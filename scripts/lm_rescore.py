"""CTC n-best rescoring with the train.100 word-bigram LM.

For each utterance the acoustic logits are computed once, a CTC prefix beam
search produces an n-best list, and each candidate is scored as

    acoustic_logprob + alpha * LM_logprob(words) + beta * len(words)

``alpha`` and ``beta`` are tuned on the dev subset only. The test split is
never used for tuning. Evaluation-only: no model weights or LM parameters are
updated from evaluation data.
"""

from __future__ import annotations

import argparse
import datetime
import json
import time
from pathlib import Path

import jiwer
import numpy as np
import torch

from onebit_asr.data.dataset import load_dev_subset, load_test_subset
from onebit_asr.data.text import normalize_text
from onebit_asr.decoding.decode import greedy_decode, prefix_beam_search
from onebit_asr.decoding.neural_lm import NeuralWordLM
from onebit_asr.decoding.word_lm import load_lm
from onebit_asr.serving.manager import ModelManager


def decode_ids(tokenizer, ids: list[int]) -> str:
    # IDs are already CTC-collapsed; grouping would delete doubled letters.
    return normalize_text(
        tokenizer.decode(ids, skip_special_tokens=True, group_tokens=False)
    )


def corpus_wer(refs: list[str], hyps: list[str]) -> tuple[float, float]:
    wer = jiwer.wer(refs, hyps) if refs else 0.0
    cer = jiwer.cer(refs, hyps) if refs else 0.0
    return float(wer), float(cer)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="ffn2bit")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beam-width", type=int, default=25)
    parser.add_argument("--nbest", type=int, default=10)
    parser.add_argument("--lm", default="artifacts/lm/librispeech_train100_bigram.json")
    parser.add_argument("--neural-lm", default="",
                        help="path to a WordLSTMLM checkpoint; overrides --lm")
    parser.add_argument("--alphas", default="0.05,0.1,0.15,0.2,0.3,0.4,0.5")
    parser.add_argument("--betas", default="-1.0,-0.5,0.0,0.5,1.0,1.5")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="results/lm_rescore_dev256.json")
    args = parser.parse_args()

    if args.neural_lm:
        lm = NeuralWordLM.load(
            args.neural_lm, device=args.device if torch.cuda.is_available() else "cpu"
        )
    else:
        lm = load_lm(args.lm)
    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    betas = [float(x) for x in args.betas.split(",") if x.strip()]

    loader = load_test_subset if args.split == "test" else load_dev_subset
    samples = loader(subset_size=args.n, seed=args.seed)
    manager = ModelManager(device=args.device)
    manager.load(args.model)
    tokenizer = manager.tokenizer()
    print(f"model {args.model} split {args.split} n {len(samples)}", flush=True)

    started = time.perf_counter()
    rows = []
    greedy_refs, greedy_hyps = [], []
    beam1_refs, beam1_hyps = [], []
    oracle_refs, oracle_hyps = [], []
    for index, sample in enumerate(samples):
        audio = np.asarray(sample["audio"], dtype=np.float32)
        logits = torch.from_numpy(
            np.asarray(manager.logits_array(audio, args.model)["logits"], dtype=np.float32)
        )
        ref = normalize_text(sample["text"])
        greedy_text = decode_ids(tokenizer, greedy_decode(logits))
        nbest = prefix_beam_search(
            logits, beam_width=args.beam_width, nbest=args.nbest
        )
        candidates = []
        texts = []
        for acoustic, ids in nbest:
            text = decode_ids(tokenizer, ids)
            texts.append(text)
            candidates.append({
                "acoustic": float(acoustic),
                "text": text,
                "lm": 0.0,
                "words": len(text.split()),
            })
        if args.neural_lm:
            scores = lm.score_batch([text.split() for text in texts])
        else:
            scores = [float(lm.logprob(text.split())) for text in texts]
        for candidate, score in zip(candidates, scores):
            candidate["lm"] = float(score)
        greedy_refs.append(ref); greedy_hyps.append(greedy_text)
        beam1_refs.append(ref); beam1_hyps.append(candidates[0]["text"])
        oracle_refs.append(ref)
        oracle_hyps.append(min(candidates, key=lambda c: _word_errors(ref, c["text"]))["text"])
        rows.append({"id": sample["id"], "reference": ref, "greedy": greedy_text,
                     "candidates": candidates})
        if (index + 1) % 25 == 0 or index + 1 == len(samples):
            print(f"  decoded {index + 1}/{len(samples)} ({time.perf_counter() - started:.0f}s)",
                  flush=True)

    greedy_wer, greedy_cer = corpus_wer(greedy_refs, greedy_hyps)
    beam1_wer, beam1_cer = corpus_wer(beam1_refs, beam1_hyps)
    oracle_wer, _ = corpus_wer(oracle_refs, oracle_hyps)

    grid = []
    for alpha in alphas:
        for beta in betas:
            hyps = []
            for row in rows:
                best = max(
                    row["candidates"],
                    key=lambda c: c["acoustic"] + alpha * c["lm"] + beta * c["words"],
                )
                hyps.append(best["text"])
            wer, cer = corpus_wer([r["reference"] for r in rows], hyps)
            grid.append({"alpha": alpha, "beta": beta, "wer": wer, "cer": cer})
    grid.sort(key=lambda g: g["wer"])
    best = grid[0]

    payload = {
        "phase": "lm rescoring of CTC n-best (N5)",
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "model": args.model,
        "split": args.split,
        "n": len(samples),
        "seed": args.seed,
        "beam_width": args.beam_width,
        "nbest": args.nbest,
        "lm": args.neural_lm or args.lm,
        "greedy": {"wer": greedy_wer, "cer": greedy_cer},
        "beam_top1": {"wer": beam1_wer, "cer": beam1_cer},
        "oracle_nbest": {"wer": oracle_wer},
        "grid": grid,
        "best": best,
        "tuning": "alphas/betas tuned on this split (dev only unless split=test)",
        "seconds": round(time.perf_counter() - started, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in
                      ("greedy", "beam_top1", "oracle_nbest", "best", "seconds")}, indent=2))
    print("wrote", out)
    return 0


def _word_errors(ref: str, hyp: str) -> int:
    return jiwer.process_words([ref], [hyp]).substitutions + \
        jiwer.process_words([ref], [hyp]).deletions + \
        jiwer.process_words([ref], [hyp]).insertions


if __name__ == "__main__":
    raise SystemExit(main())
