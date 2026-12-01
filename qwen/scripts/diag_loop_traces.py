"""Token-level diagnosis of streaming repetition loops.

Runs selected LibriSpeech utterances through A (original shadow forward),
B (canonical materialized Q), and C (canonical packed Q), at selected chunk
sizes.  For every chunk it records the exact prompt tail, generated token IDs,
token probabilities, EOS probability/rank, loop onset, and LSP state.

This is diagnostic only: it does not modify weights, decoding, or the canonical
quantization semantics.

Example::

    python scripts/diag_loop_traces.py \
      --packed artifacts/stage1/base3_b12_step1600_canonical.a3p \
      --paths A,B,C --chunk-ms 160,320,1000 \
      --case 61-70970-0000=clean --case 533-131564-0006=other \
      --out artifacts/stage1/base3_loop_traces.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from run_stage1_qat import load_checkpoint, patch_outer_forward

from asr1bit.bitlinear import materialize_effective_weights
from asr1bit.data.load import iter_librispeech
from asr1bit.packed.qwen_model import load_packed_model
from asr1bit.qwen import backends
from asr1bit.qwen.stream import ChunkedStreamer, LSPState, flush_lsp
from asr1bit.replace import apply_layer_policy


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-ASR-1.7B")
    p.add_argument("--checkpoint", default="data/checkpoints/qat_stream_aligned17b12/step1600.pt")
    p.add_argument("--packed", default="artifacts/stage1/base3_b12_step1600_canonical.a3p")
    p.add_argument("--policy", default="decoder_attn_ffn")
    p.add_argument("--paths", default="A,B,C")
    p.add_argument("--chunk-ms", default="160,320,1000")
    p.add_argument("--case", action="append", required=True, metavar="ID=CONFIG")
    p.add_argument("--sample-n", type=int, default=3000)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--unfixed-token-num", type=int, default=5)
    p.add_argument("--lsp-margin-words", type=int, default=3)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default="artifacts/stage1/base3_loop_traces.json")
    return p.parse_args()


def _token_loop(ids: list[int], max_width: int = 5, min_repeats: int = 3) -> dict[str, Any] | None:
    best = None
    for width in range(1, max_width + 1):
        index = 0
        while index + width * min_repeats <= len(ids):
            unit = ids[index : index + width]
            repeats = 1
            cursor = index + width
            while ids[cursor : cursor + width] == unit:
                repeats += 1
                cursor += width
            if repeats >= min_repeats:
                score = width * repeats
                if best is None or score > best["score"]:
                    best = {
                        "unit_ids": unit,
                        "width": width,
                        "repeats": repeats,
                        "onset_token": index,
                        "score": score,
                    }
                index = cursor
            else:
                index += 1
    return best


def _load_path(path: str, args: argparse.Namespace):
    if path in {"A", "B"}:
        wrapper = backends.load_model(
            args.model,
            backend="transformers",
            dtype=torch.float32,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
        )
        model = wrapper.model
        patch_outer_forward(model)
        apply_layer_policy(
            model,
            args.policy,
            bit_width=1.58,
            group_size=None,
            learnable_scale=True,
        )
        model.to(args.device)
        step = load_checkpoint(args.checkpoint, model)
        materialized = 0
        if path == "B":
            materialized = materialize_effective_weights(model)
        print(f"{path}: restored checkpoint step {step}; materialized={materialized}", flush=True)
    elif path == "C":
        wrapper, report, _manifest = load_packed_model(
            args.packed, device=args.device, model_name=args.model
        )
        model = wrapper.model
        patch_outer_forward(model)
        print(f"C: packed load {report.as_dict()}", flush=True)
    else:
        raise ValueError(f"unknown path: {path}")
    model.eval()
    return wrapper


def _find_utterances(cases: list[tuple[str, str]], sample_n: int) -> dict[str, Any]:
    wanted = {utterance_id for utterance_id, _config in cases}
    found: dict[str, Any] = {}
    for config in sorted({config for _, config in cases}):
        for utterance in iter_librispeech(config, "test", sample_n=sample_n, sample_seed=0):
            if utterance.id in wanted:
                found[utterance.id] = utterance
            if len(found) == len(wanted):
                return found
    missing = sorted(wanted - set(found))
    if missing:
        raise SystemExit(f"utterances not found in sampled split: {missing}")
    return found


def _run_case(
    wrapper,
    utterance,
    *,
    chunk_ms: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    inner = wrapper.model
    processor = wrapper.processor
    tokenizer = processor.tokenizer
    eos_id = tokenizer.eos_token_id
    traces: list[dict[str, Any]] = []
    states: list[dict[str, Any]] = []
    chunk_counter = {"index": 0}

    def decode_fn(prompt: str, audio: np.ndarray) -> str:
        started = time.perf_counter()
        inputs = processor(
            text=[prompt],
            audio=[np.asarray(audio, dtype=np.float32)],
            return_tensors="pt",
            padding=True,
        )
        inputs = inputs.to(inner.device).to(inner.dtype)
        with torch.no_grad():
            generated = inner.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                output_scores=True,
            )
        prompt_len = inputs["input_ids"].shape[1]
        ids = generated.sequences[0, prompt_len:].tolist()
        scores = generated.scores or ()
        token_rows = []
        for token_id, score in zip(ids, scores):
            logits = score[0].float()
            probabilities = torch.softmax(logits, dim=-1)
            eos_probability = float(probabilities[eos_id])
            eos_rank = int((logits > logits[eos_id]).sum())
            top_values, top_ids = torch.topk(probabilities, k=5)
            token_rows.append(
                {
                    "token_id": int(token_id),
                    "token": tokenizer.decode([int(token_id)]),
                    "probability": float(probabilities[token_id]),
                    "eos_probability": eos_probability,
                    "eos_rank": eos_rank,
                    "top_ids": [int(value) for value in top_ids.tolist()],
                    "top_tokens": [tokenizer.decode([int(value)]) for value in top_ids.tolist()],
                    "top_probabilities": [float(value) for value in top_values.tolist()],
                }
            )
        text = processor.batch_decode(
            generated.sequences[:, prompt_len:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        loop = _token_loop(ids) if len(ids) >= 3 else None
        traces.append(
            {
                "chunk": chunk_counter["index"],
                "audio_sec": round(float(audio.shape[0]) / 16000.0, 3),
                "prompt_chars": len(prompt),
                "prompt_tail": prompt[-160:],
                "generated_tokens": len(ids),
                "eos_emitted": eos_id in ids,
                "text": text,
                "loop": loop,
                "tokens": token_rows,
                "decode_sec": time.perf_counter() - started,
            }
        )
        chunk_counter["index"] += 1
        return text

    streamer = ChunkedStreamer(
        decode_fn,
        backends.TokenizerCodec(tokenizer),
        chunk_size_sec=chunk_ms / 1000.0,
        unfixed_chunk_num=2,
        unfixed_token_num=args.unfixed_token_num,
    )
    prompt_raw = wrapper._build_text_prompt(context="", force_language=None)
    state = streamer.init_state(prompt_raw=prompt_raw)
    lsp = LSPState(margin_words=args.lsp_margin_words, truncate_loops=True)
    step_samples = max(1, round(chunk_ms / 1000.0 * 16000))
    with torch.no_grad():
        for position in range(0, utterance.audio.shape[0], step_samples):
            streamer.push(utterance.audio[position : position + step_samples], state)
            lsp.update(state.text)
            states.append(
                {
                    "chunk": chunk_counter["index"] - 1,
                    "audio_sec": round(min(position + step_samples, utterance.audio.shape[0]) / 16000.0, 3),
                    "state_text": state.text,
                    "lsp_revisions": lsp.revisions,
                    "lsp_loop_truncations": lsp.loop_truncations,
                }
            )
        streamer.finish(state)
        lsp.update(state.text)
        committed = flush_lsp(lsp)

    return {
        "chunk_ms": chunk_ms,
        "utterance_id": utterance.id,
        "reference": utterance.text,
        "duration": utterance.duration,
        "final_raw_text": state.text,
        "final_lsp_text": committed,
        "lsp_revisions": lsp.revisions,
        "lsp_loop_truncations": lsp.loop_truncations,
        "chunks": traces,
        "states": states,
    }


def main() -> int:
    args = parse_args()
    paths = [item.strip() for item in args.paths.split(",") if item.strip()]
    chunk_sizes = [int(item) for item in args.chunk_ms.split(",") if item.strip()]
    cases = []
    for item in args.case:
        if "=" not in item:
            raise SystemExit(f"--case must be ID=CONFIG, got {item!r}")
        utterance_id, config = item.split("=", 1)
        if config not in {"clean", "other"}:
            raise SystemExit(f"invalid config in case: {config}")
        cases.append((utterance_id, config))

    utterances = _find_utterances(cases, args.sample_n)
    results: dict[str, Any] = {
        "experiment": "base3_loop_traces",
        "model": args.model,
        "checkpoint": args.checkpoint,
        "packed": args.packed,
        "paths": paths,
        "chunk_ms": chunk_sizes,
        "cases": cases,
        "results": {},
    }
    for path in paths:
        wrapper = _load_path(path, args)
        results["results"][path] = {}
        for utterance_id, config in cases:
            utterance = utterances[utterance_id]
            results["results"][path][utterance_id] = {}
            for chunk_ms in chunk_sizes:
                print(
                    f"=== {path} {utterance_id} ({config}) chunk {chunk_ms} ms ===",
                    flush=True,
                )
                results["results"][path][utterance_id][str(chunk_ms)] = _run_case(
                    wrapper, utterance, chunk_ms=chunk_ms, args=args
                )
        del wrapper
        torch.cuda.empty_cache()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    summary = {}
    for path, by_id in results["results"].items():
        summary[path] = {}
        for utterance_id, by_chunk in by_id.items():
            summary[path][utterance_id] = {
                chunk: {
                    "final_lsp_text": value["final_lsp_text"][:200],
                    "lsp_revisions": value["lsp_revisions"],
                    "lsp_loop_truncations": value["lsp_loop_truncations"],
                    "loop_chunks": [
                        trace["chunk"] for trace in value["chunks"] if trace["loop"] is not None
                    ],
                }
                for chunk, value in by_chunk.items()
            }
    print(json.dumps(summary, indent=2))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
