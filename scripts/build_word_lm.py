"""Build the word-bigram LM from LibriSpeech train.100 transcripts.

Text only (no audio is decoded): the dataset's ``text`` column is read via
``select_columns``. Used by ``scripts/lm_rescore.py``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from onebit_asr.data.text import normalize_text
from onebit_asr.decoding.word_lm import WordBigramLM, WordFourgramLM, WordTrigramLM


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train.100")
    parser.add_argument("--min-bigram-count", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--order", type=int, choices=[2, 3, 4], default=2)
    parser.add_argument("--splits", default=None, help="comma list of config:split, e.g. clean:train.100,clean:train.360")
    parser.add_argument("--out", default="artifacts/lm/librispeech_train100_bigram.json")
    args = parser.parse_args()

    from datasets import load_dataset

    started = time.perf_counter()
    specs = ([s.strip() for s in args.splits.split(",") if s.strip()]
             if args.splits else [f"clean:{args.split}"])
    text_chunks = []
    count = 0
    for spec in specs:
        config, split = spec.split(":")
        dataset = load_dataset("openslr/librispeech_asr", config, split=split)
        count += len(dataset)
        text_chunks.append(dataset.select_columns(["text"]))
    def _normalized():
        for chunk in text_chunks:
            for row in chunk:
                yield normalize_text(row["text"])
    normalized = _normalized()
    if args.order == 4:
        lm = WordFourgramLM.fit(
            normalized, min_bigram_count=args.min_bigram_count,
            min_trigram_count=args.min_bigram_count,
            min_fourgram_count=args.min_bigram_count,
        )
    elif args.order == 3:
        lm = WordTrigramLM.fit(
            normalized, min_bigram_count=args.min_bigram_count, alpha=args.alpha
        )
    else:
        lm = WordBigramLM.fit(
            normalized, min_bigram_count=args.min_bigram_count, alpha=args.alpha
        )
    out = Path(args.out)
    lm.save(out)
    summary = {
        "split": args.split,
        "utterances": count,
        "tokens": lm.total,
        "vocab": len(lm.unigram),
        "bigram_contexts": len(lm.bigram),
        "trigram_contexts": len(getattr(lm, "trigram", {})),
        "fourgram_contexts": len(getattr(lm, "fourgram", {})),
        "bytes": out.stat().st_size,
        "seconds": round(time.perf_counter() - started, 1),
        "path": str(out),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
