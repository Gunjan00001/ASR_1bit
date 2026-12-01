"""Collect deterministic activation statistics for the PTQ prototype.

This is a **calibration-only** pass: no parameter updates, no WER.  It loads a
few training audio utterances (the QAT cache), runs the fp16/fp32 model once,
and records input activation magnitudes at each decoder projection.  The
calibration set is separate from the fixed 50/100 test IDs.

The 1.7B model can run on CPU for a small calibration batch, but it is slow; the
script records device, dtype, utterance IDs and layer count so the result cannot
be mistaken for a full evaluation.

Run::

    PYTHONPATH=src python scripts/calibrate_ptq_activations.py \
      --n 2 --out artifacts/stage1/ptq_calibration.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from asr1bit.data.load import load_utterance_cache
from asr1bit.ptq.calibration import collect_activation_stats
from asr1bit.ptq.diagnostics import is_decoder_projection
from asr1bit.qwen import backends
from asr1bit.train.dataset import build_examples, collate
from asr1bit.train.model_prep import patch_outer_forward


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-ASR-1.7B")
    parser.add_argument("--cache", default="data/qat_clean_train.100_n8000.pt")
    parser.add_argument("--n", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--max-samples-per-layer", type=int, default=4096)
    parser.add_argument("--out", default="artifacts/stage1/ptq_calibration.json")
    args = parser.parse_args()

    started = time.perf_counter()
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    utterances = load_utterance_cache(args.cache)[: args.n]
    wrapper = backends.load_model(
        args.model, backend="transformers", dtype=dtype, device=args.device,
        max_new_tokens=32,
    )
    model = wrapper.model
    patch_outer_forward(model)
    processor = wrapper.processor
    examples = build_examples(utterances, processor)
    batches = [collate([example], processor) for example in examples]
    layer_names = [
        name for name, module in model.named_modules()
        if is_decoder_projection(name + ".weight")
    ]
    stats = collect_activation_stats(
        model,
        layer_names,
        batches,
        lambda m, batch: m(**batch),
        max_batches=args.n,
        max_samples_per_layer=args.max_samples_per_layer,
    )
    payload = {
        "model": args.model,
        "cache": args.cache,
        "device": args.device,
        "dtype": args.dtype,
        "calibration_n": len(batches),
        "utterance_ids": [utterance.id for utterance in utterances],
        "layers": {name: observer.state() for name, observer in stats.items()},
        "seconds": time.perf_counter() - started,
        "wer": "NOT_RUN",
        "note": (
            "Audio-derived training activations; calibration only. "
            "No test utterance was used and no WER was evaluated."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"layers": len(stats), "calibration_n": len(batches), "out": str(out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
