"""CPU parameter-parity check for a base-3 packed checkpoint.

This checks the *deployed* ternary weight ``codes * gamma`` and every
non-ternary tensor.  It does not run streaming inference; use
``scripts/eval_streaming.py --packed-checkpoint`` and
``scripts/compare_streaming_parity.py`` for prediction parity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from asr1bit.packed.checkpoint import PackedCheckpoint
from asr1bit.packed.loader import assert_parameter_parity
from asr1bit.packed.qwen_model import load_packed_model, load_ternary_model


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--packed", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-ASR-1.7B")
    p.add_argument("--policy", default="decoder_attn_ffn")
    p.add_argument("--bit-width", type=float, default=1.58)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    source_hash = sha256_file(args.checkpoint)
    with PackedCheckpoint(args.packed) as packed:
        manifest_hash = packed.manifest.get("source", {}).get("checkpoint_sha256")
        if manifest_hash != source_hash:
            raise SystemExit(
                f"source checkpoint hash mismatch: file {source_hash} != manifest {manifest_hash}"
            )
        model_meta = packed.manifest["model"]
        baseline_wrapper, _step = load_ternary_model(
            args.checkpoint,
            args.model,
            policy=args.policy,
            bit_width=args.bit_width,
            group_size=model_meta.get("group_size"),
            learnable_scale=bool(model_meta.get("learnable_scale", True)),
            quantize_activations=bool(model_meta.get("quantize_activations", True)),
            device=args.device,
        )
        packed_wrapper, load_report, _manifest = load_packed_model(
            args.packed, device=args.device, model_name=args.model
        )
        parity = assert_parameter_parity(
            baseline_wrapper.model, packed_wrapper.model, packed
        )
        result = {
            "checkpoint": args.checkpoint,
            "checkpoint_sha256": source_hash,
            "packed": args.packed,
            "packed_file_bytes": packed.file_bytes,
            "load_report": load_report.as_dict(),
            "parameter_parity": parity,
            "wer": "NOT_RUN",
            "note": "Effective ternary weights and non-ternary state only; streaming inference is separate.",
        }
    print(json.dumps(result, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print("wrote", out)
    return 0 if parity["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
