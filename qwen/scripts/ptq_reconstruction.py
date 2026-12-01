"""Layer-wise calibrated-PTQ reconstruction diagnostic.

This script is deliberately **not** an evaluator.  It consumes decoder
projection weights (from a QAT shadow checkpoint or an fp16 safetensors shard),
quantizes each layer at 2/3/4/8-bit affine PTQ, and reports:

* relative weight reconstruction error at each width;
* actual packed bytes (codes + fp16 scale/zero-point metadata);
* a sensitivity-guided mixed-bit plan under an average-bit target.

There is no PTQ inference path in the repository yet, so ``wer`` is always
``NOT_RUN`` in the output.  Activation calibration is implemented in
``asr1bit.ptq.calibration`` and tested separately; it is not silently replaced
by weight reconstruction.

Usage::

    PYTHONPATH=src python scripts/ptq_reconstruction.py \
      --checkpoint data/checkpoints/qat_stream_aligned17b12/step1600.pt \
      --sensitivity artifacts/stage1/layer_sensitivity.json \
      --base-bytes 4698521512 \
      --target-bits 2.5,3.0,4.0 \
      --out-dir artifacts/stage1/ptq_prototype
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from asr1bit.ptq.diagnostics import (
    build_plan,
    load_qat_weights,
    load_safetensors_shards,
    load_sensitivity,
    profile_layers,
    write_diagnostics,
)


def parse_bits(text: str) -> tuple[int, ...]:
    values = tuple(sorted({int(part.strip()) for part in text.split(",") if part.strip()}))
    if not values or any(value not in (2, 3, 4, 8) for value in values):
        raise argparse.ArgumentTypeError("bits must be a comma list from {2,3,4,8}")
    return values


def parse_targets(text: str) -> tuple[float, ...]:
    values = tuple(float(part.strip()) for part in text.split(",") if part.strip())
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("target bits must be positive")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", help="QAT shadow checkpoint.")
    source.add_argument(
        "--safetensors", action="append",
        help="fp16/bf16 safetensors shard; repeat for a sharded checkpoint.",
    )
    parser.add_argument("--sensitivity", required=True, help="layer_sensitivity.json")
    parser.add_argument(
        "--calibration", default=None,
        help="Optional activation calibration JSON from scripts/calibrate_ptq_activations.py.",
    )
    parser.add_argument("--bits", type=parse_bits, default=(2, 3, 4, 8))
    parser.add_argument("--target-bits", type=parse_targets, default=(2.5, 3.0, 4.0))
    parser.add_argument(
        "--granularity", choices=("per_tensor", "per_channel", "per_group"),
        default="per_channel",
    )
    parser.add_argument("--group-size", type=int, default=0)
    parser.add_argument("--max-layers", type=int, default=0)
    parser.add_argument("--base-bytes", type=int, default=0,
                        help="Measured full bf16 model bytes, for effective-size reporting.")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    max_layers = args.max_layers or None
    if args.checkpoint:
        weights = load_qat_weights(args.checkpoint, max_layers=max_layers)
        source_name = args.checkpoint
        source_kind = "qat_shadow_fp32"
    else:
        weights = load_safetensors_shards(args.safetensors, max_layers=max_layers)
        source_name = list(args.safetensors)
        source_kind = "safetensors_shards"
    sensitivity = load_sensitivity(args.sensitivity)
    missing = sorted(set(weights) - set(sensitivity))
    activation_scale = None
    calibration_note = "NOT_RUN_FOR_1.7B"
    if args.calibration:
        calibration = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
        calibration_layers = calibration.get("layers", {})
        # q0.99 is a bounded activation magnitude; fall back to absmax.
        activation_scale = {
            name: float(values.get("q0.99", values.get("absmax", 1.0)))
            for name, values in calibration_layers.items()
        }
        calibration_note = f"USED:{args.calibration}"
    profiles = profile_layers(
        weights,
        sensitivity,
        bits=args.bits,
        granularity=args.granularity,
        group_size=args.group_size or None,
        activation_scale=activation_scale,
    )
    plans = [
        build_plan(profiles, target, options=args.bits)
        for target in args.target_bits
    ]
    quantized_params = sum(profile.params for profile in profiles)
    non_quantized_bytes = None
    total_params = None
    if args.base_bytes > 0:
        non_quantized_bytes = int(args.base_bytes) - quantized_params * 2
        total_params = int(args.base_bytes) // 2
        if non_quantized_bytes < 0:
            raise SystemExit("--base-bytes is smaller than the bf16 decoder weights")
    metadata = {
        "source": source_name,
        "source_kind": source_kind,
        "granularity": args.granularity,
        "group_size": args.group_size or None,
        "bits": list(args.bits),
        "target_bits": list(args.target_bits),
        "quantized_layers": len(profiles),
        "quantized_params": quantized_params,
        "calibration": calibration_note,
        "calibration_note": (
            "ActivationObserver is implemented and tested; if --calibration is "
            "absent, task sensitivity is the committed first-order screen from "
            "the calibration train split and reconstruction is weight-only."
        ),
        "activation_weighted_reconstruction": activation_scale is not None,
        "sensitivity_layers_missing": missing,
        "wer": "NOT_RUN",
    }
    paths = write_diagnostics(
        profiles,
        plans,
        args.out_dir,
        metadata=metadata,
        non_quantized_bytes=non_quantized_bytes,
        total_params=total_params,
    )
    summary = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    summary["artifacts"] = {key: str(value) for key, value in paths.items()}
    # Persist the artifact map in the same summary, without touching a WER field.
    paths["summary_json"].write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
