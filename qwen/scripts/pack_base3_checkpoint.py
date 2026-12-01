"""Build a base-3 packed checkpoint from the authoritative ternary QAT model.

This script is read-only with respect to the source checkpoint.  It stores the
learned-gamma codes, raw log-scales, and every non-ternary tensor, and never
retrains or edits the model.

Usage::

    PYTHONPATH=src python scripts/pack_base3_checkpoint.py \
      --checkpoint data/checkpoints/qat_stream_aligned17b12/step1600.pt \
      --out artifacts/stage1/base3_b12_step1600.a3p \
      --summary artifacts/stage1/base3_b12_step1600_summary.json \
      --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from asr1bit.packed.checkpoint import PackedCheckpoint, write_packed_checkpoint
from asr1bit.packed.loader import assert_parameter_parity
from asr1bit.packed.qwen_model import load_packed_model, load_ternary_model


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--summary", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--policy", default=None)
    p.add_argument("--bit-width", type=float, default=None)
    p.add_argument("--group-size", type=int, default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--verify", action="store_true", help="Load the packed file into a fresh model and compare.")
    p.add_argument("--created-utc", default=None)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = payload.get("config", {})
    shadows = payload.get("shadows", {})
    if not shadows:
        raise SystemExit("checkpoint has no shadows")
    model_name = args.model or config.get("model")
    if not model_name:
        raise SystemExit("--model is required (checkpoint config has no model)")
    policy = args.policy or config.get("policy", "decoder_attn_ffn")
    bit_width = args.bit_width if args.bit_width is not None else float(config.get("bit_width", 1.58))
    cfg_group = config.get("group_size", 0)
    group_size = args.group_size if args.group_size is not None else (cfg_group or None)
    learnable_scale = bool(config.get("learnable_scale", 1))
    if abs(bit_width - 1.58) > 1e-9:
        raise SystemExit(f"this packer stores ternary only; checkpoint bit width is {bit_width}")
    del payload

    print(
        f"source {checkpoint} | model {model_name} | policy {policy} | "
        f"bit_width {bit_width} | group_size {group_size}",
        flush=True,
    )
    source_hash = sha256_file(checkpoint)
    wrapper, step = load_ternary_model(
        checkpoint,
        model_name,
        policy=policy,
        bit_width=bit_width,
        group_size=group_size,
        learnable_scale=learnable_scale,
        quantize_activations=True,
        device=args.device,
    )
    print(f"loaded checkpoint step {step}; source sha256 {source_hash}", flush=True)
    summary = write_packed_checkpoint(
        wrapper.model,
        args.out,
        model_name=model_name,
        policy=policy,
        bit_width=bit_width,
        group_size=group_size,
        learnable_scale=learnable_scale,
        quantize_activations=True,
        source_checkpoint=str(checkpoint),
        source_checkpoint_sha256=source_hash,
        created_utc=args.created_utc,
        overwrite=args.overwrite,
    )
    report = summary.as_dict()
    report.update(
        {
            "source_checkpoint": str(checkpoint),
            "source_checkpoint_sha256": source_hash,
            "source_checkpoint_step": step,
            "packing": "base3 learned-gamma codes + bf16-exact nonternary state",
            "wer": "NOT_RUN",
        }
    )
    if args.verify:
        packed_wrapper, load_report, _manifest = load_packed_model(
            args.out, device=args.device, model_name=model_name
        )
        with PackedCheckpoint(args.out) as packed:
            parity = assert_parameter_parity(wrapper.model, packed_wrapper.model, packed)
        report["parameter_parity"] = parity
        report["load_report"] = load_report.as_dict()
        if not parity["pass"]:
            print(json.dumps(report, indent=2))
            return 2
    print(json.dumps(report, indent=2))
    if args.summary:
        out = Path(args.summary)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
