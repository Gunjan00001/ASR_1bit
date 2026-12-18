"""Average compatible QAT master checkpoints (weight-space soup).

All inputs must share the same architecture / layer selection / quantization
config (e.g. checkpoints from one robust run, or two FFN 2-bit robust runs).
Writes a checkpoint directory compatible with load_qat_checkpoint: averaged
FP32 master weights plus config/manifest copied from the first checkpoint.

Example:
    python scripts/soup_qat_checkpoints.py --checkpoints \\
        checkpoints/qat_ffn_2bit_robust_v2/checkpoint-2500 \\
        checkpoints/qat_ffn_2bit_robust_v2 --weights 0.5 0.5 \\
        --out checkpoints/soup_v2_2500_final
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def soup(checkpoints: list[Path], out_dir: Path, weights: list[float] | None = None) -> Path:
    if not checkpoints:
        raise ValueError("at least one checkpoint is required")
    weights = [1.0] * len(checkpoints) if weights is None else [float(w) for w in weights]
    if len(weights) != len(checkpoints):
        raise ValueError("weights length must match checkpoints")
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("weights must sum to > 0")
    files = [p / "model.safetensors" for p in checkpoints]
    for p, f in zip(checkpoints, files):
        if not f.is_file():
            raise FileNotFoundError(f"missing weights file {f}")
    out_dir.mkdir(parents=True, exist_ok=True)
    averaged: dict[str, torch.Tensor] = {}
    with safe_open(files[0], framework="pt") as first:
        keys = list(first.keys())
        sample_meta = first.metadata()
        for key in keys:
            t0 = first.get_tensor(key)
            if not t0.is_floating_point():
                averaged[key] = t0.clone()
                continue
            acc = t0.float() * weights[0]
            for path, w in zip(files[1:], weights[1:]):
                with safe_open(path, framework="pt") as fh:
                    acc.add_(fh.get_tensor(key).float(), alpha=w)
            averaged[key] = (acc / total).to(t0.dtype)
    save_file(averaged, out_dir / "model.safetensors", metadata=sample_meta)
    for name in ("config.json", "checkpoint_manifest.json"):
        src = checkpoints[0] / name
        if src.is_file():
            if name == "checkpoint_manifest.json":
                manifest = json.loads(src.read_text())
                manifest["souped_from"] = [str(p) for p in checkpoints]
                manifest["soup_weights"] = weights
                (out_dir / name).write_text(json.dumps(manifest, indent=2))
            else:
                shutil.copy2(src, out_dir / name)
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--weights", nargs="*", type=float, default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = soup([Path(p) for p in args.checkpoints], Path(args.out), args.weights)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
