"""Quantify the fp32-shadow STE term that base-3 packing cannot preserve.

``BitLinear._quantized_weight`` at alpha=1 evaluates approximately
``W + (Q - W)``, where ``W`` is the fp32 shadow and ``Q = codes * gamma``.
A packed model sets ``W = Q``, so its forward evaluates exactly ``Q``.  These
are mathematically equal but not bit-identical in float32.  This script
measures that difference from the authoritative checkpoint; it is a diagnostic,
not WER.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from asr1bit.quant import (
    canonical_ternary_codes,
    canonical_ternary_scale,
    dequantize_weights,
)

CHECKPOINT = Path("data/checkpoints/qat_stream_aligned17b12/step1600.pt")


def main() -> int:
    payload = torch.load(
        CHECKPOINT, map_location="cpu", weights_only=False, mmap=True
    )
    shadows = payload["shadows"]
    rows = []
    total = 0
    changed = 0
    max_abs = 0.0
    for key, weight in shadows.items():
        if not key.endswith(".weight") or weight.ndim != 2:
            continue
        scale = shadows.get(key[:-7] + ".weight_scale")
        if scale is None:
            continue
        gamma = canonical_ternary_scale(scale, dtype=weight.dtype)
        q = canonical_ternary_codes(weight, scale)
        effective = dequantize_weights(q.to(weight.dtype), gamma)
        # This is the exact alpha=1 expression in BitLinear._quantized_weight.
        ste_value = weight + (effective - weight)
        delta = ste_value - effective
        mismatch = int((delta != 0).sum().item())
        layer_max = float(delta.abs().max().item()) if delta.numel() else 0.0
        total += weight.numel()
        changed += mismatch
        max_abs = max(max_abs, layer_max)
        rows.append(
            {
                "layer": key[:-7],
                "elements": weight.numel(),
                "changed_elements": mismatch,
                "fraction": mismatch / weight.numel() if weight.numel() else 0.0,
                "max_abs_delta": layer_max,
            }
        )
    result = {
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": "0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345",
        "layers": len(rows),
        "elements": total,
        "changed_elements": changed,
        "changed_fraction": changed / total if total else 0.0,
        "max_abs_forward_delta": max_abs,
        "worst_layers": sorted(rows, key=lambda row: -row["max_abs_delta"])[:10],
        "wer": "NOT_RUN",
        "note": (
            "A packed model sets W=Q, producing exactly Q; the original alpha=1 "
            "forward produces W+(Q-W), which differs by float32 rounding. "
            "This is sufficient to change greedy streaming tokens."
        ),
    }
    out = Path("artifacts/stage1/base3_forward_parity_canonical.json")
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in (
        "layers", "elements", "changed_elements", "changed_fraction",
        "max_abs_forward_delta", "wer"
    )}, indent=2))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
