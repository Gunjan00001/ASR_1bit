"""Audit int4 scale choices on the authoritative b12 decoder projections.

Read-only.  For every 196 decoder projection we compare candidate step sizes
against the learned ternary scale and record relative weight error, clipping,
and code utilization.  This explains the pilot initialization decision; it is
not a WER experiment.

Run::

    PYTHONPATH=src python scripts/audit_int4_scales.py \
      --checkpoint data/checkpoints/qat_stream_aligned17b12/step1600.pt \
      --out artifacts/stage1/int4_scale_audit.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import torch

from asr1bit.quant import dequantize_weights, quantize_int4, quantize_ternary

PROJ = re.compile(r"(?:^|\.)(self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)\.weight$")


def _rel_error(original: torch.Tensor, dequantized: torch.Tensor) -> float:
    denominator = float(original.float().norm())
    return float((dequantized.float() - original.float()).norm()) / denominator if denominator else 0.0


def _sample(weight: torch.Tensor, limit: int = 50_000) -> torch.Tensor:
    flat = weight.detach().float().reshape(-1)
    step = max(1, flat.numel() // limit)
    return flat[::step]


def _int4(weight: torch.Tensor, gamma: torch.Tensor | None, group_size: int | None = None) -> tuple[float, int, float, float]:
    q, scale = quantize_int4(weight, group_size=group_size, gamma=gamma)
    dequant = dequantize_weights(q, scale, group_size=group_size)
    safe = scale.clamp(min=1e-12)
    ratio = weight / safe
    clipped = int(((ratio > 7) | (ratio < -8)).sum().item())
    sampled_q = _sample(q)
    return (
        _rel_error(weight, dequant),
        int(torch.unique(sampled_q).numel()),
        clipped / weight.numel(),
        float((sampled_q == 0).float().mean()),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="artifacts/stage1/int4_scale_audit.json")
    args = parser.parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    shadows = payload.get("shadows", {})
    rows = []
    for key, weight in shadows.items():
        if not key.endswith(".weight") or weight.ndim != 2 or not PROJ.search(key):
            continue
        name = key[:-7]
        scale_key = key[:-7] + ".weight_scale"
        learned = shadows.get(scale_key)
        learned_gamma = float(learned.exp().reshape(-1)[0]) if learned is not None and learned.numel() == 1 else None
        mean_abs = float(weight.abs().mean())
        max_abs = float(weight.abs().max())
        std = float(weight.std())
        # Quantiles are expensive on 5M-element projections; a deterministic
        # 50k sample is sufficient for the scale audit and is reported as such.
        sampled_abs = _sample(weight.abs())
        q99 = float(torch.quantile(sampled_abs, 0.99))
        q999 = float(torch.quantile(sampled_abs, 0.999))
        candidates = {
            "max_over_8": max_abs / 8.0,
            "max_over_7": max_abs / 7.0,
            "mean_abs": mean_abs,
            "lsq_2mean_sqrt7": 2.0 * mean_abs / math.sqrt(7.0),
            "q999_over_8": q999 / 8.0,
        }
        ternary_q, ternary_scale = quantize_ternary(
            weight, gamma=torch.tensor(learned_gamma) if learned_gamma is not None else None
        )
        ternary_error = _rel_error(weight, dequantize_weights(ternary_q, ternary_scale))
        row = {
            "layer": name,
            "params": int(weight.numel()),
            "max_abs": max_abs,
            "mean_abs": mean_abs,
            "std": std,
            "q99": q99,
            "q999": q999,
            "max_over_mean": max_abs / mean_abs if mean_abs else None,
            "learned_ternary_gamma": learned_gamma,
            "ternary_relative_error": ternary_error,
            "int4": {},
        }
        for candidate, gamma in candidates.items():
            error, unique, clipped, zero_frac = _int4(weight, torch.tensor(gamma))
            if not rows:
                print("auditing first layer", name, flush=True)
            row["int4"][candidate] = {
                "gamma": gamma,
                "relative_error": error,
                "unique_codes": unique,
                "clipped_fraction": clipped,
                "zero_code_fraction": zero_frac,
            }
        # Per-channel max/8 is an audit reference, not the one-variable candidate.
        pc_error, pc_unique, pc_clipped, _ = _int4(weight, None, group_size=weight.shape[1])
        row["int4"]["per_channel_max_over_8"] = {
            "gamma": None,
            "relative_error": pc_error,
            "unique_codes": pc_unique,
            "clipped_fraction": pc_clipped,
            "zero_code_fraction": None,
        }
        rows.append(row)
        if len(rows) % 25 == 0:
            print(f"audited {len(rows)} layers", flush=True)
    if not rows:
        raise SystemExit("no decoder projections found")

    def weighted(key: str) -> float:
        total = sum(row["params"] for row in rows)
        return sum(row[key] * row["params"] for row in rows) / total

    summary = {
        "checkpoint": args.checkpoint,
        "layers": len(rows),
        "params": sum(row["params"] for row in rows),
        "weighted_ternary_relative_error": weighted("ternary_relative_error"),
        "weighted_int4_relative_error": {
            name: sum(row["int4"][name]["relative_error"] * row["params"] for row in rows)
            / sum(row["params"] for row in rows)
            for name in rows[0]["int4"]
        },
        "mean_gamma": {
            name: sum(row["int4"][name]["gamma"] * row["params"] for row in rows if row["int4"][name]["gamma"] is not None)
            / sum(row["params"] for row in rows if row["int4"][name]["gamma"] is not None)
            for name in rows[0]["int4"]
            if rows[0]["int4"][name]["gamma"] is not None
        },
        "weighted_clipped_fraction": {
            name: sum(row["int4"][name]["clipped_fraction"] * row["params"] for row in rows)
            / sum(row["params"] for row in rows)
            for name in rows[0]["int4"]
        },
        "wer": "NOT_RUN",
        "note": "Weight-space scale audit only; not WER. The corrected pilot used max_over_8 per tensor.",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "layers": rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
