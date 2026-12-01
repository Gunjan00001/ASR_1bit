"""Verify canonical ternary codes against the checkpoint and a packed artifact.

This is a tensor-level diagnostic.  It does not load the ASR model, run
inference, or produce WER.  It answers:

* how many codes the canonical rule changes versus the legacy CPU FP32 rule;
* whether a packed artifact's codes match the canonical codes;
* whether materialization (B) and packed loading (C) produce the same effective
  weights when both use the canonical gamma;
* what the legacy per-device gamma would have done instead.

Usage::

    PYTHONPATH=src python scripts/verify_canonical_ternary.py \
      --checkpoint data/checkpoints/qat_stream_aligned17b12/step1600.pt \
      --packed artifacts/stage1/base3_b12_step1600.a3p \
      --out artifacts/stage1/base3_canonical_verification.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from asr1bit.packed.checkpoint import PackedCheckpoint
from asr1bit.quant import (
    canonical_ternary_codes,
    canonical_ternary_scale,
    quantize_ternary,
)

DEFAULT_CHECKPOINT = Path("data/checkpoints/qat_stream_aligned17b12/step1600.pt")
DEFAULT_PACKED = Path("artifacts/stage1/base3_b12_step1600.a3p")
DEFAULT_OUT = Path("artifacts/stage1/base3_canonical_verification.json")
PROBLEM_LAYER = "thinker.model.layers.2.self_attn.q_proj"
PROBLEM_INDEX = (656, 300)


def _code_details(
    name: str,
    weight: torch.Tensor,
    log_scale: torch.Tensor,
    codes_old: torch.Tensor,
    codes_canonical: torch.Tensor,
    packed_codes: torch.Tensor | None,
) -> list[dict[str, Any]]:
    mask = codes_old != codes_canonical
    if packed_codes is not None:
        mask = mask | (codes_canonical != packed_codes)
    flat = mask.reshape(-1).nonzero().reshape(-1)
    if flat.numel() == 0:
        return []
    weight_flat = weight.reshape(-1)
    old_flat = codes_old.reshape(-1)
    canonical_flat = codes_canonical.reshape(-1)
    packed_flat = packed_codes.reshape(-1) if packed_codes is not None else None
    gamma32 = canonical_ternary_scale(log_scale, dtype=torch.float32)
    gamma64 = gamma32.double()
    rows = []
    for index in flat.tolist():
        row, col = divmod(index, weight.shape[1])
        value = weight_flat[index].double()
        rows.append(
            {
                "layer": name,
                "row": row,
                "col": col,
                "flat_index": index,
                "weight": float(weight_flat[index]),
                "log_scale": float(log_scale.reshape(-1)[0]),
                "gamma_canonical": float(gamma32.reshape(-1)[0]),
                "ratio_fp64": float(value / gamma64.reshape(-1)[0]),
                "code_old_cpu_fp32": int(old_flat[index]),
                "code_canonical": int(canonical_flat[index]),
                "code_packed": int(packed_flat[index]) if packed_flat is not None else None,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--packed", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    payload = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False, mmap=True
    )
    shadows = payload["shadows"]
    packed = PackedCheckpoint(args.packed) if args.packed is not None else None
    entries = {entry.name: entry for entry in packed.ternary} if packed else {}

    total_elements = 0
    layers = 0
    old_code_diffs = 0
    packed_code_diffs = 0
    packed_code_diff_layers = 0
    exact_half = 0
    b_vs_c_weight_diffs = 0
    b_vs_c_max_abs = 0.0
    legacy_weight_diffs = 0
    legacy_max_abs = 0.0
    details: list[dict[str, Any]] = []
    problem: dict[str, Any] | None = None

    for key in sorted(shadows):
        if not key.endswith(".weight"):
            continue
        name = key[: -len(".weight")]
        scale_key = name + ".weight_scale"
        if scale_key not in shadows:
            continue
        weight = shadows[key]
        if weight.ndim != 2:
            continue
        log_scale = shadows[scale_key].detach().cpu().float()

        old_gamma = log_scale.exp().clamp(min=1e-8, max=1.0)
        old_codes, _ = quantize_ternary(weight, gamma=old_gamma)
        old_codes = old_codes.to(torch.int8)
        canonical_codes = canonical_ternary_codes(weight, log_scale)
        canonical_gamma32 = canonical_ternary_scale(log_scale, dtype=torch.float32)

        ratio = weight.detach().cpu().double() / canonical_gamma32.double().reshape(-1, 1)
        exact_half += int((ratio.abs() == 0.5).sum())

        diff = int((old_codes != canonical_codes).sum())
        old_code_diffs += diff
        total_elements += weight.numel()
        layers += 1

        packed_codes = None
        if packed is not None:
            entry = entries.get(name)
            if entry is None:
                raise SystemExit(f"packed artifact has no ternary entry for {name}")
            packed_codes, _scale_log = packed.read_ternary(entry)
            packed_diff = int((packed_codes != canonical_codes).sum())
            packed_code_diffs += packed_diff
            if packed_diff:
                packed_code_diff_layers += 1

            # B: canonical materialization. C: packed codes with canonical gamma.
            gamma32 = canonical_gamma32
            b_effective = canonical_codes.float() * gamma32
            c_effective = packed_codes.float() * gamma32
            weight_diff = int((b_effective != c_effective).sum())
            b_vs_c_weight_diffs += weight_diff
            if weight_diff:
                b_vs_c_max_abs = max(
                    b_vs_c_max_abs,
                    float((b_effective - c_effective).abs().max()),
                )

            # Legacy loader: packed codes with per-device FP32 exp gamma.
            legacy_effective = packed_codes.float() * old_gamma
            legacy_diff = int((legacy_effective != b_effective).sum())
            legacy_weight_diffs += legacy_diff
            if legacy_diff:
                legacy_max_abs = max(
                    legacy_max_abs, float((legacy_effective - b_effective).abs().max())
                )

        details.extend(
            _code_details(
                name, weight, log_scale, old_codes, canonical_codes, packed_codes
            )
        )

        if name == PROBLEM_LAYER:
            index = PROBLEM_INDEX
            value = weight[index].item()
            gamma32 = canonical_ternary_scale(log_scale, dtype=torch.float32)
            problem = {
                "layer": name,
                "row_col": list(index),
                "weight": value,
                "log_scale": float(log_scale.reshape(-1)[0]),
                "gamma_canonical": float(gamma32.reshape(-1)[0]),
                "ratio_fp64": float(
                    weight[index].double() / gamma32.double().reshape(-1)[0]
                ),
                "code_old_cpu_fp32": int(old_codes[index]),
                "code_canonical": int(canonical_codes[index]),
                "code_packed": (
                    int(packed_codes[index]) if packed_codes is not None else None
                ),
                "canonical_effective_weight": float(
                    canonical_codes[index].item() * gamma32.reshape(-1)[0].item()
                ),
            }

    if packed is not None:
        packed.close()

    result = {
        "experiment": "canonical_ternary_verification",
        "checkpoint": str(args.checkpoint),
        "packed": str(args.packed) if args.packed is not None else None,
        "layers": layers,
        "elements": total_elements,
        "canonical_rule": (
            "gamma=fp32(exp_fp64(log_scale)) clamped [1e-8,1]; "
            "ratio=fp64(weight)/fp64(gamma); round-half-to-even; clamp [-1,1]"
        ),
        "old_cpu_fp32_vs_canonical_code_differences": old_code_diffs,
        "old_cpu_fp32_vs_canonical_fraction": old_code_diffs / total_elements,
        "canonical_vs_packed_code_differences": (
            packed_code_diffs if packed is not None else None
        ),
        "canonical_vs_packed_differing_layers": (
            packed_code_diff_layers if packed is not None else None
        ),
        "exact_half_ratio_count": exact_half,
        "b_vs_c_canonical_effective_weight_differences": (
            b_vs_c_weight_diffs if packed is not None else None
        ),
        "b_vs_c_canonical_max_abs_weight_error": (
            b_vs_c_max_abs if packed is not None else None
        ),
        "b_vs_legacy_loader_effective_weight_differences": (
            legacy_weight_diffs if packed is not None else None
        ),
        "b_vs_legacy_loader_max_abs_weight_error": (
            legacy_max_abs if packed is not None else None
        ),
        "problematic_index": problem,
        "changed_code_details": details[:50],
        "wer": "NOT_RUN",
        "note": (
            "Tensor-level canonical parity only. B is canonical materialization; "
            "C is packed codes with canonical gamma. The legacy comparison uses "
            "the old CPU FP32 exp gamma to show why device-independent gamma is "
            "required."
        ),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "layers",
                    "elements",
                    "old_cpu_fp32_vs_canonical_code_differences",
                    "canonical_vs_packed_code_differences",
                    "b_vs_c_canonical_effective_weight_differences",
                    "b_vs_c_canonical_max_abs_weight_error",
                    "b_vs_legacy_loader_effective_weight_differences",
                    "exact_half_ratio_count",
                    "problematic_index",
                    "wer",
                )
            },
            indent=2,
        )
    )
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
