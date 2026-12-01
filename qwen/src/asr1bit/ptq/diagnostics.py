"""Layer-wise PTQ reconstruction diagnostics and plan construction.

The functions here operate on an explicit state mapping of decoder projection
weights.  They never load a full ASR model, never run the evaluator, and never
write a WER field.  A reconstruction number is a weight-space diagnostic only.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Mapping
from pathlib import Path

import torch

from .allocation import AllocationPlan, LayerProfile, greedy_allocation
from .quantization import QuantizedWeight, quantize_weight, relative_error

PROJ = re.compile(r"(?:^|\.)(self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)\.weight$")


def is_decoder_projection(name: str) -> bool:
    return "audio_tower" not in name and bool(PROJ.search(name))


def layer_name(key: str) -> str:
    return key.removesuffix(".weight")


def load_qat_weights(checkpoint: str | Path, *, max_layers: int | None = None) -> dict[str, torch.Tensor]:
    """Read decoder projection weights from a QAT shadow checkpoint."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    shadows = payload.get("shadows", {})
    weights = {
        layer_name(key): tensor.float()
        for key, tensor in shadows.items()
        if key.endswith(".weight") and tensor.ndim == 2 and is_decoder_projection(key)
    }
    if max_layers is not None:
        weights = dict(sorted(weights.items())[:max_layers])
    if not weights:
        raise ValueError(f"no decoder projection weights in {checkpoint}")
    return weights


def load_safetensors_weights(
    path: str | Path, *, max_layers: int | None = None
) -> dict[str, torch.Tensor]:
    """Read decoder projection weights from one safetensors shard."""
    from safetensors import safe_open

    weights: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        # safetensors' handle exposes keys() but is not iterable itself.
        for key in handle.keys():  # noqa: SIM118
            if not key.endswith(".weight") or not is_decoder_projection(key):
                continue
            tensor = handle.get_tensor(key)
            if tensor.ndim != 2:
                continue
            weights[layer_name(key)] = tensor.float()
            if max_layers is not None and len(weights) >= max_layers:
                break
    if not weights:
        raise ValueError(f"no decoder projection weights in {path}")
    return weights


def load_safetensors_shards(
    paths: list[str | Path], *, max_layers: int | None = None
) -> dict[str, torch.Tensor]:
    """Read and merge decoder projection weights from multiple shards."""
    merged: dict[str, torch.Tensor] = {}
    for path in paths:
        part = load_safetensors_weights(path, max_layers=None)
        for name, tensor in part.items():
            if name in merged:
                raise ValueError(f"duplicate layer across shards: {name}")
            merged[name] = tensor
        if max_layers is not None and len(merged) >= max_layers:
            break
    if not merged:
        raise ValueError("no decoder projection weights in safetensors shards")
    if max_layers is not None:
        merged = dict(sorted(merged.items())[:max_layers])
    return merged


def load_sensitivity(path: str | Path) -> dict[str, float]:
    """Load the committed first-order task sensitivity by layer name."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    layers = payload.get("layers")
    if not isinstance(layers, list):
        raise TypeError(f"{path}: expected a layers list")
    values: dict[str, float] = {}
    for layer in layers:
        name = str(layer["name"])
        values[name] = float(layer.get("task_impact_share", 0.0))
    return values


def profile_layers(
    weights: Mapping[str, torch.Tensor],
    sensitivity: Mapping[str, float],
    *,
    bits: tuple[int, ...] = (2, 3, 4, 8),
    granularity: str = "per_channel",
    group_size: int | None = None,
    activation_scale: Mapping[str, float] | None = None,
) -> list[LayerProfile]:
    """Quantize every layer at every candidate width and record actual bytes.

    ``activation_scale`` optionally multiplies the weight reconstruction error
    by a calibration-derived input magnitude (e.g. q99).  This is still a
    reconstruction diagnostic, not a task loss; the caller must label it.
    """
    profiles: list[LayerProfile] = []
    for name in sorted(weights):
        weight = weights[name]
        if weight.ndim != 2:
            continue
        errors: dict[int, float] = {}
        byte_counts: dict[int, int] = {}
        scale = float(activation_scale.get(name, 1.0)) if activation_scale else 1.0
        for width in bits:
            record, dequantized = quantize_weight(
                weight,
                width,
                granularity=granularity,  # type: ignore[arg-type]
                group_size=group_size,
            )
            errors[width] = relative_error(weight, dequantized) * scale
            byte_counts[width] = record.packed_bytes
        profiles.append(
            LayerProfile(
                name=name,
                params=int(weight.numel()),
                sensitivity=float(sensitivity.get(name, 0.0)),
                error_by_bits=errors,
                bytes_by_bits=byte_counts,
            )
        )
    if not profiles:
        raise ValueError("no 2-D layer weights to profile")
    return profiles


def build_plan(
    profiles: list[LayerProfile],
    target_average_bits: float,
    *,
    options: tuple[int, ...] = (2, 3, 4, 8),
) -> AllocationPlan:
    return greedy_allocation(profiles, target_average_bits, options=options)


def write_diagnostics(
    profiles: list[LayerProfile],
    plans: list[AllocationPlan],
    output_dir: str | Path,
    *,
    metadata: Mapping[str, object],
    non_quantized_bytes: int | None = None,
    total_params: int | None = None,
) -> dict[str, Path]:
    """Write machine-readable layer diagnostics and allocation plans."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    layer_json = out / "layer_reconstruction.json"
    layer_csv = out / "layer_reconstruction.csv"
    plan_json = out / "allocation_plans.json"
    summary_json = out / "diagnostic_summary.json"

    rows = []
    for profile in profiles:
        row = {
            "layer": profile.name,
            "params": profile.params,
            "sensitivity": profile.sensitivity,
            "bytes": {str(bits): value for bits, value in sorted(profile.bytes_by_bits.items())},
            "relative_error": {
                str(bits): value for bits, value in sorted(profile.error_by_bits.items())
            },
        }
        rows.append(row)
    layer_json.write_text(json.dumps({"layers": rows}, indent=2) + "\n", encoding="utf-8")
    with layer_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["layer", "params", "sensitivity", "bits", "relative_error", "packed_bytes"])
        for profile in profiles:
            for bits in sorted(profile.error_by_bits):
                writer.writerow(
                    [
                        profile.name,
                        profile.params,
                        profile.sensitivity,
                        bits,
                        profile.error_by_bits[bits],
                        profile.bytes_by_bits[bits],
                    ]
                )
    plan_json.write_text(
        json.dumps({"plans": [plan.to_dict() for plan in plans]}, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = {
        "metadata": dict(metadata),
        "layers": len(profiles),
        "plans": [
            {
                "target_average_bits": plan.target_average_bits,
                "average_bits": plan.average_bits,
                "quantized_bytes": plan.quantized_bytes,
                "weighted_reconstruction_error": plan.weighted_reconstruction_error,
                **(
                    {
                        "total_model_bytes": plan.total_model_bytes(non_quantized_bytes),
                        "effective_bits_per_param": plan.effective_bits(
                            total_params, non_quantized_bytes
                        ),
                    }
                    if non_quantized_bytes is not None and total_params is not None
                    else {}
                ),
            }
            for plan in plans
        ],
        "wer": "NOT_RUN",
        "warning": "Reconstruction error is a weight-space diagnostic, not WER.",
    }
    summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return {
        "layer_json": layer_json,
        "layer_csv": layer_csv,
        "plan_json": plan_json,
        "summary_json": summary_json,
    }


def quantized_record_summary(record: QuantizedWeight) -> dict:
    return {
        "bits": record.bits,
        "granularity": record.granularity,
        "group_size": record.group_size,
        "groups": record.groups,
        "levels": record.levels,
        "code_utilization": record.code_utilization,
        "packed_weight_bytes": record.packed_weight_bytes,
        "metadata_bytes": record.metadata_bytes,
        "packed_bytes": record.packed_bytes,
    }
