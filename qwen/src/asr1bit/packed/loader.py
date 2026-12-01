"""Apply a base-3 packed checkpoint to a live BitLinear model.

The loader touches one tensor at a time.  It never materializes a second copy
of the model, never reads the original fp32 shadow weights, and never
re-quantizes a weight in ``forward``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from asr1bit.bitlinear import BitLinear
from asr1bit.quant import (
    canonical_ternary_codes,
    canonical_ternary_scale,
    dequantize_weights,
)

from .checkpoint import PackedCheckpoint, PackedFormatError


@dataclass(frozen=True)
class LoadReport:
    quantized_layers: int
    nonternary_entries: int
    alias_names: int
    ternary_bytes: int
    nonternary_bytes: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "quantized_layers": self.quantized_layers,
            "nonternary_entries": self.nonternary_entries,
            "alias_names": self.alias_names,
            "ternary_bytes": self.ternary_bytes,
            "nonternary_bytes": self.nonternary_bytes,
        }


def _expected_state_names(packed: PackedCheckpoint) -> set[str]:
    expected = {entry.weight_name for entry in packed.ternary}
    expected |= {entry.scale_name for entry in packed.ternary}
    for entry in packed.nonternary:
        expected.update(entry.names)
    return expected


def apply_packed_to_model(packed: PackedCheckpoint, model: nn.Module) -> LoadReport:
    """Load fixed ternary codes/scales and every non-ternary tensor exactly.

    The model must have the same architecture/policy as the one used to write
    the file.  Extra, missing, differently-shaped, or non-BitLinear quantized
    entries are rejected before any tensor is copied.
    """
    modules = dict(model.named_modules())
    for entry in packed.ternary:
        module = modules.get(entry.name)
        if not isinstance(module, BitLinear):
            raise PackedFormatError(f"{entry.name} is not a BitLinear module")
        if tuple(module.weight.shape) != entry.shape:
            raise PackedFormatError(
                f"{entry.name}: model shape {tuple(module.weight.shape)} != {entry.shape}"
            )
        if module.weight_scale is None:
            raise PackedFormatError(f"{entry.name}: model has no weight_scale")
        if tuple(module.weight_scale.shape) != entry.scale_shape:
            raise PackedFormatError(
                f"{entry.name}: scale shape {tuple(module.weight_scale.shape)} != {entry.scale_shape}"
            )

    state = model.state_dict()
    expected = _expected_state_names(packed)
    actual = set(state)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        raise PackedFormatError(f"model is missing packed state entries: {missing[:5]}")
    if extra:
        raise PackedFormatError(f"model has state entries not present in pack: {extra[:5]}")

    # Validate all non-ternary targets before loading anything.
    for entry in packed.nonternary:
        for name in entry.names:
            target = state[name]
            if tuple(target.shape) != entry.shape:
                raise PackedFormatError(
                    f"{name}: model shape {tuple(target.shape)} != packed shape {entry.shape}"
                )

    with torch.no_grad():
        for entry in packed.ternary:
            module = modules[entry.name]
            codes, scale_log = packed.read_ternary(entry)
            module.weight_scale.copy_(scale_log.to(module.weight_scale.dtype))
            gamma = canonical_ternary_scale(
                scale_log,
                dtype=module.weight.dtype,
                device=module.weight.device,
            )
            effective = dequantize_weights(
                codes.to(device=module.weight.device, dtype=module.weight.dtype),
                gamma,
                module.group_size,
            )
            if tuple(effective.shape) != tuple(module.weight.shape):
                raise PackedFormatError(
                    f"{entry.name}: reconstructed shape {tuple(effective.shape)} is wrong"
                )
            module.weight.copy_(effective)
            module.alpha = 1.0
            module.stochastic = False

        for entry in packed.nonternary:
            value = packed.read_nonternary(entry)
            for name in entry.names:
                target = state[name]
                if value.numel() != target.numel():
                    raise PackedFormatError(f"{name}: packed tensor element count mismatch")
                target.copy_(value.to(device=target.device, dtype=target.dtype))

    return LoadReport(
        quantized_layers=len(packed.ternary),
        nonternary_entries=len(packed.nonternary),
        alias_names=sum(len(entry.names) for entry in packed.nonternary),
        ternary_bytes=sum(entry.code_bytes for entry in packed.ternary),
        nonternary_bytes=sum(entry.byte_count for entry in packed.nonternary),
    )


def assert_parameter_parity(
    baseline: nn.Module,
    packed_model: nn.Module,
    packed: PackedCheckpoint,
) -> dict[str, Any]:
    """Compare effective quantized weights, scales, and non-ternary state.

    The fp32 QAT shadows are intentionally not reconstructed; parity is defined
    on the deployed effective weight ``codes * gamma``, which is what the
    ``alpha=1`` forward actually uses.
    """
    packed_state = packed_model.state_dict()
    mismatches: list[str] = []
    max_quant_diff = 0.0
    max_nonternary_diff = 0.0
    quantized_checked = 0
    nonternary_checked = 0
    code_mismatch_layers = 0

    for entry in packed.ternary:
        module = dict(baseline.named_modules()).get(entry.name)
        if not isinstance(module, BitLinear):
            mismatches.append(f"{entry.name}: baseline is not BitLinear")
            continue
        if module.weight_scale is None:
            mismatches.append(f"{entry.name}: baseline has no weight_scale")
            continue
        gamma = canonical_ternary_scale(
            module.weight_scale.detach(),
            dtype=module.weight.dtype,
            device=module.weight.device,
        )
        codes = canonical_ternary_codes(
            module.weight.detach(),
            module.weight_scale.detach(),
            module.group_size,
        )
        effective = dequantize_weights(
            codes.to(dtype=module.weight.dtype), gamma, module.group_size
        )
        got = packed_state[entry.weight_name].detach().float()
        packed_codes, _packed_scale = packed.read_ternary(entry)
        if not torch.equal(codes.cpu(), packed_codes):
            code_mismatch_layers += 1
            code_diff = int((codes.cpu() != packed_codes).sum())
            mismatches.append(
                f"{entry.name}: canonical codes differ from packed codes "
                f"({code_diff} elements)"
            )
        if not torch.equal(effective, got):
            mismatch = (effective - got).abs()
            max_quant_diff = max(max_quant_diff, float(mismatch.max()) if mismatch.numel() else 0.0)
            mismatches.append(f"{entry.name}: effective weight differs")
        if not torch.equal(module.weight_scale.detach(), packed_state[entry.scale_name].detach()):
            mismatches.append(f"{entry.name}: weight_scale differs")
        quantized_checked += 1

    for entry in packed.nonternary:
        value = packed.read_nonternary(entry)
        for name in entry.names:
            got = packed_state[name].detach().float()
            if tuple(got.shape) != tuple(value.shape):
                mismatches.append(f"{name}: non-ternary shape differs")
                continue
            if not torch.equal(got, value.to(got.dtype)):
                diff = (got - value.float()).abs()
                max_nonternary_diff = max(
                    max_nonternary_diff, float(diff.max()) if diff.numel() else 0.0
                )
                mismatches.append(f"{name}: non-ternary tensor differs")
            nonternary_checked += 1

    return {
        "pass": not mismatches,
        "quantized_layers_checked": quantized_checked,
        "nonternary_tensors_checked": nonternary_checked,
        "ternary_code_mismatch_layers": code_mismatch_layers,
        "max_effective_weight_abs_diff": max_quant_diff,
        "max_nonternary_abs_diff": max_nonternary_diff,
        "mismatches": mismatches[:20],
        "mismatch_count": len(mismatches),
        "note": "Raw fp32 QAT shadows are not stored; parity is on canonical ternary codes and effective weight codes*gamma.",
    }
