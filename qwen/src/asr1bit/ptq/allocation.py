"""Sensitivity-guided mixed-bit allocation.

This is a deterministic greedy prototype of the GenPTQ allocation idea, not a
claim to reproduce the paper's continuous search.  It minimizes a
sensitivity-weighted sum of layer reconstruction errors subject to an average
bit budget.  The result is a *plan* for a future PTQ inference experiment; it
does not produce WER.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class LayerProfile:
    name: str
    params: int
    sensitivity: float
    error_by_bits: Mapping[int, float]
    bytes_by_bits: Mapping[int, int]

    def validate(self, options: tuple[int, ...]) -> None:
        missing_error = [bits for bits in options if bits not in self.error_by_bits]
        missing_bytes = [bits for bits in options if bits not in self.bytes_by_bits]
        if missing_error or missing_bytes:
            raise ValueError(
                f"{self.name}: missing errors {missing_error} / bytes {missing_bytes}"
            )


@dataclass(frozen=True)
class AllocationPlan:
    target_average_bits: float
    average_bits: float
    layers: Mapping[str, int]
    quantized_bytes: int
    quantized_params: int
    weighted_reconstruction_error: float

    def total_model_bytes(self, non_quantized_bytes: int) -> int:
        return int(non_quantized_bytes) + int(self.quantized_bytes)

    def effective_bits(self, total_params: int, non_quantized_bytes: int) -> float:
        if total_params <= 0:
            raise ValueError("total_params must be positive")
        return self.total_model_bytes(non_quantized_bytes) * 8.0 / total_params

    def to_dict(self) -> dict:
        return {
            "target_average_bits": self.target_average_bits,
            "average_bits": self.average_bits,
            "layers": dict(sorted(self.layers.items())),
            "quantized_bytes": self.quantized_bytes,
            "quantized_params": self.quantized_params,
            "weighted_reconstruction_error": self.weighted_reconstruction_error,
        }


def _sensitivity(profile: LayerProfile) -> float:
    value = float(profile.sensitivity)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{profile.name}: sensitivity must be finite and >= 0")
    return value


def greedy_allocation(
    profiles: list[LayerProfile],
    target_average_bits: float,
    *,
    options: tuple[int, ...] = (2, 3, 4, 8),
) -> AllocationPlan:
    """Greedy bit allocation with a deterministic name tie-break."""
    if not profiles:
        raise ValueError("at least one layer profile is required")
    if target_average_bits <= 0:
        raise ValueError("target_average_bits must be positive")
    options = tuple(sorted({int(bits) for bits in options}))
    if not options:
        raise ValueError("options cannot be empty")
    for profile in profiles:
        profile.validate(options)

    bits = {profile.name: options[0] for profile in profiles}
    total_params = sum(profile.params for profile in profiles)
    if total_params <= 0:
        raise ValueError("layer params must be positive")
    total_bits = sum(profile.params * bits[profile.name] for profile in profiles)

    # Start at the minimum and buy one step at a time while the budget allows.
    while total_bits / total_params + 1e-12 < target_average_bits:
        best: tuple[float, int, str, int, int] | None = None
        for profile in profiles:
            current = bits[profile.name]
            current_index = options.index(current)
            if current_index + 1 >= len(options):
                continue
            next_bits = options[current_index + 1]
            extra = profile.params * (next_bits - current)
            new_average = (total_bits + extra) / total_params
            if new_average > target_average_bits + 1e-9:
                continue
            sensitivity = _sensitivity(profile)
            error_drop = profile.error_by_bits[current] - profile.error_by_bits[next_bits]
            gain = sensitivity * error_drop / max(extra, 1)
            # Higher gain first; stable name tie-break.
            candidate = (gain, profile.params, profile.name, next_bits, extra)
            if best is None or candidate[:3] > best[:3]:
                best = candidate
        if best is None:
            break
        _gain, _params, name, next_bits, extra = best
        bits[name] = next_bits
        total_bits += extra

    quantized_bytes = sum(profile.bytes_by_bits[bits[profile.name]] for profile in profiles)
    quantized_params = sum(profile.params for profile in profiles)
    sensitivity_sum = sum(_sensitivity(profile) for profile in profiles)
    if sensitivity_sum > 0:
        weighted_error = sum(
            _sensitivity(profile) * profile.error_by_bits[bits[profile.name]]
            for profile in profiles
        ) / sensitivity_sum
    else:
        weighted_error = sum(
            profile.error_by_bits[bits[profile.name]] for profile in profiles
        ) / len(profiles)
    return AllocationPlan(
        target_average_bits=float(target_average_bits),
        average_bits=total_bits / total_params,
        layers=bits,
        quantized_bytes=int(quantized_bytes),
        quantized_params=int(quantized_params),
        weighted_reconstruction_error=float(weighted_error),
    )


def allocation_summary(plan: AllocationPlan) -> dict[str, int]:
    """Small helper for reports: count layers at each bit width."""
    counts: dict[int, int] = {}
    for bits in plan.layers.values():
        counts[bits] = counts.get(bits, 0) + 1
    return dict(sorted(counts.items()))
