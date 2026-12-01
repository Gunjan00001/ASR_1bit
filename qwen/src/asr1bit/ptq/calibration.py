"""Deterministic activation calibration for the PTQ prototype.

The observer attaches to named decoder projections and records input activation
magnitudes on a caller-supplied calibration set.  It is read-only: no gradients,
no parameter updates, and hooks are removed in a ``finally`` block.  The
calibration set must be disjoint from the evaluation IDs; the selection helper
makes that explicit.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class CalibrationSpec:
    source: str
    indices: tuple[int, ...]
    sample_seed: int
    note: str = ""

    def assert_disjoint(self, evaluation_indices: Iterable[int]) -> None:
        overlap = set(self.indices) & set(evaluation_indices)
        if overlap:
            raise ValueError(f"calibration/evaluation overlap: {sorted(overlap)[:10]}")


def select_calibration_indices(
    total: int,
    n: int,
    *,
    seed: int = 0,
    evaluation_indices: Iterable[int] = (),
) -> tuple[int, ...]:
    """Choose ``n`` deterministic indices that are disjoint from evaluation.

    This is a split-selection helper, not a claim that any particular sample is
    representative.  The caller remains responsible for using a real calibration
    distribution (audio-derived training examples, not test data).
    """
    if n <= 0 or n > total:
        raise ValueError("n must be in 1..total")
    excluded = {int(index) for index in evaluation_indices}
    pool = [index for index in range(total) if index not in excluded]
    if len(pool) < n:
        raise ValueError(f"only {len(pool)} indices remain after excluding evaluation")
    chosen = random.Random(seed).sample(pool, n)
    return tuple(sorted(chosen))


class ActivationObserver:
    """Accumulate min/max, absmax and selected quantiles of a tensor."""

    def __init__(self, *, quantiles: Sequence[float] = (0.99, 0.999), max_samples: int = 1_000_000):
        if not quantiles or any(not 0.0 < q <= 1.0 for q in quantiles):
            raise ValueError("quantiles must be in (0, 1]")
        self.quantiles = tuple(float(q) for q in quantiles)
        self.max_samples = int(max_samples)
        self.count = 0
        self.minimum = float("inf")
        self.maximum = float("-inf")
        self.absmax = 0.0
        self._samples: list[torch.Tensor] = []
        self._sample_count = 0

    @torch.no_grad()
    def update(self, value: torch.Tensor) -> None:
        flat = value.detach().float().reshape(-1).abs()
        if flat.numel() == 0:
            return
        self.count += int(flat.numel())
        self.minimum = min(self.minimum, float(flat.min()))
        self.maximum = max(self.maximum, float(flat.max()))
        self.absmax = max(self.absmax, float(flat.max()))
        if self._sample_count < self.max_samples:
            remaining = self.max_samples - self._sample_count
            sample = flat[:remaining].cpu()
            self._samples.append(sample)
            self._sample_count += int(sample.numel())

    @property
    def samples(self) -> torch.Tensor:
        if not self._samples:
            return torch.empty(0)
        return torch.cat(self._samples)

    def quantile(self, q: float) -> float:
        samples = self.samples
        if samples.numel() == 0:
            return 0.0
        return float(torch.quantile(samples, float(q)))

    def state(self) -> dict[str, float | int]:
        return {
            "count": self.count,
            "min_abs": self.minimum if self.count else 0.0,
            "max_abs": self.maximum if self.count else 0.0,
            "absmax": self.absmax,
            **{f"q{q}": self.quantile(q) for q in self.quantiles},
        }


def collect_activation_stats(
    model: nn.Module,
    layer_names: Iterable[str],
    batches: Iterable[Any],
    forward_fn: Callable[[nn.Module, Any], Any],
    *,
    max_batches: int | None = None,
    quantiles: Sequence[float] = (0.99, 0.999),
    max_samples_per_layer: int = 1_000_000,
) -> dict[str, ActivationObserver]:
    """Run calibration forwards and return one observer per named layer.

    ``batches`` is intentionally generic: tests can pass tensors/dicts, and the
    real caller can pass the collated Qwen batches.  ``forward_fn(model, batch)``
    defines the architecture-specific call.  No gradients are recorded.
    """
    modules = dict(model.named_modules())
    missing = [name for name in layer_names if name not in modules]
    if missing:
        raise KeyError(f"calibration layers not found: {missing[:5]}")
    observers = {
        name: ActivationObserver(
            quantiles=quantiles, max_samples=max_samples_per_layer
        )
        for name in layer_names
    }
    hooks = []
    try:
        for name, observer in observers.items():
            module = modules[name]

            def hook(_module, inputs, _output, *, observer=observer):
                if inputs:
                    observer.update(inputs[0])

            hooks.append(module.register_forward_hook(hook))
        was_training = model.training
        model.eval()
        with torch.no_grad():
            for index, batch in enumerate(batches):
                if max_batches is not None and index >= max_batches:
                    break
                forward_fn(model, batch)
        model.train(was_training)
    finally:
        for hook in hooks:
            hook.remove()
    return observers
