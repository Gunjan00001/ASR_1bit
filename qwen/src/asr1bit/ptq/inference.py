"""Fixed-code PTQ inference.

A ``PTQLinear`` stores only the quantized codes, per-group scale and zero point.
Its forward path dequantizes those *stored* codes; it never reads or
re-quantizes the original fp weights.  This is deliberately separate from the
QAT ``BitLinear`` (which keeps fp shadows and quantizes every forward).

The module is a cache of a weight-only quantization plan.  It preserves the
ordinary ``nn.Linear`` interface (same input/output shape and bias) so the
official Qwen3-ASR streaming evaluator can use it unchanged.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .quantization import Granularity, quantize_weight


@dataclass(frozen=True)
class PTQSpec:
    bits: int
    granularity: Granularity = "per_channel"
    group_size: int | None = None


class PTQLinear(nn.Module):
    """Inference-only linear layer with immutable quantized codes and scale."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        codes: torch.Tensor,
        scale: torch.Tensor,
        zero_point: torch.Tensor,
        bits: int,
        granularity: Granularity,
        group_size: int | None = None,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.bits = int(bits)
        self.granularity = granularity
        self.group_size = group_size
        self.weight_shape = (self.out_features, self.in_features)
        if tuple(codes.shape) != self.weight_shape:
            raise ValueError(f"codes shape {tuple(codes.shape)} != {self.weight_shape}")
        self.register_buffer("codes", codes.to(torch.uint8), persistent=True)
        self.register_buffer("scale", scale.detach().float(), persistent=True)
        self.register_buffer("zero_point", zero_point.detach().float(), persistent=True)
        self.register_buffer("_dequantized", torch.empty(0), persistent=False)
        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.register_parameter("bias", nn.Parameter(bias.detach().clone(), requires_grad=False))
        self._refresh()

    def _dequantize(self) -> torch.Tensor:
        """Dequantize stored codes; per-group codes are reshaped back first."""
        codes = self.codes.to(self.scale.dtype)
        if self.granularity == "per_group":
            if not self.group_size:
                raise ValueError("per_group PTQ requires a group size")
            groups = codes.numel() // int(self.group_size)
            values = (
                codes.reshape(groups, int(self.group_size)) - self.zero_point
            ) * self.scale
            return values.reshape(self.weight_shape)
        return (codes - self.zero_point) * self.scale

    def _refresh(self) -> None:
        self._dequantized = self._dequantize()

    @property
    def dequantized(self) -> torch.Tensor:
        return self._dequantized

    def assert_consistency(self) -> None:
        expected = self._dequantize().reshape(self.weight_shape)
        if not torch.equal(self._dequantized, expected):
            raise AssertionError("PTQ cache differs from its stored codes/scales")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self._dequantized, self.bias)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self._refresh()
        return result

    def _apply(self, fn, recurse: bool = True):
        result = super()._apply(fn, recurse)
        if self.codes.numel():
            self._refresh()
        return result

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        bits: int,
        granularity: Granularity = "per_channel",
        group_size: int | None = None,
    ) -> PTQLinear:
        record, _ = quantize_weight(
            linear.weight.detach().float(),
            bits,
            granularity=granularity,
            group_size=group_size,
        )
        layer = cls(
            linear.in_features,
            linear.out_features,
            codes=record.codes,
            scale=record.scale,
            zero_point=record.zero_point,
            bits=bits,
            granularity=granularity,
            group_size=group_size,
            bias=linear.bias,
        )
        return layer.to(device=linear.weight.device, dtype=linear.weight.dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, granularity={self.granularity}, "
            f"group_size={self.group_size}, code_buffer={self.codes.numel()}"
        )


def replace_ptq_layers(
    model: nn.Module,
    plan: Mapping[str, int],
    *,
    granularity: Granularity = "per_channel",
    group_size: int | None = None,
) -> int:
    """Replace every ``nn.Linear`` named in ``plan`` with a fixed-code PTQLinear.

    All plan names must exist and be plain linears.  The replacement does not
    change any other module.  The original full-precision weights are not kept
    by the replacement; only codes/scales/zero-points are retained.
    """
    if not plan:
        raise ValueError("PTQ plan is empty")
    modules = dict(model.named_modules())
    missing = [name for name in plan if name not in modules]
    if missing:
        raise KeyError(f"PTQ plan layers not found: {missing[:5]}")
    replaced = 0
    for name, bits in sorted(plan.items()):
        module = modules[name]
        if not isinstance(module, nn.Linear) or isinstance(module, PTQLinear):
            raise TypeError(f"{name} is not a plain nn.Linear")
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        setattr(
            parent,
            attr,
            PTQLinear.from_linear(
                module, bits=int(bits), granularity=granularity, group_size=group_size
            ),
        )
        replaced += 1
    model.ptq_replaced = replaced
    return replaced


def load_ptq_plan(path: str | Path, target_average_bits: float) -> dict[str, int]:
    """Read the layer->bits map for one target from allocation_plans.json."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    plans = payload.get("plans")
    if not isinstance(plans, list):
        raise TypeError(f"{path}: expected a plans list")
    for plan in plans:
        if math.isclose(float(plan["target_average_bits"]), float(target_average_bits), abs_tol=1e-6):
            layers = plan.get("layers")
            if not isinstance(layers, dict):
                raise TypeError(f"{path}: plan has no layer map")
            return {str(name): int(bits) for name, bits in layers.items()}
    raise KeyError(f"{path}: no plan with target_average_bits={target_average_bits}")


def ptq_state_dict(model: nn.Module) -> dict[str, dict]:
    """Only the fixed PTQ modules and their code/scale buffers."""
    return {
        name: module.state_dict()
        for name, module in model.named_modules()
        if isinstance(module, PTQLinear)
    }


def load_ptq_state_dict(model: nn.Module, state: Mapping[str, Mapping]) -> int:
    """Reload a saved PTQ state into an already-replaced model."""
    loaded = 0
    modules = dict(model.named_modules())
    for name, payload in state.items():
        module = modules.get(name)
        if not isinstance(module, PTQLinear):
            raise KeyError(f"{name} is not a PTQLinear in this model")
        module.load_state_dict(payload)
        loaded += 1
    return loaded
