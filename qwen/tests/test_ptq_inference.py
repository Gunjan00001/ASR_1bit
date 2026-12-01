"""Tests for fixed-code PTQ inference (no original-weight requantization)."""

from __future__ import annotations

import json

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from asr1bit.ptq.inference import (
    PTQLinear,
    load_ptq_plan,
    load_ptq_state_dict,
    ptq_state_dict,
    replace_ptq_layers,
)
from asr1bit.ptq.quantization import quantize_weight


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(8, 16, bias=True)
        self.head = nn.Linear(16, 4, bias=False)
        self.frozen = nn.Linear(4, 4, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.frozen(self.head(torch.relu(self.encoder(x))))


def test_ptq_linear_matches_fixed_dequantization_and_bias():
    torch.manual_seed(0)
    linear = nn.Linear(8, 4, bias=True)
    layer = PTQLinear.from_linear(linear, bits=4)
    _record, dequantized = quantize_weight(linear.weight.detach().float(), 4, granularity="per_channel")
    x = torch.randn(3, 8)
    expected = F.linear(x, dequantized, linear.bias)
    assert torch.equal(layer(x), expected)
    assert torch.equal(layer.dequantized, dequantized)
    layer.assert_consistency()
    assert not hasattr(layer, "weight")
    assert layer.codes.dtype == torch.uint8


def test_ptq_linear_does_not_read_original_weight_after_construction():
    torch.manual_seed(0)
    linear = nn.Linear(8, 4, bias=False)
    layer = PTQLinear.from_linear(linear, bits=3)
    x = torch.randn(3, 8)
    before = layer(x).clone()
    with torch.no_grad():
        linear.weight.add_(100.0)
    after = layer(x)
    assert torch.equal(before, after)
    layer.assert_consistency()


def test_ptq_linear_is_deterministic_and_state_dict_roundtrips():
    torch.manual_seed(0)
    linear = nn.Linear(8, 4, bias=True)
    first = PTQLinear.from_linear(linear, bits=4)
    second = PTQLinear.from_linear(linear, bits=4)
    x = torch.randn(5, 8)
    assert torch.equal(first(x), second(x))
    state = first.state_dict()
    fresh = PTQLinear.from_linear(nn.Linear(8, 4, bias=True), bits=4)
    fresh.load_state_dict(state)
    assert torch.equal(fresh(x), first(x))
    fresh.assert_consistency()


def test_replace_ptq_layers_only_touches_planned_names():
    torch.manual_seed(0)
    model = TinyModel()
    frozen_before = model.frozen.weight.detach().clone()
    count = replace_ptq_layers(model, {"encoder": 4, "head": 3}, granularity="per_channel")
    assert count == 2
    assert isinstance(model.encoder, PTQLinear)
    assert isinstance(model.head, PTQLinear)
    assert isinstance(model.frozen, nn.Linear)
    assert torch.equal(model.frozen.weight, frozen_before)
    assert not hasattr(model.encoder, "weight")
    with pytest.raises(KeyError):
        replace_ptq_layers(model, {"missing": 4})


def test_ptq_model_state_roundtrip_without_original_weights():
    torch.manual_seed(0)
    model = TinyModel()
    plan = {"encoder": 4, "head": 3, "frozen": 4}
    replace_ptq_layers(model, plan)
    x = torch.randn(7, 8)
    expected = model(x).detach().clone()
    state = ptq_state_dict(model)

    fresh = TinyModel()
    replace_ptq_layers(fresh, plan)
    loaded = load_ptq_state_dict(fresh, state)
    assert loaded == 3
    assert torch.equal(fresh(x), expected)
    for module in (fresh.encoder, fresh.head, fresh.frozen):
        assert isinstance(module, PTQLinear)
        module.assert_consistency()


def test_load_ptq_plan_selects_target_and_rejects_missing(tmp_path):
    path = tmp_path / "plans.json"
    path.write_text(
        json.dumps(
            {
                "plans": [
                    {"target_average_bits": 2.5, "layers": {"a": 2, "b": 3}},
                    {"target_average_bits": 4.0, "layers": {"a": 4, "b": 4}},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert load_ptq_plan(path, 2.5) == {"a": 2, "b": 3}
    assert load_ptq_plan(path, 4.0) == {"a": 4, "b": 4}
    with pytest.raises(KeyError):
        load_ptq_plan(path, 3.0)


def test_per_group_dequantizes_with_group_scales() -> None:
    torch.manual_seed(0)
    linear = torch.nn.Linear(64, 32, bias=True)
    layer = PTQLinear.from_linear(
        linear, bits=4, granularity="per_group", group_size=32
    )
    layer.assert_consistency()
    assert layer.scale.numel() == (64 * 32) // 32
    x = torch.randn(5, 64)
    assert layer(x).shape == linear(x).shape

    eight = PTQLinear.from_linear(
        linear, bits=8, granularity="per_group", group_size=32
    )
    eight.assert_consistency()
    x = torch.randn(7, 64)
    rel = (eight(x) - linear(x)).norm() / linear(x).norm()
    assert rel.item() < 0.02
