"""Tests for the signed int4 quantizer and its BitLinear integration."""

from __future__ import annotations

from argparse import Namespace

import pytest
import torch

from asr1bit.bitlinear import BitLinear
from asr1bit.quant import (
    INT4_LEVELS,
    dequantize_weights,
    quantize_4bit,
    quantize_int4,
)
from asr1bit.train.checkpoints import load_checkpoint, save_checkpoint
from asr1bit.train.qat import (
    reinitialize_int4_scales,
    resolve_quantization_delay,
    validate_quant_scales,
)


def test_quantizer_exposes_exactly_sixteen_levels():
    weight = torch.arange(-8, 8, dtype=torch.float32).reshape(1, 16)
    codes, scale = quantize_int4(weight, gamma=torch.tensor(1.0))
    assert INT4_LEVELS == 16
    assert int(codes.min()) == -8
    assert int(codes.max()) == 7
    assert int(torch.unique(codes).numel()) == 16
    assert torch.equal(scale, torch.tensor(1.0))


def test_alias_and_dequantization_are_grid_valued():
    torch.manual_seed(0)
    weight = torch.randn(8, 32)
    q, scale = quantize_4bit(weight)
    assert int(torch.unique(q).numel()) <= 16
    assert torch.allclose(dequantize_weights(q, scale), q * scale)
    assert torch.isfinite(dequantize_weights(q, scale)).all()


def test_groupwise_shapes_and_gamma_override():
    weight = torch.tensor([[1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0]])
    q, scale = quantize_int4(weight, group_size=4)
    assert q.shape == weight.shape
    assert scale.shape == (2, 1)
    gamma = torch.tensor([[0.5], [1.0]])
    q2, scale2 = quantize_int4(weight, group_size=4, gamma=gamma)
    assert torch.allclose(scale2, gamma)
    assert q2.shape == weight.shape


def test_wrong_gamma_group_count_raises():
    with pytest.raises(ValueError):
        quantize_int4(torch.zeros(2, 8), group_size=4, gamma=torch.ones(3, 1))


def test_bitlinear_uses_int4_and_learnable_scale_initialization():
    torch.manual_seed(0)
    layer = BitLinear(16, 8, bit_width=4.0, learnable_scale=True, quantize_activations=False)
    expected = 2.0 * layer.weight.detach().abs().mean() / (7.0 ** 0.5)
    assert torch.allclose(layer.gamma(), expected, atol=1e-7)
    layer.alpha = 1.0
    quantized = layer._quantized_weight()
    assert torch.isfinite(quantized).all()
    assert int(torch.unique(quantized / layer.gamma()).numel()) <= 16


def test_int4_gradients_flow_to_shadow_and_scale():
    torch.manual_seed(0)
    layer = BitLinear(16, 8, bit_width=4.0, learnable_scale=True, quantize_activations=False)
    layer.alpha = 1.0
    layer(torch.randn(4, 16)).pow(2).mean().backward()
    assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
    assert layer.weight_scale.grad is not None and torch.isfinite(layer.weight_scale.grad).all()
    assert layer.weight.grad.abs().sum() > 0
    assert layer.weight_scale.grad.abs().sum() > 0


def test_int4_optimizer_step_changes_the_shadow_and_stays_finite():
    torch.manual_seed(0)
    layer = BitLinear(16, 8, bit_width=4.0, learnable_scale=True, quantize_activations=False)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-3)
    before = layer.weight.detach().clone()
    optimizer.zero_grad()
    layer(torch.randn(8, 16)).pow(2).mean().backward()
    optimizer.step()
    assert not torch.equal(before, layer.weight.detach())
    layer.alpha = 1.0
    qw = layer._quantized_weight()
    assert torch.isfinite(qw).all()
    # Every dequantized value is on the int4 grid: q in [-8, 7] times gamma.
    ratio = (qw / layer.gamma()).detach()
    assert torch.allclose(ratio, torch.round(ratio), atol=1e-5)
    assert float(ratio.min()) >= -8.0 - 1e-5
    assert float(ratio.max()) <= 7.0 + 1e-5


def test_checkpoint_roundtrip_preserves_int4_shadow_and_scale(tmp_path):
    torch.manual_seed(0)
    layer = BitLinear(16, 8, bit_width=4.0, learnable_scale=True, quantize_activations=False)
    with torch.no_grad():
        layer.weight.add_(0.01)
        layer.weight_scale.add_(0.02)
    checkpoint = tmp_path / "step4.pt"
    save_checkpoint(checkpoint, layer, 4, Namespace(bit_width=4.0))
    restored = BitLinear(16, 8, bit_width=4.0, learnable_scale=True, quantize_activations=False)
    step = load_checkpoint(checkpoint, restored)
    assert step == 4
    assert torch.allclose(restored.weight, layer.weight)
    assert torch.allclose(restored.weight_scale, layer.weight_scale)
    assert torch.allclose(restored.gamma(), layer.gamma())


def test_reinitialize_int4_scales_uses_loaded_weights():
    layer = BitLinear(16, 8, bit_width=4.0, learnable_scale=True, quantize_activations=False)
    with torch.no_grad():
        layer.weight_scale.fill_(-5.0)  # a stale ternary-scale value
    count = reinitialize_int4_scales(layer)
    assert count == 1
    expected = 2.0 * layer.weight.detach().abs().mean() / (7.0 ** 0.5)
    assert torch.allclose(layer.gamma(), expected, atol=1e-7)


def test_absolute_quantization_delay_is_respected():
    assert resolve_quantization_delay(100, 0.02, 40) == 40
    assert resolve_quantization_delay(25, 0.02, None) == 1
    assert resolve_quantization_delay(2000, 0.02, None) == 40
    with pytest.raises(ValueError):
        resolve_quantization_delay(100, 0.02, -1)


def test_invalid_scale_is_rejected():
    layer = BitLinear(8, 4, bit_width=4.0, learnable_scale=True)
    with torch.no_grad():
        layer.weight_scale.fill_(float("inf"))
    with pytest.raises(FloatingPointError):
        validate_quant_scales(layer)


def test_int4_and_ternary_are_different_quantizers():
    torch.manual_seed(0)
    layer = BitLinear(16, 8, bit_width=4.0, learnable_scale=False, quantize_activations=False)
    layer.alpha = 1.0
    int4_out = layer(torch.randn(4, 16))
    layer.bit_width = 1.58
    layer._init_weight_scale()  # no-op without a learnable scale
    ternary_out = layer(torch.randn(4, 16))
    assert not torch.allclose(int4_out, ternary_out)
