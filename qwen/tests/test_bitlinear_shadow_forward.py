"""Regression guard for the fp32-shadow STE behavior diagnosed in parity work.

This is a diagnostic regression: it records that the original alpha=1 forward
is not bit-identical to a materialized effective ternary weight Q.  Any future
change that claims packed-path parity must account for this behavior explicitly.
"""

from __future__ import annotations

import torch

from asr1bit.bitlinear import BitLinear, materialize_effective_weights
from asr1bit.quant import (
    canonical_ternary_codes,
    canonical_ternary_scale,
    dequantize_weights,
)


def test_alpha1_shadow_expression_is_not_bit_identical_to_materialized_q():
    torch.manual_seed(0)
    layer = BitLinear(16, 8, bit_width=1.58, learnable_scale=True, quantize_activations=False)
    with torch.no_grad():
        layer.weight.copy_(torch.randn_like(layer.weight) * 0.1)
        layer.weight_scale.fill_(torch.tensor(0.01).log())
    layer.alpha = 1.0
    q = canonical_ternary_codes(layer.weight, layer.weight_scale)
    gamma = canonical_ternary_scale(layer.weight_scale, dtype=layer.weight.dtype)
    effective = dequantize_weights(q.to(layer.weight.dtype), gamma)
    shadow_forward = layer._quantized_weight()
    assert shadow_forward.shape == effective.shape
    assert not torch.equal(shadow_forward, effective)
    diff = (shadow_forward - effective).abs()
    assert int((diff != 0).sum()) > 0
    assert torch.isfinite(shadow_forward).all()
    assert diff.max().item() < 1e-5


def test_materialize_effective_weights_replaces_shadow_with_exact_q():
    torch.manual_seed(0)
    layer = BitLinear(16, 8, bit_width=1.58, learnable_scale=True, quantize_activations=False)
    with torch.no_grad():
        layer.weight.copy_(torch.randn_like(layer.weight) * 0.1)
        layer.weight_scale.fill_(torch.tensor(0.01).log())
    q = canonical_ternary_codes(layer.weight, layer.weight_scale)
    gamma = canonical_ternary_scale(layer.weight_scale, dtype=layer.weight.dtype)
    expected = dequantize_weights(q.to(layer.weight.dtype), gamma)
    count = materialize_effective_weights(layer)
    assert count == 1
    assert torch.equal(layer.weight, expected)
    assert layer.alpha == 1.0
