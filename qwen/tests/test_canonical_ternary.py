"""Canonical ternary quantization: boundaries, determinism, and B/C parity.

The checkpoint stores ``log_scale``.  Canonical deployment derives gamma with
FP64 ``exp`` on CPU, divides in FP64, rounds with explicit ties-to-even, and
clamps to ``{-1, 0, +1}``.  Materialization and Base-3 packing must consume the
same code stream.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from asr1bit.bitlinear import BitLinear, materialize_effective_weights
from asr1bit.packed.base3 import pack_ternary_codes, unpack_ternary_codes
from asr1bit.packed.checkpoint import PackedCheckpoint, write_packed_checkpoint
from asr1bit.packed.loader import apply_packed_to_model, assert_parameter_parity
from asr1bit.quant import (
    CANONICAL_SCALE_MIN,
    canonical_ternary_codes,
    canonical_ternary_scale,
    dequantize_weights,
    round_half_to_even,
)

# The layer-2 q_proj boundary from the B/C divergence (2026-10-30).
PROBLEM_LOG_SCALE = -3.7976765632629395
PROBLEM_WEIGHT = -0.011211405508220196
PROBLEM_CANONICAL_GAMMA = 0.022422809153795242
PROBLEM_OLD_GPU_GAMMA = 0.02242281101644039


class BoundaryModel(nn.Module):
    """Tiny model with the real boundary pair plus ordinary values."""

    def __init__(self) -> None:
        super().__init__()
        self.quant = BitLinear(
            6, 2, bit_width=1.58, learnable_scale=True, quantize_activations=False
        )
        with torch.no_grad():
            weight = torch.tensor(
                [
                    PROBLEM_WEIGHT,
                    0.020,
                    -0.020,
                    0.0,
                    0.040,
                    -0.040,
                    -0.020,
                    0.010,
                    0.030,
                    -0.030,
                    0.005,
                    -0.005,
                ],
                dtype=torch.float32,
            ).reshape(2, 6)
            self.quant.weight.copy_(weight)
            self.quant.weight_scale.fill_(torch.tensor(PROBLEM_LOG_SCALE))
        self.register_buffer("extra", torch.arange(3, dtype=torch.float32))


def _write(model: nn.Module, path, *, group_size=None):
    return write_packed_checkpoint(
        model,
        path,
        model_name="tiny",
        policy="test",
        bit_width=1.58,
        group_size=group_size,
        learnable_scale=True,
        quantize_activations=False,
        source_checkpoint="synthetic",
        source_checkpoint_sha256="0" * 64,
        created_utc="2026-01-01T00:00:00+00:00",
        overwrite=True,
    )


def test_round_half_to_even_exact_ties():
    values = torch.tensor(
        [0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5], dtype=torch.float64
    )
    expected = torch.tensor(
        [0.0, 2.0, 2.0, 4.0, 0.0, -2.0, -2.0, -4.0], dtype=torch.float64
    )
    assert torch.equal(round_half_to_even(values), expected)


def test_canonical_codes_at_and_around_half_boundaries():
    log_scale = torch.zeros((), dtype=torch.float32)  # canonical gamma = 1
    pos_below = torch.nextafter(torch.tensor(0.5), torch.tensor(0.0))
    pos_above = torch.nextafter(torch.tensor(0.5), torch.tensor(1.0))
    weights = torch.stack(
        [
            torch.tensor(0.5),
            torch.tensor(-0.5),
            pos_below,
            pos_above,
            -pos_below,
            -pos_above,
            torch.tensor(1.5),
            torch.tensor(-1.5),
        ]
    )
    codes = canonical_ternary_codes(weights, log_scale)
    expected = torch.tensor([0, 0, 0, 1, 0, -1, 1, -1], dtype=torch.int8)
    assert torch.equal(codes, expected)


def test_problematic_gamma_boundary_is_canonical_minus_one():
    weight = torch.tensor(PROBLEM_WEIGHT, dtype=torch.float32)
    log_scale = torch.tensor(PROBLEM_LOG_SCALE, dtype=torch.float32)

    gamma = canonical_ternary_scale(log_scale, dtype=torch.float32)
    assert torch.equal(gamma, torch.tensor(PROBLEM_CANONICAL_GAMMA, dtype=torch.float32))
    assert canonical_ternary_codes(weight, log_scale).item() == -1

    # The old GPU FP32 exp() value placed this exact ratio at -0.5, where
    # ties-to-even rounds it to -0.0 / code 0.
    old_gamma = torch.tensor(PROBLEM_OLD_GPU_GAMMA, dtype=torch.float32)
    old_ratio = weight / old_gamma
    assert old_ratio.item() == -0.5
    assert torch.round(old_ratio).item() == 0.0


def test_canonical_matches_roundclip_away_from_boundaries():
    log_scale = torch.zeros((), dtype=torch.float32)
    weights = torch.tensor(
        [-1.9, -1.1, -0.9, -0.1, 0.1, 0.9, 1.1, 1.9], dtype=torch.float32
    )
    expected = torch.tensor([-1, -1, -1, 0, 0, 1, 1, 1], dtype=torch.int8)
    assert torch.equal(canonical_ternary_codes(weights, log_scale), expected)


def test_canonical_scale_clamps_like_bitlinear_gamma():
    log_scale = torch.tensor([10.0, -1000.0], dtype=torch.float32)
    gamma = canonical_ternary_scale(log_scale, dtype=torch.float32)
    assert gamma[0].item() == 1.0
    assert gamma[1].item() == torch.tensor(CANONICAL_SCALE_MIN, dtype=torch.float32).item()


def test_canonical_scale_matches_bitlinear_gamma_on_cpu():
    layer = BitLinear(2, 2, learnable_scale=True, quantize_activations=False)
    for value in (PROBLEM_LOG_SCALE, 10.0):
        with torch.no_grad():
            layer.weight_scale.fill_(torch.tensor(value))
        assert torch.equal(
            layer.gamma(),
            canonical_ternary_scale(layer.weight_scale, dtype=torch.float32),
        )


def test_canonical_quantization_is_repeatable():
    torch.manual_seed(0)
    weight = torch.randn(32, 16, dtype=torch.float32) * 0.03
    log_scale = torch.tensor(PROBLEM_LOG_SCALE)
    reference = canonical_ternary_codes(weight, log_scale)
    for _ in range(5):
        assert torch.equal(reference, canonical_ternary_codes(weight, log_scale))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_canonical_codes_and_materialization_are_device_independent():
    torch.manual_seed(1)
    weight = torch.randn(64, dtype=torch.float32) * 0.03
    log_scale = torch.tensor(PROBLEM_LOG_SCALE)

    cpu_codes = canonical_ternary_codes(weight, log_scale)
    gpu_codes = canonical_ternary_codes(weight.cuda(), log_scale.cuda())
    assert gpu_codes.device.type == "cuda"
    assert torch.equal(cpu_codes, gpu_codes.cpu())

    cpu_layer = BitLinear(
        8, 4, bit_width=1.58, learnable_scale=True, quantize_activations=False
    )
    with torch.no_grad():
        cpu_layer.weight.copy_(torch.randn_like(cpu_layer.weight) * 0.03)
        cpu_layer.weight_scale.fill_(torch.tensor(PROBLEM_LOG_SCALE))
    gpu_layer = BitLinear(
        8, 4, bit_width=1.58, learnable_scale=True, quantize_activations=False
    )
    gpu_layer.load_state_dict(cpu_layer.state_dict())
    gpu_layer.cuda()

    materialize_effective_weights(cpu_layer)
    materialize_effective_weights(gpu_layer)
    assert torch.equal(cpu_layer.weight, gpu_layer.weight.cpu())


def test_materialization_and_base3_packing_share_codes(tmp_path):
    baseline = BoundaryModel()
    path = tmp_path / "canonical.a3p"
    _write(baseline, path)

    materialized = BoundaryModel()
    materialized.load_state_dict(baseline.state_dict())
    assert materialize_effective_weights(materialized) == 1

    loaded = BoundaryModel()
    with PackedCheckpoint(path) as packed:
        apply_packed_to_model(packed, loaded)
        codes, scale_log = packed.read_ternary(packed.ternary[0])
        expected_codes = canonical_ternary_codes(
            baseline.quant.weight, baseline.quant.weight_scale
        )
        assert torch.equal(codes, expected_codes)
        assert int(codes[0, 0]) == -1
        assert torch.equal(scale_log.reshape(-1), baseline.quant.weight_scale.reshape(-1))
        parity = assert_parameter_parity(baseline, loaded, packed)
    assert parity["pass"], parity
    assert parity["ternary_code_mismatch_layers"] == 0

    assert torch.equal(materialized.quant.weight, loaded.quant.weight)
    gamma = canonical_ternary_scale(
        baseline.quant.weight_scale, dtype=baseline.quant.weight.dtype
    )
    expected_weight = dequantize_weights(
        expected_codes.to(baseline.quant.weight.dtype), gamma
    )
    assert torch.equal(materialized.quant.weight, expected_weight)

    payload, padding = pack_ternary_codes(expected_codes)
    assert padding == 3  # 12 codes -> 15 trits -> three padding trits
    assert torch.equal(
        unpack_ternary_codes(payload, expected_codes.numel()),
        expected_codes.reshape(-1),
    )


def test_groupwise_canonical_parity(tmp_path):
    class GroupModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.quant = BitLinear(
                4,
                2,
                bit_width=1.58,
                learnable_scale=True,
                group_size=2,
                quantize_activations=False,
            )
            with torch.no_grad():
                self.quant.weight.copy_(
                    torch.tensor(
                        [0.5, -0.5, 0.25, -0.25, 0.75, -0.75, 0.125, -0.125],
                        dtype=torch.float32,
                    ).reshape(2, 4)
                )
                self.quant.weight_scale.copy_(
                    torch.tensor(
                        [[0.0], [0.0], [-2.0], [-2.0]], dtype=torch.float32
                    )
                )
            self.register_buffer("extra", torch.zeros(2))

    baseline = GroupModel()
    path = tmp_path / "group.a3p"
    _write(baseline, path, group_size=2)

    materialized = GroupModel()
    materialized.load_state_dict(baseline.state_dict())
    materialize_effective_weights(materialized)

    loaded = GroupModel()
    with PackedCheckpoint(path) as packed:
        apply_packed_to_model(packed, loaded)
        parity = assert_parameter_parity(baseline, loaded, packed)
    assert parity["pass"], parity
    assert torch.equal(materialized.quant.weight, loaded.quant.weight)
