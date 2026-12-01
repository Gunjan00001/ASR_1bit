"""Tests for the calibrated-PTQ prototype (reconstruction only)."""

from __future__ import annotations

import json

import pytest
import torch
from torch import nn

from asr1bit.ptq.allocation import LayerProfile, greedy_allocation
from asr1bit.ptq.calibration import (
    ActivationObserver,
    CalibrationSpec,
    collect_activation_stats,
    select_calibration_indices,
)
from asr1bit.ptq.diagnostics import (
    build_plan,
    profile_layers,
    write_diagnostics,
)
from asr1bit.ptq.quantization import (
    pack_codes,
    quantize_weight,
    relative_error,
    unpack_codes,
)


def test_four_bit_affine_uses_sixteen_levels():
    weight = torch.linspace(0, 15, 16).reshape(1, 16)
    record, dequantized = quantize_weight(weight, 4, granularity="per_tensor")
    assert record.levels == 16
    assert record.code_utilization == 16
    assert int(record.codes.min()) == 0
    assert int(record.codes.max()) == 15
    assert torch.allclose(dequantized, weight, atol=1e-5)


def test_per_channel_is_no_worse_than_per_tensor_on_scaled_rows():
    torch.manual_seed(0)
    weight = torch.stack([torch.randn(32) * 0.01, torch.randn(32) * 10.0])
    _, per_tensor = quantize_weight(weight, 4, granularity="per_tensor")
    _, per_channel = quantize_weight(weight, 4, granularity="per_channel")
    assert relative_error(weight, per_channel) <= relative_error(weight, per_tensor) + 1e-9


def test_pack_and_unpack_generic_codes():
    codes = torch.arange(0, 16, dtype=torch.int64)
    for bits in (2, 3, 4, 8):
        valid = (codes % (1 << bits)).to(torch.uint8)
        payload = pack_codes(valid, bits)
        restored = unpack_codes(payload, bits, valid.numel())
        assert torch.equal(restored, valid)
    assert len(pack_codes(codes, 4)) == 8


def test_quantized_record_reports_actual_bytes():
    weight = torch.randn(8, 16)
    record, _ = quantize_weight(weight, 4, granularity="per_group", group_size=8)
    assert record.packed_weight_bytes == 8 * 16 * 4 // 8
    assert record.metadata_bytes == 4 * (8 * 16 // 8)
    assert record.packed_bytes > record.packed_weight_bytes


def test_calibration_indices_are_deterministic_and_disjoint():
    first = select_calibration_indices(100, 8, seed=3, evaluation_indices=[1, 2, 3])
    second = select_calibration_indices(100, 8, seed=3, evaluation_indices=[1, 2, 3])
    assert first == second
    assert not set(first) & {1, 2, 3}
    with pytest.raises(ValueError):
        CalibrationSpec("train", first, 3).assert_disjoint([first[0]])


def test_activation_observer_and_hooks_are_read_only():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
    model.train()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    batches = [{"x": torch.randn(4, 8)} for _ in range(3)]
    stats = collect_activation_stats(
        model,
        ["0", "2"],
        batches,
        lambda m, batch: m(batch["x"]),
        quantiles=(0.5, 0.99),
    )
    assert set(stats) == {"0", "2"}
    assert stats["0"].count == 4 * 8 * 3
    assert stats["0"].absmax > 0
    assert 0 < stats["0"].quantile(0.5) <= stats["0"].absmax
    assert all(torch.equal(parameter, before[index]) for index, parameter in enumerate(model.parameters()))
    assert model.training
    # A second call starts from fresh observers, not stale hooks.
    again = collect_activation_stats(
        model, ["0"], batches, lambda m, batch: m(batch["x"])
    )
    assert again["0"].count == 4 * 8 * 3


def test_greedy_allocation_respects_budget_and_prefers_sensitivity():
    low = LayerProfile(
        "low", 100, 0.1,
        error_by_bits={2: 0.5, 3: 0.4, 4: 0.3},
        bytes_by_bits={2: 25, 3: 38, 4: 50},
    )
    high = LayerProfile(
        "high", 100, 10.0,
        error_by_bits={2: 0.5, 3: 0.05, 4: 0.01},
        bytes_by_bits={2: 25, 3: 38, 4: 50},
    )
    plan = greedy_allocation([low, high], 3.0, options=(2, 3, 4))
    assert plan.layers["high"] >= plan.layers["low"]
    assert plan.average_bits >= 2.0
    assert plan.average_bits <= 3.0 + 1e-9
    assert plan.quantized_bytes == sum(
        (low if name == "low" else high).bytes_by_bits[bits]
        for name, bits in plan.layers.items()
    )
    assert plan.to_dict()["layers"] == plan.layers


def test_diagnostics_are_reconstruction_only(tmp_path):
    weights = {
        "thinker.model.layers.0.self_attn.q_proj": torch.randn(8, 16),
        "thinker.model.layers.0.self_attn.k_proj": torch.randn(8, 16),
    }
    sensitivity = {
        "thinker.model.layers.0.self_attn.q_proj": 0.1,
        "thinker.model.layers.0.self_attn.k_proj": 0.9,
    }
    profiles = profile_layers(
        weights, sensitivity, bits=(2, 3, 4), granularity="per_channel"
    )
    plan = build_plan(profiles, 2.5, options=(2, 3, 4))
    paths = write_diagnostics(
        profiles,
        [plan],
        tmp_path,
        metadata={"source": "synthetic", "calibration": "synthetic"},
        non_quantized_bytes=1000,
        total_params=100,
    )
    summary = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    assert summary["wer"] == "NOT_RUN"
    assert "not WER" in summary["warning"]
    assert summary["plans"][0]["target_average_bits"] == 2.5
    assert summary["plans"][0]["total_model_bytes"] >= 1000
    assert paths["layer_csv"].exists()
    assert paths["plan_json"].exists()


def test_observer_quantiles_and_empty_state():
    observer = ActivationObserver(quantiles=(0.5, 0.99))
    assert observer.quantile(0.5) == 0.0
    observer.update(torch.tensor([-2.0, 1.0, 3.0]))
    state = observer.state()
    assert state["count"] == 3
    assert state["absmax"] == 3.0
    assert state["q0.5"] == pytest.approx(2.0, abs=0.2)
