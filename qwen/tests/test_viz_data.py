"""Tests for the validated data layer behind the figures."""

from __future__ import annotations

import math

import pytest

from asr1bit.viz import data


@pytest.fixture(scope="module")
def dataset() -> data.Dataset:
    return data.load_dataset()


def test_current_matrix_values_are_verified(dataset: data.Dataset) -> None:
    by_key = {experiment.key: experiment for experiment in dataset.experiments}
    assert list(by_key) == ["baseline", "qec", "ct25", "ct125", "mixed"]
    assert by_key["baseline"].clean.wer == pytest.approx(15.148305084745765, abs=1e-9)
    assert by_key["baseline"].other.wer == pytest.approx(18.977272727272727, abs=1e-9)
    assert by_key["qec"].clean.wer == pytest.approx(15.466101694915254, abs=1e-9)
    assert by_key["qec"].other.wer == pytest.approx(19.090909090909093, abs=1e-9)
    assert by_key["ct25"].clean.wer == pytest.approx(16.3135593220339, abs=1e-9)
    assert by_key["ct25"].other.wer == pytest.approx(17.386363636363637, abs=1e-9)
    assert by_key["ct125"].clean.wer == pytest.approx(16.52542372881356, abs=1e-9)
    assert by_key["ct125"].other.wer == pytest.approx(18.295454545454547, abs=1e-9)
    assert by_key["mixed"].clean.wer == pytest.approx(37.71186440677966, abs=1e-9)
    for experiment in dataset.experiments:
        assert experiment.clean is not None
        assert experiment.clean.n == 50
        assert experiment.clean.chunk_ms == 320


def test_mixed_other_is_not_run_not_zero(dataset: data.Dataset) -> None:
    mixed = dataset.by_key("mixed")
    assert mixed.other is None
    assert mixed.other_status == "NOT_RUN"
    deltas = data.delta_vs_baseline(dataset)
    assert deltas["mixed"]["other"] is None
    assert mixed.clean_wer is not None
    assert mixed.clean_wer > 30  # the qualitative verdict is preserved
    summary = data.summarize(dataset)
    assert summary["experiments"]["mixed"]["other"] is None  # type: ignore[index]


def test_packed_sizes_and_effective_bits(dataset: data.Dataset) -> None:
    by_key = {experiment.key: experiment for experiment in dataset.experiments}
    assert by_key["baseline"].packed_bytes == 2_232_271_152
    assert by_key["qec"].packed_bytes == 2_232_271_152
    assert by_key["ct25"].packed_bytes == 2_232_271_152
    assert by_key["ct125"].packed_bytes == 2_232_271_152
    assert by_key["mixed"].packed_bytes == 2_335_031_544
    assert by_key["baseline"].effective_bits == pytest.approx(7.601612196683713, abs=1e-12)
    assert by_key["mixed"].effective_bits == pytest.approx(7.951544886743939, abs=1e-12)
    assert by_key["baseline"].packed_gb == pytest.approx(2.232271152, abs=1e-12)
    assert by_key["mixed"].packed_gb == pytest.approx(2.335031544, abs=1e-12)


def test_deltas_have_the_expected_signs(dataset: data.Dataset) -> None:
    deltas = data.delta_vs_baseline(dataset)
    assert deltas["qec"]["clean"] == pytest.approx(0.31779661016948957, abs=1e-12)
    assert deltas["qec"]["other"] == pytest.approx(0.11363636363636687, abs=1e-12)
    assert deltas["ct25"]["clean"] == pytest.approx(1.165254237288135, abs=1e-12)
    assert deltas["ct25"]["other"] == pytest.approx(-1.59090909090909, abs=1e-12)
    assert deltas["ct125"]["clean"] == pytest.approx(1.3771186440677958, abs=1e-12)
    assert deltas["ct125"]["other"] == pytest.approx(-0.6818181818181799, abs=1e-12)
    assert deltas["mixed"]["clean"] == pytest.approx(22.563559322033896, abs=1e-12)
    assert deltas["mixed"]["other"] is None


def test_best_candidate_logic_does_not_crown_a_single_split(dataset: data.Dataset) -> None:
    best = data.best_candidates(dataset)
    assert best["clean"] is not None and best["clean"].key == "baseline"
    assert best["other"] is not None and best["other"].key == "ct25"
    assert best["joint"] is None
    assert dataset.baseline.clean_wer == pytest.approx(15.1483, abs=1e-4)
    assert dataset.baseline.other_wer == pytest.approx(18.9773, abs=1e-4)


def test_gate_and_optional_100_utt_reference(dataset: data.Dataset) -> None:
    assert data.GATE_CLEAN == 3.74
    assert data.GATE_OTHER == 6.11
    # These artifacts live on state-distill and are absent on this branch.
    assert dataset.baseline_100 is None or dataset.baseline_100.clean.n == 100


def test_historical_quantization_arms(dataset: data.Dataset) -> None:
    arms = {arm.key: arm for arm in dataset.historical}
    assert set(arms) == {"b21", "b20", "b17"}
    assert arms["b21"].clean.wer == pytest.approx(15.677966101694915, abs=1e-9)
    assert arms["b21"].other.wer == pytest.approx(21.477272727272727, abs=1e-9)
    assert arms["b20"].clean.wer == pytest.approx(28.177966101694917, abs=1e-9)
    assert arms["b20"].other.wer == pytest.approx(34.77272727272727, abs=1e-9)
    assert arms["b17"].clean.wer == pytest.approx(69.27966101694916, abs=1e-9)
    assert arms["b17"].other.wer == pytest.approx(107.27272727272728, abs=1e-9)
    assert arms["b21"].effective_bits > arms["b20"].effective_bits
    assert arms["b17"].effective_bits > arms["b21"].effective_bits
    assert arms["b21"].packed_gb is None  # no separate packed measurement


def test_training_histories_and_auxiliary_term(dataset: data.Dataset) -> None:
    runs = {run.key: run for run in dataset.training}
    assert set(runs) == {"baseline", "qec", "ct25", "ct125", "mixed"}
    for run in runs.values():
        assert run.history
        assert max(int(record["step"]) for record in run.history) <= 2000
        assert any(abs(int(record["step"]) - 1600) <= 5 for record in run.history)
        assert all(
            math.isfinite(float(record[field]))
            for record in run.history
            for field in ("ce", "kl", "loss", "max_grad_norm")
            if record.get(field) is not None
        )
    _qec_steps, qec_values = runs["qec"].series("qec")
    assert qec_values
    assert sum(qec_values) / len(qec_values) == pytest.approx(0.2929, abs=0.002)
    ct125_readout = runs["ct125"].readout_series("fp16_wer")[1]
    assert max(ct125_readout) == pytest.approx(82.94491525423729, abs=1e-6)


def test_sensitivity_is_task_aware(dataset: data.Dataset) -> None:
    components = {component.name: component for component in dataset.sensitivity_components}
    assert set(components) == {"ffn_in", "k", "o", "v", "ffn_out", "q"}
    assert sum(component.task_impact_share for component in components.values()) == pytest.approx(1.0, abs=1e-6)
    assert components["k"].task_impact_share == pytest.approx(0.2795467994484198, abs=1e-12)
    assert components["k"].param_share == pytest.approx(0.041666666666666664, abs=1e-12)
    assert components["k"].impact_per_param == pytest.approx(6.709123186762075, abs=1e-6)
    assert components["o"].local_relative_error > components["k"].local_relative_error
    assert components["k"].task_impact_share > components["o"].task_impact_share
    assert len(dataset.sensitivity_layers) == 196
    top = max(dataset.sensitivity_layers, key=lambda layer: layer.task_impact_share)
    assert top.component == "ffn_in"


def test_quantizer_reconstruction_measurements(dataset: data.Dataset) -> None:
    errors = {error.name: error for error in dataset.quantizer_errors}
    assert errors["ternary tensor"].value == pytest.approx(0.5654160842603567, abs=1e-12)
    assert errors["binary tensor"].value == pytest.approx(0.6482479563172983, abs=1e-12)
    assert errors["ternary g64"].value < errors["binary g64"].value


def test_streaming_history_and_fp16_reference(dataset: data.Dataset) -> None:
    history = dataset.streaming_history
    assert len(history) == 11
    by_stage = {point.stage: point for point in history}
    assert by_stage["Ternary prefix (first attempt)"].wer == pytest.approx(951.8008474576271, abs=1e-9)
    assert by_stage["Aligned + longer cycle (AL8)"].wer == pytest.approx(9.957627118644067, abs=1e-9)
    other = next(point for point in history if point.split == "other")
    assert other.wer == pytest.approx(20.113636363636363, abs=1e-9)
    binary = next(point for point in history if point.kind == "binary")
    assert binary.wer == pytest.approx(18.43220338983051, abs=1e-9)
    assert dataset.fp16_reference.clean_wer == pytest.approx(2.2410, abs=1e-4)
    assert dataset.fp16_reference.other_wer == pytest.approx(4.6076, abs=1e-4)
    assert dataset.fp16_reference.n == 500
