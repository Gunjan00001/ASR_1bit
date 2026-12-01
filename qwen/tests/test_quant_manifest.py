"""The machine-readable quant manifest must not promote a non-result."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/quantization_experiment_manifest.json"



def test_manifest_is_honest_about_unrun_and_pilots():
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    baseline = payload["baseline"]
    assert baseline["clean"] == 15.1483
    assert baseline["other"] == 18.9773
    assert baseline["n"] == 50
    assert baseline["sha256"].startswith("0728fe2e")

    four_bit = payload["experiments"]["4bit_qat"]
    assert four_bit["status"] == "PILOT_100_QUEUED"
    assert four_bit["official_wer"] == "NOT_RUN"
    assert four_bit["full_run"]["status"] == "NOT_RUN"
    assert four_bit["pilot100"]["status"] == "QUEUED_AT_REPORT"
    assert four_bit["pilot100"]["jobs"] == [12894, 12895]
    assert four_bit["promotion"] is False
    assert four_bit["storage"]["code_levels"] == 16
    assert four_bit["storage"]["compressed_gb"] > 2.232
    pilots = four_bit["pilots"]
    assert pilots["invalid_scale_inherited"]["status"] == "INVALID_SCALE_INIT"
    assert pilots["control_ternary"]["status"] == "PILOT_COMPLETE"
    assert pilots["corrected_int4"]["status"] == "PILOT_UNSTABLE"
    for pilot in pilots.values():
        assert pilot["wer"] == "NOT_RUN"
        assert pilot["pilot_readouts_n2"]["official"] is False

    base3 = payload["storage_only_base3"]
    assert base3["status"] == "GO_STORAGE_ONLY"
    assert base3["saving_percent"] > 3.0
    assert base3["behavior_status"] == "FAIL_STREAMING_PARITY"
    assert base3["official_re_evaluation"] == "FAIL"
    packed3 = payload["base3_packed_loader"]
    assert packed3["status"] == "FAIL_STREAMING_PARITY"
    assert packed3["parameter_parity"]["pass"] is True
    assert packed3["parameter_parity"]["quantized_layers_checked"] == 196
    assert packed3["parameter_parity"]["nonternary_tensors_checked"] == 512
    assert packed3["weight_saving_bytes"] == 70464212
    assert packed3["streaming_parity"] == "FAIL"
    assert packed3["official_wer"]["status"] == "FAIL"
    assert packed3["one_hundred_utterance"] == "NOT_RUN"
    assert packed3["correction"]["status"] == "NONE_SAFE_WITH_BASELINE_PRESERVED"
    assert packed3["three_paths"]["layer_outputs"]["B_vs_C"]["max_abs"] == 0.0
    assert packed3["streaming_parity_detail"]["clean"]["packed_wer"] > 0
    assert packed3["streaming_parity_detail"]["other"]["packed_wer"] > 0

    ptq = payload["experiments"]["calibrated_ptq"]
    assert ptq["status"] == "PROTOTYPE_RECONSTRUCTION"
    assert ptq["official_wer"] == "NOT_RUN"
    assert ptq["inference"] == "IMPLEMENTED_TESTED"
    assert ptq["calibration8"] == "COMPLETE_8"
    assert ptq["calibration"]["n_utterances"] == 8
    assert ptq["promotion"] is False
    assert ptq["weight_only"]["wer"] == "NOT_RUN"
    assert ptq["activation_weighted"]["wer"] == "NOT_RUN"
    assert payload["decision"]["promotion"] == "NONE"
    strategy_ab = payload["strategy_ab_20261028"]
    assert strategy_ab["decision"].startswith("NO-GO")
    assert strategy_ab["A"]["conclusion"].startswith("NO-GO")
    assert strategy_ab["B"]["fixed_code_original_B"]["status"] == "COMPLETE"
    assert strategy_ab["B"]["fixed_code_original_B"]["clean_wer"] > 0
    assert strategy_ab["B"]["fixed_code_original_B"]["other_wer"] > 0
    assert strategy_ab["B"]["layer_equivalence"]["max_abs"] == 0.0
    assert strategy_ab["B"]["pairwise"]["B_vs_C"]["clean"]["mismatch_count"] > 0
    assert strategy_ab["B"]["pairwise"]["B_vs_C"]["other"]["mismatch_count"] > 0
    assert payload["samegpu_20261029"]["status"] == "COMPLETE"
    assert payload["samegpu_20261029"]["job_id"] == 13230
    assert payload["samegpu_20261029"]["gpu_index"] == 6
    assert payload["samegpu_20261029"]["results"]["clean"]["B_vs_C"]["status"] == "FAIL"
    assert payload["samegpu_20261029"]["results"]["other"]["B_vs_C"]["status"] == "FAIL"
    divergence = payload["samegpu_20261029"]["first_divergence_detail"]
    assert divergence["layer"] == "thinker.model.layers.2.self_attn.q_proj:output"
    assert divergence["q_proj_differing"] == 18
    assert divergence["q_proj_input_exact"] is True
    assert divergence["k_proj_output_exact"] is True
    assert divergence["v_proj_output_exact"] is True
    isolated = payload["isolated_qproj_20261030"]
    assert isolated["status"] == "COMPLETE"
    assert isolated["equality"]["inputs_equal"] is True
    assert isolated["equality"]["effective_weights_equal"] is True
    assert isolated["equality"]["codes_equal"] is True
    assert isolated["equality"]["scales_equal"] is True
    assert isolated["isolated_b_vs_c"]["max_abs"] == 0.0
    assert isolated["isolated_b_vs_c"]["differing"] == 0
    assert isolated["captured_c_vs_isolated_c"]["max_abs"] < 1e-6
    assert isolated["captured_b_vs_isolated_b"]["max_abs"] > 1e-3
    assert isolated["captured_b_vs_c"]["differing"] == 18
    weight_diff = isolated["weight_difference"]
    assert weight_diff["count"] == 1
    assert weight_diff["index"] == [656, 300]
    assert weight_diff["b_code"] == 0.0
    assert weight_diff["c_code"] == -1.0
    assert weight_diff["cpu_round"] == -1.0
    audit = payload["samegpu_20261029"]["gpu_code_audit"]
    assert audit["gpu_vs_cpu_differing"] == 0
    assert audit["all_packed_codes_equal_cpu"] is True
    assert audit["all_packed_codes_equal_gpu"] is True
    assert any("4-bit" in item for item in payload["not_run"])
