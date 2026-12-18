"""Unit tests for the robustness gate checker."""

from __future__ import annotations

from scripts.robustness_gates import evaluate_gates


def _conds(clean=0.025, white10=0.035, white5=0.045, babble10=0.035,
           babble5=0.045, reverb03=0.035, telephone=0.028):
    return {
        "clean": {"final_wer": clean},
        "white10": {"final_wer": white10},
        "white5": {"final_wer": white5},
        "babble10": {"final_wer": babble10},
        "babble5": {"final_wer": babble5},
        "reverb03": {"final_wer": reverb03},
        "telephone8k": {"final_wer": telephone},
    }


def test_all_gates_pass_for_ideal_values():
    result = evaluate_gates(_conds())
    assert result["all_pass"] is True
    assert all(g["pass"] for g in result["gates"].values())


def test_gate_failures_and_missing_conditions_fail_closed():
    result = evaluate_gates(_conds(clean=0.027))
    assert result["all_pass"] is False
    assert result["gates"]["clean<=2.60%"]["pass"] is False
    partial = _conds()
    partial.pop("babble5")
    missing = evaluate_gates(partial)
    assert missing["gates"]["babble5<=2.0x_clean"]["missing"] is True
    assert missing["all_pass"] is False
