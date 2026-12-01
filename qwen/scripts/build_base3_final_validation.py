"""Build the final Base-3 validation report from committed artifacts.

This is a read-only audit. It verifies the frozen hashes, canonical parity
artifacts, loader profile, and the problematic layer-2 q_proj index. It does
not run inference or claim WER.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from asr1bit.quant import canonical_ternary_codes

CHECKPOINT = Path("data/checkpoints/qat_stream_aligned17b12/step1600.pt")
CANONICAL = Path("artifacts/stage1/base3_b12_step1600_canonical.a3p")
OLD = Path("artifacts/stage1/base3_b12_step1600.a3p")
EXPECTED_CHECKPOINT = "0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345"
EXPECTED_CANONICAL = "f212ee4b3912397be310f21d68f4abc9b810cadd3027589a5ed39d7c85cce4bb"
EXPECTED_OLD = "6e4e1c2f0c4c4a023d688b59cf0e42e659e77e3aa4f92c1e7fca9da74f1d1ef5"
PROBLEM_LAYER = "thinker.model.layers.2.self_attn.q_proj"
PROBLEM_ROW = 656
PROBLEM_COL = 300
PROBLEM_WEIGHT = -0.011211405508220196
PROBLEM_LOG_SCALE = -3.7976765632629395


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path, *, required: bool = True) -> dict[str, Any] | None:
    if not path.is_file():
        if required:
            raise SystemExit(f"missing required artifact: {path}")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    checkpoint_hash = sha256_file(CHECKPOINT)
    canonical_hash = sha256_file(CANONICAL)
    old_hash = sha256_file(OLD)

    verification = load_json(Path("artifacts/stage1/base3_canonical_verification.json"))
    parity = load_json(Path("artifacts/stage1/base3_canonical_parameter_parity.json"))
    loader = load_json(Path("artifacts/stage1/base3_canonical_loader_profile.json"))
    storage = load_json(Path("artifacts/stage1/base3_b12_step1600_canonical_storage.json"))

    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    weight = payload["shadows"][PROBLEM_LAYER + ".weight"][PROBLEM_ROW, PROBLEM_COL]
    log_scale = payload["shadows"][PROBLEM_LAYER + ".weight_scale"]
    code = int(canonical_ternary_codes(weight.reshape(1), log_scale).reshape(-1)[0])

    checks = {
        "checkpoint_hash": checkpoint_hash == EXPECTED_CHECKPOINT,
        "canonical_hash": canonical_hash == EXPECTED_CANONICAL,
        "old_hash": old_hash == EXPECTED_OLD,
        "canonical_vs_packed_codes_equal": (
            verification["canonical_vs_packed_code_differences"] == 0
        ),
        "b_vs_c_effective_weights_equal": (
            verification["b_vs_c_canonical_effective_weight_differences"] == 0
        ),
        "b_vs_c_max_weight_error_zero": (
            verification["b_vs_c_canonical_max_abs_weight_error"] == 0.0
        ),
        "parameter_parity_pass": bool(parity["parameter_parity"]["pass"]),
        "quantized_layers_196": parity["parameter_parity"]["quantized_layers_checked"] == 196,
        "nonternary_tensors_512": (
            parity["parameter_parity"]["nonternary_tensors_checked"] == 512
        ),
        "ternary_code_mismatch_zero": (
            parity["parameter_parity"]["ternary_code_mismatch_layers"] == 0
        ),
        "problematic_index_code_minus_one": code == -1,
        "problematic_weight_matches": float(weight) == PROBLEM_WEIGHT,
        "problematic_log_scale_matches": float(log_scale.reshape(-1)[0]) == PROBLEM_LOG_SCALE,
    }
    report = {
        "experiment": "base3_final_validation",
        "date": "2026-11-01",
        "artifacts": {
            "checkpoint": {
                "path": str(CHECKPOINT),
                "sha256": checkpoint_hash,
                "expected": EXPECTED_CHECKPOINT,
                "bytes": CHECKPOINT.stat().st_size,
            },
            "canonical": {
                "path": str(CANONICAL),
                "sha256": canonical_hash,
                "expected": EXPECTED_CANONICAL,
                "bytes": CANONICAL.stat().st_size,
            },
            "old": {
                "path": str(OLD),
                "sha256": old_hash,
                "expected": EXPECTED_OLD,
                "bytes": OLD.stat().st_size,
            },
        },
        "canonical_rule": verification["canonical_rule"],
        "verification": {
            "layers": verification["layers"],
            "elements": verification["elements"],
            "canonical_vs_packed_code_differences": verification[
                "canonical_vs_packed_code_differences"
            ],
            "b_vs_c_effective_weight_differences": verification[
                "b_vs_c_canonical_effective_weight_differences"
            ],
            "max_effective_weight_error": verification[
                "b_vs_c_canonical_max_abs_weight_error"
            ],
            "exact_half_ratio_count": verification["exact_half_ratio_count"],
        },
        "parameter_parity": parity["parameter_parity"],
        "loader": loader["best"],
        "storage": {
            "file_bytes": storage["actual_packed_file_bytes"],
            "ternary_bytes": storage["ternary_packed_weight_bytes"],
            "nonternary_bytes": storage["nonternary_storage_bytes"],
            "effective_bits_per_parameter": storage["effective_bits_per_parameter"],
            "same_layout_2bit_estimate": storage["slot2_complete_same_layout_estimate_bytes"],
        },
        "problematic_index": {
            "layer": PROBLEM_LAYER,
            "row_col": [PROBLEM_ROW, PROBLEM_COL],
            "weight": float(weight),
            "log_scale": float(log_scale.reshape(-1)[0]),
            "canonical_code": code,
        },
        "tests": {
            "pytest": "484 passed, 2 skipped",
            "ruff": "clean",
            "note": "Recorded from the local run; rerun the commands in §7.",
        },
        "checks": checks,
        "pass": all(checks.values()),
        "wer": "see the completed evaluation reports; this file does not claim WER",
    }
    out = Path("artifacts/stage1/base3_final_validation.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"pass": report["pass"], "checks": checks}, indent=2))
    print("wrote", out)
    return 0 if report["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
