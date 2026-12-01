"""Build the machine-readable manifest for the quantization-method pass.

Reads the committed current-matrix CSV, the pilot result JSONs, the packed-size
measurement, the PTQ summaries and the calibration output.  It never writes a
WER field for a run that did not have an official evaluation; pilot readouts are
explicitly marked ``official: false``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "stage1"
OUT = ROOT / "docs" / "quantization_experiment_manifest.json"

PILOTS = {
    "control_ternary": {
        "job_id": 12827,
        "path": ART / "stage1_decoder_attn_ffn_bw1.58_gNone_lr2.5e-06_adamw_delay_ls1_n2400_ternary_pilot.json",
        "checkpoint": ROOT / "data/checkpoints/qat_ternary_pilot/last.pt",
        "status": "PILOT_COMPLETE",
        "note": "Ternary control for the 25-step paired pilot; no official WER.",
    },
    "invalid_scale_inherited": {
        "job_id": 12826,
        "path": ART / "stage1_decoder_attn_ffn_bw4.0_gNone_lr2.5e-06_adamw_delay_ls1_n2400_4bit_pilot.json",
        "checkpoint": ROOT / "data/checkpoints/qat_4bit_pilot/last.pt",
        "status": "INVALID_SCALE_INIT",
        "note": "Int4 pilot inherited the ternary mean scale from the checkpoint; preserved, not a valid 4-bit candidate.",
    },
    "corrected_int4": {
        "job_id": 12845,
        "path": ART / "stage1_decoder_attn_ffn_bw4.0_gNone_lr2.5e-06_adamw_delay_ls1_n2400_4bit_pilot_scaled.json",
        "checkpoint": ROOT / "data/checkpoints/qat_4bit_pilot_scaled/last.pt",
        "status": "PILOT_UNSTABLE",
        "note": "Int4 scales reinitialized from loaded weights (max|W|/8); max grad >1000 twice and loss jumped; stopped before full run.",
    },
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _pilot(path: Path, checkpoint: Path) -> dict:
    payload = _load(path)
    history = payload.get("history", [])
    readouts: dict = {"official": False}
    for key in ("ternary", "binary", "quantized", "fp16", "pretrained"):
        if key in payload:
            readouts[key] = payload[key]
    return {
        "config": {
            key: payload.get("config", {}).get(key)
            for key in (
                "bit_width", "steps", "init_from", "run_tag", "warmup_steps",
                "alpha_warmup_frac", "policy", "lr", "learnable_scale",
            )
        },
        "history": history,
        "pilot_readouts_n2": readouts,
        "quantization_code_stats": payload.get("quantization_code_stats"),
        "peak_gpu_memory_bytes": payload.get("peak_gpu_memory_bytes"),
        "qat_seconds": payload.get("qat_seconds"),
        "checkpoint": str(checkpoint.relative_to(ROOT)) if checkpoint.exists() else None,
        "checkpoint_file_bytes": checkpoint.stat().st_size if checkpoint.exists() else None,
        "wer": "NOT_RUN",
        "readout_caveat": "The n=2 offline readouts are pilot diagnostics, not official 50/100-utt evaluations.",
    }


def _prior_matrix() -> list[dict]:
    rows = list(csv.DictReader((ROOT / "docs/experiment_results.csv").open(encoding="utf-8")))
    selected = []
    for row in rows:
        if row.get("n") != "50":
            continue
        selected.append(
            {
                "experiment": row.get("experiment"),
                "arm": row.get("arm"),
                "split": row.get("split"),
                "wer": float(row["wer"]) if row.get("wer") else None,
                "status": row.get("status"),
                "artifact": row.get("artifact"),
            }
        )
    return selected


def main() -> int:
    baseline_rows = [row for row in _prior_matrix() if row["experiment"] == "baseline"]
    baseline = {
        "clean": next(row["wer"] for row in baseline_rows if row["split"] == "clean"),
        "other": next(row["wer"] for row in baseline_rows if row["split"] == "other"),
        "n": 50,
        "checkpoint": "data/checkpoints/qat_stream_aligned17b12/step1600.pt",
        "sha256": "0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345",
    }
    packed = _load(ART / "packed_size_4bit_candidate.json")
    baseline_proxy = _load(ART / "packed_size_4bit_b12.json")
    base3 = _load(ART / "packed_size_ternary_base3_b12.json")
    slot2 = _load(ART / "packed_size_aligned17b12_step1600.json")
    base3_packed = _load(ART / "base3_b12_step1600_summary.json")
    base3_storage = _load(ART / "base3_b12_step1600_storage.json")
    base3_code_audit = _load(ART / "base3_code_audit.json")
    base3_parity_clean = _load(ART / "streaming_current_parity_clean.json")
    base3_parity_other = _load(ART / "streaming_current_parity_other.json")
    current_clean = _load(ART / "streaming_current_baseline_clean.json")
    current_other = _load(ART / "streaming_current_baseline_other.json")
    packed_clean = _load(ART / "streaming_parity_packed_clean.json")
    packed_other = _load(ART / "streaming_parity_packed_other.json")
    forward_audit = _load(ART / "base3_forward_parity.json")
    three_paths = _load(ART / "base3_three_paths.json")
    loader_profile = _load(ART / "base3_loader_profile.json")
    strategy_ab = _load(ART / "base3_strategies_20261028/strategy_comparison.json")
    samegpu_results = _load(ART / "base3_samegpu_20261029/samegpu_results.json")
    isolated_qproj = _load(ART / "base3_isolated_qproj_20261030.json")
    audit = _load(ART / "int4_scale_audit.json")["summary"]
    synthetic = _load(ART / "quant_pilot_synthetic.json")
    calibration = _load(ART / "ptq_calibration_cpu8.json")
    weight_only = _load(ART / "ptq_fp16_weight_only/diagnostic_summary.json")
    calibrated = _load(ART / "ptq_fp16_calibrated8/diagnostic_summary.json")
    pilots = {name: _pilot(meta["path"], meta["checkpoint"]) for name, meta in PILOTS.items()}
    for name, meta in PILOTS.items():
        pilots[name].update({"job_id": meta["job_id"], "status": meta["status"], "note": meta["note"]})

    manifest = {
        "schema_version": 1,
        "generated_at": "2026-10-26",
        "branch": "quant-methods",
        "protocol": {
            "evaluation": "official Qwen3-ASR prefix algorithm; 320 ms; greedy; 32 tokens/chunk; LSP margin 3",
            "subset": "fixed 50-utt diagnostic subset (seed 0); not full LibriSpeech",
            "gate": {"clean": 3.74, "other": 6.11},
        },
        "baseline": baseline,
        "prior_current_matrix": _prior_matrix(),
        "storage_only_base3": {
            "status": "GO_STORAGE_ONLY",
            "packing": "ternary codes as five base-3 trits per byte (3^5=243 states/byte)",
            "packed_weight_bytes": base3["packed_weight_bytes"],
            "compressed_bytes": base3["compressed_bytes"],
            "saving_bytes": slot2["compressed_bytes"] - base3["compressed_bytes"],
            "saving_percent": 100.0 * (slot2["compressed_bytes"] - base3["compressed_bytes"]) / slot2["compressed_bytes"],
            "effective_bits_per_param": base3["effective_bits_per_param"],
            "slot2_compressed_bytes": slot2["compressed_bytes"],
            "slot2_effective_bits_per_param": slot2["effective_bits_per_param"],
            "wer": "FAIL_STREAMING_PARITY",
            "wer_source": "current baseline vs packed official 50-utt: see base3_packed_loader",
            "behavior_status": "FAIL_STREAMING_PARITY",
            "official_re_evaluation": "FAIL",
            "runtime": "LOADER_IMPLEMENTED_NO_PACKED_KERNEL",
            "note": "Size win remains real, but behavior is not preserved; see streaming parity.",
        },
        "base3_packed_loader": {
            "status": "FAIL_STREAMING_PARITY",
            "packed_file": "artifacts/stage1/base3_b12_step1600.a3p",
            "packed_sha256": "6e4e1c2f0c4c4a023d688b59cf0e42e659e77e3aa4f92c1e7fca9da74f1d1ef5",
            "summary": "artifacts/stage1/base3_b12_step1600_summary.json",
            "storage_report": "artifacts/stage1/base3_b12_step1600_storage.json",
            "format": {
                "container": "deterministic ZIP_STORED",
                "magic": "ASR1BIT-BASE3",
                "version": 1,
                "trits_per_byte": 5,
                "trit_to_digit": {"-1": 0, "0": 1, "1": 2},
                "digit_order": "least-significant-first",
                "padding": "trailing digit 0",
                "scale_encoding": "raw log-scale float32",
                "nonternary": "bf16 only when exact; tied aliases stored once",
                "byte_order": "little-endian raw tensors",
            },
            "commands": {
                "pack": "PYTHONPATH=src python scripts/pack_base3_checkpoint.py --checkpoint data/checkpoints/qat_stream_aligned17b12/step1600.pt --out artifacts/stage1/base3_b12_step1600.a3p --summary artifacts/stage1/base3_b12_step1600_summary.json --verify --overwrite",
                "storage": "PYTHONPATH=src python scripts/report_packed_storage.py --packed artifacts/stage1/base3_b12_step1600.a3p --out artifacts/stage1/base3_b12_step1600_storage.json",
                "baseline_clean": "PYTHONPATH=src python scripts/eval_streaming.py --model Qwen/Qwen3-ASR-1.7B --checkpoint data/checkpoints/qat_stream_aligned17b12/step1600.pt --policy decoder_attn_ffn --bit-width 1.58 --group-size 0 --device cuda:0 --n 50 --config clean --conditions quantized --chunk-ms 320 --unfixed-token-num 5 --lsp-margin-words 3 --lsp-truncate-loops 1 --out artifacts/stage1/streaming_parity_baseline_clean.json",
                "packed_clean": "PYTHONPATH=src python scripts/eval_streaming.py --packed-checkpoint artifacts/stage1/base3_b12_step1600.a3p --device cuda:0 --n 50 --config clean --chunk-ms 320 --unfixed-token-num 5 --lsp-margin-words 3 --lsp-truncate-loops 1 --out artifacts/stage1/streaming_parity_packed_clean.json",
                "compare": "PYTHONPATH=src python scripts/compare_streaming_parity.py --baseline artifacts/stage1/streaming_parity_baseline_clean.json --packed artifacts/stage1/streaming_parity_packed_clean.json --out artifacts/stage1/streaming_parity_clean.json",
                "status": "NOT_RUN (no free GPU; baseline/other commands follow the same pattern)",
            },
            "actual_file_bytes": base3_packed["file_bytes"],
            "ternary_packed_weight_bytes": base3_packed["ternary_bytes"],
            "slot2_reference_weight_bytes": base3_packed["slot2_bytes"],
            "weight_saving_bytes": base3_packed["packed_weight_saving_bytes"],
            "weight_saving_percent": base3_packed["packed_weight_saving_percent"],
            "nonternary_storage_bytes": base3_packed["nonternary_bytes"],
            "scale_metadata_bytes": base3_packed["scale_bytes"],
            "manifest_bytes": base3_packed["manifest_bytes"],
            "padding_trits": base3_packed["padding_trits"],
            "total_parameters_unique": base3_packed["total_parameters"],
            "effective_bits_per_parameter": base3_packed["effective_bits_per_param"],
            "alias_count": base3_packed["alias_count"],
            "source_checkpoint_sha256": base3_packed["source_checkpoint_sha256"],
            "code_audit": base3_code_audit["learned_gamma_vs_mean_codes"],
            "parameter_parity": base3_packed["parameter_parity"],
            "streaming_parity": "FAIL",
            "three_paths": three_paths,
            "correction": {
                "status": "NONE_SAFE_WITH_BASELINE_PRESERVED",
                "reason": (
                    "Making packed C match A requires the original fp32 shadow W; "
                    "materializing Q for A changes the committed baseline WER. "
                    "Neither is a storage-neutral, baseline-preserving correction."
                ),
                "not_implemented": [
                    "storing all fp32 shadows (loses storage optimization)",
                    "silently materializing Q in original inference (changes baseline WER)",
                    "unverified residual/bitmap workaround",
                ],
            },
            "runtime_profile": {
                "packed_loader_reads_each_tensor_once": True,
                "per_forward_unpacking": False,
                "bitlinear_forward_same_ops": True,
                "one_time_loader": loader_profile,
                "measured": "packed was ~5.3x slower in the separate 1-CPU/1-GPU jobs; this is not attributed to the loader",
                "note": "No speedup or memory-reduction claim; GPU/contention was not controlled.",
            },
            "streaming_parity_detail": {
                "status": "FAIL",
                "dataset": {
                    "configs": ["clean", "other"],
                    "split": "test",
                    "n": 50,
                    "sample_seed": 0,
                    "utterance_ids_match": bool(
                        base3_parity_clean["utterance_ids_match"]
                        and base3_parity_other["utterance_ids_match"]
                    ),
                },
                "clean": {
                    "baseline_wer": base3_parity_clean["baseline_wer"],
                    "packed_wer": base3_parity_clean["packed_wer"],
                    "baseline_cer": base3_parity_clean["baseline_cer"],
                    "packed_cer": base3_parity_clean["packed_cer"],
                    "hypothesis_mismatch_count": base3_parity_clean[
                        "hypothesis_mismatch_count"
                    ],
                    "n": 50,
                },
                "other": {
                    "baseline_wer": base3_parity_other["baseline_wer"],
                    "packed_wer": base3_parity_other["packed_wer"],
                    "baseline_cer": base3_parity_other["baseline_cer"],
                    "packed_cer": base3_parity_other["packed_cer"],
                    "hypothesis_mismatch_count": base3_parity_other[
                        "hypothesis_mismatch_count"
                    ],
                    "n": 50,
                },
                "current_baseline_reproduces_committed": {
                    "clean_hypothesis_differences": 0,
                    "other_hypothesis_differences": 0,
                    "clean_wer": current_clean["conditions"]["quantized"]["wer"],
                    "other_wer": current_other["conditions"]["quantized"]["wer"],
                },
                "runtime_memory": {
                    "current_baseline_clean_wall_sec": current_clean["conditions"]["quantized"]["wall_sec"],
                    "current_baseline_other_wall_sec": current_other["conditions"]["quantized"]["wall_sec"],
                    "packed_clean_wall_sec": packed_clean["conditions"]["quantized"]["wall_sec"],
                    "packed_other_wall_sec": packed_other["conditions"]["quantized"]["wall_sec"],
                    "current_baseline_clean_peak_allocated": current_clean["conditions"]["quantized"]["peak_cuda_allocated_bytes"],
                    "packed_clean_peak_allocated": packed_clean["conditions"]["quantized"]["peak_cuda_allocated_bytes"],
                    "current_baseline_other_peak_allocated": current_other["conditions"]["quantized"]["peak_cuda_allocated_bytes"],
                    "packed_other_peak_allocated": packed_other["conditions"]["quantized"]["peak_cuda_allocated_bytes"],
                    "note": "No speed/memory-reduction claim; packed ran slower under this job/GPU contention.",
                },
                "comparison_artifacts": [
                    "artifacts/stage1/streaming_current_parity_clean.json",
                    "artifacts/stage1/streaming_current_parity_other.json",
                    "artifacts/stage1/streaming_parity_clean.json",
                    "artifacts/stage1/streaming_parity_other.json",
                ],
                "root_cause": {
                    "forward_audit": "artifacts/stage1/base3_forward_parity.json",
                    "changed_elements": forward_audit["changed_elements"],
                    "elements": forward_audit["elements"],
                    "changed_fraction": forward_audit["changed_fraction"],
                    "max_abs_forward_delta": forward_audit["max_abs_forward_delta"],
                    "explanation": (
                        "BitLinear alpha=1 computes W+(Q-W) from the fp32 shadow; "
                        "the packed model has W=Q and computes Q. Mathematically "
                        "equal, not bit-identical; greedy streaming diverges."
                    ),
                },
            },
            "official_wer": {
                "clean": {
                    "baseline": base3_parity_clean["baseline_wer"],
                    "packed": base3_parity_clean["packed_wer"],
                    "n": 50,
                },
                "other": {
                    "baseline": base3_parity_other["baseline_wer"],
                    "packed": base3_parity_other["packed_wer"],
                    "n": 50,
                },
                "status": "FAIL",
            },
            "baseline_wer": {"clean": 15.1483, "other": 18.9773, "n": 50},
            "promotion": False,
            "one_hundred_utterance": "NOT_RUN",
            "same_layout_slot2_estimate_bytes": base3_storage[
                "slot2_complete_same_layout_estimate_bytes"
            ],
            "historical_slot2_total_bytes": base3_storage["historical_slot2_total_bytes"],
            "source_checkpoint_saving_bytes": base3_storage["source_checkpoint_saving_bytes"],
            "source_checkpoint_saving_percent": base3_storage[
                "source_checkpoint_saving_percent"
            ],
            "tests": [
                "tests/test_packed_base3.py",
                "tests/test_packed_checkpoint.py",
                "tests/test_quant_pack.py",
                "tests/test_bitlinear_shadow_forward.py",
                "tests/test_packed_parity_compare.py",
            ],
            "diagnostic_B": {
                "status": "COMPLETE",
                "job_id": 13147,
                "host": "jiit-gpu01",
                "gpu": "NVIDIA A100-SXM4-80GB GPU 3",
                "implementation": "opt-in materialize_effective_weights; default path unchanged",
                "layer_B_vs_C_max_abs": three_paths["layer_outputs"]["B_vs_C"]["max_abs"],
                "clean_wer": strategy_ab["B"]["fixed_code_original_B"]["clean_wer"],
                "other_wer": strategy_ab["B"]["fixed_code_original_B"]["other_wer"],
                "B_vs_C": strategy_ab["B"]["pairwise"]["B_vs_C"],
                "A_vs_B": strategy_ab["B"]["pairwise"]["A_vs_B"],
                "device_confound": strategy_ab["B"]["device_confound"],
                "same_gpu_control": strategy_ab["B"].get("same_gpu_control"),
                "conclusion": strategy_ab["B"]["conclusion"],
            },
            "verification": {
                "pytest": "470 passed, 1 skipped",
                "ruff": "clean",
                "git_diff_check": "clean",
            },
            "note": (
                "Parameter/effective-weight parity is exact, but official streaming "
                "parity FAILED on both 50-utterance splits. The only unpreserved "
                "state is the fp32 shadow in BitLinear's alpha=1 STE expression. "
                "The historical 2.232GB total counted tied embed/lm_head twice; "
                "actual dedup is a separate storage change from base-3."
            ),
        },
        "strategy_ab_20261028": strategy_ab,
        "samegpu_20261029": samegpu_results,
        "isolated_qproj_20261030": {
            "status": "COMPLETE",
            "artifact": "artifacts/stage1/base3_isolated_qproj_20261030.json",
            "layer": isolated_qproj["layer"],
            "gpu": isolated_qproj["gpu"],
            "settings": isolated_qproj["settings"],
            "equality": isolated_qproj["equality"],
            "shape": isolated_qproj["shape"],
            "strides": isolated_qproj["strides"],
            "isolated_b_vs_c": isolated_qproj["comparisons"]["isolated_b_vs_c"],
            "isolated_b_repeat": isolated_qproj["comparisons"]["isolated_b_repeat"],
            "matmul_b_vs_linear_b": isolated_qproj["comparisons"]["matmul_b_vs_linear_b"],
            "captured_b_vs_isolated_b": isolated_qproj["comparisons"][
                "captured_b_vs_isolated_b"
            ],
            "captured_c_vs_isolated_c": isolated_qproj["comparisons"][
                "captured_c_vs_isolated_c"
            ],
            "captured_b_vs_c": isolated_qproj["comparisons"]["captured_b_vs_c"],
            "cpu_module_vs_direct": {"max_abs": 0.0, "differing": 0, "elements": 38912},
            "weight_difference": {
                "count": 1,
                "index": [656, 300],
                "flat_index": 1343788,
                "value_b": -0.0,
                "value_c": -0.02242281101644039,
                "gamma": 0.02242281101644039,
                "cpu_ratio": -0.5000000596046448,
                "cpu_round": -1.0,
                "b_code": 0.0,
                "c_code": -1.0,
            },
            "interpretation": (
                "The isolated projection is bit-identical and module/direct execution is exact. "
                "A single ternary weight code at layer-2 q_proj [656, 300] differs: B materializes "
                "-0.0 (code 0) while C packed stores -gamma (code -1). CPU W/gamma is "
                "-0.5000000596 and rounds to -1. This one code explains all 18 q_proj output "
                "differences and is a CPU/GPU rounding-tie path, not GEMM, layout, packing, or bias."
            ),
            "fix": "NONE",
            "promotion": "NONE",
            "one_hundred_utterance": "NOT_RUN",
        },
        "root_cause_audit_int4": {
            "checkpoint": audit["checkpoint"],
            "weighted_relative_error": {
                "ternary_learned": audit["weighted_ternary_relative_error"],
                **audit["weighted_int4_relative_error"],
            },
            "mean_gamma": audit["mean_gamma"],
            "corrected_pilot": {
                "initialization": "max_over_8 per tensor",
                "fp_only_steps_in_25_step_pilot": 1,
                "loss_step6": 19.4465,
                "max_grad_step6": 2092.6,
                "max_grad_step16": 1212.5,
            },
            "interpretation": (
                "max/8 is outlier-dominated and has worse weighted reconstruction than ternary "
                "(0.6226 vs 0.5490); the 25-step pilot also had only one fp-only step. "
                "Both are implicated; learning rate is not supported as the sole cause. "
                "100-step LSQ-init + absolute 40-step delay is the controlled follow-up."
            ),
        },
        "experiments": {
            "4bit_qat": {
                "status": "PILOT_100_QUEUED",
                "official_wer": "NOT_RUN",
                "full_run": {
                    "status": "NOT_RUN",
                    "reason": "Corrected 25-step pilot exceeded the safety threshold (max grad 2092.6 / 1212.5, loss 19.45); no full run launched.",
                },
                "pilot100": {
                    "jobs": [12894, 12895],
                    "status": "QUEUED_AT_REPORT",
                    "candidate": "int4 LSQ init, 40-step absolute delay",
                    "control": "ternary, 40-step absolute delay",
                    "official_wer": "NOT_RUN",
                    "artifacts_expected": [
                        "artifacts/stage1/stage1_decoder_attn_ffn_bw4.0_gNone_lr2.5e-06_adamw_delay_ls1_n2400_4bit_pilot100_lsq.json",
                        "artifacts/stage1/stage1_decoder_attn_ffn_bw1.58_gNone_lr2.5e-06_adamw_delay_ls1_n2400_ternary_pilot100.json",
                    ],
                    "note": "Queued behind an unrelated job; no result was available at report time.",
                },
                "quantizer": {
                    "codebook": "signed int4 {-8..+7}",
                    "levels": 16,
                    "scale": "per-tensor learnable; reinitialized to max|W|/8 after checkpoint load for int4",
                    "forward": "quantize-dequantize (fake/native-grid) + STE; no integer kernel",
                },
                "storage": {
                    "packed_weight_bytes": packed["packed_weight_bytes"],
                    "compressed_bytes": packed["compressed_bytes"],
                    "compressed_gb": packed["compressed_bytes"] / 1e9,
                    "effective_bits_per_param": packed["effective_bits_per_param"],
                    "checkpoint_file_bytes": packed["checkpoint_file_bytes"],
                    "code_levels": packed["code_levels"],
                    "unique_codes_min": packed["unique_codes_min"],
                    "unique_codes_mean": packed["unique_codes_mean"],
                    "unique_codes_max": packed["unique_codes_max"],
                    "source_checkpoint": packed["checkpoint"],
                    "baseline_proxy": {
                        "path": "artifacts/stage1/packed_size_4bit_b12.json",
                        "compressed_bytes": baseline_proxy["compressed_bytes"],
                        "effective_bits_per_param": baseline_proxy["effective_bits_per_param"],
                        "checkpoint_file_bytes": baseline_proxy["checkpoint_file_bytes"],
                    },
                    "note": "Packed serialization of the corrected 25-step candidate; not runtime memory.",
                },
                "synthetic_cpu_pilot": synthetic,
                "pilots": pilots,
                "promotion": False,
            },
            "calibrated_ptq": {
                "status": "PROTOTYPE_RECONSTRUCTION",
                "official_wer": "NOT_RUN",
                "inference": "IMPLEMENTED_TESTED",
                "inference_note": "PTQLinear stores fixed codes/scales/zero-points, never reads original weights in forward, and round-trips through state_dict; 6 tests. Actual Qwen3-ASR dry run replaced 196/196 decoder projections; plan uses 2/3/4/8-bit layers.",
                "calibration8": "COMPLETE_8",
                "evaluation": "NOT_RUN",
                "calibration": {
                    "path": "artifacts/stage1/ptq_calibration_cpu8.json",
                    "n_utterances": calibration["calibration_n"],
                    "utterance_ids": calibration["utterance_ids"],
                    "layers": len(calibration["layers"]),
                    "device": calibration["device"],
                    "dtype": calibration["dtype"],
                    "note": "Training-cache utterance, disjoint from the 50/100 test IDs; CPU; no WER.",
                },
                "weight_only": {
                    "path": "artifacts/stage1/ptq_fp16_weight_only/diagnostic_summary.json",
                    "plans": weight_only["plans"],
                    "wer": weight_only["wer"],
                },
                "activation_weighted": {
                    "path": "artifacts/stage1/ptq_fp16_calibrated/diagnostic_summary.json",
                    "plans": calibrated["plans"],
                    "wer": calibrated["wer"],
                },
                "sensitivity": "artifacts/stage1/layer_sensitivity.json (committed first-order screen, calibration train split)",
                "promotion": False,
            },
        },
        "decision": {
            "promotion": "NONE",
            "storage_only_base3": "SIZE_GO_BEHAVIOR_FAIL — smaller file; parameter parity exact; streaming parity FAIL",
            "4bit_qat": "NO-GO for storage (2.585GB > 2.232GB); corrected pilot unstable; 100-step LSQ/delay pilot pending",
            "calibrated_ptq": "NO-GO for storage at 2.5 bits (2.323GB > 2.232GB); inference implemented/tested; 8-utt calibration complete; WER not run",
            "next": [
                "Base-3 streaming parity FAILED. Choose whether to preserve fp32 shadow weights, re-baseline a fixed-code Q inference path for both models, or stop; do not run the 100-utterance confirmation before that decision.",
                "Do not launch the 2000-step 4-bit run. The 100-step LSQ-init + 40-step-delay pilot must pass first.",
                "Calibrate PTQ on >=8 training utterances and run official WER only after the fixed-code PTQ inference path is validated; the 2.5-bit decoder-only plan is larger than ternary.",
                "Do not promote on reconstruction, a 2-utt pilot readout, or a single split.",
            ],
        },
        "not_run": [
            "Official 50/100-utt WER for every 4-bit checkpoint",
            "Full 2000-step 4-bit QAT",
            "Calibrated-PTQ official WER (fixed-code inference implemented; 8-utterance CPU calibration complete; evaluation not launched)",
            "Base-3 100-utterance confirmation (50-utterance parity failed; not run)",
            "Base-3 packed inference kernel (storage only; no kernel)",
            "GPU peak memory for PTQ (only QAT pilot peak memory measured)",
        ],
    }
    OUT.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
