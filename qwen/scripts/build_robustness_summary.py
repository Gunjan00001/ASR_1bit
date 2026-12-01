"""Build the final machine-readable streaming-robustness summary."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("artifacts/stage1")
RUNS = {
    "dev320_clean": ROOT / "base3_decode_guards_clean_n50_s0/analysis_clean.json",
    "dev320_other": ROOT / "base3_decode_guards_other_n50_s0/analysis_other.json",
    "heldout50_clean": ROOT / "base3_decode_guards_heldout_clean_n50_s1/analysis.json",
    "heldout50_other": ROOT / "base3_decode_guards_heldout_other_n50_s1/analysis.json",
    "heldout250_other": ROOT / "base3_decode_guards_heldout250_other_s2/analysis.json",
    "dev160_clean": ROOT / "base3_decode_guards_clean_n50_s0_c160/analysis.json",
    "dev160_other": ROOT / "base3_decode_guards_other_n50_s0_c160/analysis.json",
    "dev1000_clean": ROOT / "base3_decode_guards_clean_n50_s0_c1000/analysis.json",
    "dev1000_other": ROOT / "base3_decode_guards_other_n50_s0_c1000/analysis.json",
}


def _run(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    result = {
        "n": payload["n"],
        "seed": payload["seed"],
        "config": payload["config"],
        "chunk_ms": payload["chunk_ms"],
        "split": "validation",
        "baseline": payload["baseline"],
        "guards": {},
    }
    for name, item in payload["guards"].items():
        result["guards"][name] = {
            "wer": item["wer"],
            "cer": item["cer"],
            "wer_delta_vs_base": item["wer_delta_vs_base"],
            "ci95": [item["paired"]["ci95_low"], item["paired"]["ci95_high"]],
            "lsp_truncations": item["lsp_truncations"],
            "detector_loops": item["detector_loops"],
            "guard_events": item["guard_events"],
            "guard_cut_tokens": item["guard_cut_tokens"],
            "changed_utterances": item["changed_utterances"],
            "helpful_utterances": item["helpful_utterances"],
            "harmful_utterances": item["harmful_utterances"],
            "rtf": item["rtf"],
        }
    return result


def main() -> int:
    offline = json.loads(
        (ROOT / "base3_detector_offline_comparison.json").read_text(encoding="utf-8")
    )
    summary = {
        "experiment": "base3_streaming_robustness_validation",
        "frozen": {
            "checkpoint": {
                "path": "data/checkpoints/qat_stream_aligned17b12/step1600.pt",
                "sha256": "0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345",
            },
            "canonical_artifact": {
                "path": "artifacts/stage1/base3_b12_step1600_canonical.a3p",
                "sha256": "f212ee4b3912397be310f21d68f4abc9b810cadd3027589a5ed39d7c85cce4bb",
                "bytes": 1539710262,
            },
            "unchanged": True,
        },
        "manifests": {
            "dev": "artifacts/stage1/base3_dev_manifest.json",
            "heldout50": "artifacts/stage1/base3_heldout_manifest.json",
            "heldout250_exclusion": "artifacts/stage1/base3_exclude_dev_heldout50.json",
        },
        "taxonomy": {
            "path": "artifacts/stage1/base3_repetition_taxonomy.json",
            "unique_loops": 54,
            "primary_counts": {
                "near_periodic_repetition": 17,
                "legitimate_repeated_speech": 8,
                "eos_collapse": 4,
                "exact_periodic_repetition": 1,
                "other_repetition": 24,
            },
        },
        "offline_detectors": offline,
        "online": {name: _run(path) for name, path in RUNS.items()},
        "decision": {
            "promotion": "NO-GO",
            "guard_default": "off",
            "reasons": [
                "heldout250_other WER 20.49 vs 20.70 (delta -0.20, CI -0.63..0.00), CER 9.85 vs 10.15",
                "heldout250_other LSP truncations unchanged 16 vs 16; detector loops 2 vs 3",
                "heldout50 clean/other neutral (0 guard events)",
                "160 ms clean/other neutral (0 guard events)",
                "1000 ms other WER unchanged 22.93; CER 11.13 vs 14.54; truncations 7 vs 7",
                "dev320 improvements are one-outlier corrections; CIs include zero",
                "no false positives or harmful utterances observed; guard is safe but not materially effective",
            ],
            "next_direction": "EOS-aware stopping policy calibrated on validation/dev traces; do not promote text truncation.",
        },
        "tests": {"passed": 491, "skipped": 2, "ruff": "clean"},
        "notes": [
            "Runtime differences across duplicate runs were environmental (identical text, RTF 2.8-15.7); no speedup is claimed.",
            "Thresholds were fixed from token-trace mechanism analysis and not tuned on held-out WER.",
        ],
    }
    out = ROOT / "base3_streaming_robustness_validation.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
