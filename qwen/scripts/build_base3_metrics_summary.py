"""Build consolidated Base-3 metrics summaries from completed evaluation JSONs.

Only existing files are included. Missing jobs are listed as pending; no value
is inferred.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path("artifacts/stage1")
OUT = ROOT


def load(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    condition = payload["conditions"]["quantized"]
    return {
        "path": str(path),
        "n": payload["n"],
        "config": payload["config"],
        "chunk_ms": payload["chunk_ms"],
        "wer": condition["wer"],
        "cer": condition["cer"],
        "wall_sec": condition["wall_sec"],
        "rtf_decode": condition["rtf_decode"],
        "peak_cuda_allocated_bytes": condition.get("peak_cuda_allocated_bytes"),
        "peak_cuda_reserved_bytes": condition.get("peak_cuda_reserved_bytes"),
        "loop_truncations": condition.get("lsp", {}).get("loop_truncations"),
        "revisions": condition.get("lsp", {}).get("revisions"),
        "chunk_latency": condition.get("chunk_latency"),
        "hypotheses": condition["hypotheses"],
    }


def agreement(a: dict[str, Any] | None, b: dict[str, Any] | None) -> int | None:
    if a is None or b is None:
        return None
    if len(a["hypotheses"]) != len(b["hypotheses"]):
        return None
    return sum(x == y for x, y in zip(a["hypotheses"], b["hypotheses"]))


CASES = [
    (50, "clean", ROOT / "base3_samegpu_20261101"),
    (50, "other", ROOT / "base3_samegpu_20261101"),
    (100, "clean", ROOT / "base3_samegpu_n100"),
    (100, "other", ROOT / "base3_samegpu_n100"),
    (250, "clean", ROOT / "base3_samegpu_n250"),
    (250, "other", ROOT / "base3_samegpu_n250"),
    (500, "clean", ROOT / "base3_samegpu_n500"),
    (500, "other", ROOT / "base3_samegpu_n500"),
]

accuracy = []
runtime = []
pending = []
for n, split, directory in CASES:
    paths = {label: directory / f"{label}_{split}.json" for label in "ABC"}
    loaded = {label: load(path) for label, path in paths.items()}
    for label, item in loaded.items():
        if item is not None:
            runtime.append({"n": n, "split": split, "path": label, **item})
    if all(item is not None for item in loaded.values()):
        accuracy.append(
            {
                "n": n,
                "split": split,
                "A": {k: loaded["A"][k] for k in ("wer", "cer", "wall_sec", "rtf_decode", "loop_truncations")},
                "B": {k: loaded["B"][k] for k in ("wer", "cer", "wall_sec", "rtf_decode", "loop_truncations")},
                "C": {k: loaded["C"][k] for k in ("wer", "cer", "wall_sec", "rtf_decode", "loop_truncations")},
                "A_vs_B_exact_agreement": agreement(loaded["A"], loaded["B"]),
                "B_vs_C_exact_agreement": agreement(loaded["B"], loaded["C"]),
                "A_vs_C_exact_agreement": agreement(loaded["A"], loaded["C"]),
                "status": "complete",
            }
        )
    else:
        present = [label for label, item in loaded.items() if item is not None]
        pending.append({"n": n, "split": split, "present": present, "missing": [l for l in "ABC" if l not in present]})

full_split = []
for split, path in [
    ("clean", ROOT / "base3_full_clean_c" / "C_clean.json"),
    ("other", ROOT / "base3_full_other_c" / "C_other.json"),
]:
    item = load(path)
    if item is None:
        continue
    full_split.append(
        {
            "split": split,
            "path": "C",
            "n": item["n"],
            "wer": item["wer"],
            "cer": item["cer"],
            "wall_sec": item["wall_sec"],
            "rtf_decode": item["rtf_decode"],
            "loop_truncations": item["loop_truncations"],
            "revisions": item["revisions"],
        }
    )
    runtime.append({"n": item["n"], "split": split, "path": "C-full", **item})

accuracy_payload = {
    "experiment": "base3_accuracy_summary",
    "protocol": {
        "backend": "transformers/portable ChunkedStreamer",
        "algorithm": "official Qwen3-ASR prefix algorithm",
        "chunk_ms": 320,
        "max_new_tokens": 32,
        "unfixed_token_num": 5,
        "lsp_margin_words": 3,
        "lsp_truncate_loops": True,
        "sample_seed": 0,
    },
    "completed": accuracy,
    "full_split_c_path": full_split,
    "pending": pending,
    "note": "Only completed A/B/C triples are in completed; full-split rows are the C path only. No missing value is inferred.",
}
(OUT / "base3_accuracy_summary.json").write_text(json.dumps(accuracy_payload, indent=2) + "\n", encoding="utf-8")

runtime_payload = {
    "experiment": "base3_runtime_memory_metrics",
    "measurements": [
        {k: v for k, v in item.items() if k != "hypotheses"} for item in runtime
    ],
    "note": "Shared-cluster measurements; RTF is descriptive, not a benchmark. chunk_latency is present only for instrumented Phase 2/5 jobs.",
}
(OUT / "base3_runtime_memory_metrics.json").write_text(json.dumps(runtime_payload, indent=2) + "\n", encoding="utf-8")

streaming = []
for chunk, split, directory in [
    (160, "clean", ROOT / "base3_chunk160_clean"),
    (320, "clean", ROOT / "base3_samegpu_20261101"),
    (1000, "clean", ROOT / "base3_chunk1000_clean"),
    (160, "other", ROOT / "base3_chunk160_other"),
    (320, "other", ROOT / "base3_samegpu_20261101"),
    (1000, "other", ROOT / "base3_chunk1000_other"),
]:
    item = load(directory / "C_clean.json" if split == "clean" else directory / "C_other.json")
    if item is None:
        continue
    streaming.append(
        {
            "split": split,
            "chunk_ms": chunk,
            "wer": item["wer"],
            "cer": item["cer"],
            "rtf_decode": item["rtf_decode"],
            "wall_sec": item["wall_sec"],
            "loop_truncations": item["loop_truncations"],
            "revisions": item["revisions"],
            "chunk_latency": item["chunk_latency"],
        }
    )
streaming_payload = {
    "experiment": "base3_streaming_metrics",
    "artifact": "artifacts/stage1/base3_b12_step1600_canonical.a3p",
    "measurements": streaming,
    "note": "C path, official prefix algorithm, 50-utterance fixed subsets, LSP margin 3 + loop truncation.",
}
(OUT / "base3_streaming_metrics.json").write_text(json.dumps(streaming_payload, indent=2) + "\n", encoding="utf-8")

print(json.dumps({"accuracy_completed": len(accuracy), "accuracy_pending": len(pending), "runtime_rows": len(runtime), "streaming_rows": len(streaming)}, indent=2))
print("wrote", OUT / "base3_accuracy_summary.json")
print("wrote", OUT / "base3_runtime_memory_metrics.json")
print("wrote", OUT / "base3_streaming_metrics.json")
