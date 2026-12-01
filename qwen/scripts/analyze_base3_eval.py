"""Analyze Base-3 A/B/C evaluation JSONs.

Produces per-utterance WER/CER, aggregate metrics, paired bootstrap confidence
intervals, exact transcript agreement, error categories, and the first
divergence for every pair of evaluations.  It reads the same JSONs written by
``scripts/eval_streaming.py`` and does not run inference.

Usage::

    PYTHONPATH=src python scripts/analyze_base3_eval.py \
      --eval A=artifacts/stage1/.../A_clean.json \
      --eval B=artifacts/stage1/.../B_clean.json \
      --eval C=artifacts/stage1/.../C_clean.json \
      --out artifacts/stage1/.../analysis_clean.json \
      --csv artifacts/stage1/.../per_utterance_clean.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import jiwer
import numpy as np

from asr1bit.eval.wer import corpus_cer, corpus_wer
from asr1bit.text import DEFAULT_MODE, normalize_text


def _percent(value: float) -> float:
    return float(value) * 100.0


def _normalized(reference: str, hypothesis: str) -> tuple[str, str]:
    return (
        normalize_text(reference, mode=DEFAULT_MODE),
        normalize_text(hypothesis, mode=DEFAULT_MODE),
    )


def _word_stats(reference: str, hypothesis: str) -> dict[str, Any]:
    ref, hyp = _normalized(reference, hypothesis)
    out = jiwer.process_words(ref, hyp)
    return {
        "wer": corpus_wer([reference], [hypothesis]),
        "hits": int(out.hits),
        "substitutions": int(out.substitutions),
        "deletions": int(out.deletions),
        "insertions": int(out.insertions),
        "ref_words": int(out.hits + out.substitutions + out.deletions),
    }


def _char_stats(reference: str, hypothesis: str) -> dict[str, Any]:
    ref, hyp = _normalized(reference, hypothesis)
    out = jiwer.process_characters(ref, hyp)
    return {
        "cer": corpus_cer([reference], [hypothesis]),
        "hits": int(out.hits),
        "substitutions": int(out.substitutions),
        "deletions": int(out.deletions),
        "insertions": int(out.insertions),
        "ref_chars": int(out.hits + out.substitutions + out.deletions),
    }


def _load(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    condition = payload["conditions"]["quantized"]
    refs = list(condition["references"])
    hyps = list(condition["hypotheses"])
    ids = list(payload["utterance_ids"])
    durations = list(payload.get("utterance_durations") or [None] * len(ids))
    if not (len(refs) == len(hyps) == len(ids)):
        raise ValueError(f"{path}: references/hypotheses/ids lengths differ")
    rows = []
    for index, (utterance_id, duration, reference, hypothesis) in enumerate(
        zip(ids, durations, refs, hyps)
    ):
        word = _word_stats(reference, hypothesis)
        char = _char_stats(reference, hypothesis)
        rows.append(
            {
                "index": index,
                "utterance_id": utterance_id,
                "duration": duration,
                "reference": reference,
                "hypothesis": hypothesis,
                "wer": word["wer"],
                "cer": char["cer"],
                "word_hits": word["hits"],
                "word_substitutions": word["substitutions"],
                "word_deletions": word["deletions"],
                "word_insertions": word["insertions"],
                "ref_words": word["ref_words"],
                "char_hits": char["hits"],
                "char_substitutions": char["substitutions"],
                "char_deletions": char["deletions"],
                "char_insertions": char["insertions"],
                "ref_chars": char["ref_chars"],
            }
        )
    return {
        "path": str(path),
        "checkpoint": payload.get("checkpoint"),
        "packed_checkpoint": payload.get("packed_checkpoint"),
        "packed_file_sha256": payload.get("packed_file_sha256"),
        "n": int(payload["n"]),
        "config": payload.get("config"),
        "split": payload.get("split", "test"),
        "sample_seed": payload.get("sample_seed", 0),
        "chunk_ms": payload.get("chunk_ms"),
        "policy": payload.get("policy"),
        "materialize_effective": payload.get("materialize_effective"),
        "json_wer": float(condition["wer"]),
        "json_cer": float(condition["cer"]),
        "wall_sec": condition.get("wall_sec"),
        "rtf_decode": condition.get("rtf_decode"),
        "peak_cuda_allocated_bytes": condition.get("peak_cuda_allocated_bytes"),
        "peak_cuda_reserved_bytes": condition.get("peak_cuda_reserved_bytes"),
        "lsp": condition.get("lsp"),
        "rows": rows,
    }


def _aggregate(rows: list[dict[str, Any]], key: str) -> float:
    ref = "ref_words" if key == "word" else "ref_chars"
    errors = {
        "word": ("word_substitutions", "word_deletions", "word_insertions"),
        "char": ("char_substitutions", "char_deletions", "char_insertions"),
    }[key]
    total_ref = sum(row[ref] for row in rows)
    total_err = sum(row[field] for row in rows for field in errors)
    return 100.0 * total_err / total_ref if total_ref else 0.0


def _paired_bootstrap(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    *,
    metric: str,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    if metric == "wer":
        aggregate_key = "word"
        ref_key = "ref_words"
        error_fields = ("word_substitutions", "word_deletions", "word_insertions")
    else:
        aggregate_key = "char"
        ref_key = "ref_chars"
        error_fields = ("char_substitutions", "char_deletions", "char_insertions")
    ref = np.array([row[ref_key] for row in rows_a], dtype=np.float64)
    err_a = np.array(
        [sum(row[field] for field in error_fields) for row in rows_a], dtype=np.float64
    )
    err_b = np.array(
        [sum(row[field] for field in error_fields) for row in rows_b], dtype=np.float64
    )
    if not np.array_equal(ref, np.array([row[ref_key] for row in rows_b])):
        raise ValueError("paired bootstrap requires identical references/lengths")
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    n = len(ref)
    for index in range(n_boot):
        sample = rng.integers(0, n, size=n)
        total_ref = ref[sample].sum()
        delta_a = err_a[sample].sum() / total_ref if total_ref else 0.0
        delta_b = err_b[sample].sum() / total_ref if total_ref else 0.0
        deltas[index] = 100.0 * (delta_a - delta_b)
    return {
        "delta": _aggregate(rows_a, aggregate_key) - _aggregate(rows_b, aggregate_key),
        "ci95_low": float(np.percentile(deltas, 2.5)),
        "ci95_high": float(np.percentile(deltas, 97.5)),
        "bootstrap_samples": n_boot,
    }


def _pairwise(label_a: str, a: dict[str, Any], label_b: str, b: dict[str, Any]) -> dict[str, Any]:
    rows_a, rows_b = a["rows"], b["rows"]
    if len(rows_a) != len(rows_b):
        raise ValueError(f"{label_a} and {label_b} have different utterance counts")
    if [row["utterance_id"] for row in rows_a] != [row["utterance_id"] for row in rows_b]:
        raise ValueError(f"{label_a} and {label_b} have different utterance IDs")
    agreements = sum(
        row_a["hypothesis"] == row_b["hypothesis"]
        for row_a, row_b in zip(rows_a, rows_b)
    )
    first = next(
        (
            {
                "index": row_a["index"],
                "utterance_id": row_a["utterance_id"],
                "reference": row_a["reference"],
                f"{label_a}_hypothesis": row_a["hypothesis"],
                f"{label_b}_hypothesis": row_b["hypothesis"],
                f"{label_a}_wer": row_a["wer"],
                f"{label_b}_wer": row_b["wer"],
            }
            for row_a, row_b in zip(rows_a, rows_b)
            if row_a["hypothesis"] != row_b["hypothesis"]
        ),
        None,
    )
    return {
        "labels": [label_a, label_b],
        "exact_agreement": agreements,
        "n": len(rows_a),
        "exact_agreement_fraction": agreements / len(rows_a),
        "wer_delta": _aggregate(rows_a, "word") - _aggregate(rows_b, "word"),
        "cer_delta": _aggregate(rows_a, "char") - _aggregate(rows_b, "char"),
        "wer_bootstrap": _paired_bootstrap(rows_a, rows_b, metric="wer"),
        "cer_bootstrap": _paired_bootstrap(rows_a, rows_b, metric="cer"),
        "first_divergence": first,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="Named evaluation JSON (repeat for each path).",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()

    evaluations: dict[str, dict[str, Any]] = {}
    for item in args.eval:
        if "=" not in item:
            raise SystemExit(f"--eval must be LABEL=PATH, got {item!r}")
        label, path = item.split("=", 1)
        if label in evaluations:
            raise SystemExit(f"duplicate label: {label}")
        evaluations[label] = _load(path)

    labels = list(evaluations)
    summary = {}
    for label, evaluation in evaluations.items():
        rows = evaluation["rows"]
        summary[label] = {
            key: value
            for key, value in evaluation.items()
            if key != "rows"
        }
        summary[label]["recomputed_wer"] = _aggregate(rows, "word")
        summary[label]["recomputed_cer"] = _aggregate(rows, "char")
        summary[label]["word_errors"] = {
            field: sum(row[f"word_{field}"] for row in rows)
            for field in ("substitutions", "deletions", "insertions")
        }
        summary[label]["char_errors"] = {
            field: sum(row[f"char_{field}"] for row in rows)
            for field in ("substitutions", "deletions", "insertions")
        }

    pairwise = {}
    for i, label_a in enumerate(labels):
        for label_b in labels[i + 1 :]:
            pairwise[f"{label_a}_vs_{label_b}"] = _pairwise(
                label_a, evaluations[label_a], label_b, evaluations[label_b]
            )

    result = {
        "evaluations": summary,
        "pairwise": pairwise,
        "per_utterance": {
            label: evaluation["rows"] for label, evaluation in evaluations.items()
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "label",
            "index",
            "utterance_id",
            "duration",
            "wer",
            "cer",
            "word_substitutions",
            "word_deletions",
            "word_insertions",
            "ref_words",
            "hypothesis",
            "reference",
        ]
        with args.csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for label, evaluation in evaluations.items():
                for row in evaluation["rows"]:
                    writer.writerow({"label": label, **{field: row[field] for field in fields[1:]}})

    print(
        json.dumps(
            {
                "evaluations": {
                    label: {
                        "n": item["n"],
                        "wer": item["recomputed_wer"],
                        "cer": item["recomputed_cer"],
                        "json_wer": item["json_wer"],
                        "json_cer": item["json_cer"],
                        "wall_sec": item["wall_sec"],
                        "rtf_decode": item["rtf_decode"],
                        "peak_cuda_allocated_bytes": item["peak_cuda_allocated_bytes"],
                        "peak_cuda_reserved_bytes": item["peak_cuda_reserved_bytes"],
                        "lsp": item["lsp"],
                    }
                    for label, item in summary.items()
                },
                "pairwise": {
                    pair: {
                        "exact_agreement": value["exact_agreement"],
                        "n": value["n"],
                        "wer_delta": value["wer_delta"],
                        "wer_ci95": [
                            value["wer_bootstrap"]["ci95_low"],
                            value["wer_bootstrap"]["ci95_high"],
                        ],
                        "cer_delta": value["cer_delta"],
                        "cer_ci95": [
                            value["cer_bootstrap"]["ci95_low"],
                            value["cer_bootstrap"]["ci95_high"],
                        ],
                        "first_divergence": value["first_divergence"],
                    }
                    for pair, value in pairwise.items()
                },
            },
            indent=2,
        )
    )
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
