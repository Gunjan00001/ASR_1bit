"""Build a multi-label taxonomy of streaming repetition failures.

Evidence sources:
- the loop audit (final hypotheses),
- exact-period LSP detection,
- approximate token/character periodicity,
- diversity/compression,
- token-level traces (EOS, onset, chunk/rollback evidence),
- repeated n-grams in the reference (legitimate speech control).

Diagnostic only. No hypothesis is modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import zlib
from pathlib import Path
from typing import Any

from asr1bit.qwen.stream import truncate_trailing_loop


def _periodicity(text: str) -> dict[str, Any]:
    words = text.split()[-80:]
    best_token = 0.0
    best_token_period = 0
    for period in range(1, 9):
        if len(words) <= period:
            continue
        matches = sum(
            words[index].lower() == words[index - period].lower()
            for index in range(period, len(words))
        )
        rate = matches / (len(words) - period)
        if rate > best_token:
            best_token = rate
            best_token_period = period
    tail = text[-240:]
    best_char = 0.0
    best_char_period = 0
    for period in range(2, 65):
        if len(tail) <= period:
            continue
        matches = sum(tail[index] == tail[index - period] for index in range(period, len(tail)))
        rate = matches / (len(tail) - period)
        if rate > best_char:
            best_char = rate
            best_char_period = period
    return {
        "token_match": best_token,
        "token_period": best_token_period,
        "char_match": best_char,
        "char_period": best_char_period,
    }


def _diversity(text: str) -> dict[str, float]:
    tail = " ".join(text.split()[-40:])
    words = tail.split()
    joined = " ".join(words)
    return {
        "ttr": len({word.lower() for word in words}) / max(1, len(words)),
        "compression": len(zlib.compress(joined.encode("utf-8"))) / max(1, len(joined)),
        "words": len(words),
    }


def _reference_repeat_count(reference: str, unit: str) -> int:
    if not unit:
        return 0
    needle = unit.strip().lower()
    if not needle:
        return 0
    return reference.lower().count(needle)


def _trace_evidence(traces: dict[str, Any] | None, utterance_id: str) -> dict[str, Any]:
    if not traces:
        return {"available": False}
    rows = []
    for path, by_id in traces.get("results", {}).items():
        if utterance_id not in by_id:
            continue
        for chunk_ms, result in by_id[utterance_id].items():
            loops = [
                trace
                for trace in result.get("chunks", [])
                if trace.get("loop") is not None
            ]
            if not loops:
                continue
            first = loops[0]
            onset = first["loop"]["onset_token"]
            tokens = first.get("tokens", [])
            onset_token = tokens[onset] if onset < len(tokens) else {}
            rows.append(
                {
                    "path": path,
                    "chunk_ms": int(chunk_ms),
                    "loop_chunk": first["chunk"],
                    "audio_sec": first["audio_sec"],
                    "prompt_chars": first["prompt_chars"],
                    "prompt_tail": first["prompt_tail"],
                    "onset_eos_probability": onset_token.get("eos_probability"),
                    "onset_eos_rank": onset_token.get("eos_rank"),
                    "unit": first["loop"].get("unit_ids"),
                    "repeats": first["loop"].get("repeats"),
                }
            )
    return {"available": bool(rows), "rows": rows}


MANUAL_TRACE_LABELS = {
    "61-70970-0000": {
        "near_tie": True,
        "eos_collapse": True,
        "chunk_restart": True,
        "rollback_related": False,
        "shared_with_a": False,
        "notes": "A/B diverge at AS vs ' AS; A emits EOS; B/C EOS collapses.",
    },
    "1320-122612-0012": {
        "near_tie": True,
        "eos_collapse": True,
        "chunk_restart": True,
        "rollback_related": True,
        "shared_with_a": False,
        "notes": "A/B diverge at ING vs N; A EOS; B/C repeated 'T.",
    },
    "237-126133-0010": {
        "near_tie": False,
        "eos_collapse": True,
        "chunk_restart": True,
        "rollback_related": False,
        "shared_with_a": True,
        "notes": "A/B/C all loop on repeated TO after a content chunk.",
    },
    "533-131564-0006": {
        "near_tie": False,
        "eos_collapse": True,
        "chunk_restart": True,
        "rollback_related": True,
        "shared_with_a": True,
        "notes": "A/B/C loop on LE from the first content chunk; early rollback.",
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit",
        type=Path,
        default=Path("artifacts/stage1/base3_loop_audit.json"),
    )
    parser.add_argument(
        "--traces",
        type=Path,
        default=Path("artifacts/stage1/base3_loop_traces.json"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/stage1/base3_repetition_taxonomy.json"),
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("artifacts/stage1/base3_repetition_taxonomy.csv"),
    )
    args = parser.parse_args()

    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    traces = (
        json.loads(args.traces.read_text(encoding="utf-8"))
        if args.traces.is_file()
        else None
    )
    rows = [row for row in audit["rows"] if row["loop_flag"]]
    by_utterance: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_utterance.setdefault(row["utterance_id"], []).append(row)

    taxonomy = []
    for utterance_id, utterance_rows in sorted(by_utterance.items()):
        best = max(
            utterance_rows,
            key=lambda row: (len(row["hypothesis"].split()), row["wer"]),
        )
        hypothesis = best["hypothesis"]
        reference = best["reference"]
        loop = best["loop"] or {}
        _exact, exact_looped = truncate_trailing_loop(hypothesis)
        periodic = _periodicity(hypothesis)
        diversity = _diversity(hypothesis)
        approximate = (
            periodic["token_match"] >= 0.4 and periodic["char_match"] >= 0.4
        )
        diverse = diversity["ttr"] < 0.5 and diversity["compression"] < 0.4
        unit_count = _reference_repeat_count(reference, loop.get("unit", ""))
        legitimate = (
            unit_count >= 2
            and int(loop.get("repeats", 0)) <= max(3, unit_count * 2)
            and best["wer"] < 50.0
            and len(hypothesis.split()) <= 1.5 * max(1, len(reference.split()))
        )
        trace = _trace_evidence(traces, utterance_id)
        manual = MANUAL_TRACE_LABELS.get(utterance_id, {})
        labels = []
        if legitimate:
            labels.append("legitimate_repeated_speech")
        if exact_looped:
            labels.append("exact_periodic_repetition")
        if approximate:
            labels.append("near_periodic_repetition")
        if manual.get("near_tie"):
            labels.append("near_tie_token_selection")
        if manual.get("eos_collapse"):
            labels.append("eos_collapse")
        if manual.get("chunk_restart"):
            labels.append("chunk_boundary_repetition")
        if manual.get("rollback_related"):
            labels.append("rollback_related_repetition")
        if manual.get("shared_with_a"):
            labels.append("shared_with_a")
        if not labels:
            labels.append("other_repetition")
        if legitimate:
            primary = "legitimate_repeated_speech"
        elif exact_looped:
            primary = "exact_periodic_repetition"
        elif manual.get("eos_collapse"):
            primary = "eos_collapse"
        elif manual.get("near_tie"):
            primary = "near_tie_token_selection"
        elif approximate:
            primary = "near_periodic_repetition"
        else:
            primary = "other_repetition"
        taxonomy.append(
            {
                "utterance_id": utterance_id,
                "reference": reference,
                "best_hypothesis_file": best["file"],
                "best_path": best["path"],
                "best_split": best["split"],
                "best_chunk_ms": best["chunk_ms"],
                "hypothesis_words": len(hypothesis.split()),
                "reference_words": len(reference.split()),
                "wer": best["wer"],
                "loop_unit": loop.get("unit"),
                "loop_type": loop.get("type"),
                "loop_repeats": loop.get("repeats"),
                "exact_periodic": exact_looped,
                "approximate_periodic": approximate,
                "diverse": diverse,
                "legitimate_repeat": legitimate,
                "primary_category": primary,
                "labels": labels,
                "periodicity": periodic,
                "diversity": diversity,
                "trace": trace,
                "manual": manual,
                "seen_in": sorted(
                    {f"{row['evaluation']}/{row['path']}" for row in utterance_rows}
                ),
                "n_loop_rows": len(utterance_rows),
            }
        )

    category_counts: dict[str, int] = {}
    for item in taxonomy:
        category_counts[item["primary_category"]] = (
            category_counts.get(item["primary_category"], 0) + 1
        )
    label_counts: dict[str, int] = {}
    for item in taxonomy:
        for label in item["labels"]:
            label_counts[label] = label_counts.get(label, 0) + 1

    result = {
        "experiment": "base3_repetition_taxonomy",
        "n_unique_loop_utterances": len(taxonomy),
        "primary_category_counts": category_counts,
        "label_counts": label_counts,
        "taxonomy": taxonomy,
        "definitions": {
            "exact_periodic": "truncate_trailing_loop finds an exact periodic tail",
            "near_periodic": "token match >=0.4 and char match >=0.4 over the tail",
            "diverse": "TTR <0.5 and compression <0.4 over the last 40 words",
            "legitimate": "the repeated unit occurs in the reference and length ratio <=1.5",
            "near_tie": "token-level trace shows A/B divergence at a low-margin token",
            "eos_collapse": "token-level trace shows EOS probability collapses at/after onset",
            "chunk_boundary": "trace shows onset at a chunk restart/content chunk",
            "rollback": "trace shows onset after an empty/short rolled-back prompt",
        },
        "note": "Manual trace labels are available only for the traced cases; text-only labels cover all unique loops.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "utterance_id",
            "primary_category",
            "labels",
            "loop_unit",
            "loop_repeats",
            "hypothesis_words",
            "reference_words",
            "wer",
            "exact_periodic",
            "approximate_periodic",
            "diverse",
            "legitimate_repeat",
            "seen_in",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in taxonomy:
            writer.writerow(
                {
                    **{field: item[field] for field in fields if field != "labels"},
                    "labels": ";".join(item["labels"]),
                }
            )
    print(
        json.dumps(
            {
                "unique_loops": len(taxonomy),
                "primary_category_counts": category_counts,
                "label_counts": label_counts,
            },
            indent=2,
        )
    )
    print("wrote", args.out, "and", args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
