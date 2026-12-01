"""Audit repetition loops across completed Base-3 evaluations.

Reads every supplied evaluation JSON, preserves the exact LibriSpeech utterance
IDs and references, detects repeated word n-grams and repeated character
substrings, and reports loop-specific statistics alongside corpus WER.

This is a diagnostic, not a decoding intervention. It never changes a
hypothesis or a score.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

from asr1bit.eval.wer import corpus_wer

WORD_LOOP = re.compile(r"\b(\w+(?:\s+\w+){0,4})(?:\s+\1\b){2,}", re.IGNORECASE)
CHAR_LOOP = re.compile(r"(.{2,64}?)\1{2,}")


def _word_loop(hypothesis: str) -> dict[str, Any] | None:
    words = hypothesis.split()
    best = None
    for width in range(1, 6):
        index = 0
        while index + width * 3 <= len(words):
            unit = words[index : index + width]
            repeats = 1
            cursor = index + width
            while words[cursor : cursor + width] == unit:
                repeats += 1
                cursor += width
            if repeats >= 3:
                score = width * repeats
                if best is None or score > best["score"]:
                    best = {
                        "type": "word",
                        "unit": " ".join(unit),
                        "unit_tokens": width,
                        "repeats": repeats,
                        "onset_word": index,
                        "onset_char": len(" ".join(words[:index])) + (1 if index else 0),
                        "score": score,
                    }
                index = cursor
            else:
                index += 1
    return best


def _char_loop(hypothesis: str) -> dict[str, Any] | None:
    best = None
    for match in CHAR_LOOP.finditer(hypothesis):
        unit = match.group(1)
        repeats = len(match.group(0)) // len(unit)
        if repeats < 3:
            continue
        score = len(unit) * repeats
        if best is None or score > best["score"]:
            best = {
                "type": "char",
                "unit": unit[:80],
                "unit_tokens": len(unit),
                "repeats": repeats,
                "onset_word": len(hypothesis[: match.start()].split()),
                "onset_char": match.start(),
                "score": score,
            }
    return best


def _loop(hypothesis: str) -> dict[str, Any] | None:
    word = _word_loop(hypothesis)
    char = _char_loop(hypothesis)
    candidates = [item for item in (word, char) if item is not None]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item["score"])


def _load(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    condition = payload["conditions"]["quantized"]
    rows = []
    for index, (utterance_id, reference, hypothesis) in enumerate(
        zip(payload["utterance_ids"], condition["references"], condition["hypotheses"])
    ):
        loop = _loop(hypothesis)
        rows.append(
            {
                "evaluation": path.parent.name,
                "path": path.name[0],
                "file": str(path),
                "n": payload["n"],
                "config": payload["config"],
                "data_split": payload.get("split", "test"),
                "chunk_ms": payload["chunk_ms"],
                "index": index,
                "utterance_id": utterance_id,
                "reference": reference,
                "hypothesis": hypothesis,
                "reference_words": len(reference.split()),
                "hypothesis_words": len(hypothesis.split()),
                "length_ratio": (
                    len(hypothesis.split()) / max(1, len(reference.split()))
                ),
                "wer": corpus_wer([reference], [hypothesis]),
                "loop": loop,
                "loop_flag": loop is not None,
            }
        )
    return payload, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval",
        action="append",
        default=[],
        help="Explicit evaluation JSON; if omitted, scan --glob.",
    )
    parser.add_argument(
        "--glob",
        default="artifacts/stage1/base3_*/{A,B,C}_*.json",
        help="Glob for evaluation JSONs when --eval is not used.",
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/stage1/base3_loop_audit.json"))
    parser.add_argument("--csv", type=Path, default=Path("artifacts/stage1/base3_loop_audit.csv"))
    args = parser.parse_args()

    paths: list[Path] = []
    if args.eval:
        paths = [Path(item) for item in args.eval]
    else:
        # Expand the brace pattern manually (Path.glob does not support braces).
        for directory in Path("artifacts/stage1").glob("base3_*"):
            for prefix in ("A_", "B_", "C_"):
                paths.extend(sorted(directory.glob(f"{prefix}*.json")))
    paths = [path for path in paths if path.is_file()]

    evaluations = []
    all_rows: list[dict[str, Any]] = []
    for path in sorted(set(paths)):
        try:
            payload, rows = _load(path)
        except (KeyError, json.JSONDecodeError):
            continue
        loops = [row for row in rows if row["loop_flag"]]
        condition = payload["conditions"]["quantized"]
        evaluations.append(
            {
                "evaluation": path.parent.name,
                "path": path.name[0],
                "file": str(path),
                "n": payload["n"],
                "config": payload["config"],
                "data_split": payload.get("split", "test"),
                "chunk_ms": payload["chunk_ms"],
                "wer": condition["wer"],
                "cer": condition["cer"],
                "lsp_loop_truncations": condition.get("lsp", {}).get("loop_truncations"),
                "loop_flagged": len(loops),
                "loop_rate": len(loops) / len(rows),
                "loop_ids": [row["utterance_id"] for row in loops],
            }
        )
        all_rows.extend(rows)

    unique: dict[str, list[dict[str, Any]]] = {}
    for row in all_rows:
        if row["loop_flag"]:
            unique.setdefault(row["utterance_id"], []).append(row)

    unique_rows = []
    for utterance_id, rows in sorted(unique.items()):
        first = rows[0]
        unique_rows.append(
            {
                "utterance_id": utterance_id,
                "reference": first["reference"],
                "loop_hypotheses": [
                    {
                        "evaluation": row["evaluation"],
                        "path": row["path"],
                        "config": row["config"],
                        "data_split": row["data_split"],
                        "chunk_ms": row["chunk_ms"],
                        "wer": row["wer"],
                        "loop": row["loop"],
                        "hypothesis": row["hypothesis"],
                    }
                    for row in rows
                ],
                "seen_in": sorted({f"{row['evaluation']}/{row['path']}" for row in rows}),
            }
        )

    result = {
        "experiment": "base3_loop_audit",
        "evaluations": evaluations,
        "unique_loop_utterances": len(unique_rows),
        "unique_loops": unique_rows,
        "rows": all_rows,
        "note": (
            "Loop detection is diagnostic. Word n-grams of 1-5 words repeated "
            "three or more times and character substrings of 2-64 chars repeated "
            "three or more times are flagged. No hypothesis is modified."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "evaluation",
            "path",
            "n",
            "config",
            "data_split",
            "chunk_ms",
            "index",
            "utterance_id",
            "wer",
            "length_ratio",
            "loop_flag",
            "loop_type",
            "loop_unit",
            "loop_repeats",
            "loop_onset_word",
            "reference",
            "hypothesis",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in all_rows:
            loop = row["loop"] or {}
            writer.writerow(
                {
                    "evaluation": row["evaluation"],
                    "path": row["path"],
                    "n": row["n"],
                    "config": row["config"],
                    "data_split": row["data_split"],
                    "chunk_ms": row["chunk_ms"],
                    "index": row["index"],
                    "utterance_id": row["utterance_id"],
                    "wer": row["wer"],
                    "length_ratio": row["length_ratio"],
                    "loop_flag": row["loop_flag"],
                    "loop_type": loop.get("type"),
                    "loop_unit": loop.get("unit"),
                    "loop_repeats": loop.get("repeats"),
                    "loop_onset_word": loop.get("onset_word"),
                    "reference": row["reference"],
                    "hypothesis": row["hypothesis"],
                }
            )

    print(
        json.dumps(
            {
                "evaluations": [
                    {
                        "evaluation": item["evaluation"],
                        "path": item["path"],
                        "n": item["n"],
                        "config": item["config"],
                        "data_split": item["data_split"],
                        "chunk_ms": item["chunk_ms"],
                        "wer": item["wer"],
                        "lsp_loop_truncations": item["lsp_loop_truncations"],
                        "loop_flagged": item["loop_flagged"],
                        "loop_rate": item["loop_rate"],
                    }
                    for item in evaluations
                ],
                "unique_loop_utterances": len(unique_rows),
            },
            indent=2,
        )
    )
    print("wrote", args.out, "and", args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
