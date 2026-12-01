"""Compare decode-guard evaluation JSONs against the no-guard baseline.

Reports ordinary WER/CER, raw-vs-policy WER, LSP truncations, detector-positive
loops, guard events/cut tokens, paired bootstrap deltas, and per-utterance
regressions/improvements. Diagnostic only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
from analyze_base3_loops import _loop

from asr1bit.text import DEFAULT_MODE, normalize_text


def _per_utterance(reference: str, hypothesis: str) -> tuple[int, int]:
    ref = normalize_text(reference, mode=DEFAULT_MODE)
    hyp = normalize_text(hypothesis, mode=DEFAULT_MODE)
    out = jiwer.process_words(ref, hyp)
    return int(out.substitutions + out.deletions + out.insertions), int(
        out.hits + out.substitutions + out.deletions
    )


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    condition = payload["conditions"]["quantized"]
    rows = []
    for reference, hypothesis in zip(condition["references"], condition["hypotheses"]):
        errors, words = _per_utterance(reference, hypothesis)
        rows.append(
            {
                "reference": reference,
                "hypothesis": hypothesis,
                "errors": errors,
                "words": words,
                "wer": 100.0 * errors / max(1, words),
                "loop": _loop(hypothesis) is not None,
            }
        )
    return {
        "file": str(path),
        "wer": condition["wer"],
        "cer": condition["cer"],
        "wer_raw": condition.get("lsp", {}).get("wer_raw"),
        "lsp_truncations": condition.get("lsp", {}).get("loop_truncations"),
        "guard": condition.get("guard", {}),
        "rtf": condition.get("rtf_decode"),
        "wall_sec": condition.get("wall_sec"),
        "chunk_latency": condition.get("chunk_latency"),
        "rows": rows,
    }


def _bootstrap(a: list[dict[str, Any]], b: list[dict[str, Any]], n_boot: int = 2000, seed: int = 0):
    errors_a = np.array([row["errors"] for row in a], dtype=np.float64)
    errors_b = np.array([row["errors"] for row in b], dtype=np.float64)
    words = np.array([row["words"] for row in a], dtype=np.float64)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot)
    n = len(words)
    for index in range(n_boot):
        sample = rng.integers(0, n, size=n)
        total = words[sample].sum()
        deltas[index] = 100.0 * (errors_a[sample].sum() - errors_b[sample].sum()) / total
    return {
        "delta": 100.0 * (errors_a.sum() - errors_b.sum()) / words.sum(),
        "ci95_low": float(np.percentile(deltas, 2.5)),
        "ci95_high": float(np.percentile(deltas, 97.5)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", default="clean")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk-ms", type=int, default=320)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()

    suffixes = [
        f"_{args.config}_n{args.n}_s{args.seed}_c{args.chunk_ms}.json",
        f"_{args.config}_n{args.n}_s{args.seed}.json",
    ]

    def _path(guard: str) -> Path | None:
        for suffix in suffixes:
            candidate = args.root / f"{guard}{suffix}"
            if candidate.is_file():
                return candidate
        return None

    base_path = _path("none")
    if base_path is None:
        raise SystemExit(f"missing baseline in {args.root}")
    base = _load(base_path)
    guards = {}
    for guard in ("approx", "eos", "state", "combined"):
        path = _path(guard)
        if path is None:
            continue
        item = _load(path)
        pairwise = _bootstrap(item["rows"], base["rows"])
        changed = [
            (index, row, base["rows"][index])
            for index, row in enumerate(item["rows"])
            if row["hypothesis"] != base["rows"][index]["hypothesis"]
        ]
        harmful = [
            {
                "index": index,
                "guard_wer": row["wer"],
                "base_wer": base_row["wer"],
                "delta": row["wer"] - base_row["wer"],
                "base_loop": base_row["loop"],
                "guard_loop": row["loop"],
            }
            for index, row, base_row in changed
            if row["wer"] > base_row["wer"] + 0.5 and not base_row["loop"]
        ]
        helpful = [
            {
                "index": index,
                "guard_wer": row["wer"],
                "base_wer": base_row["wer"],
                "delta": row["wer"] - base_row["wer"],
                "base_loop": base_row["loop"],
                "guard_loop": row["loop"],
            }
            for index, row, base_row in changed
            if row["wer"] < base_row["wer"] - 0.5
        ]
        guards[guard] = {
            "file": str(path),
            "wer": item["wer"],
            "cer": item["cer"],
            "wer_raw": item["wer_raw"],
            "lsp_truncations": item["lsp_truncations"],
            "detector_loops": sum(row["loop"] for row in item["rows"]),
            "guard_events": item["guard"].get("events"),
            "guard_cut_tokens": item["guard"].get("cut_tokens"),
            "guard_reasons": item["guard"].get("reasons"),
            "rtf": item["rtf"],
            "wall_sec": item["wall_sec"],
            "chunk_latency": item["chunk_latency"],
            "wer_delta_vs_base": item["wer"] - base["wer"],
            "paired": pairwise,
            "changed_utterances": len(changed),
            "harmful_utterances": harmful,
            "helpful_utterances": helpful,
        }
    result = {
        "experiment": "base3_decode_guard_analysis",
        "root": str(args.root),
        "config": args.config,
        "n": args.n,
        "seed": args.seed,
        "chunk_ms": args.chunk_ms,
        "baseline": {
            "wer": base["wer"],
            "cer": base["cer"],
            "wer_raw": base["wer_raw"],
            "lsp_truncations": base["lsp_truncations"],
            "detector_loops": sum(row["loop"] for row in base["rows"]),
            "rtf": base["rtf"],
            "wall_sec": base["wall_sec"],
            "chunk_latency": base["chunk_latency"],
        },
        "guards": guards,
        "note": "Paired delta is guard - baseline. A negative WER delta is better. Harmful utterances require guard WER > base +0.5 on a non-looping baseline.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "guard", "wer", "cer", "wer_raw", "lsp_truncations",
                    "detector_loops", "guard_events", "wer_delta_vs_base",
                    "ci95_low", "ci95_high", "rtf", "wall_sec",
                    "changed_utterances", "harmful_utterances",
                ],
            )
            writer.writeheader()
            for guard, item in guards.items():
                writer.writerow(
                    {
                        "guard": guard,
                        "wer": item["wer"],
                        "cer": item["cer"],
                        "wer_raw": item["wer_raw"],
                        "lsp_truncations": item["lsp_truncations"],
                        "detector_loops": item["detector_loops"],
                        "guard_events": item["guard_events"],
                        "wer_delta_vs_base": item["wer_delta_vs_base"],
                        "ci95_low": item["paired"]["ci95_low"],
                        "ci95_high": item["paired"]["ci95_high"],
                        "rtf": item["rtf"],
                        "wall_sec": item["wall_sec"],
                        "changed_utterances": item["changed_utterances"],
                        "harmful_utterances": len(item["harmful_utterances"]),
                    }
                )
    print(
        json.dumps(
            {
                "baseline": result["baseline"],
                "guards": {
                    guard: {
                        "wer": item["wer"],
                        "cer": item["cer"],
                        "delta": item["wer_delta_vs_base"],
                        "ci": [item["paired"]["ci95_low"], item["paired"]["ci95_high"]],
                        "trunc": item["lsp_truncations"],
                        "loops": item["detector_loops"],
                        "events": item["guard_events"],
                        "rtf": item["rtf"],
                        "harmful": len(item["harmful_utterances"]),
                    }
                    for guard, item in guards.items()
                },
            },
            indent=2,
        )
    )
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
