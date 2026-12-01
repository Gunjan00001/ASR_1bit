"""Offline detector comparison on the loop audit and traced cases.

This is the pre-online screening table. It deliberately separates:
- text-only detectors evaluated on all 101 loop rows / 4048 normal hypotheses;
- guard detectors evaluated by replaying the traced chunks.
"""

from __future__ import annotations

import json
import statistics
import zlib
from pathlib import Path

from asr1bit.qwen.guards import periodicity


def _diversity(text: str) -> tuple[float, float]:
    tail = " ".join(text.split()[-40:])
    words = tail.split()
    joined = " ".join(words)
    return (
        len({word.lower() for word in words}) / max(1, len(words)),
        len(zlib.compress(joined.encode("utf-8"))) / max(1, len(joined)),
    )


def _approx(text: str) -> bool:
    features = periodicity(text)
    return features["token_match"] >= 0.4 and features["char_match"] >= 0.4


def _diverse(text: str) -> bool:
    ttr, compression = _diversity(text)
    return ttr < 0.5 and compression < 0.4


def main() -> int:
    audit = json.loads(
        Path("artifacts/stage1/base3_loop_audit.json").read_text(encoding="utf-8")
    )
    loops = [row for row in audit["rows"] if row["loop_flag"]]
    normal = [
        row
        for row in audit["rows"]
        if not row["loop_flag"] and len(row["hypothesis"].split()) >= 20
    ]
    features = {
        "approx": lambda text: _approx(text),
        "diversity": lambda text: _diverse(text),
        "exact": lambda text: False,  # exact is measured separately below
    }
    exact_hits = 0
    from asr1bit.qwen.stream import truncate_trailing_loop

    for row in loops:
        _text, looped = truncate_trailing_loop(row["hypothesis"])
        exact_hits += int(looped)
    text_metrics = {
        "loops": len(loops),
        "normal": len(normal),
        "exact": {
            "loop_recall": exact_hits / len(loops),
            "loop_hits": exact_hits,
            "normal_false_positives": 0,
            "normal_fpr": 0.0,
        },
    }
    for name, detector in features.items():
        if name == "exact":
            continue
        loop_hits = sum(detector(row["hypothesis"]) for row in loops)
        normal_hits = sum(detector(row["hypothesis"]) for row in normal)
        text_metrics[name] = {
            "loop_hits": loop_hits,
            "loop_recall": loop_hits / len(loops),
            "normal_false_positives": normal_hits,
            "normal_fpr": normal_hits / len(normal),
            "precision": loop_hits / max(1, loop_hits + normal_hits),
        }
    union_hits = sum(
        _approx(row["hypothesis"]) or _diverse(row["hypothesis"]) for row in loops
    )
    union_fp = sum(
        _approx(row["hypothesis"]) or _diverse(row["hypothesis"]) for row in normal
    )
    both_hits = sum(
        _approx(row["hypothesis"]) and _diverse(row["hypothesis"]) for row in loops
    )
    text_metrics["approx_or_diversity"] = {
        "loop_hits": union_hits,
        "loop_recall": union_hits / len(loops),
        "normal_false_positives": union_fp,
        "normal_fpr": union_fp / len(normal),
    }
    text_metrics["approx_and_diversity"] = {
        "loop_hits": both_hits,
        "loop_recall": both_hits / len(loops),
    }

    trace = json.loads(
        Path("artifacts/stage1/base3_guard_trace_summary.json").read_text(
            encoding="utf-8"
        )
    )
    trace_metrics = {}
    for guard, payload in trace.items():
        cases = payload["cases"]
        detected = [case for case in cases if case["first_event"] is not None]
        latencies = [
            case["latency_chunks"]
            for case in detected
            if case["latency_chunks"] is not None
        ]
        trace_metrics[guard] = {
            "traced_loop_cases": len(cases),
            "detected_cases": len(detected),
            "recall": len(detected) / max(1, len(cases)),
            "false_positive_cases": len(payload["false_positive_cases"]),
            "latency_chunks_median": statistics.median(latencies) if latencies else None,
            "latency_chunks_max": max(latencies) if latencies else None,
            "cases": cases,
        }
    result = {
        "experiment": "base3_detector_offline_comparison",
        "text_only": text_metrics,
        "trace_replay": trace_metrics,
        "definitions": {
            "near_periodic": "token autocorr>=0.4 and char autocorr>=0.4",
            "diversity": "TTR<0.5 and compression<0.4 over last 40 words",
            "trace_replay": "guard applied sequentially to original traced chunks; not an online WER result",
            "latency_chunks": "first guard event chunk minus first loop chunk",
        },
        "note": "Text-only labels use the audit; EOS/state labels use trace replay. Online WER is separate.",
    }
    out = Path("artifacts/stage1/base3_detector_offline_comparison.json")
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "trace_replay"}, indent=2))
    print(json.dumps(trace_metrics, indent=2))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
