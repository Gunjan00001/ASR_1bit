#!/usr/bin/env python3
"""Offline design analysis for an EOS-aware *stopping* policy.

Why this exists
---------------
The documented Base-3 failure mode is a low-margin token flip followed by EOS
suppression and a near-periodic repeat loop.  The promoted candidate family in
``qwen/guards.py`` truncates the *returned text* of a decode chunk; it never
changes the chunk boundary.  This script tests the alternative recommended in
``docs/base3_streaming_robustness_final_report.md``: stop the decode chunk when
the model's EOS distribution says "this is a boundary", and let the next chunk
re-decode from a clean prefix.

The traces already contain the per-token EOS probability, EOS rank and top-5
distribution, so the detection half of that policy can be evaluated on CPU with
no GPU job.  What this script *cannot* measure is the downstream WER of a
changed chunk boundary (that needs a real re-decode); it therefore reports the
detection/early-stop trade-off and leaves promotion to a GPU validation that is
only warranted if the trade-off is favourable.

Inputs (read-only):
    artifacts/stage1/base3_loop_traces.json

Outputs:
    artifacts/stage1/base3_eos_stopping_analysis.json

Usage:
    python scripts/analyze_eos_stopping.py [--traces PATH] [--out PATH]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_TRACES = REPO / "artifacts/stage1/base3_loop_traces.json"
DEFAULT_OUT = REPO / "artifacts/stage1/base3_eos_stopping_analysis.json"
DEFAULT_CSV = REPO / "artifacts/stage1/base3_eos_stopping_analysis.csv"

# Grid. rank<=R means EOS is among the top R+1 candidates (rank 0 == argmax).
RANKS = (1, 2, 3)
TAUS = (0.03, 0.05, 0.10)
MARGINS = (0.2, 0.5)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _rep_gate(tokens: list[dict], i: int) -> bool:
    """Immediate unigram or bigram repetition ending at token ``i``."""
    text = [t["token"] for t in tokens]
    if i >= 1 and text[i] == text[i - 1]:
        return True
    return bool(i >= 3 and text[i] == text[i - 2] and text[i - 1] == text[i - 3])


def _first_fire(tokens: list[dict], rank: int, tau: float, margin: float,
                gated: bool) -> int | None:
    """Earliest token index where the EOS-stop rule fires."""
    for i, tok in enumerate(tokens):
        if tok["eos_rank"] > rank:
            continue
        eos_p = tok["eos_probability"]
        top1 = tok.get("top_probabilities", [tok["probability"]])[0]
        if eos_p < tau or (top1 - eos_p) > margin:
            continue
        if gated and not _rep_gate(tokens, i):
            continue
        return i
    return None


def analyse(traces: dict) -> dict:
    paths = traces["paths"]
    chunks_ms = traces["chunk_ms"]

    episodes = []   # first looping chunk per (path, case, chunk_ms)
    loop_chunks = 0
    normal_chunks = []
    for path in paths:
        for case, split in traces["cases"]:
            for cm in chunks_ms:
                result = traces["results"].get(path, {}).get(case, {}).get(str(cm))
                if not result:
                    continue
                looping = [c for c in result["chunks"] if c["loop"]]
                loop_chunks += len(looping)
                if looping:
                    first = looping[0]
                    episodes.append({
                        "path": path,
                        "case": case,
                        "split": split,
                        "chunk_ms": cm,
                        "onset_token": first["loop"]["onset_token"],
                        "tokens": first["tokens"],
                    })
                for chunk in result["chunks"]:
                    if not chunk["loop"]:
                        normal_chunks.append(chunk["tokens"])

    configs = []
    for rank in RANKS:
        for tau in TAUS:
            for margin in MARGINS:
                for gated in (True, False):
                    caught_episodes = 0
                    before = after = 0
                    leads = []
                    for ep in episodes:
                        fire = _first_fire(ep["tokens"], rank, tau, margin, gated)
                        if fire is None:
                            continue
                        if fire <= ep["onset_token"]:
                            caught_episodes += 1
                            before += 1
                            leads.append(ep["onset_token"] - fire)
                        else:
                            after += 1

                    early = at_end = 0
                    for tokens in normal_chunks:
                        if not tokens:
                            continue
                        fire = _first_fire(tokens, rank, tau, margin, gated)
                        if fire is None:
                            continue
                        if fire >= len(tokens) - 1:
                            at_end += 1
                        else:
                            early += 1

                    configs.append({
                        "rank_max": rank,
                        "tau": tau,
                        "margin": margin,
                        "require_repeat": gated,
                        "episodes": len(episodes),
                        "episodes_caught_before_onset": caught_episodes,
                        "loop_chunks_caught_before_onset": before,
                        "loop_chunks_caught_after_onset": after,
                        "episode_recall": (caught_episodes / len(episodes)) if episodes else 0.0,
                        "median_lead_tokens": (sorted(leads)[len(leads) // 2] if leads else None),
                        "normal_chunks": len(normal_chunks),
                        "normal_early_stops": early,
                        "normal_end_stops": at_end,
                        "normal_early_stop_rate": (early / len(normal_chunks)) if normal_chunks else 0.0,
                    })

    # Rank configurations by episode recall, then by early-stop rate.
    configs.sort(key=lambda c: (-c["episodes_caught_before_onset"],
                                c["normal_early_stop_rate"]))

    return {
        "experiment": "base3_eos_stopping_analysis",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "source": "artifacts/stage1/base3_loop_traces.json",
        "definition": {
            "rule": "stop the decode chunk at the first token with "
                    "eos_rank <= R, eos_probability >= tau, "
                    "(top1_probability - eos_probability) <= margin, and "
                    "optionally an immediate unigram/bigram repeat",
            "episode": "one (path, case, chunk_ms) with at least one looping chunk; "
                       "only the first looping chunk is scored",
            "caught_before_onset": "rule fires at or before the first repeated token",
            "normal_early_stop": "rule fires before the last token of a non-looping chunk",
            "caveat": "Trace replay cannot measure the WER effect of a changed "
                      "chunk boundary; early stops are a proxy for risk, not a WER delta.",
        },
        "corpus": {
            "episodes": len(episodes),
            "loop_chunks": loop_chunks,
            "normal_chunks": len(normal_chunks),
        },
        "configs": configs,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", type=Path, default=DEFAULT_TRACES)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    args = ap.parse_args()

    traces = json.loads(args.traces.read_text(encoding="utf-8"))
    result = analyse(traces)
    result["trace_sha256"] = _sha256(args.traces)
    result["trace_bytes"] = args.traces.stat().st_size

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    columns = list(result["configs"][0])
    with args.csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(result["configs"])

    print(f"episodes={result['corpus']['episodes']} "
          f"loop_chunks={result['corpus']['loop_chunks']} "
          f"normal_chunks={result['corpus']['normal_chunks']}")
    print(f"{'R':>2} {'tau':>5} {'margin':>6} {'rep':>4} "
          f"{'ep_caught':>9} {'early_stops':>11} {'early_rate':>10}")
    for c in result["configs"][:12]:
        print(f"{c['rank_max']:>2} {c['tau']:>5} {c['margin']:>6} "
              f"{c['require_repeat']!s:>4} "
              f"{c['episodes_caught_before_onset']:>9} "
              f"{c['normal_early_stops']:>11} "
              f"{c['normal_early_stop_rate']:>10.3f}")
    print(f"wrote {args.out} and {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
