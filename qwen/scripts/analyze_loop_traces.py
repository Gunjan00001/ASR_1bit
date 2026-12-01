"""Summarize token-level loop traces.

For each path/utterance/chunk size, reports the first looping chunk, loop onset
token, repeated token unit, EOS probability/rank at onset, and the prompt tail.
Diagnostic only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def summarize_chunk(trace: dict[str, Any]) -> dict[str, Any] | None:
    loop = trace.get("loop")
    if not loop:
        return None
    onset = int(loop["onset_token"])
    tokens = trace.get("tokens", [])
    unit_ids = loop.get("unit_ids", [])
    unit_tokens = []
    for offset in range(min(len(unit_ids), 12)):
        index = onset + offset
        if index < len(tokens):
            unit_tokens.append(tokens[index]["token"])
    onset_token = tokens[onset] if onset < len(tokens) else {}
    loop_tokens = tokens[onset:]
    eos_values = [item["eos_probability"] for item in loop_tokens]
    return {
        "chunk": trace["chunk"],
        "audio_sec": trace["audio_sec"],
        "prompt_chars": trace["prompt_chars"],
        "prompt_tail": trace["prompt_tail"],
        "onset_token": onset,
        "unit_ids": unit_ids,
        "unit_tokens": unit_tokens,
        "repeats": loop.get("repeats"),
        "width": loop.get("width"),
        "onset_token_id": onset_token.get("token_id"),
        "onset_token_text": onset_token.get("token"),
        "onset_token_probability": onset_token.get("probability"),
        "onset_eos_probability": onset_token.get("eos_probability"),
        "onset_eos_rank": onset_token.get("eos_rank"),
        "loop_min_eos_probability": min(eos_values) if eos_values else None,
        "loop_max_eos_probability": max(eos_values) if eos_values else None,
        "generated_tokens": trace["generated_tokens"],
        "text": trace["text"][:200],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--traces",
        type=Path,
        default=Path("artifacts/stage1/base3_loop_traces.json"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/stage1/base3_loop_trace_summary.json"),
    )
    args = parser.parse_args()
    payload = json.loads(args.traces.read_text(encoding="utf-8"))

    summary = []
    for path, by_id in payload["results"].items():
        for utterance_id, by_chunk in by_id.items():
            for chunk_ms, result in by_chunk.items():
                loop_chunks = [
                    item for item in (summarize_chunk(trace) for trace in result["chunks"])
                    if item is not None
                ]
                summary.append(
                    {
                        "path": path,
                        "utterance_id": utterance_id,
                        "reference": result["reference"],
                        "chunk_ms": int(chunk_ms),
                        "final_raw_words": len(result["final_raw_text"].split()),
                        "final_lsp_words": len(result["final_lsp_text"].split()),
                        "lsp_revisions": result["lsp_revisions"],
                        "lsp_loop_truncations": result["lsp_loop_truncations"],
                        "loop_chunk_count": len(loop_chunks),
                        "first_loop": loop_chunks[0] if loop_chunks else None,
                        "loop_chunks": loop_chunks,
                    }
                )

    result = {
        "experiment": "base3_loop_trace_summary",
        "traces": str(args.traces),
        "summary": summary,
        "note": (
            "First loop is the first chunk containing a repeated token n-gram "
            "(1-5 tokens, >=3 repeats). EOS probability/rank are measured at "
            "the loop onset token."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for row in summary:
        first = row["first_loop"]
        if first is None:
            print(
                f"{row['path']} {row['utterance_id']:18s} {row['chunk_ms']:4d} "
                f"no-token-loop rawW{row['final_raw_words']:4d} lspW{row['final_lsp_words']:4d} "
                f"trunc={row['lsp_loop_truncations']}"
            )
        else:
            print(
                f"{row['path']} {row['utterance_id']:18s} {row['chunk_ms']:4d} "
                f"loop@{first['chunk']} audio={first['audio_sec']:.2f}s "
                f"onsetTok={first['onset_token']} unit={first['unit_tokens']} "
                f"x{first['repeats']} eosP={first['onset_eos_probability']:.3g} "
                f"eosRank={first['onset_eos_rank']} rawW{row['final_raw_words']:4d} "
                f"lspW{row['final_lsp_words']:4d} trunc={row['lsp_loop_truncations']}"
            )
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
