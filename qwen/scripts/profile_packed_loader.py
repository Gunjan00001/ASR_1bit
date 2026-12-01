"""Profile the one-time Base-3 loader work (no model, no GPU required).

The packed path decodes codes and non-ternary tensors once when the model is
loaded; it does not unpack per forward.  This script measures that one-time
work so runtime comparisons are not confused with loader overhead.

Usage::

    PYTHONPATH=src python scripts/profile_packed_loader.py \
      --packed artifacts/stage1/base3_b12_step1600_canonical.a3p \
      --out artifacts/stage1/base3_canonical_loader_profile.json
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

from asr1bit.packed.checkpoint import PackedCheckpoint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()

    runs = []
    for _ in range(max(1, args.repeat)):
        start = time.perf_counter()
        with PackedCheckpoint(args.packed) as packed:
            open_validate = time.perf_counter() - start

            start = time.perf_counter()
            ternary_elements = 0
            ternary_bytes = 0
            for entry in packed.ternary:
                codes, _scale = packed.read_ternary(entry)
                ternary_elements += codes.numel()
                ternary_bytes += entry.code_bytes
            ternary_decode = time.perf_counter() - start

            start = time.perf_counter()
            nonternary_elements = 0
            nonternary_bytes = 0
            for entry in packed.nonternary:
                tensor = packed.read_nonternary(entry)
                nonternary_elements += tensor.numel()
                nonternary_bytes += entry.byte_count
            nonternary_decode = time.perf_counter() - start

            file_bytes = packed.file_bytes
            ternary_layers = len(packed.ternary)
            nonternary_entries = len(packed.nonternary)
            alias_count = sum(len(entry.names) - 1 for entry in packed.nonternary)

        runs.append(
            {
                "manifest_open_validate_sec": open_validate,
                "ternary_decode_sec": ternary_decode,
                "nonternary_decode_sec": nonternary_decode,
                "total_read_sec": open_validate + ternary_decode + nonternary_decode,
                "ternary_elements": ternary_elements,
                "ternary_bytes": ternary_bytes,
                "nonternary_elements": nonternary_elements,
                "nonternary_bytes": nonternary_bytes,
                "ternary_megabytes_per_sec": (
                    ternary_bytes / 1e6 / ternary_decode if ternary_decode else None
                ),
                "nonternary_megabytes_per_sec": (
                    nonternary_bytes / 1e6 / nonternary_decode if nonternary_decode else None
                ),
                "file_bytes": file_bytes,
                "ternary_layers": ternary_layers,
                "nonternary_entries": nonternary_entries,
                "alias_count": alias_count,
            }
        )

    best = min(runs, key=lambda run: run["total_read_sec"])
    result = {
        "experiment": "base3_loader_profile",
        "packed": str(args.packed),
        "runs": runs,
        "best": best,
        "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "note": (
            "One-time CPU read/decode profile. It is not included in eval "
            "wall_sec and is not repeated per forward."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["best"], indent=2))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
