"""Report actual serialized bytes for a base-3 packed checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from asr1bit.packed.checkpoint import PackedCheckpoint

HISTORICAL_SLOT2_TOTAL = 2_232_271_152
HISTORICAL_SLOT2_WEIGHTS = 352_321_536
HISTORICAL_BASE3_WEIGHTS = 281_857_324


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--packed", required=True)
    p.add_argument("--checkpoint-file-bytes", type=int, default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    with PackedCheckpoint(args.packed) as packed:
        summary = packed.summary()
        manifest = packed.manifest
        source_bytes = (Path(manifest["source"]["checkpoint"]).stat().st_size
                        if manifest.get("source", {}).get("checkpoint") and
                        Path(manifest["source"]["checkpoint"]).is_file()
                        else args.checkpoint_file_bytes)
        result = {
            "packed": str(packed.path),
            "source_checkpoint": manifest.get("source", {}).get("checkpoint"),
            "source_checkpoint_sha256": manifest.get("source", {}).get("checkpoint_sha256"),
            "source_checkpoint_file_bytes": source_bytes,
            "actual_packed_file_bytes": summary.file_bytes,
            "ternary_packed_weight_bytes": summary.ternary_bytes,
            "slot2_reference_weight_bytes": summary.slot2_bytes,
            "weight_saving_bytes": summary.slot2_bytes - summary.ternary_bytes,
            "weight_saving_percent": summary.as_dict()["packed_weight_saving_percent"],
            "nonternary_storage_bytes": summary.nonternary_bytes,
            "scale_metadata_bytes": summary.scale_bytes,
            "manifest_bytes": summary.manifest_bytes,
            "serialization_overhead_bytes": (
                summary.file_bytes
                - summary.ternary_bytes
                - summary.nonternary_bytes
                - summary.scale_bytes
            ),
            "padding_trits": summary.padding_trits,
            "total_parameters": summary.total_parameters,
            "effective_bits_per_parameter": summary.effective_bits_per_param,
            "ternary_layers": summary.ternary_count,
            "nonternary_entries": summary.nonternary_count,
            "alias_names": summary.alias_count,
            "slot2_complete_same_layout_estimate_bytes": (
                summary.file_bytes - summary.ternary_bytes + summary.slot2_bytes
            ),
            "historical_slot2_total_bytes": HISTORICAL_SLOT2_TOTAL,
            "historical_slot2_weight_bytes": HISTORICAL_SLOT2_WEIGHTS,
            "historical_base3_weight_bytes": HISTORICAL_BASE3_WEIGHTS,
            "historical_vs_actual_weight_saving_bytes": (
                HISTORICAL_SLOT2_WEIGHTS - summary.ternary_bytes
            ),
            "actual_vs_historical_total_bytes": (
                summary.file_bytes - HISTORICAL_SLOT2_TOTAL
            ),
            "source_checkpoint_saving_bytes": (
                source_bytes - summary.file_bytes if source_bytes else None
            ),
            "source_checkpoint_saving_percent": (
                100.0 * (source_bytes - summary.file_bytes) / source_bytes
                if source_bytes
                else None
            ),
            "runtime": "NOT_RUN",
            "wer": "NOT_RUN",
            "note": (
                "Actual serializer bytes. The non-ternary state is stored once per "
                "exact aliased tensor (tied embed/lm_head), so the historical 2.232 GB "
                "estimate is not directly comparable; slot2_complete_same_layout_estimate "
                "isolates the base-3 effect. No runtime memory or speed is claimed."
            ),
        }
    print(json.dumps(result, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
