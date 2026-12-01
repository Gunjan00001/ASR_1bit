"""Add missing provenance/IDs to a committed baseline streaming JSON.

This does **not** rerun the model and does not change hypotheses, references,
WER, CER, or timing.  It reconstructs the deterministic fixed-subset IDs and
verifies that their transcripts exactly match the committed references, then
writes a separate annotated copy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from asr1bit.data.load import iter_librispeech


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True)
    p.add_argument("--config", required=True, choices=("clean", "other"))
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    source = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    condition = source.get("conditions", {}).get("quantized")
    if condition is None:
        raise SystemExit("baseline has no quantized condition")
    refs = condition.get("references") or []
    utterances = list(
        iter_librispeech(args.config, "test", sample_n=args.n, sample_seed=0)
    )
    ids = [utterance.id for utterance in utterances]
    derived_refs = [utterance.text for utterance in utterances]
    if len(refs) != len(derived_refs) or refs != derived_refs:
        raise SystemExit(
            f"derived reference transcript mismatch for {args.config}: "
            f"committed={len(refs)} derived={len(derived_refs)}"
        )
    if len(set(ids)) != len(ids):
        raise SystemExit("derived utterance IDs are not unique")

    source["utterance_ids"] = ids
    source["utterance_durations"] = [utterance.duration for utterance in utterances]
    source["max_new_tokens"] = args.max_new_tokens
    source["streaming_backend"] = "transformers/portable ChunkedStreamer"
    source["evaluation_scope"] = (
        f"fixed {len(utterances)}-utterance diagnostic subset; not full LibriSpeech"
    )
    source["checkpoint_sha256"] = _sha256(args.checkpoint)
    source["checkpoint_file_bytes"] = Path(args.checkpoint).stat().st_size
    source["policy"] = "decoder_attn_ffn"
    source["bit_width"] = 1.58
    # The launcher passed 0, which apply_layer_policy normalizes to per-tensor
    # (None).  Record the effective value so the packed manifest matches.
    source["group_size"] = None
    source["source_artifact"] = str(args.baseline)
    source["provenance"] = (
        "Committed baseline hypotheses/WER; IDs and missing metadata added by "
        "scripts/prepare_parity_baseline.py after exact reference verification. "
        "No model was rerun."
    )
    source["metadata_note"] = (
        "max_new_tokens/policy/bit_width/group_size are from the committed "
        "eval_streaming_17b.pbs launcher; the historical JSON did not store them. "
        "Hypotheses/references/WER are unchanged."
    )
    source["references_verified"] = True
    source["model_rerun"] = False
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(out),
                "config": args.config,
                "n": len(ids),
                "ids": ids,
                "wer": condition.get("wer"),
                "references_verified": True,
                "model_rerun": False,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
