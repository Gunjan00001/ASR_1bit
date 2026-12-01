"""Compare baseline and packed-path streaming JSON outputs utterance by utterance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from asr1bit.eval.wer import corpus_cer, corpus_wer


def _load(path: str | Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if "conditions" not in payload:
        raise ValueError(f"{path}: no conditions")
    return payload


def _condition(payload: dict, name: str = "quantized") -> dict:
    try:
        return payload["conditions"][name]
    except KeyError as exc:
        raise ValueError(f"missing condition {name}") from exc


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True)
    p.add_argument("--packed", required=True)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    baseline = _load(args.baseline)
    packed = _load(args.packed)
    base = _condition(baseline)
    got = _condition(packed)
    refs_a = base.get("references") or []
    refs_b = got.get("references") or []
    hyps_a = base.get("hypotheses") or []
    hyps_b = got.get("hypotheses") or []
    ids_a = baseline.get("utterance_ids")
    ids_b = packed.get("utterance_ids")
    if not refs_a or not refs_b:
        raise SystemExit("both files must contain references")
    differences = [
        {
            "utterance_index": index,
            "utterance_id": ids_a[index] if isinstance(ids_a, list) and index < len(ids_a) else None,
            "baseline": left,
            "packed": right,
        }
        for index, (left, right) in enumerate(zip(hyps_a, hyps_b))
        if left != right
    ]
    n_mismatch = sum(1 for left, right in zip(hyps_a, hyps_b) if left != right)
    length_mismatch = len(hyps_a) != len(hyps_b) or len(refs_a) != len(refs_b)
    def _normalized_group(value):
        # CLI 0 and the effective per-tensor None are the same architecture.
        return None if value in (None, 0) else value

    protocol_mismatch = any(
        baseline.get(key) != packed.get(key)
        for key in (
            "chunk_ms", "config", "n", "unfixed_token_num", "max_new_tokens",
            "generate_kwargs", "streaming_backend", "bit_width",
        )
    ) or _normalized_group(baseline.get("group_size")) != _normalized_group(
        packed.get("group_size")
    )
    lsp_a = base.get("lsp") or {}
    lsp_b = got.get("lsp") or {}
    lsp_settings_match = (
        lsp_a.get("margin_words") == lsp_b.get("margin_words")
        and lsp_a.get("truncate_loops") == lsp_b.get("truncate_loops")
    )
    protocol_mismatch = protocol_mismatch or not lsp_settings_match
    refs_equal = refs_a == refs_b
    ids_match = (
        ids_a == ids_b if isinstance(ids_a, list) and isinstance(ids_b, list) else None
    )
    if isinstance(ids_a, list) and len(ids_a) != len(refs_a):
        ids_match = False
    if isinstance(ids_b, list) and len(ids_b) != len(refs_b):
        ids_match = False
    wer_a = corpus_wer(refs_a, hyps_a)
    wer_b = corpus_wer(refs_b, hyps_b) if refs_equal else None
    cer_a = corpus_cer(refs_a, hyps_a)
    cer_b = corpus_cer(refs_b, hyps_b) if refs_equal else None
    passed = (
        not length_mismatch
        and not protocol_mismatch
        and refs_equal
        and ids_match is not False
        and not differences
        and wer_a == wer_b
        and cer_a == cer_b
    )
    result = {
        "status": "PASS" if passed else "FAIL",
        "baseline": str(args.baseline),
        "packed": str(args.packed),
        "protocol": {
            "chunk_ms": [baseline.get("chunk_ms"), packed.get("chunk_ms")],
            "config": [baseline.get("config"), packed.get("config")],
            "n": [baseline.get("n"), packed.get("n")],
            "unfixed_token_num": [
                baseline.get("unfixed_token_num"),
                packed.get("unfixed_token_num"),
            ],
            "max_new_tokens": [
                baseline.get("max_new_tokens"), packed.get("max_new_tokens")
            ],
            "generate_kwargs": [
                baseline.get("generate_kwargs"), packed.get("generate_kwargs")
            ],
            "streaming_backend": [
                baseline.get("streaming_backend"), packed.get("streaming_backend")
            ],
            "bit_width": [baseline.get("bit_width"), packed.get("bit_width")],
            "group_size": [
                _normalized_group(baseline.get("group_size")),
                _normalized_group(packed.get("group_size")),
            ],
            "lsp_margin_words": [lsp_a.get("margin_words"), lsp_b.get("margin_words")],
            "lsp_truncate_loops": [
                lsp_a.get("truncate_loops"), lsp_b.get("truncate_loops")
            ],
            "match": not protocol_mismatch,
        },
        "utterance_ids_match": ids_match,
        "utterance_ids": ids_b if isinstance(ids_b, list) else ids_a,
        "references_match": refs_equal,
        "hypotheses_count": [len(hyps_a), len(hyps_b)],
        "hypothesis_mismatch_count": n_mismatch,
        "hypothesis_mismatches": differences[:20],
        "baseline_wer": wer_a,
        "packed_wer": wer_b,
        "baseline_cer": cer_a,
        "packed_cer": cer_b,
        "wer_delta": (wer_b - wer_a) if wer_b is not None else None,
        "cer_delta": (cer_b - cer_a) if cer_b is not None else None,
        "note": "Prediction parity only; no new benchmark scope.",
    }
    print(json.dumps(result, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print("wrote", out)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
