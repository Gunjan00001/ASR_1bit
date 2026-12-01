"""Tests for the streaming parity comparator (no model/GPU required)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _payload(hypotheses=("ALPHA", "BETA"), ids=("u1", "u2")):
    return {
        "chunk_ms": 320,
        "config": "clean",
        "n": 2,
        "unfixed_token_num": 5,
        "max_new_tokens": 32,
        "generate_kwargs": {},
        "streaming_backend": "transformers/portable ChunkedStreamer",
        "bit_width": 1.58,
        "group_size": None,
        "utterance_ids": list(ids),
        "conditions": {
            "quantized": {
                "references": ["ALPHA", "BETA"],
                "hypotheses": list(hypotheses),
                "lsp": {"margin_words": 3, "truncate_loops": True},
            }
        },
    }


def _run(tmp_path: Path, baseline: dict, packed: dict):
    base_path = tmp_path / "baseline.json"
    packed_path = tmp_path / "packed.json"
    out_path = tmp_path / "parity.json"
    base_path.write_text(json.dumps(baseline), encoding="utf-8")
    packed_path.write_text(json.dumps(packed), encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/compare_streaming_parity.py"),
            "--baseline", str(base_path),
            "--packed", str(packed_path),
            "--out", str(out_path),
        ],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    result = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else None
    return proc, result


def test_comparator_passes_identical_outputs(tmp_path):
    baseline = _payload()
    baseline["group_size"] = 0  # CLI form; packed stores the effective None
    proc, result = _run(tmp_path, baseline, _payload())
    assert proc.returncode == 0, proc.stderr
    assert result["status"] == "PASS"
    assert result["utterance_ids_match"] is True
    assert result["hypothesis_mismatch_count"] == 0
    assert result["baseline_wer"] == result["packed_wer"]
    assert result["protocol"]["group_size"] == [None, None]
    assert result["protocol"]["match"] is True


def test_comparator_fails_on_hypothesis_or_id_mismatch(tmp_path):
    proc, result = _run(tmp_path, _payload(), _payload(hypotheses=("ALPHA", "GAMMA")))
    assert proc.returncode == 1
    assert result["status"] == "FAIL"
    assert result["hypothesis_mismatch_count"] == 1
    assert result["hypothesis_mismatches"][0]["utterance_id"] == "u2"

    proc, result = _run(tmp_path, _payload(), _payload(ids=("u1", "different")))
    assert proc.returncode == 1
    assert result["status"] == "FAIL"
    assert result["utterance_ids_match"] is False


def test_comparator_fails_on_protocol_mismatch(tmp_path):
    packed = _payload()
    packed["chunk_ms"] = 640
    proc, result = _run(tmp_path, _payload(), packed)
    assert proc.returncode == 1
    assert result["status"] == "FAIL"
    assert result["protocol"]["match"] is False
