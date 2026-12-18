"""Tests for the release-asset weight fetcher (no network needed)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from scripts.fetch_models import (
    asset_url,
    download,
    expected_sha256,
    fetch_word_lm,
    is_valid,
    sha256_file,
)


def _package(tmp_path: Path, payload: bytes) -> tuple[Path, str]:
    model_dir = tmp_path / "deploy" / "models" / "ffn2bit"
    model_dir.mkdir(parents=True)
    digest = hashlib.sha256(payload).hexdigest()
    (model_dir / "SHA256SUMS").write_text(
        f"{'0' * 64}  README.md\n{digest}  model_packed.safetensors\n", encoding="utf-8"
    )
    return model_dir, digest


def test_expected_sha256_reads_the_weight_line(tmp_path):
    model_dir, digest = _package(tmp_path, b"weights")
    assert expected_sha256(model_dir) == digest


def test_expected_sha256_missing_raises(tmp_path):
    model_dir, _ = _package(tmp_path, b"weights")
    with pytest.raises(ValueError):
        expected_sha256(model_dir, "other.safetensors")


def test_download_verifies_and_installs_from_file_url(tmp_path):
    payload = b"x" * 1024
    model_dir, digest = _package(tmp_path, payload)
    source_dir = tmp_path / "mirror"
    source_dir.mkdir()
    (source_dir / "ffn2bit_model_packed.safetensors").write_bytes(payload)
    url = asset_url("unused/repo", "v2.0.0", "ffn2bit_model_packed.safetensors",
                    base_url=source_dir.as_uri())
    target = model_dir / "model_packed.safetensors"
    download(url, target, digest)
    assert is_valid(target, digest)
    assert sha256_file(target) == digest


def test_download_rejects_wrong_checksum(tmp_path):
    payload = b"x" * 1024
    model_dir, _ = _package(tmp_path, payload)
    source_dir = tmp_path / "mirror"
    source_dir.mkdir()
    (source_dir / "ffn2bit_model_packed.safetensors").write_bytes(b"corrupt")
    url = asset_url("unused/repo", "v2.0.0", "ffn2bit_model_packed.safetensors",
                    base_url=source_dir.as_uri())
    target = model_dir / "model_packed.safetensors"
    with pytest.raises(ValueError, match="checksum mismatch"):
        download(url, target, "0" * 64)
    assert not target.exists() and not target.with_name(target.name + ".part").exists()


def test_asset_url_default_and_override():
    assert asset_url("o/r", "v2.0.0", "a.safetensors") == (
        "https://github.com/o/r/releases/download/v2.0.0/a.safetensors"
    )
    assert asset_url("o/r", "v2.0.0", "a.safetensors", base_url="https://mirror/x/") == (
        "https://mirror/x/a.safetensors"
    )


def test_fetch_word_lm_from_mirror(tmp_path):
    payload = b"lm" * 100
    digest = hashlib.sha256(payload).hexdigest()
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    (mirror / "word_lstm_lm_460h.pt").write_bytes(payload)
    target = fetch_word_lm("unused/repo", "v2.0.0", tmp_path / "artifacts" / "lm",
                           base_url=mirror.as_uri(), expected=digest)
    assert target == tmp_path / "artifacts" / "lm" / "word_lstm_lm_460h.pt"
    assert sha256_file(target) == digest


def test_release_assets_cover_all_six_profiles_and_word_lm():
    from scripts.fetch_models import RELEASE_ASSETS, WORD_LM_ASSET, WORD_LM_SHA256

    assert set(RELEASE_ASSETS) == {
        "ffn2bit", "strategy_a", "ffn2bit_robust",
        "ffn2bit_robust_v2", "ffn2bit_robust_v3", "strategy_a_robust",
    }
    assert WORD_LM_ASSET == "word_lstm_lm_460h.pt"
    assert len(WORD_LM_SHA256) == 64


def test_lfs_patterns_and_local_weights_present():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    attrs = (root / ".gitattributes").read_text()
    assert "deploy/models/**/*.safetensors filter=lfs" in attrs
    assert "artifacts/lm/*.pt filter=lfs" in attrs
    # Blob presence is verified by the LFS pull / fetch_models step, not in a
    # unit-test process that may run on a checkout without LFS objects.
    for model_id in ("ffn2bit", "strategy_a", "ffn2bit_robust",
                     "ffn2bit_robust_v2", "ffn2bit_robust_v3", "strategy_a_robust"):
        meta = (root / "deploy" / "models" / model_id / "metadata.json")
        assert meta.is_file(), meta
