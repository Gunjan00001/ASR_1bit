#!/usr/bin/env python3
"""Fetch deployment weights from GitHub release assets and verify SHA-256.

The repository carries model metadata and per-package ``SHA256SUMS`` files but
not the large weight blobs. The packed artifacts are published as release
assets (each under GitHub's 2 GiB per-file limit). This script downloads them
into ``deploy/models/<id>/model_packed.safetensors`` and verifies the checksum
recorded in the repository before making the file visible.

Usage::

    python scripts/fetch_models.py                  # ffn2bit + strategy_a
    python scripts/fetch_models.py --models strategy_a
    python scripts/fetch_models.py --release v2.0.0
    python scripts/fetch_models.py --dest /opt/onebit/models
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO = "Gunjan00001/ASR_1bit"
DEFAULT_RELEASE = "v2.0.0"
ASSET_FILE = "model_packed.safetensors"
# model id -> release asset name
RELEASE_ASSETS = {
    "ffn2bit": "ffn2bit_model_packed.safetensors",
    "strategy_a": "strategy_a_model_packed.safetensors",
}
# fp32 is > 2 GiB and therefore not a GitHub release asset.
UNAVAILABLE = {"fp32": "fp32 reference weights are not a release asset (2.37 GB > 2 GiB); use a local checkpoint."}


def expected_sha256(model_dir: Path, filename: str = ASSET_FILE) -> str:
    """Return the checksum for ``filename`` from a deploy ``SHA256SUMS``."""
    sums = model_dir / "SHA256SUMS"
    for line in sums.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*") == filename:
            return parts[0]
    raise ValueError(f"{sums} has no checksum for {filename}")


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def is_valid(path: Path, expected: str) -> bool:
    return path.is_file() and sha256_file(path) == expected


def download(url: str, dest: Path, expected: str) -> None:
    """Stream ``url`` to ``dest`` via a .part file; verify before replacing."""
    tmp = dest.with_name(dest.name + ".part")
    if tmp.exists():
        tmp.unlink()
    try:
        with urllib.request.urlopen(url) as response, tmp.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=8 << 20)
        actual = sha256_file(tmp)
        if actual != expected:
            raise ValueError(
                f"checksum mismatch for {dest.name}: expected {expected}, got {actual}"
            )
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def asset_url(repo: str, release: str, asset: str, base_url: str | None = None) -> str:
    if base_url:
        return f"{base_url.rstrip('/')}/{asset}"
    return f"https://github.com/{repo}/releases/download/{release}/{asset}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="ffn2bit,strategy_a")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--release", default=DEFAULT_RELEASE)
    parser.add_argument("--dest", default=str(ROOT / "deploy" / "models"))
    parser.add_argument("--base-url", default=None,
                        help="Override the release download base URL (mirror / file://).")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    dest_root = Path(args.dest).expanduser()
    status = 0
    for model_id in [m.strip() for m in args.models.split(",") if m.strip()]:
        if model_id in UNAVAILABLE:
            print(f"[skip] {model_id}: {UNAVAILABLE[model_id]}")
            continue
        asset = RELEASE_ASSETS.get(model_id)
        if asset is None:
            print(f"[error] unknown model id {model_id!r}; known: {', '.join(RELEASE_ASSETS)}")
            status = 2
            continue
        model_dir = dest_root / model_id
        try:
            expected = expected_sha256(model_dir)
        except (OSError, ValueError) as exc:
            print(f"[error] {model_id}: {exc}")
            status = 2
            continue
        target = model_dir / ASSET_FILE
        if not args.force and is_valid(target, expected):
            print(f"[ok] {model_id}: already present and verified ({target})")
            continue
        url = asset_url(args.repo, args.release, asset, args.base_url)
        print(f"[get] {model_id}: {url}")
        try:
            download(url, target, expected)
        except Exception as exc:  # noqa: BLE001 - report and continue other models
            print(f"[error] {model_id}: {exc}")
            status = 1
            continue
        print(f"[ok] {model_id}: verified {target} ({target.stat().st_size} bytes)")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
