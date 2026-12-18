#!/usr/bin/env python3
"""Fetch deployment weights from GitHub release assets and verify SHA-256.

The repository carries model metadata and per-package ``SHA256SUMS`` files but
not the large weight blobs. The packed artifacts are published as release
assets (each under GitHub's 2 GiB per-file limit). This script downloads them
into ``deploy/models/<id>/model_packed.safetensors`` and verifies the checksum
recorded in the repository before making the file visible.

Usage::

    python scripts/fetch_models.py                  # ffn2bit + strategy_a
    python scripts/fetch_models.py --all            # all six profiles + word LM
    python scripts/fetch_models.py --models ffn2bit_robust_v3
    python scripts/fetch_models.py --release v2.0.0
    python scripts/fetch_models.py --dest /opt/onebit/models

The same six packed weights and the optional word-LSTM checkpoint are also
committed to Git LFS (``deploy/models/*/model_packed.safetensors`` and
``artifacts/lm/word_lstm_lm_460h.pt``); this script is the fallback for clones
made without Git LFS and verifies every SHA-256 before use.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import time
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
    "ffn2bit_robust": "ffn2bit_robust_model_packed.safetensors",
    "ffn2bit_robust_v2": "ffn2bit_robust_v2_model_packed.safetensors",
    "ffn2bit_robust_v3": "ffn2bit_robust_v3_model_packed.safetensors",
    "strategy_a_robust": "strategy_a_robust_model_packed.safetensors",
}
# fp32 is > 2 GiB and therefore not a GitHub release asset.
UNAVAILABLE = {"fp32": "fp32 reference weights are not a release asset (2.37 GB > 2 GiB); use a local checkpoint."}
# Optional neural LM checkpoint for opt-in n-best rescoring.
WORD_LM_ASSET = "word_lstm_lm_460h.pt"
WORD_LM_SHA256 = "30056121067206bede62a1491c15720d47587320f01297ae245fe74331b50120"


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


def download(url: str, dest: Path, expected: str, attempts: int = 6) -> None:
    """Stream ``url`` to ``dest`` via a .part file, resuming and retrying.

    Long downloads from the release CDN can be reset mid-transfer. Each attempt
    requests the remaining bytes with an HTTP Range header (when a partial
    ``.part`` exists), so a reset costs a retry rather than the whole file. The
    file is only moved into place after its SHA-256 matches ``expected``.
    """
    tmp = dest.with_name(dest.name + ".part")
    last_error: Exception | None = None
    for attempt in range(attempts):
        have = tmp.stat().st_size if tmp.exists() else 0
        try:
            request = urllib.request.Request(url)
            if have:
                request.add_header("Range", f"bytes={have}-")
            with urllib.request.urlopen(request) as response, tmp.open(
                "ab" if have and getattr(response, "status", 200) == 206 else "wb"
            ) as handle:
                shutil.copyfileobj(response, handle, length=8 << 20)
            last_error = None
        except Exception as exc:  # noqa: BLE001 - retry transient network errors
            last_error = exc
            if tmp.exists() and tmp.stat().st_size == 0:
                tmp.unlink()
        if tmp.exists() and sha256_file(tmp) == expected:
            os.replace(tmp, dest)
            return
        if last_error is None:
            # The transfer completed without a network error but the bytes are
            # wrong; retrying the same URL will not help.
            tmp.unlink(missing_ok=True)
            raise ValueError(
                f"checksum mismatch for {dest.name}: expected {expected}"
            )
        if attempt < attempts - 1:
            time.sleep(min(10, 2 + 2 * attempt))
    if tmp.exists():
        tmp.unlink()
    if last_error is not None:
        raise last_error
    raise ValueError(
        f"download incomplete or checksum mismatch for {dest.name} (expected {expected})"
    )


def fetch_word_lm(repo: str, release: str, lm_dir: str | Path,
                  base_url: str | None = None, force: bool = False,
                  expected: str = WORD_LM_SHA256) -> Path:
    """Download and verify the optional word-LSTM rescoring checkpoint."""
    target = Path(lm_dir).expanduser() / WORD_LM_ASSET
    target.parent.mkdir(parents=True, exist_ok=True)
    if not force and is_valid(target, expected):
        print(f"[ok] word_lm: already present and verified ({target})")
        return target
    url = asset_url(repo, release, WORD_LM_ASSET, base_url)
    print(f"[get] word_lm: {url}")
    download(url, target, expected)
    print(f"[ok] word_lm: verified {target} ({target.stat().st_size} bytes)")
    return target


def asset_url(repo: str, release: str, asset: str, base_url: str | None = None) -> str:
    if base_url:
        return f"{base_url.rstrip('/')}/{asset}"
    return f"https://github.com/{repo}/releases/download/{release}/{asset}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="ffn2bit,strategy_a")
    parser.add_argument("--all", action="store_true",
                        help="Fetch every release profile plus the optional word-LSTM checkpoint.")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--release", default=DEFAULT_RELEASE)
    parser.add_argument("--dest", default=str(ROOT / "deploy" / "models"))
    parser.add_argument("--base-url", default=None,
                        help="Override the release download base URL (mirror / file://).")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--lm", action="store_true",
                        help="Also fetch the optional word-LSTM rescoring checkpoint.")
    parser.add_argument("--lm-dir", default=str(ROOT / "artifacts" / "lm"),
                        help="Destination directory for --lm (default: artifacts/lm).")
    args = parser.parse_args()

    if args.all:
        args.models = ",".join(RELEASE_ASSETS)
        args.lm = True
    dest_root = Path(args.dest).expanduser()
    status = 0
    if args.lm:
        try:
            fetch_word_lm(args.repo, args.release, args.lm_dir, base_url=args.base_url,
                          force=args.force)
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"[error] word_lm: {exc}")
            status = 1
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
