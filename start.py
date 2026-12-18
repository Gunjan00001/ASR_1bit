#!/usr/bin/env python3
"""Cross-platform one-command launcher for One-Bit ASR.

Usage:
    python start.py [run_streaming_app.py options]

Creates ``.venv`` (if missing), installs/repairs the ``serve`` dependencies,
downloads model weights from the verified release assets if no usable weights
are present, then starts the FastAPI/Uvicorn app. Works on Linux, macOS, and
Windows PowerShell/cmd.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_IDS = (
    "ffn2bit",
    "strategy_a",
    "ffn2bit_robust",
    "ffn2bit_robust_v2",
    "ffn2bit_robust_v3",
    "strategy_a_robust",
)
WEIGHT_MIN_BYTES = 500_000_000
REQUIRED_MODULES = (
    "fastapi",
    "uvicorn",
    "starlette",
    "multipart",
    "av",
    "soundfile",
    "torch",
    "torchaudio",
    "transformers",
    "datasets",
    "jiwer",
    "psutil",
    "prometheus_client",
    "accelerate",
    "silero_vad",
    "onnxruntime",
)


def _help() -> int:
    print(
        """Usage: python start.py [run_streaming_app.py options]

One command: creates .venv (if missing), installs missing dependencies,
fetches model weights from the verified release if none are present, then
starts the local ASR service. Default URL: http://127.0.0.1:7860/app

Common options:
  --port 7860          HTTP port (default 7860)
  --host 127.0.0.1     bind address (use 0.0.0.0 to expose on LAN)
  --device auto        auto | cuda | cpu
  --log-level warning  uvicorn log level
"""
    )
    return 0


def _venv_python(venv: Path) -> Path:
    if os.name == "nt":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def _deps_missing(py: Path) -> bool:
    code = (
        "import importlib.util as u, sys;"
        "sys.exit(0 if all(u.find_spec(m) for m in sys.argv[1:]) else 1)"
    )
    completed = subprocess.run(
        [str(py), "-c", code, *REQUIRED_MODULES],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return completed.returncode != 0


def _install_serve(py: Path, *, upgrade_pip: bool = False) -> None:
    if upgrade_pip:
        subprocess.check_call([str(py), "-m", "pip", "install", "--upgrade", "pip"])
    print("Installing dependencies (pip install -e '.[serve]') ...")
    subprocess.check_call(
        [str(py), "-m", "pip", "install", "-e", ".[serve]"], cwd=str(ROOT)
    )


def _ensure_venv() -> Path:
    venv = ROOT / ".venv"
    py = _venv_python(venv)
    if not (py.is_file() and (venv / "pyvenv.cfg").is_file()):
        print("Creating .venv ...")
        subprocess.check_call([sys.executable, "-m", "venv", str(venv)])
        _install_serve(py, upgrade_pip=True)
    elif _deps_missing(py):
        _install_serve(py)
    return py


def _usable_models() -> list[str]:
    usable = []
    for model_id in MODEL_IDS:
        path = ROOT / "deploy" / "models" / model_id / "model_packed.safetensors"
        try:
            if path.stat().st_size >= WEIGHT_MIN_BYTES:
                usable.append(model_id)
        except OSError:
            continue
    return usable


def _port(argv: list[str]) -> str:
    port = os.environ.get("ASR_PORT", "7860")
    for i, arg in enumerate(argv):
        if arg == "--port" and i + 1 < len(argv):
            port = argv[i + 1]
        elif arg.startswith("--port="):
            port = arg.split("=", 1)[1]
    return port


def main(argv: list[str]) -> int:
    if any(a in {"-h", "--help"} for a in argv):
        return _help()
    if sys.version_info < (3, 11):  # noqa: UP036 - checked before venv install
        print(
            "error: Python >= 3.11 is required "
            f"(found {sys.version.split()[0]}); install Python 3.12 or newer.",
            file=sys.stderr,
        )
        return 1

    py = _ensure_venv()
    if not _usable_models():
        print("Fetching model weights from release assets (SHA-256 verified) ...")
        rc = subprocess.call(
            [str(py), str(ROOT / "scripts" / "fetch_models.py"), "--all"],
            cwd=str(ROOT),
        )
        if rc != 0:
            print(
                "error: could not fetch model weights; run "
                "'python scripts/fetch_models.py --all' to retry.",
                file=sys.stderr,
            )
            return rc

    port = _port(argv)
    print(f"Open http://127.0.0.1:{port}/app (or / for the research demo). Ctrl-C to stop.")
    try:
        return subprocess.call(
            [str(py), str(ROOT / "scripts" / "run_streaming_app.py"), *argv],
            cwd=str(ROOT),
        )
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
