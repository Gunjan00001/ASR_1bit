"""Launch the live streaming ASR research demo."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import uvicorn

from onebit_asr.serving.api import create_app
from onebit_asr.serving.manager import ModelManager

ROOT = Path(__file__).resolve().parent.parent


def _configure_logging(level: str) -> Path:
    log_dir = ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "app.log"
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    return log_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Live chunked-streaming ASR demo.")
    parser.add_argument("--host", default=os.environ.get("ASR_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("ASR_PORT", "7860")))
    parser.add_argument("--device", default=os.environ.get("ASR_DEVICE", "auto"),
                        choices=["auto", "cpu", "cuda"])
    parser.add_argument("--log-level", default="info")
    parser.add_argument(
        "--cache-weights", action=argparse.BooleanOptionalAction, default=None,
        help="Expand packed weights once for serving (default: on; "
             "--no-cache-weights disables).",
    )
    args = parser.parse_args()
    log_path = _configure_logging(args.log_level)
    logging.getLogger(__name__).info(
        "Starting onebit-asr service on %s:%s device=%s log=%s",
        args.host, args.port, args.device, log_path,
    )
    manager = ModelManager(
        device=args.device,
        cache_packed_weights=args.cache_weights,
    )
    app = create_app(manager)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level,
                log_config=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
