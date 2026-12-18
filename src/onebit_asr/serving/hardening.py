"""Deployment hardening helpers for the streaming ASR service.

Everything is opt-in via environment variables so the local demo stays
zero-config:

- ``ONEBIT_API_KEY``: require ``X-API-Key`` header (HTTP) or ``api_key`` query
  (WebSocket). Health, version, metrics, the index page and static assets stay
  open. Unset = no authentication (local single-user default).
- ``ONEBIT_MAX_STREAMS``: maximum concurrent WebSocket streaming sessions
  (default 8). Excess sessions receive a JSON error and close.
- ``ONEBIT_WS_IDLE_TIMEOUT``: seconds without a WebSocket message before the
  server closes the session (default 300; 0 disables).
- ``ONEBIT_MAX_WS_BYTES``: maximum size of one binary WebSocket frame (default
  8 MiB).

Prometheus metrics are exposed at ``/metrics`` (text exposition format).
"""

from __future__ import annotations

import hmac
import logging
import os
from time import perf_counter
from typing import Callable

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

log = logging.getLogger("onebit_asr.serving")

HTTP_REQUESTS = Counter(
    "onebit_http_requests_total", "HTTP requests", ["path", "status"]
)
TRANSCRIBE_SECONDS = Histogram(
    "onebit_transcribe_seconds", "Whole-file /api/transcribe latency"
)
STREAMS_TOTAL = Counter("onebit_streams_total", "WebSocket stream sessions")
ACTIVE_STREAMS = Gauge(
    "onebit_active_streams", "Currently open WebSocket stream sessions"
)
STREAM_DURATION = Histogram(
    "onebit_stream_duration_seconds", "WebSocket stream session duration"
)
FINALIZE_SECONDS = Histogram(
    "onebit_stream_finalize_seconds", "Server finalize() latency"
)
STREAM_ERRORS = Counter(
    "onebit_stream_errors_total", "Streaming errors", ["kind"]
)

OPEN_PATHS = {"/", "/app", "/api/health", "/api/version", "/metrics"}


def api_key() -> str:
    return os.environ.get("ONEBIT_API_KEY", "").strip()


def max_streams() -> int:
    try:
        return max(1, int(os.environ.get("ONEBIT_MAX_STREAMS", "8")))
    except ValueError:
        return 8


def ws_idle_timeout() -> float:
    try:
        return max(0.0, float(os.environ.get("ONEBIT_WS_IDLE_TIMEOUT", "300")))
    except ValueError:
        return 300.0


def max_ws_bytes() -> int:
    try:
        return max(1024, int(os.environ.get("ONEBIT_MAX_WS_BYTES", str(8 << 20))))
    except ValueError:
        return 8 << 20


def key_matches(supplied: str | None, expected: str) -> bool:
    return bool(supplied) and hmac.compare_digest(supplied, expected)


def authorized(path: str, supplied: str | None) -> bool:
    """True when the request may proceed (auth disabled or key matches)."""
    expected = api_key()
    if not expected:
        return True
    if path in OPEN_PATHS or path.startswith("/static/"):
        return True
    return key_matches(supplied, expected)


def metrics_payload() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST


def timed(callable_: Callable[[], object]) -> tuple[object, float]:
    started = perf_counter()
    result = callable_()
    return result, perf_counter() - started
