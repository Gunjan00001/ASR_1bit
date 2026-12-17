"""P4 concurrent WebSocket load-test harness for the streaming ASR service.

Connects N concurrent clients to ``/ws/stream`` using the same protocol as the
browser UI / ``scripts/e2e_stateful_gpu.py``: the server sends a ``status``
(``loading_model``) and ``ready`` message, the client sends sequence-numbered
float32 PCM chunks, then a ``stop`` control message and waits for ``final``.

The harness is CPU-client-only and talks to an already-running server.  Per
session it records model-load/ready time, time-to-first-partial (wall and
audio-timeline), partial update intervals, finalization latency, RTF, errors,
and final text length.  It prints and writes a JSON report with aggregates and
provenance.

Pure helpers (percentile aggregation, audio tiling/trimming, pacing schedule,
audio-timeline latency, result schema) are importable without network access or
any model/dataset import so they can be unit-tested on CPU.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlencode, urlsplit, urlunsplit

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_RATE = 16_000

# Top-level schema version for results JSON; bump on incompatible changes.
SCHEMA_VERSION = 1

SESSION_REQUIRED_FIELDS = (
    "stream_index",
    "utterance_id",
    "source",
    "status",
    "error",
    "device",
    "ready_latency_s",
    "connect_s",
    "server_load_time_s",
    "ready_cached",
    "first_partial_wall_s",
    "first_partial_audio_timeline_s",
    "first_partial_audio_position_s",
    "update_intervals_s",
    "partial_updates",
    "finalization_latency_s",
    "rtf",
    "e2e_rtf",
    "server_finalization_latency_s",
    "final_text_len",
    "final_text",
    "reference",
    "chunks_sent",
    "events_seen",
    "status_events",
)


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested; no network / model / dataset dependencies)
# ---------------------------------------------------------------------------


def percentile(values, q: float) -> float | None:
    """Linear-interpolation percentile (same convention as numpy.percentile).

    ``None`` and non-finite values are ignored. Returns ``None`` when empty.
    """
    if not 0.0 <= q <= 100.0:
        raise ValueError("q must be in [0, 100]")
    cleaned: list[float] = []
    for value in values:
        if value is None or isinstance(value, bool):
            continue
        f = float(value)
        if math.isfinite(f):
            cleaned.append(f)
    if not cleaned:
        return None
    cleaned.sort()
    if len(cleaned) == 1:
        return cleaned[0]
    pos = (len(cleaned) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return cleaned[lo]
    return cleaned[lo] + (cleaned[hi] - cleaned[lo]) * (pos - lo)


def aggregate_stats(values) -> dict:
    """Return count/p50/p95/max for a sequence of optional numeric values."""
    cleaned = [
        float(v)
        for v in values
        if v is not None
        and not isinstance(v, bool)
        and isinstance(v, (int, float))
        and math.isfinite(float(v))
    ]
    if not cleaned:
        return {"count": 0, "p50": None, "p95": None, "max": None}
    return {
        "count": len(cleaned),
        "p50": percentile(cleaned, 50.0),
        "p95": percentile(cleaned, 95.0),
        "max": max(cleaned),
    }


def aggregate_sessions(rows: list[dict]) -> dict:
    """Aggregate per-session rows into summary percentiles.

    Update intervals are flattened across all sessions (all observed
    partial-to-partial wall gaps). Other metrics aggregate per-session values.
    """
    update_intervals: list[float] = []
    for row in rows:
        for value in row.get("update_intervals_s") or []:
            if (
                value is not None
                and not isinstance(value, bool)
                and isinstance(value, (int, float))
                and math.isfinite(float(value))
            ):
                update_intervals.append(float(value))

    def _per_session(key: str) -> list:
        return [row.get(key) for row in rows]

    return {
        "first_partial_wall_s": aggregate_stats(_per_session("first_partial_wall_s")),
        "first_partial_audio_timeline_s": aggregate_stats(
            _per_session("first_partial_audio_timeline_s")
        ),
        "update_interval_s": aggregate_stats(update_intervals),
        "finalization_latency_s": aggregate_stats(
            _per_session("finalization_latency_s")
        ),
        "rtf": aggregate_stats(_per_session("rtf")),
        "e2e_rtf": aggregate_stats(_per_session("e2e_rtf")),
        "ready_latency_s": aggregate_stats(_per_session("ready_latency_s")),
    }


def tile_or_trim(audio, target_samples: int) -> np.ndarray:
    """Return a float32 mono waveform of exactly ``target_samples``.

    Shorter audio is tiled from the start; longer audio is trimmed from the
    start.  Empty audio or a non-positive target raises ``ValueError``.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError("audio must be a 1-D mono waveform")
    if arr.size == 0:
        raise ValueError("audio is empty")
    if target_samples <= 0:
        raise ValueError("target_samples must be positive")
    if len(arr) >= target_samples:
        out = arr[:target_samples]
    else:
        repeats = int(math.ceil(target_samples / len(arr)))
        out = np.tile(arr, repeats)[:target_samples]
    return np.ascontiguousarray(out, dtype=np.float32)


def iter_audio_chunks(audio, chunk_samples: int):
    """Yield contiguous float32 chunks, including a shorter final remainder."""
    if chunk_samples <= 0:
        raise ValueError("chunk_samples must be positive")
    arr = np.asarray(audio, dtype=np.float32)
    for start in range(0, len(arr), chunk_samples):
        yield np.ascontiguousarray(arr[start:start + chunk_samples], dtype=np.float32)


def pacing_offsets(n_chunks: int, chunk_ms: int, realtime: bool = True) -> list[float]:
    """Send-schedule offsets (seconds from stream start) for each chunk.

    In realtime mode chunk ``i`` is sent at ``i * chunk_ms / 1000`` (the first
    chunk immediately at t=0, then one chunk-duration of audio per interval).
    In fast-feed mode every chunk is scheduled immediately at t=0.
    """
    if n_chunks < 0:
        raise ValueError("n_chunks must be non-negative")
    if chunk_ms <= 0:
        raise ValueError("chunk_ms must be positive")
    if n_chunks == 0:
        return []
    if not realtime:
        return [0.0] * n_chunks
    step_s = chunk_ms / 1000.0
    return [i * step_s for i in range(n_chunks)]


def audio_timeline_latency(
    seg_end_s: float | None,
    chunk_ms: int,
    send_offsets_s: list[float],
    partial_wall_offset_s: float | None,
) -> float | None:
    """Estimate first-partial latency on the audio timeline.

    The partial corresponds to audio up to ``seg_end_s`` (the event's
    ``seg_end_s`` / legacy ``window_end_s``).  Find the chunk covering that
    audio position, measure how long after that chunk was sent the partial
    arrived, and add that response delay to the audio position:

        audio_timeline_s = seg_end_s + max(0, t_partial - t_send_chunk)

    In fast-feed mode ``t_send_chunk ~ 0`` so this is roughly
    ``seg_end_s + compute_latency`` (matching the server's end-to-end audio
    timeline estimate).  In realtime mode the send time already includes paced
    audio time, so it is close to the wall-clock latency.
    """
    if (
        seg_end_s is None
        or partial_wall_offset_s is None
        or chunk_ms <= 0
        or not send_offsets_s
        or seg_end_s <= 0
    ):
        return None
    chunk_s = chunk_ms / 1000.0
    idx = int(math.ceil(seg_end_s / chunk_s - 1e-9)) - 1
    idx = max(0, min(idx, len(send_offsets_s) - 1))
    delay = partial_wall_offset_s - send_offsets_s[idx]
    return float(seg_end_s + max(0.0, delay))


def build_stream_url(
    base_url: str,
    *,
    model: str = "ffn2bit",
    device: str = "auto",
    chunk_ms: int = 320,
    current_s: float = 0.5,
    left_s: float = 0.8,
    right_s: float = 0.32,
    streaming_version: str = "stateful",
    seq_header: bool = True,
) -> str:
    """Build the ``ws://host:port/ws/stream?...`` URL with query params."""
    parts = urlsplit(base_url.strip())
    path = parts.path.rstrip("/")
    if not path.endswith("/ws/stream"):
        path = path + "/ws/stream"
    query = urlencode(
        {
            "model_id": model,
            "device": device,
            "chunk_ms": int(chunk_ms),
            "current_s": current_s,
            "left_s": left_s,
            "right_s": right_s,
            "streaming_version": streaming_version,
            "seq_header": "1" if seq_header else "0",
        }
    )
    return urlunsplit((parts.scheme, parts.netloc, path, query, ""))


def new_session_row(
    index: int,
    utterance_id: str | None = None,
    source: str | None = None,
) -> dict:
    """Create the per-session result row with all required fields defaulted."""
    return {
        "stream_index": int(index),
        "utterance_id": utterance_id,
        "source": source,
        "status": "running",
        "error": None,
        "device": None,
        "ready_latency_s": None,
        "connect_s": None,
        "server_load_time_s": None,
        "ready_cached": None,
        "first_partial_wall_s": None,
        "first_partial_audio_timeline_s": None,
        "first_partial_audio_position_s": None,
        "update_intervals_s": [],
        "partial_updates": 0,
        "finalization_latency_s": None,
        "rtf": None,
        "e2e_rtf": None,
        "server_finalization_latency_s": None,
        "final_text_len": 0,
        "final_text": None,
        "reference": None,
        "chunks_sent": 0,
        "events_seen": 0,
        "status_events": [],
    }


def build_result(
    *,
    config: dict,
    rows: list[dict],
    wall_time_s: float,
    provenance: dict,
    audio: dict | None = None,
    timestamp_utc: str | None = None,
) -> dict:
    """Assemble the top-level results JSON schema."""
    by_status: dict[str, int] = {}
    for row in rows:
        status = str(row.get("status", "unknown"))
        by_status[status] = by_status.get(status, 0) + 1
    failed = sum(count for status, count in by_status.items() if status != "ok")
    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": timestamp_utc
        or datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "config": config,
        "audio": audio,
        "n_streams": len(rows),
        "sessions": rows,
        "aggregates": aggregate_sessions(rows),
        "error_counts": {
            "total": len(rows),
            "failed": failed,
            "by_status": by_status,
        },
        "wall_time_s": float(wall_time_s),
        "provenance": provenance,
    }


# ---------------------------------------------------------------------------
# Audio loading (runtime only; imports the dataset loader / audio helpers lazily)
# ---------------------------------------------------------------------------


def load_default_utterance(audio_seconds: float) -> tuple[np.ndarray, str, str, str]:
    """Load the first pinned dev-clean utterance, tiled/trimmed to duration.

    Returns ``(audio, utterance_id, source_label, reference_text)``.
    """
    # Use the repo's soundfile decoder path for the dataset loader.
    os.environ["ONEBIT_AUDIO_DECODER"] = "soundfile"
    from onebit_asr.data.dataset import load_dev_subset  # lazy heavy import

    samples = load_dev_subset(subset_size=1, seed=42)
    if not samples:
        raise RuntimeError("load_dev_subset(subset_size=1, seed=42) returned no samples")
    sample = samples[0]
    audio = np.asarray(sample["audio"], dtype=np.float32)
    target = int(round(float(audio_seconds) * SAMPLE_RATE))
    tiled = tile_or_trim(audio, target)
    utterance_id = str(sample.get("id", ""))
    reference = str(sample.get("text", ""))
    return tiled, utterance_id, "librispeech_dev_clean", reference


def load_wav_utterance(path: str | Path, audio_seconds: float) -> tuple[np.ndarray, str, str, None]:
    """Load a local audio file (mono/16k resampled via serving helpers)."""
    from onebit_asr.serving.audio import prepare_audio_file  # lazy heavy import

    prepared = prepare_audio_file(path)
    audio = np.asarray(prepared["audio"], dtype=np.float32)
    target = int(round(float(audio_seconds) * SAMPLE_RATE))
    tiled = tile_or_trim(audio, target)
    utterance_id = Path(path).stem
    return tiled, utterance_id, str(path), None


# ---------------------------------------------------------------------------
# Async WebSocket transport adapters (prefer ``websockets``, fall back to ``aiohttp``)
# ---------------------------------------------------------------------------


class _WebsocketsConnection:
    def __init__(self, ws):
        self._ws = ws
        self._backend = "websockets"

    async def recv_text(self, timeout: float) -> str | bytes | None:
        import websockets.exceptions  # noqa: F401

        try:
            message = await asyncio.wait_for(self._ws.recv(), timeout=timeout)
        except Exception as exc:  # connection closed
            name = type(exc).__name__
            if "ConnectionClosed" in name:
                return None
            raise
        return message

    async def send_bytes(self, payload: bytes) -> None:
        await self._ws.send(payload)

    async def send_text(self, text: str) -> None:
        await self._ws.send(text)

    async def close(self) -> None:
        try:
            await asyncio.wait_for(self._ws.close(), timeout=1.0)
        except Exception:
            pass


class _AiohttpConnection:
    def __init__(self, session, ws):
        self._session = session
        self._ws = ws
        self._backend = "aiohttp"

    async def recv_text(self, timeout: float) -> str | bytes | None:
        import aiohttp

        message = await asyncio.wait_for(self._ws.receive(), timeout=timeout)
        if message.type == aiohttp.WSMsgType.TEXT:
            return message.data
        if message.type == aiohttp.WSMsgType.BINARY:
            return message.data
        if message.type in (
            aiohttp.WSMsgType.CLOSE,
            aiohttp.WSMsgType.CLOSED,
            aiohttp.WSMsgType.CLOSING,
        ):
            return None
        if message.type == aiohttp.WSMsgType.ERROR:
            raise ConnectionError(f"WebSocket error: {self._ws.exception() or message.data}")
        return None

    async def send_bytes(self, payload: bytes) -> None:
        await self._ws.send_bytes(payload)

    async def send_text(self, text: str) -> None:
        await self._ws.send_str(text)

    async def close(self) -> None:
        try:
            await asyncio.wait_for(self._ws.close(), timeout=1.0)
        except Exception:
            pass
        try:
            await asyncio.wait_for(self._session.close(), timeout=1.0)
        except Exception:
            pass


async def open_connection(
    url: str, *, timeout: float, backend: str = "auto"
) -> _WebsocketsConnection | _AiohttpConnection:
    """Open a client WebSocket using websockets or aiohttp."""
    chosen = backend
    if chosen == "auto":
        try:
            import websockets  # noqa: F401

            chosen = "websockets"
        except Exception:
            try:
                import aiohttp  # noqa: F401

                chosen = "aiohttp"
            except Exception as exc:  # pragma: no cover - env dependent
                raise RuntimeError(
                    "No WebSocket client library installed; install 'websockets' "
                    "(requirements-demo.txt) or 'aiohttp'."
                ) from exc
    if chosen == "websockets":
        import websockets

        ws = await asyncio.wait_for(
            websockets.connect(
                url,
                max_size=None,
                open_timeout=None,
                ping_interval=None,
                close_timeout=1.0,
            ),
            timeout=timeout,
        )
        return _WebsocketsConnection(ws)
    if chosen == "aiohttp":
        import aiohttp

        client_timeout = aiohttp.ClientTimeout(total=None, sock_connect=None, sock_read=None)
        session = aiohttp.ClientSession(timeout=client_timeout)
        try:
            ws = await asyncio.wait_for(
                session.ws_connect(url, max_msg_size=0, heartbeat=None),
                timeout=timeout,
            )
        except BaseException:
            await session.close()
            raise
        return _AiohttpConnection(session, ws)
    raise ValueError(f"Unknown WebSocket backend {backend!r}")


# ---------------------------------------------------------------------------
# Session driver
# ---------------------------------------------------------------------------


class _ServerErrorEvent(RuntimeError):
    """Server sent a JSON ``{"type": "error"}`` event."""


class _SessionStageError(RuntimeError):
    """Timeout/failure annotated with the stage it happened in."""

    def __init__(self, stage: str, message: str, *, is_timeout: bool = False):
        super().__init__(f"{stage}: {message}")
        self.stage = stage
        self.detail = message
        self.is_timeout = is_timeout


def _decode_json(message) -> dict:
    if isinstance(message, bytes):
        message = message.decode("utf-8", errors="replace")
    if not isinstance(message, str):
        raise ConnectionError(f"Unexpected WebSocket message type: {type(message)!r}")
    payload = json.loads(message)
    if not isinstance(payload, dict):
        raise ConnectionError("Server sent a non-object JSON message")
    return payload


def _round(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return round(number, digits)


async def _receive_events(conn, row: dict, state: dict, *, timeout_limit_fn) -> dict:
    """Read JSON events until ``final``; returns the final event."""
    final_event: dict | None = None
    while True:
        timeout = timeout_limit_fn("receive")
        try:
            message = await conn.recv_text(timeout)
        except asyncio.TimeoutError as exc:
            raise _SessionStageError(
                "receive",
                f"no message within {timeout:.1f}s while waiting for final",
                is_timeout=True,
            ) from exc
        if message is None:
            if final_event is not None:
                break
            raise _ServerErrorEvent(
                state.get("server_error")
                or state.get("send_error")
                or "connection closed before final event"
            )
        try:
            event = _decode_json(message)
        except Exception as exc:
            raise _SessionStageError("receive", f"invalid JSON event: {exc}") from exc
        now = time.perf_counter()
        row["events_seen"] += 1
        etype = event.get("type")
        if etype == "status":
            status_name = event.get("status") or event.get("message") or "status"
            if isinstance(status_name, str):
                row["status_events"].append(status_name)
        elif etype == "partial":
            stream_start = state["stream_start"]
            wall_offset = now - stream_start
            if row["partial_updates"] == 0:
                row["first_partial_wall_s"] = _round(wall_offset)
                seg_end = event.get("seg_end_s")
                if seg_end is None:
                    seg_end = event.get("window_end_s")
                row["first_partial_audio_position_s"] = (
                    _round(float(seg_end)) if seg_end is not None else None
                )
                row["first_partial_audio_timeline_s"] = _round(
                    audio_timeline_latency(
                        float(seg_end) if seg_end is not None else None,
                        state["chunk_ms"],
                        list(state["send_offsets_s"]),
                        wall_offset,
                    )
                )
            else:
                prev = state.get("last_partial_wall")
                if prev is not None:
                    row["update_intervals_s"].append(_round(wall_offset - (prev - stream_start)))
            state["last_partial_wall"] = now
            row["partial_updates"] += 1
        elif etype == "error":
            message_text = str(event.get("message", "server error"))
            state["server_error"] = message_text
            raise _ServerErrorEvent(message_text)
        elif etype == "final":
            final_event = event
            state["final_wall"] = now
            break
        elif etype in {"ready", "pong", "reset", "final_segment", "eou"}:
            # Informational events; partial/final are the load-test metrics.
            pass
    return final_event or {}


async def _send_stream(
    conn,
    audio: np.ndarray,
    row: dict,
    state: dict,
    *,
    chunk_ms: int,
    realtime: bool,
    seq_header: bool,
    reference: str,
    timeout_limit_fn,
) -> None:
    """Pace and send PCM chunks, then the ``stop`` control message."""
    chunk_samples = int(round(SAMPLE_RATE * chunk_ms / 1000))
    chunks = list(iter_audio_chunks(audio, chunk_samples))
    offsets = pacing_offsets(len(chunks), chunk_ms, realtime=realtime)
    stream_start = state["stream_start"]
    state["send_offsets_s"] = []
    for sequence, chunk in enumerate(chunks):
        timeout_limit_fn("send")
        if realtime:
            target = stream_start + offsets[sequence]
            sleep_s = target - time.perf_counter()
            if sleep_s > 0:
                max_sleep = timeout_limit_fn("send")
                await asyncio.sleep(min(sleep_s, max_sleep))
                timeout_limit_fn("send")
        payload = chunk.astype("<f4", copy=False).tobytes()
        if seq_header:
            payload = sequence.to_bytes(4, "little") + payload
        send_timeout = timeout_limit_fn("send")
        try:
            await asyncio.wait_for(conn.send_bytes(payload), timeout=send_timeout)
        except asyncio.TimeoutError as exc:
            raise _SessionStageError(
                "send",
                f"chunk {sequence} send timed out after {send_timeout:.1f}s",
                is_timeout=True,
            ) from exc
        except Exception as exc:  # server closed / transport error
            state["send_error"] = f"{type(exc).__name__}: {exc}"
            state["last_chunk_sent_wall"] = time.perf_counter()
            return
        sent_wall = time.perf_counter()
        # Record offsets keyed by sequence index; stream is sequential.
        state["send_offsets_s"].append(sent_wall - stream_start)
        row["chunks_sent"] = sequence + 1
        state["last_chunk_sent_wall"] = sent_wall
    state["last_chunk_sent_wall"] = time.perf_counter()
    send_timeout = timeout_limit_fn("send")
    try:
        await asyncio.wait_for(
            conn.send_text(json.dumps({"type": "stop", "reference": reference or ""})),
            timeout=send_timeout,
        )
    except asyncio.TimeoutError as exc:
        raise _SessionStageError(
            "send", f"stop message send timed out after {send_timeout:.1f}s",
            is_timeout=True,
        ) from exc
    except Exception as exc:
        state["send_error"] = f"{type(exc).__name__}: {exc}"
    state["stop_sent_wall"] = time.perf_counter()


async def run_session(
    index: int,
    *,
    url: str,
    audio: np.ndarray,
    utterance_id: str,
    source: str,
    reference: str,
    config: dict,
    row: dict | None = None,
    backend: str = "auto",
) -> dict:
    """Run one concurrent WebSocket session and fill its result row."""
    chunk_ms = int(config["chunk_ms"])
    realtime = bool(config["realtime"])
    seq_header = bool(config["seq_header"])
    timeouts = config.get("timeouts") or {}
    connect_timeout = float(timeouts.get("connect_s", 15.0))
    ready_timeout = float(timeouts.get("ready_s", 180.0))
    message_timeout = float(timeouts.get("message_s", 60.0))
    session_timeout = float(timeouts.get("session_s", 180.0))

    if row is None:
        row = new_session_row(index, utterance_id, source)
    else:
        row["utterance_id"] = utterance_id
        row["source"] = source
    row["reference"] = reference or None

    state: dict = {
        "stream_start": time.perf_counter(),
        "send_offsets_s": [],
        "chunk_ms": chunk_ms,
        "stage": "connect",
    }
    deadline = time.perf_counter() + session_timeout
    conn = None
    recv_task = None
    send_task = None
    try:
        attempt_start = time.perf_counter()
        state["stage"] = "connect"
        try:
            conn = await open_connection(
                url, timeout=min(connect_timeout, max(0.001, deadline - time.perf_counter())), backend=backend
            )
        except asyncio.TimeoutError as exc:
            raise _SessionStageError(
                "connect",
                f"WebSocket connect timed out after {connect_timeout:.1f}s",
                is_timeout=True,
            ) from exc
        connected_at = time.perf_counter()
        row["connect_s"] = _round(connected_at - attempt_start)

        # Handshake: server sends ``status`` (loading_model) then ``ready``.
        state["stage"] = "ready"
        ready_deadline = min(deadline, attempt_start + ready_timeout)
        ready_event = None
        while ready_event is None:
            remaining = ready_deadline - time.perf_counter()
            if remaining <= 0:
                raise _SessionStageError(
                    "ready",
                    f"model load/ready timed out after {ready_timeout:.1f}s",
                    is_timeout=True,
                )
            op_timeout = max(0.001, min(message_timeout, remaining))
            try:
                message = await conn.recv_text(op_timeout)
            except asyncio.TimeoutError as exc:
                raise _SessionStageError(
                    "ready",
                    f"no ready message within {op_timeout:.1f}s",
                    is_timeout=True,
                ) from exc
            if message is None:
                raise _SessionStageError("ready", "connection closed before ready")
            event = _decode_json(message)
            etype = event.get("type")
            if etype == "status":
                status_name = event.get("status") or event.get("message") or "status"
                if isinstance(status_name, str):
                    row["status_events"].append(status_name)
            elif etype == "error":
                raise _ServerErrorEvent(str(event.get("message", "server error")))
            elif etype == "ready":
                ready_event = event
            # ignore other pre-ready events
        ready_at = time.perf_counter()
        row["ready_latency_s"] = _round(ready_at - attempt_start)
        load_info = ready_event.get("load") or {}
        row["server_load_time_s"] = _round(load_info.get("load_time_s"))
        row["ready_cached"] = load_info.get("cached")
        row["device"] = load_info.get("device") or ready_event.get("device")
        row["ready_model_id"] = load_info.get("model_id") or ready_event.get("model")
        row["ready_config"] = ready_event.get("config")

        # Stream audio and collect events concurrently.
        state["stream_start"] = time.perf_counter()

        def _timeout_for(stage: str) -> float:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise _SessionStageError(
                    stage,
                    f"session timed out after {session_timeout:.1f}s",
                    is_timeout=True,
                )
            return max(0.001, min(message_timeout, remaining))

        state["stage"] = "streaming"
        recv_task = asyncio.create_task(
            _receive_events(conn, row, state, timeout_limit_fn=_timeout_for)
        )
        send_task = asyncio.create_task(
            _send_stream(
                conn,
                audio,
                row,
                state,
                chunk_ms=chunk_ms,
                realtime=realtime,
                seq_header=seq_header,
                reference=reference,
                timeout_limit_fn=_timeout_for,
            )
        )
        pending = {recv_task, send_task}
        final_event: dict | None = None
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                exc = task.exception()
                if exc is not None:
                    for other in pending:
                        other.cancel()
                    if pending:
                        await asyncio.gather(*pending, return_exceptions=True)
                    raise exc
                if task is recv_task:
                    final_event = task.result()
                # Sender finishing normally is expected after it sends ``stop``.
        if final_event is None:
            raise _SessionStageError("finalize", "receiver ended without final event")
        final_wall = state.get("final_wall", time.perf_counter())
        last_chunk_wall = state.get("last_chunk_sent_wall")
        if last_chunk_wall is not None:
            row["finalization_latency_s"] = _round(final_wall - last_chunk_wall)

        final_text = final_event.get("text")
        if final_text is None:
            final_text = final_event.get("final_text")
        final_text = str(final_text or "")
        row["final_text"] = final_text
        row["final_text_len"] = len(final_text)
        row["rtf"] = _round(final_event.get("rtf"))
        # End-to-end client wall time from first chunk send to final receipt,
        # divided by audio duration. Includes pacing wait and any queueing.
        audio_duration_s = len(audio) / SAMPLE_RATE
        if audio_duration_s > 0:
            row["e2e_rtf"] = _round((final_wall - state["stream_start"]) / audio_duration_s)
        row["server_finalization_latency_s"] = _round(
            final_event.get("finalization_latency_s")
        )
        row["status"] = "ok"
        row["error"] = None
    except asyncio.CancelledError:
        if row["status"] == "running":
            row["status"] = "timeout"
            row["error"] = "overall duration limit exceeded"
        raise
    except _SessionStageError as exc:
        row["status"] = "timeout" if exc.is_timeout else "error"
        row["error"] = str(exc)
    except _ServerErrorEvent as exc:
        row["status"] = "error"
        row["error"] = f"server_error: {exc}"
    except Exception as exc:  # noqa: BLE001 - report failure, never hang
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        for task in (recv_task, send_task):
            if task is not None and not task.done():
                task.cancel()
        for task in (recv_task, send_task):
            if task is not None:
                try:
                    await asyncio.gather(task, return_exceptions=True)
                except Exception:
                    pass
        if conn is not None:
            await conn.close()
    return row


# ---------------------------------------------------------------------------
# Provenance / CLI
# ---------------------------------------------------------------------------


def collect_provenance(repo_root: Path = ROOT) -> dict:
    """Collect platform and git HEAD/dirty provenance via subprocess."""
    git_head = None
    git_dirty = None
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if head.returncode == 0:
            git_head = head.stdout.strip() or None
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if status.returncode == 0:
            git_dirty = bool(status.stdout.strip())
    except Exception:
        pass
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "git_head": git_head,
        "git_dirty": git_dirty,
        "device": None,
    }


def _sanitize_tag(tag: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in tag)
    return cleaned.strip("_") or "run"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Concurrent WebSocket load test for the streaming ASR service."
    )
    parser.add_argument("--url", default="ws://127.0.0.1:7860",
                        help="Base server URL (ws://host:port) or full /ws/stream URL.")
    parser.add_argument("--model", default="ffn2bit")
    parser.add_argument("--device", default="auto", help="Server query param device (auto/cpu/cuda).")
    parser.add_argument("--current-s", type=float, default=0.5)
    parser.add_argument("--chunk-ms", type=int, default=320)
    parser.add_argument("--left-s", type=float, default=0.8)
    parser.add_argument("--right-s", type=float, default=0.32)
    parser.add_argument("--streaming-version", default="stateful",
                        choices=["stateful", "chunked"])
    parser.add_argument("--seq-header", type=int, default=1, choices=[0, 1],
                        help="1 = uint32 LE sequence header before float32 PCM (default 1).")
    parser.add_argument("--n-streams", type=int, default=1, choices=[1, 4, 8, 16])
    parser.add_argument("--audio-seconds", type=float, default=5.0,
                        help="Duration of each stream's audio after tiling/trimming.")
    parser.add_argument("--wav", action="append", default=None,
                        help="Optional WAV/FLAC path, repeatable per stream (cyclic if fewer).")
    parser.add_argument("--realtime", action=argparse.BooleanOptionalAction, default=True,
                        help="Pace chunk sends at 1x audio time (default on).")
    parser.add_argument("--duration-s", type=float, default=180.0,
                        help="Overall wall limit for the whole run.")
    parser.add_argument("--connect-timeout", type=float, default=15.0)
    parser.add_argument("--ready-timeout", type=float, default=180.0)
    parser.add_argument("--message-timeout", type=float, default=60.0)
    parser.add_argument("--session-timeout", type=float, default=180.0)
    parser.add_argument("--backend", default="auto", choices=["auto", "websockets", "aiohttp"])
    parser.add_argument("--out", default=None,
                        help="Output JSON path (relative to repo root). "
                             "Default: results/load_test_<tag>.json")
    parser.add_argument("--tag", default=None,
                        help="Tag for default output filename and report label.")
    return parser.parse_args(argv)


async def _run_all(args, stream_inputs: list[tuple[np.ndarray, str, str, str]],
                   config: dict) -> tuple[list[dict], float]:
    url = config["url"]
    rows = [
        new_session_row(i, utterance_id, source)
        for i, (_audio, utterance_id, source, _reference) in enumerate(stream_inputs)
    ]
    tasks = [
        asyncio.create_task(
            run_session(
                i,
                url=url,
                audio=audio,
                utterance_id=utterance_id,
                source=source,
                reference=reference,
                config=config,
                row=rows[i],
                backend=args.backend,
            )
        )
        for i, (audio, utterance_id, source, reference) in enumerate(stream_inputs)
    ]
    started = time.perf_counter()
    pending = set(tasks)
    try:
        while pending:
            remaining = args.duration_s - (time.perf_counter() - started)
            if remaining <= 0:
                break
            _done, pending = await asyncio.wait(
                pending, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
            )
        if pending:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        # Ensure cancelled tasks have marked their rows.
        for i, row in enumerate(rows):
            if row.get("status") == "running":
                row["status"] = "timeout"
                row["error"] = "overall duration limit exceeded"
            if tasks[i].done() and not tasks[i].cancelled():
                exc = tasks[i].exception()
                if exc is not None and row.get("error") is None:
                    row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        if any(not t.done() for t in tasks):
            await asyncio.gather(*tasks, return_exceptions=True)
    wall_time_s = time.perf_counter() - started
    return rows, wall_time_s


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.audio_seconds <= 0:
        raise SystemExit("--audio-seconds must be positive")
    if args.duration_s <= 0:
        raise SystemExit("--duration-s must be positive")

    # Resolve audio inputs before touching the network (fail fast on bad input).
    stream_inputs: list[tuple[np.ndarray, str, str, str]] = []
    wav_sources: list[str] = []
    default_utterance_id: str | None = None
    default_reference: str | None = None
    if args.wav:
        cache: dict[str, tuple[np.ndarray, str, str, None]] = {}
        for path in args.wav:
            if path not in cache:
                cache[path] = load_wav_utterance(path, args.audio_seconds)
        for i in range(args.n_streams):
            path = args.wav[i % len(args.wav)]
            audio, utterance_id, source, reference = cache[path]
            stream_inputs.append((audio, utterance_id, source, reference or ""))
            wav_sources.append(str(Path(path)))
        audio_source = "wav"
    else:
        base_audio, default_utterance_id, base_source, default_reference = (
            load_default_utterance(args.audio_seconds)
        )
        for _ in range(args.n_streams):
            stream_inputs.append(
                (base_audio, default_utterance_id, base_source, default_reference)
            )
        audio_source = "librispeech_dev_clean"

    url = build_stream_url(
        args.url,
        model=args.model,
        device=args.device,
        chunk_ms=args.chunk_ms,
        current_s=args.current_s,
        left_s=args.left_s,
        right_s=args.right_s,
        streaming_version=args.streaming_version,
        seq_header=bool(args.seq_header),
    )
    tag = args.tag or f"n{args.n_streams}"
    out_rel = args.out or f"results/load_test_{_sanitize_tag(tag)}.json"
    out_path = Path(out_rel)
    if not out_path.is_absolute():
        out_path = ROOT / out_path

    config = {
        "tag": tag,
        "url": url,
        "base_url": args.url,
        "model": args.model,
        "device_query": args.device,
        "n_streams": args.n_streams,
        "chunk_ms": args.chunk_ms,
        "current_s": args.current_s,
        "left_s": args.left_s,
        "right_s": args.right_s,
        "streaming_version": args.streaming_version,
        "seq_header": bool(args.seq_header),
        "audio_seconds": args.audio_seconds,
        "audio_source": audio_source,
        "wav": wav_sources or None,
        "realtime": bool(args.realtime),
        "duration_s": args.duration_s,
        "timeouts": {
            "connect_s": args.connect_timeout,
            "ready_s": args.ready_timeout,
            "message_s": args.message_timeout,
            "session_s": args.session_timeout,
        },
        "backend": args.backend,
        "out": str(out_rel),
        "sample_rate": SAMPLE_RATE,
    }
    audio_info = {
        "source": audio_source,
        "utterance_id": default_utterance_id,
        "utterance_ids": [item[1] for item in stream_inputs],
        "sources": [item[2] for item in stream_inputs],
        "audio_seconds": args.audio_seconds,
        "sample_rate": SAMPLE_RATE,
        "n_samples": len(stream_inputs[0][0]) if stream_inputs else 0,
    }

    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    rows, wall_time_s = asyncio.run(_run_all(args, stream_inputs, config))

    provenance = collect_provenance()
    devices = [row.get("device") for row in rows if row.get("device")]
    if devices:
        provenance["device"] = devices[0]
        provenance["ready_devices"] = sorted(set(str(d) for d in devices))
    else:
        provenance["ready_devices"] = []
    result = build_result(
        config=config,
        rows=rows,
        wall_time_s=wall_time_s,
        provenance=provenance,
        audio=audio_info,
        timestamp_utc=started_utc,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"\nWrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
