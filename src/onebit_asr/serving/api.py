"""FastAPI application for the live chunked-streaming ASR demo."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import subprocess
import time
from pathlib import Path

from fastapi import (
    Body,
    FastAPI,
    File,
    Form,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from onebit_asr.serving import hardening
from onebit_asr.serving.audio import prepare_audio_file
from onebit_asr.serving.manager import ModelManager, ServingError
from onebit_asr.serving.metrics import compute_reference_metrics
from onebit_asr.serving.stateful_streaming import (
    StatefulStreamingSession,
    StreamingProtocolError,
)
from onebit_asr.serving.streaming import StreamingSession

ROOT = Path(__file__).resolve().parents[3]
FRONTEND = ROOT / "frontend"
logger = logging.getLogger(__name__)


def _sync_active_streams(app) -> None:
    hardening.ACTIVE_STREAMS.set(
        app.state.active_streams + len(app.state.http_sessions)
    )


def _purge_http_sessions(app) -> None:
    ttl = hardening.ws_idle_timeout() or 3600.0
    now = time.time()
    stale = [
        sid for sid, entry in app.state.http_sessions.items()
        if now - entry["updated"] > ttl
    ]
    for sid in stale:
        app.state.http_sessions.pop(sid, None)
        logger.info("HTTP stream expired: session=%s", sid)
    if stale:
        _sync_active_streams(app)


DEFAULT_LIVE_CURRENT_S = 1.0
DEFAULT_LIVE_LEFT_S = 0.4
DEFAULT_LIVE_RIGHT_S = 0.16
DEFAULT_MODEL_CANDIDATES = ("ffn2bit_robust_v3", "ffn2bit")


def _default_model_id(manager) -> str:
    """Prefer the noise/live-recommended robust profile when installed."""
    try:
        models = manager.available_models()
    except Exception:  # noqa: BLE001 - defensive for lightweight test managers
        return "ffn2bit"
    usable = [
        m.get("id") for m in models
        if m.get("id") and m.get("artifact_available", True) is not False
    ]
    for candidate in DEFAULT_MODEL_CANDIDATES:
        if candidate in usable:
            return candidate
    return usable[0] if usable else "ffn2bit"


def _package_version() -> str:
    try:
        from importlib.metadata import version
        return version("onebit-asr")
    except Exception:  # noqa: BLE001 - editable/uninstalled source tree
        return "unknown"


def _git_sha() -> str | None:
    if os.environ.get("ONEBIT_GIT_SHA"):
        return os.environ["ONEBIT_GIT_SHA"]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, timeout=2
        ).strip()
    except Exception:  # noqa: BLE001 - containers without git metadata
        return None


def create_app(manager: ModelManager | None = None) -> FastAPI:
    app = FastAPI(title="One-Bit ASR Streaming Demo", version="1.0.0")
    app.state.manager = manager or ModelManager()
    app.state.active_streams = 0
    app.state.http_sessions = {}
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

    @app.middleware("http")
    async def guard(request: Request, call_next):
        path = request.url.path
        supplied = request.headers.get("x-api-key") or request.query_params.get("api_key")
        if not hardening.authorized(path, supplied):
            hardening.HTTP_REQUESTS.labels(path=path, status="401").inc()
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        response = await call_next(request)
        hardening.HTTP_REQUESTS.labels(path=path, status=str(response.status_code)).inc()
        return response

    @app.get("/metrics")
    def metrics():
        payload, content_type = hardening.metrics_payload()
        return Response(content=payload, media_type=content_type)

    @app.get("/")
    def index():
        return FileResponse(FRONTEND / "index.html")

    @app.get("/app")
    def user_app():
        """Simple end-user transcription page (record / upload / copy)."""
        return FileResponse(FRONTEND / "user.html")

    @app.get("/api/health")
    def health():
        return {"ok": True, "status": app.state.manager.status()}

    @app.get("/api/models")
    def models():
        return {"models": app.state.manager.available_models(),
                "status": app.state.manager.status()}

    @app.get("/api/status")
    def status():
        return app.state.manager.status()

    @app.get("/api/version")
    def version():
        return {
            "name": "onebit-asr",
            "version": _package_version(),
            "git_sha": _git_sha(),
            "two_pass_finalize": True,
            "default_model": _default_model_id(app.state.manager),
            "current_s_default": DEFAULT_LIVE_CURRENT_S,
            "left_s_default": DEFAULT_LIVE_LEFT_S,
            "right_s_default": DEFAULT_LIVE_RIGHT_S,
            "cache_weights_default": True,
            "vad_default": os.environ.get("ONEBIT_VAD", "auto"),
            "partial_mode_default": os.environ.get("ONEBIT_PARTIAL_MODE", "incremental"),
            "max_batch_size": int(os.environ.get("ONEBIT_MAX_BATCH_SIZE", "8")),
            "rescore_lm": os.environ.get("ONEBIT_RESCORE_LM") or None,
            "rescore_neural_lm": os.environ.get("ONEBIT_RESCORE_NEURAL_LM") or None,
            "partial_model_default": os.environ.get("ONEBIT_PARTIAL_MODEL") or None,
            "models": [m.get("id") for m in app.state.manager.available_models()],
        }

    @app.post("/api/metrics")
    def metrics_endpoint(request: dict = Body(...)):
        return compute_reference_metrics(
            str(request.get("reference", "")),
            str(request.get("hypothesis", "")),
        )

    @app.post("/api/transcribe")
    async def transcribe_file(
        audio: UploadFile = File(...),
        model_id: str = Form(""),
        reference: str = Form(""),
    ):
        model_id = model_id or _default_model_id(app.state.manager)
        payload = await audio.read()
        logger.info(
            "Transcribe request: file=%r content_type=%r bytes=%d model_id=%s",
            audio.filename, audio.content_type, len(payload), model_id,
        )
        try:
            prepared = await asyncio.to_thread(prepare_audio_file, payload)
            result = await asyncio.to_thread(
                app.state.manager.transcribe_array,
                prepared["audio"],
                model_id,
                prepared["sample_rate"],
            )
            result["audio_metadata"] = {
                "duration_s": prepared["duration_s"],
                "original_sample_rate": prepared["original_sample_rate"],
                "channels": prepared["channels"],
            }
            result["metrics"] = compute_reference_metrics(
                reference, result["transcript"]
            )
            logger.info(
                "Transcribe ok: file=%r model_id=%s duration=%.2fs transcript=%r",
                audio.filename, model_id, prepared["duration_s"],
                result.get("transcript"),
            )
            return JSONResponse(result)
        except ServingError as exc:
            logger.warning(
                "Transcribe failed: file=%r model_id=%s error=%s",
                audio.filename, model_id, exc,
            )
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:  # noqa: BLE001
            logger.exception(
                "Transcribe failed: file=%r model_id=%s bytes=%d",
                audio.filename, model_id, len(payload),
            )
            return JSONResponse({"error": f"Transcription failed: {exc}"},
                                status_code=400)

    @app.post("/api/stream/start")
    async def stream_start(request: Request):
        """Start a stateful streaming session over plain HTTP (tunnel fallback).

        Mirrors the stateful WebSocket setup so clients behind HTTP-only
        reverse proxies/tunnels can send PCM chunks via POST and receive the
        same partial/final events as JSON.
        """
        params = request.query_params
        _purge_http_sessions(app)
        if (
            app.state.active_streams + len(app.state.http_sessions)
            >= hardening.max_streams()
        ):
            return JSONResponse(
                {"error": "server busy: too many concurrent streaming sessions"},
                status_code=429,
            )
        model_id = params.get("model_id") or _default_model_id(app.state.manager)
        device = params.get("device", "auto")
        sample_rate = int(params.get("sample_rate", "16000"))
        chunk_ms = int(params.get("chunk_ms", "320"))
        current_s = float(params.get("current_s", str(DEFAULT_LIVE_CURRENT_S)))
        left_s = float(params.get("left_s", str(DEFAULT_LIVE_LEFT_S)))
        right_s = float(params.get("right_s", str(DEFAULT_LIVE_RIGHT_S)))
        vad = params.get("vad", "") or os.environ.get("ONEBIT_VAD", "auto")
        vad_threshold = float(
            params.get("vad_threshold", os.environ.get("ONEBIT_VAD_THRESHOLD", "0.5"))
        )
        partial_mode = (
            params.get("partial_mode", "")
            or os.environ.get("ONEBIT_PARTIAL_MODE", "incremental")
        )
        auto_segment = params.get("auto_segment", "0") == "1"
        expect_sequence = params.get("seq_header", "1") == "1"
        rescore_lm = params.get("rescore_lm", "") or os.environ.get("ONEBIT_RESCORE_LM", "")
        rescore_neural_lm = (
            params.get("rescore_neural_lm", "")
            or os.environ.get("ONEBIT_RESCORE_NEURAL_LM", "")
        )
        rescore_alpha = float(params.get("rescore_alpha", os.environ.get("ONEBIT_RESCORE_ALPHA", "0.15")))
        rescore_beta = float(params.get("rescore_beta", os.environ.get("ONEBIT_RESCORE_BETA", "0.5")))
        try:
            app.state.manager.set_device(device)
            load_info = await asyncio.to_thread(app.state.manager.load, model_id)
            model_meta = app.state.manager.public_metadata(model_id)
            session = await asyncio.to_thread(
                StatefulStreamingSession,
                app.state.manager,
                model_id,
                app.state.manager.tokenizer(),
                sample_rate=sample_rate,
                chunk_ms=chunk_ms,
                current_s=current_s,
                left_s=left_s,
                right_s=right_s,
                vad=vad,
                vad_threshold=vad_threshold,
                partial_mode=partial_mode,
                expect_sequence=expect_sequence,
                rescore_lm_path=rescore_lm or None,
                rescore_neural_lm_path=rescore_neural_lm or None,
                rescore_alpha=rescore_alpha,
                rescore_beta=rescore_beta,
            )
        except (ServingError, StreamingProtocolError, ValueError) as exc:
            logger.warning("HTTP stream start failed: model_id=%s error=%s", model_id, exc)
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:  # noqa: BLE001
            logger.exception("HTTP stream start failed: model_id=%s", model_id)
            return JSONResponse({"error": f"Could not start streaming: {exc}"}, status_code=400)
        sid = secrets.token_hex(12)
        now = time.time()
        app.state.http_sessions[sid] = {
            "session": session,
            "created": now,
            "updated": now,
            "model_id": model_id,
            "auto_segment": auto_segment,
            "reference": "",
        }
        hardening.STREAMS_TOTAL.inc()
        _sync_active_streams(app)
        logger.info(
            "HTTP stream start: session=%s model_id=%s device=%s chunk_ms=%s",
            sid, model_id, device, chunk_ms,
        )
        config = {
            "chunk_ms": chunk_ms, "current_s": current_s,
            "left_s": left_s, "right_s": right_s,
            "sample_rate": sample_rate, "mode": session.mode_name,
            "rescore_lm": rescore_lm or None,
            "rescore_neural_lm": rescore_neural_lm or None,
            "auto_segment": auto_segment,
            "vad": session.vad_name,
            "vad_requested": session.vad_requested,
            "vad_fallback": session.vad_fallback,
            "partial_mode": session.partial_mode,
            "transport": "http",
        }
        return JSONResponse({
            "type": "ready",
            "session_id": sid,
            "model": model_meta,
            "load": load_info,
            "config": config,
            "note": (
                "HTTP streaming fallback (same two-pass stateful pipeline as "
                "/ws/stream for HTTP-only tunnels/proxies)."
            ),
        })

    @app.post("/api/stream/chunk")
    async def stream_chunk(request: Request):
        params = request.query_params
        sid = params.get("session_id", "")
        _purge_http_sessions(app)
        entry = app.state.http_sessions.get(sid)
        if entry is None:
            return JSONResponse(
                {"error": "Unknown or expired stream session."}, status_code=404
            )
        try:
            seq_raw = params.get("seq")
            seq = int(seq_raw) if seq_raw is not None else None
            payload = await request.body()
            if not payload:
                return JSONResponse({"error": "Empty audio chunk."}, status_code=400)
            if len(payload) > hardening.max_ws_bytes():
                return JSONResponse(
                    {"error": "Audio chunk too large."}, status_code=413
                )
            events = await asyncio.to_thread(
                entry["session"].append_pcm, payload, seq
            )
            entry["updated"] = time.time()
            response = {
                "events": events,
                "audio_duration_s": entry["session"].audio_duration_s,
            }
            if entry["auto_segment"] and any(
                event.get("type") == "eou" for event in events
            ):
                final = await asyncio.to_thread(
                    entry["session"].finalize, entry["reference"]
                )
                final["auto_segment"] = True
                await asyncio.to_thread(entry["session"].reset)
                entry["updated"] = time.time()
                response["segment_final"] = final
            return JSONResponse(response)
        except (ServingError, StreamingProtocolError, ValueError) as exc:
            logger.warning("HTTP stream chunk failed: session=%s error=%s", sid, exc)
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:  # noqa: BLE001
            logger.exception("HTTP stream chunk failed: session=%s", sid)
            return JSONResponse({"error": f"Streaming failed: {exc}"}, status_code=400)

    @app.post("/api/stream/stop")
    async def stream_stop(request: Request):
        params = request.query_params
        sid = params.get("session_id", "")
        entry = app.state.http_sessions.pop(sid, None)
        if entry is None:
            return JSONResponse(
                {"error": "Unknown or expired stream session."}, status_code=404
            )
        _sync_active_streams(app)
        reference = ""
        try:
            body = await request.json()
            if isinstance(body, dict):
                reference = str(body.get("reference", ""))
        except Exception:  # noqa: BLE001 - optional JSON body
            pass
        try:
            _t = time.perf_counter()
            final = await asyncio.to_thread(entry["session"].finalize, reference)
            hardening.FINALIZE_SECONDS.observe(time.perf_counter() - _t)
            hardening.STREAM_DURATION.observe(time.perf_counter() - entry["created"])
            logger.info(
                "HTTP stream ok: session=%s model_id=%s duration=%.2fs transcript=%r",
                sid, entry["model_id"], final.get("audio_duration_s", 0.0),
                final.get("transcript") or final.get("final_text"),
            )
            return JSONResponse(final)
        except (ServingError, StreamingProtocolError, ValueError) as exc:
            logger.warning("HTTP stream stop failed: session=%s error=%s", sid, exc)
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:  # noqa: BLE001
            logger.exception("HTTP stream stop failed: session=%s", sid)
            return JSONResponse({"error": f"Finalize failed: {exc}"}, status_code=400)

    @app.websocket("/ws/stream")
    async def stream(websocket: WebSocket):
        await websocket.accept()
        query = websocket.query_params
        supplied = websocket.headers.get("x-api-key") or query.get("api_key")
        if not hardening.authorized("/ws/stream", supplied):
            await websocket.close(code=4401)
            return
        if app.state.active_streams + len(app.state.http_sessions) >= hardening.max_streams():
            await websocket.send_json({
                "type": "error",
                "message": "server busy: too many concurrent streaming sessions",
            })
            await websocket.close(code=4429)
            return
        app.state.active_streams += 1
        _sync_active_streams(app)
        hardening.STREAMS_TOTAL.inc()
        _ws_started = time.perf_counter()
        model_id = query.get("model_id") or _default_model_id(app.state.manager)
        device = query.get("device", "auto")
        chunk_ms = int(query.get("chunk_ms", "320"))
        window_s = float(query.get("window_s", "2.0"))
        overlap_s = float(query.get("overlap_s", "0.5"))
        current_s = float(query.get("current_s", str(DEFAULT_LIVE_CURRENT_S)))
        left_s = float(query.get("left_s", str(DEFAULT_LIVE_LEFT_S)))
        right_s = float(query.get("right_s", str(DEFAULT_LIVE_RIGHT_S)))
        # Opt-in LM rescoring of the offline final pass. Off by default; set
        # ONEBIT_RESCORE_LM (or pass rescore_lm=) to enable.
        rescore_lm = query.get("rescore_lm", "") or os.environ.get("ONEBIT_RESCORE_LM", "")
        rescore_neural_lm = (
            query.get("rescore_neural_lm", "")
            or os.environ.get("ONEBIT_RESCORE_NEURAL_LM", "")
        )
        rescore_alpha = float(query.get("rescore_alpha", os.environ.get("ONEBIT_RESCORE_ALPHA", "0.15")))
        rescore_beta = float(query.get("rescore_beta", os.environ.get("ONEBIT_RESCORE_BETA", "0.5")))
        sample_rate = int(query.get("sample_rate", "16000"))
        streaming_version = query.get("streaming_version", "stateful")
        seq_header = query.get("seq_header", "1") == "1"
        auto_segment = query.get("auto_segment", "0") == "1"
        vad = query.get("vad", "") or os.environ.get("ONEBIT_VAD", "auto")
        partial_mode = query.get("partial_mode", "") or os.environ.get("ONEBIT_PARTIAL_MODE", "incremental")
        partial_model_id = query.get("partial_model", "") or os.environ.get("ONEBIT_PARTIAL_MODEL", "")
        vad_threshold = float(query.get("vad_threshold", os.environ.get("ONEBIT_VAD_THRESHOLD", "0.5")))
        reference = ""
        try:
            await websocket.send_json({
                "type": "status",
                "status": "loading_model",
                "model_id": model_id,
            })
            app.state.manager.set_device(device)
            load_info = await asyncio.to_thread(app.state.manager.load, model_id)
            model_meta = app.state.manager.public_metadata(model_id)
            if streaming_version == "stateful":
                session_manager = app.state.manager
                if partial_model_id and partial_model_id != model_id:
                    from onebit_asr.serving.manager import (
                        ModelManager,
                        PartialModelProxy,
                    )
                    aux = getattr(app.state, "partial_manager", None)
                    if aux is None:
                        aux = ModelManager(
                            deploy_root=getattr(app.state.manager, "deploy_root", None),
                            device=device,
                            cache_packed_weights=getattr(
                                app.state.manager, "cache_packed_weights", None
                            ),
                        )
                        app.state.partial_manager = aux
                    else:
                        aux.set_device(device)
                    aux.load(partial_model_id)
                    session_manager = PartialModelProxy(
                        app.state.manager, aux, partial_model_id
                    )
                session = StatefulStreamingSession(
                    session_manager,
                    model_id,
                    app.state.manager.tokenizer(),
                    sample_rate=sample_rate,
                    chunk_ms=chunk_ms,
                    current_s=current_s,
                    left_s=left_s,
                    right_s=right_s,
                    vad=vad,
                    vad_threshold=vad_threshold,
                    partial_mode=partial_mode,
                    expect_sequence=seq_header,
                    rescore_lm_path=rescore_lm or None,
                    rescore_neural_lm_path=rescore_neural_lm or None,
                    rescore_alpha=rescore_alpha,
                    rescore_beta=rescore_beta,
                )
                mode = "stateful-bounded-context"
                note = (
                    "Stateful bounded-context approximation: persistent CTC state, "
                    "non-overlapping current segments, full Conformer over left/current/right "
                    "context. Exact KV-cache equivalence is not claimed. The final "
                    "transcript is refined by one offline full-utterance pass "
                    "(two-pass finalize); optional LM rescoring when configured."
                )
                config = {
                    "chunk_ms": chunk_ms, "current_s": current_s,
                    "left_s": left_s, "right_s": right_s,
                    "sample_rate": sample_rate, "mode": mode,
                    "rescore_lm": rescore_lm or None,
                    "rescore_neural_lm": rescore_neural_lm or None,
                    "auto_segment": auto_segment,
                    "vad": session.vad_name,
                    "vad_requested": session.vad_requested,
                    "vad_fallback": session.vad_fallback,
                    "partial_mode": session.partial_mode,
                    "partial_model": partial_model_id or None,
                }
            else:
                session = StreamingSession(
                    app.state.manager,
                    model_id,
                    sample_rate=sample_rate,
                    chunk_ms=chunk_ms,
                    window_s=window_s,
                    overlap_s=overlap_s,
                )
                mode = "chunked-overlap"
                note = (
                    "Legacy chunked approximation: full encoder per overlapping window. "
                    "Final text is a full-utterance refinement."
                )
                config = {
                    "chunk_ms": chunk_ms, "window_s": window_s,
                    "overlap_s": overlap_s, "sample_rate": sample_rate, "mode": mode,
                }
            await websocket.send_json({
                "type": "ready",
                "model": model_meta,
                "load": load_info,
                "config": config,
                "note": note,
            })
            while True:
                idle = hardening.ws_idle_timeout()
                try:
                    if idle:
                        message = await asyncio.wait_for(websocket.receive(), timeout=idle)
                    else:
                        message = await websocket.receive()
                except asyncio.TimeoutError:
                    hardening.STREAM_ERRORS.labels(kind="idle_timeout").inc()
                    await websocket.send_json({
                        "type": "error",
                        "message": f"idle timeout after {idle:.0f}s",
                    })
                    break
                if message.get("type") == "websocket.disconnect":
                    break
                if "bytes" in message and message["bytes"] is not None:
                    payload_bytes = message["bytes"]
                    if len(payload_bytes) > hardening.max_ws_bytes():
                        raise StreamingProtocolError(
                            f"audio frame exceeds {hardening.max_ws_bytes()} bytes"
                        )
                    sequence = None
                    if streaming_version == "stateful" and seq_header:
                        if len(payload_bytes) < 4:
                            raise StreamingProtocolError(
                                "Audio frame is missing its 4-byte sequence header."
                            )
                        sequence = int.from_bytes(payload_bytes[:4], "little")
                        payload_bytes = payload_bytes[4:]
                    events = await asyncio.to_thread(
                        session.append_pcm, payload_bytes, sequence
                    ) if streaming_version == "stateful" else await asyncio.to_thread(
                        session.append_pcm, payload_bytes
                    )
                    for event in events:
                        await websocket.send_json(event)
                    if auto_segment and streaming_version == "stateful" and any(
                        event.get("type") == "eou" for event in events
                    ):
                        _t = time.perf_counter()
                        final = await asyncio.to_thread(session.finalize, reference)
                        hardening.FINALIZE_SECONDS.observe(time.perf_counter() - _t)
                        final["auto_segment"] = True
                        await websocket.send_json(final)
                        session.reset()
                        await websocket.send_json({"type": "segment_reset"})
                elif "text" in message and message["text"] is not None:
                    try:
                        payload = json.loads(message["text"])
                    except json.JSONDecodeError:
                        await websocket.send_json({"type": "error",
                                                   "message": "Invalid JSON control message."})
                        continue
                    kind = payload.get("type")
                    if kind == "start":
                        reference = payload.get("reference", reference)
                    elif kind == "reference":
                        reference = payload.get("text", "")
                    elif kind == "reset":
                        session.reset()
                        reference = ""
                        await websocket.send_json({"type": "reset"})
                    elif kind == "stop":
                        reference = payload.get("reference", reference)
                        _t = time.perf_counter()
                        final = await asyncio.to_thread(session.finalize, reference)
                        hardening.FINALIZE_SECONDS.observe(time.perf_counter() - _t)
                        await websocket.send_json(final)
                        break
                    elif kind == "ping":
                        await websocket.send_json({"type": "pong"})
            await websocket.close()
        except WebSocketDisconnect:
            return
        except (ServingError, StreamingProtocolError) as exc:
            hardening.STREAM_ERRORS.labels(kind=type(exc).__name__).inc()
            logger.warning("WebSocket error: model_id=%s error=%s", model_id, exc)
            try:
                await websocket.send_json({"type": "error", "message": str(exc)})
                await websocket.close()
            except Exception:  # noqa: BLE001
                return
        except Exception as exc:  # noqa: BLE001
            hardening.STREAM_ERRORS.labels(kind=type(exc).__name__).inc()
            logger.exception("WebSocket session failed: model_id=%s", model_id)
            try:
                await websocket.send_json({
                    "type": "error",
                    "message": f"Streaming session failed: {exc}",
                })
                await websocket.close()
            except Exception:  # noqa: BLE001
                return
        finally:
            app.state.active_streams = max(0, app.state.active_streams - 1)
            _sync_active_streams(app)
            hardening.STREAM_DURATION.observe(time.perf_counter() - _ws_started)

    return app


app = create_app()
