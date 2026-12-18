"""Tests for serving hardening: API key auth, metrics, limits."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from onebit_asr.serving import hardening
from onebit_asr.serving.api import create_app


class _FakeManager:
    def status(self):
        return {"loaded_model_id": None, "models": []}

    def available_models(self):
        return []


def test_authorized_matrix(monkeypatch):
    monkeypatch.delenv("ONEBIT_API_KEY", raising=False)
    assert hardening.authorized("/api/models", None) is True
    monkeypatch.setenv("ONEBIT_API_KEY", "secret")
    assert hardening.authorized("/api/models", None) is False
    assert hardening.authorized("/api/models", "wrong") is False
    assert hardening.authorized("/api/models", "secret") is True
    assert hardening.authorized("/api/health", None) is True
    assert hardening.authorized("/api/version", None) is True
    assert hardening.authorized("/metrics", None) is True
    assert hardening.authorized("/static/app.js", None) is True


def test_env_parsing(monkeypatch):
    monkeypatch.setenv("ONEBIT_MAX_STREAMS", "3")
    monkeypatch.setenv("ONEBIT_WS_IDLE_TIMEOUT", "12.5")
    monkeypatch.setenv("ONEBIT_MAX_WS_BYTES", "65536")
    assert hardening.max_streams() == 3
    assert hardening.ws_idle_timeout() == 12.5
    assert hardening.max_ws_bytes() == 65536
    monkeypatch.setenv("ONEBIT_MAX_STREAMS", "bad")
    monkeypatch.setenv("ONEBIT_WS_IDLE_TIMEOUT", "bad")
    assert hardening.max_streams() == 8
    assert hardening.ws_idle_timeout() == 300.0


def test_http_auth_and_metrics(tmp_path, monkeypatch):
    monkeypatch.setenv("ONEBIT_API_KEY", "secret")
    app = create_app(_FakeManager())
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/models").status_code == 401
        assert client.get("/api/models", headers={"X-API-Key": "secret"}).status_code == 200
        assert client.get("/api/models?api_key=secret").status_code == 200
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "onebit_http_requests_total" in metrics.text
        assert "onebit_active_streams" in metrics.text


def test_ws_rejects_bad_key(monkeypatch):
    monkeypatch.setenv("ONEBIT_API_KEY", "secret")
    app = create_app(_FakeManager())
    with TestClient(app) as client:
        try:
            with client.websocket_connect("/ws/stream?model_id=ffn2bit") as ws:
                ws.receive_json()
        except Exception as exc:  # noqa: BLE001 - WebSocketDisconnect or closed
            assert "4401" in str(exc) or exc.__class__.__name__ == "WebSocketDisconnect"


def test_user_app_page_served_and_open(monkeypatch):
    monkeypatch.setenv("ONEBIT_API_KEY", "secret")
    app = create_app(_FakeManager())
    with TestClient(app) as client:
        page = client.get("/app")
        assert page.status_code == 200
        assert "One-Bit ASR" in page.text
        assert "/static/audio-worklet.js" in page.text
        assert "ws/stream" in page.text


def test_user_app_exposes_partial_mode_and_vad():
    html = (Path(__file__).resolve().parents[1] / "frontend" / "user.html").read_text()
    assert 'id="partial_mode"' not in html  # sent via WebSocket query
    assert 'partial_mode' in html and '"full"' in html
    assert 'id="vad"' in html and 'value="silero"' in html
    assert 'id="accuratePartials"' in html
