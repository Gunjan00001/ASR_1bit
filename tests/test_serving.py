from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from onebit_asr.serving.api import _default_model_id, create_app
from onebit_asr.serving.audio import (
    AudioValidationError,
    prepare_audio_file,
    prepare_pcm_f32,
)
from onebit_asr.serving.metrics import compute_reference_metrics
from onebit_asr.serving.streaming import StablePrefix


def _write_audio(path: Path, seconds: float = 1.0, sr: int = 16000) -> None:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    audio = 0.2 * np.sin(2 * np.pi * 440 * t)
    sf.write(path, audio, sr, subtype="PCM_16")


def test_prepare_wav_and_flac(tmp_path):
    for suffix in (".wav", ".flac"):
        path = tmp_path / f"tone{suffix}"
        _write_audio(path)
        prepared = prepare_audio_file(path)
        assert prepared["sample_rate"] == 16000
        assert abs(prepared["duration_s"] - 1.0) < 0.01
        assert prepared["channels"] == 1


def test_prepare_resamples_and_mono(tmp_path):
    path = tmp_path / "tone48.wav"
    t = np.arange(48000, dtype=np.float32) / 48000
    stereo = np.stack([0.1 * np.sin(2 * np.pi * 220 * t)] * 2, axis=1)
    sf.write(path, stereo, 48000, subtype="PCM_16")
    prepared = prepare_audio_file(path)
    assert prepared["original_sample_rate"] == 48000
    assert prepared["sample_rate"] == 16000
    assert prepared["channels"] == 2
    assert abs(prepared["duration_s"] - 1.0) < 0.02


def test_decode_falls_back_to_torchcodec(tmp_path, monkeypatch):
    path = tmp_path / "tone.wav"
    _write_audio(path)

    def fail_soundfile(*args, **kwargs):
        raise RuntimeError("Format not recognised.")

    import onebit_asr.serving.audio as audio_mod
    monkeypatch.setattr(audio_mod.sf, "read", fail_soundfile)
    prepared = prepare_audio_file(path)
    assert prepared["sample_rate"] == 16000
    assert abs(prepared["duration_s"] - 1.0) < 0.01


def test_invalid_audio_rejected(tmp_path):
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    for path in (empty, tmp_path / "missing.wav"):
        try:
            prepare_audio_file(path)
        except AudioValidationError:
            pass
        else:
            raise AssertionError("invalid audio should be rejected")


def test_short_audio_rejected(tmp_path):
    path = tmp_path / "short.wav"
    _write_audio(path, seconds=0.05)
    try:
        prepare_audio_file(path)
    except AudioValidationError as exc:
        assert "too short" in str(exc)
    else:
        raise AssertionError("short audio should be rejected")


def test_pcm_roundtrip_and_resample():
    pcm = (np.sin(np.linspace(0, 2 * np.pi, 3200)) * 1000).astype("<f4").tobytes()
    out = prepare_pcm_f32(pcm, 16000)
    assert len(out) == 3200
    resampled = prepare_pcm_f32(pcm, 32000)
    assert len(resampled) == 1600


def test_reference_metrics_and_normalization():
    result = compute_reference_metrics("Hello, world!", "hello word")
    assert result is not None
    assert result["wer"] == 0.5
    assert result["substitutions"] == 1
    assert result["deletions"] == 0
    assert result["insertions"] == 0


def test_stable_prefix_commits_only_stable_words():
    tracker = StablePrefix(holdback_words=1)
    assert tracker.update("hello world") == ("", "hello world", [])
    committed, partial, segment = tracker.update("hello world again")
    assert committed == "hello"
    assert partial == "world again"
    assert segment == ["hello"]
    committed, partial, segment = tracker.update("hello world again")
    assert committed == "hello world"
    assert partial == "again"
    assert segment == ["world"]


class FakeManager:
    def status(self):
        return {"loaded_model_id": "fake", "device": "cpu",
                "cuda_available": False, "models": []}

    def available_models(self):
        return [{"id": "fake", "display_name": "Fake", "kind": "packed",
                 "artifact_available": True, "artifact_bytes": 10,
                 "quantization": None, "limitations": []}]

    def public_metadata(self, model_id):
        return self.available_models()[0]

    def set_device(self, device):
        return "cpu"

    def load(self, model_id):
        return {"model_id": model_id, "cached": False, "load_time_s": 0.1,
                "device": "cpu", "n_packed_layers": 0, "bits": 2}

    def transcribe_array(self, audio, model_id, sample_rate=16000):
        duration = len(audio) / 16000
        return {"model_id": model_id, "transcript": "hello world",
                "audio_duration_s": duration, "latency_s": 0.01,
                "rtf": 0.01 / duration if duration else None,
                "device": "cpu", "artifact_bytes": 10, "quantization": None}


def test_api_and_websocket_stream():
    app = create_app(FakeManager())
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/models").status_code == 200
        metrics = client.post("/api/metrics", json={
            "reference": "hello world", "hypothesis": "hello word"
        })
        assert metrics.status_code == 200
        assert metrics.json()["wer"] == 0.5
        with client.websocket_connect(
            "/ws/stream?model_id=fake&streaming_version=chunked&window_s=0.2&overlap_s=0.05"
        ) as ws:
            assert ws.receive_json()["type"] == "status"
            assert ws.receive_json()["type"] == "ready"
            pcm = np.zeros(int(16000 * 0.32), dtype="<f4").tobytes()
            ws.send_bytes(pcm)
            partial_seen = False
            for _ in range(8):
                event = ws.receive_json()
                if event["type"] == "partial":
                    partial_seen = True
                    break
            assert partial_seen
            ws.send_json({"type": "stop", "reference": "hello world"})
            final_seen = False
            for _ in range(8):
                event = ws.receive_json()
                if event["type"] == "final":
                    final_seen = True
                    assert event["text"] == "hello world"
                    assert event["metrics"]["wer"] == 0.0
                    break
            assert final_seen


class FakeStatefulManager(FakeManager):
    class Tok:
        def get_vocab(self):
            return {"<pad>": 0, "A": 1, "|": 4}

    def tokenizer(self):
        return self.Tok()

    def feature_frame_index(self, samples):
        return max(0, int(samples) // 320)

    def feat_frames(self, samples):
        return max(0, round(samples / 320))

    def logits_array(self, audio, model_id, sample_rate=16000, position_offset=0):
        import numpy as np
        frames = max(1, len(audio) // 320)
        logits = np.full((frames, 5), -10.0, dtype=np.float32)
        logits[0, 1] = 10.0
        logits[-1, 4] = 10.0
        return {"model_id": model_id, "logits": logits, "latency_s": 0.01,
                "audio_duration_s": len(audio) / 16000, "device": "cpu"}


def test_stateful_websocket_sequence_and_final():
    app = create_app(FakeStatefulManager())
    with TestClient(app) as client, client.websocket_connect(
        "/ws/stream?model_id=fake&streaming_version=stateful&seq_header=1"
        "&current_s=0.2&left_s=0&right_s=0&vad=energy&partial_mode=full"
    ) as ws:
        assert ws.receive_json()["type"] == "status"
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        assert ready["config"]["mode"] == "stateful-bounded-context"
        assert ready["config"]["vad"] == "energy"
        assert ready["config"]["partial_mode"] == "full"
        pcm = np.zeros(int(16000 * 0.2), dtype="<f4").tobytes()
        ws.send_bytes((0).to_bytes(4, "little") + pcm)
        seen = False
        for _ in range(8):
            event = ws.receive_json()
            if event["type"] == "partial":
                seen = True
                break
        assert seen
        ws.send_json({"type": "stop", "reference": "a"})
        for _ in range(8):
            event = ws.receive_json()
            if event["type"] == "final":
                assert event["mode"] == "stateful-bounded-context"
                assert event["metrics"]["wer"] == 0.0
                break
        else:
            raise AssertionError("stateful stream did not finalize")


def test_version_endpoint():
    app = create_app(FakeManager())
    with TestClient(app) as client:
        response = client.get("/api/version")
        assert response.status_code == 200
        payload = response.json()
        assert payload["name"] == "onebit-asr"
        assert payload["two_pass_finalize"] is True
        assert payload["current_s_default"] == 1.0
        assert payload["left_s_default"] == 0.4
        assert payload["right_s_default"] == 0.16
        assert payload["default_model"] == "fake"
        assert payload["cache_weights_default"] is True
        assert "models" in payload


def _write_m4a(path: Path, seconds: float = 1.0) -> None:
    """Create a real AAC/M4A file (48 kHz stereo) via PyAV."""
    import av

    wav_path = path.with_suffix(".wav")
    t = np.arange(int(seconds * 48000), dtype=np.float32) / 48000
    stereo = np.stack([0.2 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1)
    sf.write(wav_path, stereo, 48000, subtype="PCM_16")
    with av.open(str(wav_path)) as source, av.open(str(path), mode="w", format="ipod") as out:
        stream = out.add_stream("aac", rate=48000)
        stream.layout = "stereo"
        for frame in source.decode(audio=0):
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    wav_path.unlink()


def test_prepare_m4a_aac_path_and_upload_bytes(tmp_path):
    import pytest

    pytest.importorskip("av")
    path = tmp_path / "Recorder.m4a"
    _write_m4a(path, seconds=1.0)
    for source in (path, path.read_bytes()):
        prepared = prepare_audio_file(source)
        assert prepared["sample_rate"] == 16000
        assert prepared["original_sample_rate"] == 48000
        assert prepared["channels"] == 2
        assert abs(prepared["duration_s"] - 1.0) < 0.05
        assert np.isfinite(prepared["audio"]).all()


def test_pyav_used_when_torchcodec_missing(tmp_path, monkeypatch):
    import onebit_asr.serving.audio as audio_mod

    path = tmp_path / "phone.m4a"
    _write_m4a(path, seconds=1.0)

    def no_torchcodec(*args, **kwargs):
        raise ImportError("torchcodec unavailable")

    monkeypatch.setattr(audio_mod, "_decode_torchcodec", no_torchcodec)
    prepared = prepare_audio_file(path)
    assert prepared["sample_rate"] == 16000
    assert abs(prepared["duration_s"] - 1.0) < 0.05


def _encode_media(source_wav: Path, dest: Path, fmt: str, codec: str) -> None:
    """Transcode a WAV fixture to another container/codec with PyAV."""
    import av

    with av.open(str(source_wav)) as source, av.open(
        str(dest), mode="w", format=fmt
    ) as out:
        stream = out.add_stream(codec, rate=48000)
        stream.layout = "stereo"
        for frame in source.decode(audio=0):
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def test_prepare_common_upload_formats(tmp_path):
    """Soundfile fast paths plus PyAV fallbacks decode phone/browser formats."""
    import pytest

    pytest.importorskip("av")

    source = tmp_path / "source.wav"
    # 48 kHz stereo fixture matching real phone/browser recordings.
    t = np.arange(24000, dtype=np.float32) / 48000
    stereo = np.stack([0.2 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1)
    sf.write(source, stereo, 48000, subtype="PCM_16")

    cases = [
        ("m4a", "ipod", "aac", True),
        ("mp4", "mp4", "alac", True),
        ("3gp", "3gp", "aac", True),
        ("webm", "webm", "libopus", True),
        ("mp3", "mp3", "libmp3lame", False),
        ("flac", "flac", "flac", False),
        ("ogg", "ogg", "libopus", False),
        ("opus", "opus", "libopus", False),
    ]
    tested = 0
    for suffix, fmt, codec, compressed in cases:
        dest = tmp_path / f"sample.{suffix}"
        try:
            _encode_media(source, dest, fmt, codec)
        except Exception as exc:  # noqa: BLE001 - codec may be absent in local wheel
            if compressed:
                pytest.skip(f"PyAV cannot encode {suffix}/{codec}: {exc}")
            continue
        for upload in (dest, dest.read_bytes()):
            prepared = prepare_audio_file(upload)
            assert prepared["sample_rate"] == 16000
            assert prepared["original_sample_rate"] == 48000
            assert prepared["channels"] == 2
            assert abs(prepared["duration_s"] - 0.5) < 0.08
            assert np.isfinite(prepared["audio"]).all()
            assert 0.05 < prepared["rms"] < 0.3
        tested += 1
    assert tested >= 4


def test_pyav_direct_packed_stereo_and_unsigned(tmp_path):
    import pytest

    pytest.importorskip("av")
    import onebit_asr.serving.audio as audio_mod

    t = np.arange(2400, dtype=np.float32) / 48000
    stereo = np.stack([0.2 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1)
    for subtype, expected_peak in (("PCM_16", 0.2), ("PCM_U8", 0.2)):
        path = tmp_path / f"{subtype}.wav"
        sf.write(path, stereo, 48000, subtype=subtype)
        for source in (str(path), path):
            audio, sr = audio_mod._decode_pyav(source)
            assert sr == 48000
            assert audio.shape == (2400, 2)
            assert abs(float(np.abs(audio).max()) - expected_peak) < 0.02
            assert abs(float(audio.mean())) < 0.01


def test_http_streaming_fallback_start_chunk_stop():
    """HTTP-only tunnel/proxy fallback mirrors the stateful WebSocket flow."""
    app = create_app(FakeStatefulManager())
    with TestClient(app) as client:
        started = client.post(
            "/api/stream/start?model_id=fake&streaming_version=stateful"
            "&chunk_ms=200&current_s=0.2&left_s=0&right_s=0"
            "&vad=energy&partial_mode=full"
        )
        assert started.status_code == 200
        ready = started.json()
        assert ready["type"] == "ready"
        assert ready["config"]["mode"] == "stateful-bounded-context"
        assert ready["config"]["transport"] == "http"
        sid = ready["session_id"]

        pcm = np.zeros(int(16000 * 0.2), dtype="<f4").tobytes()
        first = client.post(f"/api/stream/chunk?session_id={sid}&seq=0", content=pcm)
        assert first.status_code == 200
        events = first.json()["events"]
        assert any(event["type"] == "partial" for event in events)

        # Wrong sequence is rejected with a clear error.
        bad_seq = client.post(f"/api/stream/chunk?session_id={sid}&seq=9", content=pcm)
        assert bad_seq.status_code == 400
        assert "Expected audio chunk" in bad_seq.json()["error"]

        stopped = client.post(f"/api/stream/stop?session_id={sid}", json={"reference": "a"})
        assert stopped.status_code == 200
        final = stopped.json()
        assert final["type"] == "final"
        assert final["final_text"] == "a"
        assert final["metrics"]["wer"] == 0.0
        assert final["sequence_errors"] == 1

        # Session is removed after stop and old sessions return a clear 404.
        gone = client.post(f"/api/stream/chunk?session_id={sid}&seq=1", content=pcm)
        assert gone.status_code == 404
        assert "Unknown or expired" in gone.json()["error"]


def test_http_streaming_respects_api_key_and_empty_chunk():
    monkeypatch_key = "test-secret-key"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ONEBIT_API_KEY", monkeypatch_key)
        app = create_app(FakeStatefulManager())
        with TestClient(app) as client:
            params = "model_id=fake&chunk_ms=200&current_s=0.2&left_s=0&right_s=0&vad=energy"
            assert client.post(f"/api/stream/start?{params}").status_code == 401
            started = client.post(
                f"/api/stream/start?{params}", headers={"X-API-Key": monkeypatch_key}
            )
            assert started.status_code == 200
            sid = started.json()["session_id"]
            assert client.post(
                f"/api/stream/chunk?session_id={sid}&seq=0", content=b""
            ).status_code == 401
            empty = client.post(
                f"/api/stream/chunk?session_id={sid}&seq=0", content=b"",
                headers={"X-API-Key": monkeypatch_key},
            )
            assert empty.status_code == 400
            stopped = client.post(
                f"/api/stream/stop?session_id={sid}",
                headers={"X-API-Key": monkeypatch_key},
            )
            assert stopped.status_code == 200


def test_default_model_prefers_robust_v3_when_installed():
    class _Models:
        def __init__(self, rows):
            self.rows = rows

        def available_models(self):
            return self.rows

    rows = [
        {"id": "ffn2bit", "artifact_available": True},
        {"id": "ffn2bit_robust_v3", "artifact_available": True},
    ]
    assert _default_model_id(_Models(rows)) == "ffn2bit_robust_v3"
    rows[1]["artifact_available"] = False
    assert _default_model_id(_Models(rows)) == "ffn2bit"
    assert _default_model_id(_Models([{"id": "custom", "artifact_available": True}])) == "custom"
    assert _default_model_id(_Models([{"id": "custom", "artifact_available": False}])) == "ffn2bit"


def test_http_stream_defaults_use_live_robust_config():
    app = create_app(FakeStatefulManager())
    with TestClient(app) as client:
        started = client.post("/api/stream/start")
        assert started.status_code == 200
        ready = started.json()
        assert ready["config"]["mode"] == "stateful-bounded-context"
        assert ready["config"]["current_s"] == 1.0
        assert ready["config"]["left_s"] == 0.4
        assert ready["config"]["right_s"] == 0.16
        sid = ready["session_id"]
        assert client.post(f"/api/stream/stop?session_id={sid}").status_code == 200
