"""Unit tests for the energy / Silero VAD backends and EOU integration."""

from __future__ import annotations

import numpy as np
import pytest

from onebit_asr.serving.stateful_streaming import StatefulStreamingSession
from onebit_asr.serving.vad import EnergyVad, SileroVad, build_vad


class Tok:
    def get_vocab(self):
        return {"<pad>": 0, "A": 1, "|": 4}


class FakeManager:
    def feature_frame_index(self, samples):
        return max(0, int(samples) // 320)

    def logits_array(self, audio, model_id, sample_rate=16000, position_offset=0):
        frames = max(1, len(audio) // 320)
        logits = np.full((frames, 5), -10.0, dtype=np.float32)
        logits[0, 1] = 10.0
        logits[-1, 4] = 10.0
        return {"logits": logits, "latency_s": 0.01,
                "audio_duration_s": len(audio) / 16000, "device": "cpu"}


def test_energy_vad_threshold():
    vad = EnergyVad(speech_rms=0.01)
    assert not vad.is_speech(np.zeros(512, dtype=np.float32))
    assert vad.is_speech(np.full(512, 0.05, dtype=np.float32))
    assert vad.last_probability == 1.0


def test_build_vad_auto_falls_back_to_energy(monkeypatch):
    import onebit_asr.serving.vad as vad_mod
    monkeypatch.setattr(vad_mod, "SileroVad", lambda **_: (_ for _ in ()).throw(RuntimeError("no silero")))
    vad, name, reason = build_vad("auto")
    assert name == "energy" and isinstance(vad, EnergyVad) and "no silero" in reason
    with pytest.raises(ValueError):
        build_vad("bogus")


def test_silero_vad_scores_silence_low():
    pytest.importorskip("silero_vad")
    try:
        vad = SileroVad(threshold=0.5)
    except RuntimeError as exc:
        pytest.skip(f"silero backend unavailable in this environment: {exc}")
    assert vad.backend in {"jit", "onnx"}
    prob = vad.probability(np.zeros(5120, dtype=np.float32))
    assert 0.0 <= prob < 0.5
    assert not vad.is_speech(np.zeros(5120, dtype=np.float32))
    vad.reset()
    assert vad._remainder.size == 0


def test_silero_vad_onnx_backend_when_available():
    pytest.importorskip("silero_vad")
    pytest.importorskip("onnxruntime")
    vad = SileroVad(threshold=0.5, backend="onnx")
    assert vad.backend == "onnx"
    assert not vad.is_speech(np.zeros(5120, dtype=np.float32))


def test_stateful_energy_eou_has_vad_metadata():
    session = StatefulStreamingSession(
        FakeManager(), "fake", Tok(), current_s=0.2, left_s=0.0, right_s=0.0,
        eou_silence_s=0.4, vad="energy",
    )
    speech = (np.full(int(16000 * 0.2), 0.05, dtype="<f4")).tobytes()
    silence = np.zeros(int(16000 * 0.2), dtype="<f4").tobytes()
    events = session.append_pcm(speech, sequence=0)
    events += session.append_pcm(silence, sequence=1)
    events += session.append_pcm(silence, sequence=2)
    eou = [e for e in events if e["type"] == "eou"]
    assert len(eou) == 1
    assert eou[0]["vad"] == "energy"
    assert session.vad_name == "energy"


def test_stateful_silero_auto_available():
    pytest.importorskip("silero_vad")
    session = StatefulStreamingSession(
        FakeManager(), "fake", Tok(), current_s=0.2, left_s=0.0, right_s=0.0,
        vad="auto",
    )
    assert session.vad_name in {"silero", "energy"}
    if session.vad_name == "energy":
        assert session.vad_fallback  # graceful fallback when the backend cannot load
    silence = np.zeros(int(16000 * 0.2), dtype="<f4").tobytes()
    for seq in range(3):
        events = session.append_pcm(silence, sequence=seq)
    assert not any(e["type"] == "eou" for e in events)  # no speech seen yet
    session.reset()
    assert session.vad_name in {"silero", "energy"}


def test_silero_vad_auto_falls_back_to_onnx(monkeypatch):
    pytest.importorskip("silero_vad")
    pytest.importorskip("onnxruntime")
    import silero_vad

    real_load = silero_vad.load_silero_vad

    def fake_load(onnx=False, **kwargs):
        if not onnx:
            raise AttributeError("module 'torch.jit' has no attribute 'load'")
        return real_load(onnx=True, **kwargs)

    monkeypatch.setattr(silero_vad, "load_silero_vad", fake_load)
    vad = SileroVad(threshold=0.5)
    assert vad.backend == "onnx"
    assert not vad.is_speech(np.zeros(5120, dtype=np.float32))
