import numpy as np
import pytest
import torch

from onebit_asr.serving.stateful_streaming import (
    StatefulStreamingSession,
    StreamingProtocolError,
)


class Tok:
    def get_vocab(self):
        return {"<pad>": 0, "A": 1, "|": 4}


class FakeManager:
    def __init__(self):
        self.calls = 0

    def feature_frame_index(self, samples):
        return max(0, int(samples) // 320)

    def feat_frames(self, samples):
        return max(0, int(round(samples / 320)))

    def logits_array(self, audio, model_id, sample_rate=16000, position_offset=0):
        self.calls += 1
        frames = max(1, len(audio) // 320)
        logits = np.full((frames, 5), -10.0, dtype=np.float32)
        logits[0, 1] = 10.0
        logits[-1, 4] = 10.0
        return {"logits": logits, "latency_s": 0.01,
                "audio_duration_s": len(audio) / 16000, "device": "cpu"}


def pcm(seconds=0.2):
    return np.zeros(int(16000 * seconds), dtype="<f4").tobytes()


def test_stateful_session_tracks_state_and_encoder_calls():
    session = StatefulStreamingSession(
        FakeManager(), "fake", Tok(), current_s=0.2, left_s=0.0, right_s=0.0
    )
    session.append_pcm(pcm(), sequence=0)
    session.append_pcm(pcm(), sequence=1)
    final = session.finalize("a")
    assert final["type"] == "final"
    assert final["text"] == "a a"
    assert final["encoder_calls"] >= 2
    assert final["encoder_recompute_ratio"] == 1.0
    assert final["sequence_errors"] == 0


def test_stateful_sequence_gap_is_rejected_and_reported():
    session = StatefulStreamingSession(
        FakeManager(), "fake", Tok(), current_s=0.2, left_s=0.0, right_s=0.0
    )
    with pytest.raises(StreamingProtocolError, match="Expected audio chunk 0"):
        session.append_pcm(pcm(), sequence=1)
    assert session.sequence_errors == 1


def test_stateful_reset_and_independent_sessions():
    manager = FakeManager()
    a = StatefulStreamingSession(manager, "a", Tok(), current_s=0.2, left_s=0, right_s=0)
    b = StatefulStreamingSession(manager, "b", Tok(), current_s=0.2, left_s=0, right_s=0)
    a.append_pcm(pcm(), sequence=0)
    a.finalize("a")
    assert a.decoder.snapshot()["text"]
    assert b.decoder.snapshot()["text"] == ""
    a.reset()
    assert a.decoder.snapshot()["text"] == ""
    assert a.expected_sequence == 0


def test_stateful_silence_and_empty_payload():
    from onebit_asr.serving.audio import AudioValidationError
    session = StatefulStreamingSession(
        FakeManager(), "fake", Tok(), current_s=0.2, left_s=0.2, right_s=0.0
    )
    with pytest.raises(AudioValidationError):
        session.append_pcm(b"", sequence=0)
    session = StatefulStreamingSession(
        FakeManager(), "fake", Tok(), current_s=0.2, left_s=0.2, right_s=0.0
    )
    events = session.append_pcm(pcm(0.4), sequence=0)
    assert isinstance(events, list)
    final = session.finalize("")
    assert final["type"] == "final"


def test_stateful_variable_chunk_sizes_are_sequence_safe():
    session = StatefulStreamingSession(
        FakeManager(), "fake", Tok(), current_s=0.2, left_s=0.0, right_s=0.0
    )
    sizes = [0.04, 0.2, 0.11, 0.33, 0.2]
    for sequence, seconds in enumerate(sizes):
        session.append_pcm(pcm(seconds), sequence=sequence)
    final = session.finalize("")
    assert final["sequence_errors"] == 0
    assert final["chunks_received"] == len(sizes)


def test_stateful_long_session_keeps_audio_buffer_bounded():
    manager = FakeManager()
    session = StatefulStreamingSession(
        manager, "fake", Tok(), current_s=0.2, left_s=0.2, right_s=0.0
    )
    for sequence in range(40):
        session.append_pcm(pcm(0.2), sequence=sequence)
    assert len(session.audio) <= session.left_samples + session.current_samples + 3200
    final = session.finalize("")
    assert final["sequence_errors"] == 0
    assert final["chunks_received"] == 40


class FakeManagerWithModel(FakeManager):
    def __init__(self):
        super().__init__()
        self.model = object()
        self.processor = object()
        self.device = "cpu"


def test_finalize_uses_offline_refinement(monkeypatch):
    import onebit_asr.serving.stateful_streaming as mod

    monkeypatch.setattr(mod, "greedy_full_utterance", lambda *a, **k: "REFINED TEXT")
    session = StatefulStreamingSession(
        FakeManagerWithModel(), "fake", Tok(), current_s=0.2, left_s=0.0, right_s=0.0
    )
    session.append_pcm(pcm(), sequence=0)
    final = session.finalize("ref")
    assert final["final_text"] == "refined text"
    assert final["refined_text"] == "refined text"
    assert final["streaming_text"] == "a"
    assert final["final_text_source"] == "offline_refined"
    assert final["metrics"]["wer"] is not None
    assert final["streaming_metrics"]["wer"] is not None


def test_refinement_failure_falls_back_to_incremental(monkeypatch):
    import onebit_asr.serving.stateful_streaming as mod

    def boom(*args, **kwargs):
        raise RuntimeError("offline decode failed")

    monkeypatch.setattr(mod, "greedy_full_utterance", boom)
    session = StatefulStreamingSession(
        FakeManagerWithModel(), "fake", Tok(), current_s=0.2, left_s=0.0, right_s=0.0
    )
    session.append_pcm(pcm(), sequence=0)
    final = session.finalize("ref")
    assert final["final_text"] == final["streaming_text"]
    assert final["refined_text"] == ""
    assert final["final_text_source"] == "incremental"


class _Out:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class FakeRescoreModel:
    def eval(self):
        return self

    def __call__(self, values):
        return _Out(logits=torch.zeros(1, 2, 5))


class FakeRescoreProcessor:
    def __call__(self, audio, sampling_rate=16000, return_tensors="pt", padding=True):
        return _Out(input_values=torch.zeros(1, 4))


class FakeRescoreTokenizer:
    def decode(self, ids, skip_special_tokens=True, group_tokens=False):
        return "".join({1: "A", 4: " "}.get(int(i), "") for i in ids)


class FakeRescoreLM:
    def logprob(self, words):
        return -50.0 if len(words) > 1 else 0.0


def test_finalize_rescore_picks_lm_best_candidate(monkeypatch):
    import onebit_asr.serving.stateful_streaming as mod

    monkeypatch.setattr(mod, "load_lm", lambda path: FakeRescoreLM())
    monkeypatch.setattr(
        mod, "prefix_beam_search",
        lambda logits, beam_width=50, nbest=25: [(-0.1, [1, 4, 1]), (-0.2, [1])],
    )
    manager = FakeManagerWithModel()
    manager.model = FakeRescoreModel()
    manager.processor = FakeRescoreProcessor()
    manager.tokenizer = lambda: FakeRescoreTokenizer()
    session = StatefulStreamingSession(
        manager, "fake", Tok(), current_s=0.2, left_s=0.0, right_s=0.0,
        rescore_lm_path="unused.json",
    )
    session.append_pcm(pcm(), sequence=0)
    final = session.finalize("ref")
    assert final["final_text"] == "a"
    assert final["refined_text"] == "a"
    assert final["final_text_source"] == "offline_refined"


def test_stateful_full_partial_mode_encodes_prefix_and_keeps_final():
    class RecordingManager(FakeManager):
        def __init__(self):
            super().__init__()
            self.window_samples = []

        def logits_array(self, audio, model_id, sample_rate=16000, position_offset=0):
            self.window_samples.append((len(audio), position_offset))
            return super().logits_array(audio, model_id, sample_rate, position_offset)

    inc_mgr = RecordingManager()
    full_mgr = RecordingManager()
    inc = StatefulStreamingSession(
        inc_mgr, "fake", Tok(), current_s=0.2, left_s=0.0, right_s=0.0,
        partial_mode="incremental",
    )
    full = StatefulStreamingSession(
        full_mgr, "fake", Tok(), current_s=0.2, left_s=0.0, right_s=0.0,
        partial_mode="full",
    )
    n_samples = int(16000 * 0.6)
    payload = np.zeros(n_samples, dtype="<f4").tobytes()
    inc.append_pcm(payload, sequence=0)
    full_events = full.append_pcm(payload, sequence=0)
    assert any(e["type"] == "partial" for e in full_events)
    # Full mode encodes the whole prefix for every segment.
    assert len(full_mgr.window_samples) >= 2
    sizes = [samples for samples, _ in full_mgr.window_samples]
    assert sizes == sorted(sizes) and sizes[-1] == n_samples
    assert all(offset == 0 for _, offset in full_mgr.window_samples)
    assert inc_mgr.window_samples[1][0] < n_samples
    assert inc_mgr.window_samples[1][1] > 0
    final = full.finalize("a")
    assert final["type"] == "final" and final["partial_mode"] == "full"
    assert full.partial_mode == "full"
    with pytest.raises(ValueError):
        StatefulStreamingSession(FakeManager(), "fake", Tok(), partial_mode="nope")


class FakeBatchRescoreLM:
    def score_batch(self, sequences):
        return [-50.0 if len(words) > 1 else 0.0 for words in sequences]


def test_finalize_rescore_supports_neural_lm_checkpoint(monkeypatch, tmp_path):
    import onebit_asr.serving.stateful_streaming as mod

    from types import SimpleNamespace

    monkeypatch.setattr(
        mod, "NeuralWordLM",
        SimpleNamespace(load=lambda path, device="cpu": FakeBatchRescoreLM()),
    )
    monkeypatch.setattr(
        mod, "prefix_beam_search",
        lambda logits, beam_width=50, nbest=25: [(-0.1, [1, 4, 1]), (-0.2, [1])],
    )
    manager = FakeManagerWithModel()
    manager.model = FakeRescoreModel()
    manager.processor = FakeRescoreProcessor()
    manager.tokenizer = lambda: FakeRescoreTokenizer()
    ckpt = tmp_path / "lm.pt"
    ckpt.write_bytes(b"placeholder")
    session = StatefulStreamingSession(
        manager, "fake", Tok(), current_s=0.2, left_s=0.0, right_s=0.0,
        rescore_neural_lm_path=str(ckpt),
    )
    session.append_pcm(pcm(), sequence=0)
    final = session.finalize("ref")
    assert final["final_text"] == "a"
    assert final["final_text_source"] == "offline_refined"
