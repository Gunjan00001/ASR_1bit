"""Tests for the Qwen3-ASR backend adapter (Stage 0, T0.3).

The actual models need a GPU and `qwen-asr`; these tests use fakes that mimic
the official wrapper API so the adapter logic (trace extraction, prompt
building, timing) is verified without a GPU.
"""

import types
from typing import ClassVar

import numpy as np
import pytest

from asr1bit.qwen.backends import (
    SAMPLE_RATE,
    StreamTrace,
    TokenizerCodec,
    build_transformers_batch_decode_fn,
    build_transformers_batch_generate_fn,
    build_transformers_decode_fn,
    environment_report,
    load_model,
    stream_transcribe,
    stream_transcribe_official,
    stream_transcribe_portable,
)
from asr1bit.qwen.stream import LSPState


class _FakeProcessor:
    def __init__(self):
        self.tokenizer = _FakeTokenizer()
        self.calls = []

    def __call__(self, text, audio, return_tensors=None, padding=None):
        self.calls.append({"text": text, "audio": audio})
        batch = len(text) if isinstance(text, (list, tuple)) else 1
        return _FakeInputs(7, batch)

    def batch_decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return [" continued"] * int(np.asarray(ids).shape[0])


class _FakeTokenizer:
    eos_token_id = 2

    def encode(self, text):
        return text.split()

    def decode(self, ids):
        return " ".join(ids)


class _FakeInputs:
    def __init__(self, n, batch=1):
        self._n = n
        self._batch = batch

    def to(self, *args, **kwargs):
        return self

    def __getitem__(self, key):
        return self

    def keys(self):
        return ["input_ids"]

    @property
    def shape(self):
        return (self._batch, self._n)


class _FakeInner:
    device = "cpu"
    dtype = "float32"
    emit_eos = True

    def __init__(self):
        self.generate_kwargs = None

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        inputs = kwargs.get("input_ids")
        batch = inputs.shape[0] if inputs is not None else 1
        sequences = np.zeros((batch, 9), dtype=int)
        if self.emit_eos:
            sequences[:, -1] = 2
        return types.SimpleNamespace(sequences=sequences)


class _FakeTransformersModel:
    def __init__(self):
        self.processor = _FakeProcessor()
        self.model = _FakeInner()
        self.max_new_tokens = 32

    def _build_text_prompt(self, context="", force_language=None):
        return "PROMPT"


class _FakeOfficialModel:
    """Mimics the official wrapper: buffers audio and decodes per full chunk."""

    def __init__(self, step_samples):
        self._step = step_samples
        self.calls = 0
        self.finished = 0
        self.init_kwargs = None
        self._chunk_samples = 2 * SAMPLE_RATE
        self._buffer = np.zeros(0, dtype=np.float32)

    def init_streaming_state(self, **kwargs):
        self.init_kwargs = kwargs
        self._chunk_samples = round(kwargs.get("chunk_size_sec", 2.0) * SAMPLE_RATE)
        self._buffer = np.zeros(0, dtype=np.float32)
        return types.SimpleNamespace(text="", language="")

    def streaming_transcribe(self, pcm, state):
        pcm = np.asarray(pcm)
        assert pcm.dtype == np.float32
        self._buffer = np.concatenate([self._buffer, pcm])
        while self._buffer.shape[0] >= self._chunk_samples:
            self._buffer = self._buffer[self._chunk_samples :]
            self.calls += 1
            state.text = f"chunk {self.calls}"
            state.language = "English"
        return state

    def finish_streaming_transcribe(self, state):
        self.finished += 1
        state.text = state.text + " done"
        return state


class TestEnvironmentReport:
    def test_reports_expected_keys(self):
        report = environment_report()
        assert "python" in report
        assert "torch" in report
        assert "vllm" in report
        assert "qwen_asr" in report
        assert "device" in report

    def test_reports_torch_locally(self):
        report = environment_report()
        assert report["torch"] is not None
        assert "cuda_available" in report


class _FakeQwen3ASRModel:
    calls: ClassVar[list] = []

    @classmethod
    def LLM(cls, **kwargs):
        cls.calls.append(kwargs)
        return {"kwargs": kwargs}

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.calls.append({"model_id": model_id, **kwargs})
        return {"kwargs": kwargs}


class TestLoadModel:
    def test_vllm_forwards_memory_config(self, monkeypatch):
        import sys
        import types

        fake = types.ModuleType("qwen_asr")
        fake.Qwen3ASRModel = _FakeQwen3ASRModel
        _FakeQwen3ASRModel.calls = []
        monkeypatch.setitem(sys.modules, "qwen_asr", fake)

        load_model("m", backend="vllm", gpu_memory_utilization=0.9, max_model_len=8192)
        call = _FakeQwen3ASRModel.calls[-1]
        assert call["gpu_memory_utilization"] == 0.9
        assert call["max_model_len"] == 8192
        assert call["max_new_tokens"] == 1024  # offline default, not the streaming 32

    def test_vllm_streaming_max_new_tokens(self, monkeypatch):
        import sys
        import types

        fake = types.ModuleType("qwen_asr")
        fake.Qwen3ASRModel = _FakeQwen3ASRModel
        _FakeQwen3ASRModel.calls = []
        monkeypatch.setitem(sys.modules, "qwen_asr", fake)

        load_model("m", backend="vllm", max_new_tokens=32)
        assert _FakeQwen3ASRModel.calls[-1]["max_new_tokens"] == 32

    def test_transformers_passes_dtype_and_device(self, monkeypatch):
        import sys
        import types

        fake = types.ModuleType("qwen_asr")
        fake.Qwen3ASRModel = _FakeQwen3ASRModel
        _FakeQwen3ASRModel.calls = []
        monkeypatch.setitem(sys.modules, "qwen_asr", fake)

        load_model("m", backend="transformers", dtype="float32", device="cpu")
        call = _FakeQwen3ASRModel.calls[-1]
        assert call["model_id"] == "m"
        assert call["dtype"] == "float32"
        assert call["device_map"] == "cpu"


class TestTokenizerCodec:
    def test_delegates_to_tokenizer(self):
        codec = TokenizerCodec(_FakeTokenizer())
        assert codec.encode("a b c") == ["a", "b", "c"]
        assert codec.decode(["a", "b"]) == "a b"


class TestBuildTransformersDecodeFn:
    def test_returns_continuation_and_passes_prompt_audio(self):
        model = _FakeTransformersModel()
        decode_fn = build_transformers_decode_fn(model, max_new_tokens=5)
        audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
        out = decode_fn("PROMPT", audio)
        assert out == " continued"
        call = model.processor.calls[0]
        assert call["text"] == ["PROMPT"]
        assert np.asarray(call["audio"][0]).shape[0] == SAMPLE_RATE
        assert model.model.generate_kwargs["max_new_tokens"] == 5


class TestBuildTransformersBatchDecodeFn:
    def test_decodes_a_batch_in_one_call(self):
        model = _FakeTransformersModel()
        decode_batch = build_transformers_batch_decode_fn(model, max_new_tokens=7)
        prompts = ["P1", "P2"]
        audios = [
            np.zeros(SAMPLE_RATE, dtype=np.float32),
            np.zeros(2 * SAMPLE_RATE, dtype=np.float32),
        ]
        out = decode_batch(prompts, audios)
        assert out == [" continued", " continued"]
        assert len(model.processor.calls) == 1
        call = model.processor.calls[0]
        assert call["text"] == ["P1", "P2"]
        assert [np.asarray(a).shape[0] for a in call["audio"]] == [SAMPLE_RATE, 2 * SAMPLE_RATE]
        assert model.model.generate_kwargs["max_new_tokens"] == 7

    def test_single_prompt_wrapper_still_returns_a_string(self):
        model = _FakeTransformersModel()
        decode_fn = build_transformers_decode_fn(model)
        assert decode_fn("P", np.zeros(SAMPLE_RATE, dtype=np.float32)) == " continued"


class TestBuildTransformersBatchGenerateFn:
    def test_reports_eos_true_when_the_generation_stopped(self):
        model = _FakeTransformersModel()
        generate_batch = build_transformers_batch_generate_fn(model, max_new_tokens=5)
        out = generate_batch(["P"], [np.zeros(SAMPLE_RATE, dtype=np.float32)])
        assert out == [(" continued", True)]

    def test_reports_eos_false_when_the_generation_hit_the_cap(self):
        model = _FakeTransformersModel()
        model.model.emit_eos = False
        generate_batch = build_transformers_batch_generate_fn(model, max_new_tokens=5)
        out = generate_batch(["P"], [np.zeros(SAMPLE_RATE, dtype=np.float32)])
        assert out == [(" continued", False)]


class TestPortableStreaming:
    def test_feeds_chunks_and_returns_trace(self):
        model = _FakeTransformersModel()
        audio = np.zeros(2 * SAMPLE_RATE, dtype=np.float32)
        trace = stream_transcribe_portable(model, audio, chunk_size_sec=1.0, step_sec=1.0)
        assert trace.text == "continued"
        assert len(model.processor.calls) == 2  # one decode per full chunk
        assert trace.audio_sec == pytest.approx(2.0)
        assert trace.revisions == 0
        assert trace.commits == []

    def test_lsp_reports_commits_and_unrevised_text(self):
        model = _FakeTransformersModel()
        audio = np.zeros(4 * SAMPLE_RATE, dtype=np.float32)
        lsp = LSPState()
        trace = stream_transcribe_portable(
            model, audio, chunk_size_sec=1.0, step_sec=1.0, lsp=lsp
        )
        # The fake decoder repeats " continued"; LSP commits it once it has
        # survived an update, and the flush event closes the stream.
        assert trace.text == "continued"
        assert trace.commits == [(2.0, 9), (4.0, 9)]
        assert trace.revisions == 0

    def test_unknown_language_is_forwarded_to_the_prompt(self):
        model = _FakeTransformersModel()
        stream_transcribe_portable(
            model, np.zeros(SAMPLE_RATE, dtype=np.float32), chunk_size_sec=1.0, language="English"
        )
        assert model.processor.calls  # prompt built and fed


class TestStreamTrace:
    def test_rtf(self):
        trace = StreamTrace(text="x", total_decode_sec=2.0, audio_sec=4.0)
        assert trace.rtf == 0.5

    def test_rtf_infinite_for_zero_audio(self):
        trace = StreamTrace(text="", total_decode_sec=1.0, audio_sec=0.0)
        assert trace.rtf == float("inf")

    def test_decode_sec_defaults_empty(self):
        assert StreamTrace(text="x").decode_sec == []


class TestOfficialStreaming:
    def test_extracts_trace_and_flushes(self):
        model = _FakeOfficialModel(SAMPLE_RATE)
        audio = np.zeros(4 * SAMPLE_RATE, dtype=np.float32)
        trace = stream_transcribe_official(model, audio, chunk_size_sec=2.0, step_sec=1.0)
        assert model.calls == 2
        assert model.finished == 1
        assert len(trace.decode_sec) == 5  # four chunks + finish
        assert abs(sum(trace.decode_sec) - trace.total_decode_sec) < 1e-6
        assert trace.text == "chunk 2 done"
        assert trace.chunks == ["chunk 1", "chunk 2", "chunk 2 done"]
        assert trace.audio_sec == pytest.approx(4.0)
        assert model.init_kwargs["chunk_size_sec"] == 2.0


class TestDispatch:
    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError):
            stream_transcribe(object(), np.zeros(1, dtype=np.float32), mode="nope")

    def test_official_mode_dispatches(self):
        model = _FakeOfficialModel(SAMPLE_RATE)
        audio = np.zeros(2 * SAMPLE_RATE, dtype=np.float32)
        trace = stream_transcribe(model, audio, mode="official", chunk_size_sec=2.0)
        assert trace.text == "chunk 1 done"
