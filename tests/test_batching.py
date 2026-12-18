"""Tests for request micro-batching and batched rotary encoder equivalence."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers.models.wav2vec2_conformer.configuration_wav2vec2_conformer import (
    Wav2Vec2ConformerConfig,
)
from transformers.models.wav2vec2_conformer.modeling_wav2vec2_conformer import (
    Wav2Vec2ConformerForCTC,
)

from onebit_asr.serving.batching import MicroBatcher
from onebit_asr.serving.manager import ModelManager


def test_microbatcher_groups_and_maps_results():
    seen = []
    lock = threading.Lock()

    def batch_fn(key, payloads):
        with lock:
            seen.append((key, list(payloads)))
        time.sleep(0.01)
        return [{"key": key, "value": p * 2} for p in payloads]

    batcher = MicroBatcher(batch_fn, max_batch_size=4, wait_ms=15.0)
    results = [None] * 6

    def call(i):
        results[i] = batcher.submit(("m", 4) if i < 4 else ("m", 8), i)

    threads = [threading.Thread(target=call, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for i in range(6):
        assert results[i] == {"key": ("m", 4) if i < 4 else ("m", 8), "value": i * 2}
    assert any(key == ("m", 4) for key, _ in seen)
    assert any(key == ("m", 8) for key, _ in seen)
    assert all(len(p) >= 1 for _, p in seen)


def test_microbatcher_propagates_errors_and_keeps_serving():
    def batch_fn(key, payloads):
        if key == "bad":
            raise ValueError("boom")
        return [p + 1 for p in payloads]

    batcher = MicroBatcher(batch_fn, max_batch_size=2, wait_ms=1.0)
    with pytest.raises(ValueError, match="boom"):
        batcher.submit("bad", 1)
    assert batcher.submit("good", 2) == 3


class FakeProcessor:
    def __call__(self, audio, sampling_rate=16000, return_tensors="pt", padding=True):
        batch = [audio] if isinstance(audio, np.ndarray) else list(audio)
        return SimpleNamespace(input_values=torch.tensor(np.stack(batch), dtype=torch.float32))


def tiny_manager():
    torch.manual_seed(0)
    config = Wav2Vec2ConformerConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(8, 8, 8, 8, 8, 8, 8),
        conv_stride=(5, 2, 2, 2, 2, 2, 2),
        conv_kernel=(10, 3, 3, 3, 3, 2, 2),
        num_conv_pos_embeddings=8,
        num_conv_pos_embedding_groups=2,
        position_embeddings_type="rotary",
        vocab_size=10,
        feat_extract_norm="group",
    )
    model = Wav2Vec2ConformerForCTC(config).eval()
    mgr = ModelManager.__new__(ModelManager)
    mgr.device = torch.device("cpu")
    mgr._lock = threading.RLock()
    mgr._loaded_id = "tiny"
    mgr._model = model
    mgr._processor = FakeProcessor()
    mgr.max_batch_size = 4
    mgr.batch_wait_ms = 1.0
    mgr._batcher = None
    return mgr


def test_batched_forward_matches_single_with_rotary_offsets():
    mgr = tiny_manager()
    rng = np.random.default_rng(0)
    length = 2560
    audios = [rng.normal(0, 0.1, length).astype(np.float32) for _ in range(3)]
    offsets = [0, 40, 17]
    singles = [mgr._forward_single(a, "tiny", o) for a, o in zip(audios, offsets)]
    payloads = [{"audio": a, "position_offset": o} for a, o in zip(audios, offsets)]
    batched = mgr._forward_batch(("tiny", length), payloads)
    assert len(batched) == 3
    for single, multi in zip(singles, batched):
        assert multi["batch_size"] == 3
        assert np.allclose(single["logits"], multi["logits"], atol=1e-4, rtol=1e-4)
        assert multi["share_s"] <= multi["latency_s"] + 1e-12
