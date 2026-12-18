"""Unit tests for the auxiliary partial-model routing proxy."""

from __future__ import annotations

from onebit_asr.serving.manager import PartialModelProxy


class _Fake:
    def __init__(self, name, **attrs):
        self.name = name
        self.__dict__.update(attrs)
        self.calls = []

    def tokenizer(self):
        return f"{self.name}-tok"

    def feature_frame_index(self, samples):
        return samples // 320

    def feat_frames(self, samples):
        return samples // 320

    def logits_array(self, audio, model_id, sample_rate=16000, position_offset=0):
        self.calls.append((audio, model_id, sample_rate, position_offset))
        return {"logits": model_id, "latency_s": 0.01}


def test_proxy_routes_partials_and_keeps_final_on_primary():
    primary = _Fake("primary", model="canonical-model", processor="canonical-proc",
                    device="cuda")
    partial = _Fake("partial")
    proxy = PartialModelProxy(primary, partial, "ffn2bit_causal")
    assert proxy.tokenizer() == "primary-tok"
    assert proxy.model == "canonical-model"
    assert proxy.processor == "canonical-proc"
    assert proxy.device == "cuda"
    assert proxy.feature_frame_index(640) == 2
    out = proxy.logits_array("audio", "ffn2bit", sample_rate=16000, position_offset=7)
    assert out["logits"] == "ffn2bit_causal"
    assert partial.calls == [("audio", "ffn2bit_causal", 16000, 7)]
