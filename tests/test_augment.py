"""CPU-only tests for the training waveform augmenter + collator hook."""

from __future__ import annotations

import numpy as np
import pytest

from onebit_asr.data.augment import (
    WaveformAugmenter,
    apply_reverb,
    make_rir,
    mix_at_snr,
    telephone_roundtrip,
)
from onebit_asr.data.collator import DataCollatorCTCWithPadding


def _tone(n=16000, f=220.0):
    t = np.arange(n, dtype=np.float32) / 16000.0
    return np.sin(2 * np.pi * f * t).astype(np.float32)


def test_mix_at_snr_hits_target():
    x = _tone()
    noise = np.random.default_rng(0).standard_normal(len(x)).astype(np.float32)
    for snr in (0.0, 5.0, 10.0):
        y = mix_at_snr(x, noise, snr)
        added = y - x
        measured = 10 * np.log10(np.mean(x ** 2) / np.mean(added ** 2))
        assert abs(measured - snr) < 0.05


def test_rir_and_reverb_shapes():
    rng = np.random.default_rng(1)
    rir = make_rir(16000, 0.3, rng)
    assert len(rir) == 4800
    assert abs(float(np.sum(rir.astype(np.float64) ** 2)) - 1.0) < 1e-4
    x = _tone(8000)
    y = apply_reverb(x, rir)
    assert y.shape == x.shape and np.isfinite(y).all()


def test_augmenter_is_deterministic_and_respects_clean_prob():
    bank = [_tone(16000, f=330.0), _tone(16000, f=440.0)]
    cfg = {"clean_prob": 1.0, "white_prob": 0.0, "babble_prob": 0.0, "reverb_prob": 0.0}
    a = WaveformAugmenter(cfg, seed=7)
    x = _tone()
    assert np.array_equal(a(x), x)  # clean_prob=1 never changes audio
    cfg2 = {"clean_prob": 0.0, "white_prob": 0.5, "babble_prob": 0.25,
            "babble_snr_db": [0.0, 15.0], "reverb_prob": 0.25,
            "white_snr_db": [0.0, 15.0], "reverb_t60": [0.1, 0.6]}
    a1 = WaveformAugmenter(cfg2, babble_bank=bank, seed=3)
    a2 = WaveformAugmenter(cfg2, babble_bank=bank, seed=3)
    for _ in range(5):
        assert np.array_equal(a1(x), a2(x))
    with pytest.raises(ValueError):
        WaveformAugmenter({"clean_prob": 0.0, "babble_prob": 0.5}, babble_bank=[])


class _FakeProcessor:
    def pad(self, features, padding=True, return_tensors="pt"):
        import torch
        values = [f["input_values"] for f in features]
        n = max(len(v) for v in values)
        padded = np.zeros((len(values), n), dtype=np.float32)
        for i, v in enumerate(values):
            padded[i, : len(v)] = v
        return {"input_values": torch.from_numpy(padded)}

    class tokenizer:
        @staticmethod
        def pad(features, padding=True, return_tensors="pt"):
            import torch
            ids = [f["input_ids"] for f in features]
            n = max(len(v) for v in ids)
            out = torch.zeros((len(ids), n), dtype=torch.long)
            mask = torch.zeros((len(ids), n), dtype=torch.long)
            for i, v in enumerate(ids):
                out[i, : len(v)] = torch.tensor(v)
                mask[i, : len(v)] = 1
            return {"input_ids": out, "attention_mask": mask}


def test_collator_applies_augment_hook():
    calls = []

    def augment(x):
        calls.append(x.shape)
        return x * 2.0

    collator = DataCollatorCTCWithPadding(processor=_FakeProcessor(), augment=augment)
    out = collator([
        {"input_values": np.ones(4, dtype=np.float32), "labels": [1, 2]},
        {"input_values": np.ones(2, dtype=np.float32), "labels": [3]},
    ])
    assert len(calls) == 2
    assert out["input_values"].shape == (2, 4)
    assert float(out["input_values"][0, 0]) == 2.0


def test_babble_mix_k_matches_multispeaker_shape():
    rng = np.random.default_rng(0)
    bank = [rng.standard_normal(8000).astype(np.float32) for _ in range(10)]
    x = _tone(4000)
    cfg = {"clean_prob": 0.0, "babble_prob": 1.0, "babble_snr_db": [5.0, 5.0],
           "babble_mix_k": 8}
    a = WaveformAugmenter(cfg, babble_bank=bank, seed=11)
    y = a(x)
    added = y - x
    measured = 10 * np.log10(np.mean(x ** 2) / np.mean(added ** 2))
    assert abs(measured - 5.0) < 0.1
    assert np.isfinite(y).all()


def test_telephone_augmentation_preserves_length_and_is_deterministic():
    x = _tone(16001)
    y1 = telephone_roundtrip(x, 16000, 8000)
    assert y1.shape == x.shape and np.isfinite(y1).all()
    cfg = {"clean_prob": 0.0, "telephone_prob": 1.0, "telephone_rate": 8000}
    a1 = WaveformAugmenter(cfg, seed=5)
    a2 = WaveformAugmenter(cfg, seed=5)
    out1 = a1(x)
    out2 = a2(x)
    assert out1.shape == x.shape
    assert np.array_equal(out1, out2)
    assert not np.array_equal(out1, x)


def test_discrete_snr_grid_used_for_white_and_babble():
    x = _tone(16000)
    bank = [np.random.default_rng(2).standard_normal(16000).astype(np.float32)]
    cfg = {"clean_prob": 0.0, "white_prob": 1.0, "babble_prob": 0.0,
           "white_snr_values": [5.0], "babble_snr_values": [10.0]}
    y = WaveformAugmenter(cfg, seed=0)(x)
    measured = 10 * np.log10(np.mean(x ** 2) / np.mean((y - x) ** 2))
    assert abs(measured - 5.0) < 0.05
    cfg2 = {"clean_prob": 0.0, "white_prob": 0.0, "babble_prob": 1.0,
            "white_snr_values": [5.0], "babble_snr_values": [10.0]}
    y2 = WaveformAugmenter(cfg2, babble_bank=bank, seed=0)(x)
    measured2 = 10 * np.log10(np.mean(x ** 2) / np.mean((y2 - x) ** 2))
    assert abs(measured2 - 10.0) < 0.05
