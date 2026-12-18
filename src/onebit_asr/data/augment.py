"""On-the-fly waveform augmentation for noise-robust fine-tuning.

Used by :class:`onebit_asr.data.collator.DataCollatorCTCWithPadding` when the
training config enables ``qat.training.augment``. Works on the already
normalized ``input_values`` waveform, so SNRs are relative to the signal
energy. Pure numpy; deterministic for a given seed.

Config keys::

    clean_prob: 0.5
    white_prob: 0.2      white_snr_db: [0.0, 15.0]
    babble_prob: 0.2     babble_snr_db: [0.0, 15.0]
    reverb_prob: 0.1     reverb_t60: [0.1, 0.6]
    telephone_prob: 0.0  telephone_rate: 8000
    babble_utterances: 64
    babble_mix_k: 1      # >1 mixes K distinct bank utterances (eval babble uses 8)

``clean_prob`` is used first; the remaining probabilities are normalized over
the augmentation families. ``babble_bank`` is a list of normalized speech
waveforms from the *training* split (never evaluation audio).
"""

from __future__ import annotations

import numpy as np


def _fit_length(noise: np.ndarray, length: int) -> np.ndarray:
    if len(noise) >= length:
        return noise[:length]
    reps = int(np.ceil(length / max(1, len(noise))))
    return np.tile(noise, reps)[:length]


def mix_at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Add ``noise`` to ``signal`` at an utterance-level SNR in dB."""
    signal = np.asarray(signal, dtype=np.float32)
    noise = _fit_length(np.asarray(noise, dtype=np.float32), len(signal))
    s_pow = float(np.mean(signal.astype(np.float64) ** 2)) + 1e-12
    n_pow = float(np.mean(noise.astype(np.float64) ** 2)) + 1e-12
    scale = float(np.sqrt(s_pow / (n_pow * 10.0 ** (float(snr_db) / 10.0))))
    return (signal + scale * noise).astype(np.float32)


def make_rir(sample_rate: int, t60: float, rng: np.random.Generator) -> np.ndarray:
    """Unit-energy synthetic room impulse response with the given T60."""
    n = max(2, round(sample_rate * float(t60)))
    t = np.arange(n, dtype=np.float64) / sample_rate
    decay = np.exp(-6.9078 * t / max(float(t60), 1e-3))
    rir = rng.standard_normal(n).astype(np.float32) * decay.astype(np.float32)
    rir /= float(np.sqrt(np.sum(rir.astype(np.float64) ** 2))) + 1e-12
    return rir.astype(np.float32)


def apply_reverb(signal: np.ndarray, rir: np.ndarray) -> np.ndarray:
    out = np.convolve(np.asarray(signal, dtype=np.float32), rir)
    out = out[: len(signal)].astype(np.float32)
    if len(out) < len(signal):
        out = np.pad(out, (0, len(signal) - len(out)))
    return out


def telephone_roundtrip(signal: np.ndarray, sample_rate: int = 16000,
                        narrow_rate: int = 8000) -> np.ndarray:
    """Narrow-band telephone simulation matching robustness eval (torchaudio)."""
    import torch
    import torchaudio

    x = np.asarray(signal, dtype=np.float32)
    wave = torch.from_numpy(np.array(x, copy=True)).unsqueeze(0)
    down = torchaudio.functional.resample(wave, sample_rate, int(narrow_rate))
    up = torchaudio.functional.resample(down, int(narrow_rate), sample_rate)
    y = up.squeeze(0).numpy().astype(np.float32)
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return np.ascontiguousarray(y[: len(x)], dtype=np.float32)


class WaveformAugmenter:
    """Random clean / white-noise / babble / reverb augmentation per example."""

    def __init__(self, cfg: dict, *, babble_bank: list[np.ndarray] | None = None,
                 sample_rate: int = 16000, seed: int = 0) -> None:
        self.clean_prob = float(cfg.get("clean_prob", 0.5))
        self.families = {
            "white": (float(cfg.get("white_prob", 0.0)),
                      tuple(cfg.get("white_snr_db", (0.0, 15.0)))),
            "babble": (float(cfg.get("babble_prob", 0.0)),
                       tuple(cfg.get("babble_snr_db", (0.0, 15.0)))),
            "reverb": (float(cfg.get("reverb_prob", 0.0)),
                       tuple(cfg.get("reverb_t60", (0.1, 0.6)))),
            "telephone": (float(cfg.get("telephone_prob", 0.0)),
                          (int(cfg.get("telephone_rate", 8000)),)),
        }
        self.babble_bank = [np.asarray(b, dtype=np.float32) for b in (babble_bank or [])]
        if self.families["babble"][0] > 0 and not self.babble_bank:
            raise ValueError("babble augmentation requires a non-empty babble_bank")
        self.babble_mix_k = max(1, int(cfg.get("babble_mix_k", 1) or 1))
        # Optional discrete SNR grids (e.g. [0, 5, 10] dB) instead of uniform.
        self.snr_values = {
            "white": [float(x) for x in cfg.get("white_snr_values", []) or []],
            "babble": [float(x) for x in cfg.get("babble_snr_values", []) or []],
        }
        self.sample_rate = int(sample_rate)
        self.rng = np.random.default_rng(int(seed))

    def __call__(self, waveform: np.ndarray) -> np.ndarray:
        x = np.asarray(waveform, dtype=np.float32)
        if self.rng.random() < self.clean_prob:
            return x
        weights = np.array([max(0.0, v[0]) for v in self.families.values()], dtype=np.float64)
        total = float(weights.sum())
        if total <= 0:
            return x
        kind = list(self.families)[int(self.rng.choice(len(weights), p=weights / total))]
        _, params = self.families[kind]
        if kind == "white":
            grid = self.snr_values["white"]
            snr = (float(grid[int(self.rng.integers(len(grid)))]) if grid
                   else float(self.rng.uniform(params[0], params[1])))
            noise = self.rng.standard_normal(len(x)).astype(np.float32)
            return mix_at_snr(x, noise, snr)
        if kind == "babble":
            grid = self.snr_values["babble"]
            snr = (float(grid[int(self.rng.integers(len(grid)))]) if grid
                   else float(self.rng.uniform(params[0], params[1])))
            k = min(self.babble_mix_k, len(self.babble_bank))
            if k <= 1:
                idx = int(self.rng.integers(len(self.babble_bank)))
                noise = self.babble_bank[idx]
            else:
                indices = self.rng.choice(len(self.babble_bank), size=k, replace=False)
                length = len(x)
                mix = np.zeros(length, dtype=np.float64)
                for j in indices:
                    src = self.babble_bank[int(j)]
                    if len(src) < length:
                        src = np.tile(src, int(np.ceil(length / max(1, len(src)))))
                    max_start = len(src) - length
                    start = int(self.rng.integers(0, max_start + 1)) if max_start > 0 else 0
                    mix += src[start:start + length]
                noise = (mix / float(k)).astype(np.float32)
            return mix_at_snr(x, noise, snr)
        if kind == "telephone":
            return telephone_roundtrip(x, self.sample_rate, int(params[0]))
        t60 = float(self.rng.uniform(params[0], params[1]))
        return apply_reverb(x, make_rir(self.sample_rate, t60, self.rng))

    def __repr__(self) -> str:
        return (
            f"WaveformAugmenter(clean_prob={self.clean_prob}, families={self.families}, "
            f"babble_bank={len(self.babble_bank)})"
        )
