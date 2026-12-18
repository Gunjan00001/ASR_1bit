"""Voice-activity detection for streaming end-of-utterance hints.

Two backends:

- ``energy``: chunk RMS above ``speech_rms`` (the original cheap hint).
- ``silero``: Silero VAD v6 (small neural JIT or ONNX model shipped in the
  ``silero-vad`` package, CPU, 512-sample frames at 16 kHz/8 kHz). It tries the
  JIT model first and falls back to ONNX + onnxruntime (needed on newer torch
  releases where ``torch.jit.load`` is unavailable). Scores every 512-sample
  frame in a chunk and flags speech when the maximum frame probability reaches
  ``threshold``.

``auto`` selects Silero when installed and falls back to energy otherwise.
The VAD only drives the end-of-utterance hint / long-form auto-segmentation;
it never changes the final transcript of a session.
"""

from __future__ import annotations

import contextlib

import numpy as np

from onebit_asr.serving.audio import chunk_rms

SILERO_FRAME = 512  # 32 ms at 16 kHz


class EnergyVad:
    name = "energy"

    def __init__(self, speech_rms: float = 0.008) -> None:
        self.speech_rms = float(speech_rms)
        self.last_probability = 0.0

    def is_speech(self, chunk: np.ndarray) -> bool:
        rms = chunk_rms(chunk)
        self.last_probability = 1.0 if rms >= self.speech_rms else 0.0
        return rms >= self.speech_rms

    def reset(self) -> None:
        self.last_probability = 0.0


class SileroVad:
    name = "silero"

    def __init__(self, threshold: float = 0.5, sample_rate: int = 16000,
                 backend: str = "auto") -> None:
        if int(sample_rate) not in (8000, 16000):
            raise ValueError("Silero VAD supports 8000 or 16000 Hz only")
        try:
            import torch
            from silero_vad import load_silero_vad
        except Exception as exc:
            raise RuntimeError(f"silero-vad is not available: {exc}") from exc
        self._torch = torch
        self.sample_rate = int(sample_rate)
        mode = (backend or "auto").strip().lower()
        if mode not in {"auto", "jit", "onnx"}:
            raise ValueError(f"Unknown Silero backend {backend!r}; use auto, jit, or onnx.")
        order = ["jit", "onnx"] if mode == "auto" else [mode]
        errors: list[str] = []
        model = None
        resolved = None
        for candidate in order:
            try:
                model = load_silero_vad(onnx=(candidate == "onnx"))
                resolved = candidate
                break
            except Exception as exc:  # noqa: BLE001 - try the other backend
                errors.append(f"{candidate}: {exc}")
        if model is None:
            raise RuntimeError("silero-vad unavailable (" + "; ".join(errors) + ")")
        self.model = model
        self.backend = resolved
        self.threshold = float(threshold)
        self.frame_size = SILERO_FRAME if self.sample_rate == 16000 else 256
        self._remainder = np.empty(0, dtype=np.float32)
        self.last_probability = 0.0

    def reset(self) -> None:
        with contextlib.suppress(Exception):
            self.model.reset_states()
        self._remainder = np.empty(0, dtype=np.float32)
        self.last_probability = 0.0

    def probability(self, chunk: np.ndarray) -> float:
        audio = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if self._remainder.size:
            audio = np.concatenate([self._remainder, audio])
        n_frames = audio.size // self.frame_size
        remainder = audio[n_frames * self.frame_size:]
        audio = audio[: n_frames * self.frame_size]
        self._remainder = remainder.copy()
        if n_frames == 0:
            return 0.0
        max_prob = 0.0
        torch = self._torch
        with torch.no_grad():
            for i in range(n_frames):
                frame = audio[i * self.frame_size:(i + 1) * self.frame_size]
                tensor = torch.from_numpy(frame.copy())
                prob = float(self.model(tensor, self.sample_rate).item())
                max_prob = max(max_prob, prob)
        self.last_probability = max_prob
        return max_prob

    def is_speech(self, chunk: np.ndarray) -> bool:
        return self.probability(chunk) >= self.threshold


def build_vad(kind: str = "energy", *, speech_rms: float = 0.008,
              threshold: float = 0.5, sample_rate: int = 16000):
    """Return ``(vad, resolved_name, fallback_reason)``."""
    requested = (kind or "energy").strip().lower()
    if requested == "energy":
        return EnergyVad(speech_rms), "energy", None
    if requested not in {"silero", "auto"}:
        raise ValueError(f"Unknown VAD kind {kind!r}; use auto, silero, or energy.")
    try:
        return SileroVad(threshold=threshold, sample_rate=sample_rate), "silero", None
    except Exception as exc:  # noqa: BLE001 - fall back gracefully
        if requested == "silero":
            return EnergyVad(speech_rms), "energy", str(exc)
        return EnergyVad(speech_rms), "energy", str(exc)
