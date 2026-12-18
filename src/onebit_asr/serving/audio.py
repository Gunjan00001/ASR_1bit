"""Audio decoding, validation, resampling, and level helpers for the demo."""

from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

SAMPLE_RATE = 16_000
MAX_FILE_BYTES = 30 * 1024 * 1024
MAX_DURATION_S = 120.0
MIN_DURATION_S = 0.20
SUPPORTED_SUFFIXES = {".wav", ".flac", ".ogg", ".oga", ".mp3", ".m4a"}

logger = logging.getLogger(__name__)


class AudioValidationError(ValueError):
    """Raised for unsupported, corrupt, oversized, or invalid audio."""


def _decode_torchcodec(source: str | Path | bytes) -> tuple[np.ndarray, int]:
    """Decode containers libsndfile cannot read (e.g. M4A/AAC) via FFmpeg."""
    from torchcodec.decoders import AudioDecoder

    decoder = AudioDecoder(source)
    samples = decoder.get_all_samples()
    data = samples.data.detach().cpu().numpy()
    if data.ndim == 1:
        data = data[:, None]
    audio = np.ascontiguousarray(np.asarray(data.T, dtype=np.float32))
    return audio, int(samples.sample_rate)


def _decode(path_or_bytes: str | Path | bytes) -> tuple[np.ndarray, int]:
    if isinstance(path_or_bytes, (str, Path)):
        path = Path(path_or_bytes)
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                raise AudioValidationError(
                    f"Audio file exceeds {MAX_FILE_BYTES / 1e6:.0f} MB."
                )
        except OSError as exc:
            raise AudioValidationError(f"Could not read audio file: {exc}") from exc
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise AudioValidationError(
                f"Unsupported extension {suffix or '(none)'}. "
                "Use WAV, FLAC, OGG, MP3, or M4A (M4A/AAC requires FFmpeg)."
            )
        source: str | Path | bytes = path
    else:
        if len(path_or_bytes) > MAX_FILE_BYTES:
            raise AudioValidationError(
                f"Audio upload exceeds {MAX_FILE_BYTES / 1e6:.0f} MB."
            )
        source = path_or_bytes
    try:
        if isinstance(source, Path):
            audio, sr = sf.read(source, dtype="float32", always_2d=True)
        else:
            audio, sr = sf.read(io.BytesIO(source), dtype="float32",
                                always_2d=True)
    except Exception as sf_exc:  # noqa: BLE001 - try FFmpeg fallback
        try:
            audio, sr = _decode_torchcodec(source)
        except Exception as tc_exc:  # noqa: BLE001 - surface codec details to the UI
            logger.exception("Audio decode failed with soundfile and torchcodec")
            raise AudioValidationError(
                f"Could not decode audio: {sf_exc} (fallback decoder: {tc_exc})"
            ) from tc_exc
        logger.warning(
            "Decoded with torchcodec fallback after soundfile error: %s", sf_exc
        )
    if audio.size == 0:
        raise AudioValidationError("The audio file is empty.")
    return np.asarray(audio, dtype=np.float32), int(sr)


def resample_mono(audio: np.ndarray, sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.ndim != 1:
        raise AudioValidationError("Audio must be mono or a channel-first 2-D array.")
    if not np.isfinite(audio).all():
        raise AudioValidationError("Audio contains NaN or infinite samples.")
    if sr != target_sr:
        waveform = torch.from_numpy(np.array(audio, copy=True)).unsqueeze(0)
        audio = torchaudio.functional.resample(waveform, sr, target_sr).squeeze(0).numpy()
    return np.ascontiguousarray(audio, dtype=np.float32)


def prepare_audio_file(path_or_bytes: str | Path | bytes) -> dict:
    raw, sr = _decode(path_or_bytes)
    channels = int(raw.shape[1])
    duration_original = raw.shape[0] / sr
    if duration_original > MAX_DURATION_S:
        raise AudioValidationError(
            f"Audio is {duration_original:.1f}s; limit is {MAX_DURATION_S:.0f}s."
        )
    audio = resample_mono(raw, sr)
    if len(audio) < int(MIN_DURATION_S * SAMPLE_RATE):
        raise AudioValidationError(
            f"Audio is too short ({len(audio) / SAMPLE_RATE:.2f}s); "
            f"minimum is {MIN_DURATION_S:.1f}s."
        )
    return {
        "audio": audio,
        "sample_rate": SAMPLE_RATE,
        "original_sample_rate": sr,
        "channels": channels,
        "duration_s": len(audio) / SAMPLE_RATE,
        "rms": float(np.sqrt(np.mean(np.square(audio)))),
    }


def prepare_pcm_f32(payload: bytes, sample_rate: int) -> np.ndarray:
    """Decode little-endian float32 PCM from the browser and resample to 16 kHz."""
    if not payload or len(payload) % 4:
        raise AudioValidationError("PCM chunk must be non-empty float32 bytes.")
    raw = np.frombuffer(payload, dtype="<f4")
    if not np.isfinite(raw).all():
        raise AudioValidationError("PCM chunk contains NaN or infinity.")
    if sample_rate != SAMPLE_RATE:
        raw = resample_mono(raw, sample_rate)
    return np.ascontiguousarray(raw, dtype=np.float32)


def chunk_rms(audio: np.ndarray) -> float:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio))))


def pcm16_to_float32(payload: bytes) -> np.ndarray:
    if not payload or len(payload) % 2:
        raise AudioValidationError("PCM16 chunk must be non-empty even-length bytes.")
    return np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
