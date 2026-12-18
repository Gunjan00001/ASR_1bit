"""Lazy, single-model serving manager for the streaming demo."""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time

import numpy as np
from pathlib import Path

import torch
from transformers import Wav2Vec2ConformerForCTC, Wav2Vec2Processor

from onebit_asr.data.text import normalize_text
from onebit_asr.serving.audio import SAMPLE_RATE, resample_mono
from onebit_asr.serving.batching import MicroBatcher
from onebit_asr.serving.packed_runtime import load_packed_model

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DEPLOY = ROOT / "deploy/models"


class ServingError(RuntimeError):
    """User-facing backend error."""


class ModelManager:
    """Load one model at a time; reuse it across requests; serialize inference."""

    def __init__(self, deploy_root: str | Path | None = None,
                 device: str = "auto",
                 cache_packed_weights: bool | None = None,
                 max_batch_size: int | None = None,
                 batch_wait_ms: float | None = None) -> None:
        import os

        if max_batch_size is None:
            raw_batch = os.environ.get("ONEBIT_MAX_BATCH_SIZE", "8")
            try:
                max_batch_size = int(raw_batch)
            except ValueError:
                max_batch_size = 8
        if batch_wait_ms is None:
            raw_wait = os.environ.get("ONEBIT_BATCH_WAIT_MS", "2.0")
            try:
                batch_wait_ms = float(raw_wait)
            except ValueError:
                batch_wait_ms = 2.0
        self.max_batch_size = max(1, int(max_batch_size))
        self.batch_wait_ms = max(0.0, float(batch_wait_ms))
        self._batcher: MicroBatcher | None = None
        if cache_packed_weights is None:
            raw = os.environ.get("ONEBIT_CACHE_PACKED_WEIGHTS")
            # Default on: the cache expands each packed layer once (measured RTF
            # 0.069 vs 1.02 uncached, identical WER) at ~1.3 GB extra device
            # memory. Set the variable to 0/false to opt out.
            cache_packed_weights = (
                True if raw is None
                else raw.strip().lower() in {"1", "true", "yes", "on"}
            )
        self.cache_packed_weights = bool(cache_packed_weights)
        self.deploy_root = Path(deploy_root or os.environ.get("ONEBIT_DEPLOY_DIR", DEFAULT_DEPLOY))
        self._lock = threading.RLock()
        self._model = None
        self._processor = None
        self._loaded_id: str | None = None
        self._load_info: dict = {}
        self._load_time_s = 0.0
        self.device = self._resolve_device(device)
        self._metadata = self._read_metadata()

    def _get_batcher(self) -> MicroBatcher:
        with self._lock:
            if self._batcher is None:
                self._batcher = MicroBatcher(
                    self._forward_batch,
                    max_batch_size=self.max_batch_size,
                    wait_ms=self.batch_wait_ms,
                )
            return self._batcher

    def batch_stats(self) -> dict:
        batcher = self._batcher
        return {
            "enabled": self.max_batch_size > 1,
            "max_batch_size": self.max_batch_size,
            "wait_ms": self.batch_wait_ms,
            "worker_alive": bool(batcher and batcher.stats()["alive"]),
        }

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        device = (device or "auto").lower()
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device in {"cuda", "gpu"}:
            if not torch.cuda.is_available():
                raise ServingError("CUDA was requested but is not available.")
            return torch.device("cuda")
        if device == "cpu":
            return torch.device("cpu")
        raise ServingError(f"Unknown device {device!r}; use auto, cpu, or cuda.")

    def _read_metadata(self) -> dict[str, dict]:
        models = {}
        if not self.deploy_root.is_dir():
            return models
        for path in sorted(self.deploy_root.iterdir()):
            meta_path = path / "metadata.json"
            if not meta_path.is_file():
                continue
            try:
                meta = json.loads(meta_path.read_text())
            except Exception:
                continue
            if meta.get("kind") not in {"fp32", "packed"}:
                continue
            models[meta["id"]] = {**meta, "package_dir": str(path)}
        return models

    def available_models(self) -> list[dict]:
        order = ["ffn2bit", "strategy_a", "fp32"]
        ids = [x for x in order if x in self._metadata]
        ids += [x for x in self._metadata if x not in ids]
        return [self.public_metadata(x) for x in ids]

    @staticmethod
    def _fp32_local_dir(meta: dict) -> Path | None:
        """Return a local FP32 checkpoint directory if weights are present.

        The FP32 reference is >2 GiB and is not distributed with the repo or
        release assets; without local weights ``from_pretrained`` would silently
        try to download it from Hugging Face. Mark it unavailable in that case
        so local-only / offline UIs do not offer an unusable profile.
        """
        weight_names = (
            "model.safetensors",
            "pytorch_model.bin",
            "model.safetensors.index.json",
            "pytorch_model.bin.index.json",
        )
        package = Path(meta["package_dir"])
        if any((package / name).is_file() for name in weight_names):
            return package
        checkpoint = meta.get("checkpoint")
        if checkpoint:
            candidate = Path(checkpoint)
            if not candidate.is_absolute():
                candidate = ROOT / candidate
            if candidate.is_dir() and any(
                (candidate / name).is_file() for name in weight_names
            ):
                return candidate
        return None

    def public_metadata(self, model_id: str) -> dict:
        if model_id not in self._metadata:
            raise ServingError(f"Unknown model {model_id!r}.")
        meta = self._metadata[model_id]
        artifact = self._resolve_artifact_path(meta)
        if meta["kind"] == "fp32":
            available = self._fp32_local_dir(meta) is not None
        else:
            available = artifact is not None
        return {
            "id": meta["id"],
            "display_name": meta.get("display_name", meta["id"]),
            "description": meta.get("description", ""),
            "kind": meta["kind"],
            "artifact_bytes": meta.get("artifact_bytes"),
            "historical_artifact_bytes": meta.get("historical_artifact_bytes"),
            "artifact_available": available,
            "quantization": meta.get("quantization"),
            "full_test_wer": meta.get("full_test_wer"),
            "dev_wer": meta.get("dev_wer"),
            "dev_wer_note": meta.get("dev_wer_note"),
            "limitations": meta.get("limitations", []),
            "runtime": meta.get(
                "runtime",
                "FP32 expansion before F.linear" if meta["kind"] == "packed" else "FP32",
            ),
            "chunkwise": meta.get("chunkwise"),
            "checkpoint_sha256": meta.get("checkpoint_sha256"),
            "artifact_sha256": meta.get("artifact_sha256"),
        }

    def _resolve_artifact_path(self, meta: dict) -> Path | None:
        if meta["kind"] == "fp32":
            return None
        package = Path(meta["package_dir"]) / "model_packed.safetensors"
        if package.is_file():
            return package
        fallback = meta.get("local_fallback_artifact")
        if fallback:
            path = ROOT / fallback
            if path.is_file():
                return path
        return None

    def _resolve_model_dir(self, meta: dict) -> Path:
        package = Path(meta["package_dir"])
        if (package / "config.json").is_file():
            return package
        checkpoint = meta.get("checkpoint")
        if checkpoint:
            return ROOT / checkpoint
        raise ServingError(f"No config for model {meta['id']!r}.")

    def set_device(self, device: str) -> torch.device:
        with self._lock:
            resolved = self._resolve_device(device)
            if resolved != self.device:
                self.unload()
                self.device = resolved
            return self.device

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._processor = None
            self._loaded_id = None
            self._load_info = {}
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def load(self, model_id: str) -> dict:
        with self._lock:
            if model_id not in self._metadata:
                raise ServingError(f"Unknown model {model_id!r}.")
            if self._loaded_id == model_id and self._model is not None:
                return {
                    "model_id": model_id,
                    "cached": True,
                    "load_time_s": 0.0,
                    **self._load_info,
                    "device": str(self.device),
                }
            self.unload()
            meta = self._metadata[model_id]
            model_dir = self._resolve_model_dir(meta)
            artifact_path = self._resolve_artifact_path(meta)
            t0 = time.perf_counter()
            try:
                if meta["kind"] == "fp32":
                    model_id_hf = meta.get("model_id")
                    if not model_id_hf:
                        raise ServingError("FP32 model id missing.")
                    processor = Wav2Vec2Processor.from_pretrained(model_dir)
                    fp32_dir = self._fp32_local_dir(meta)
                    if fp32_dir is not None:
                        model = Wav2Vec2ConformerForCTC.from_pretrained(str(fp32_dir))
                    else:
                        model = Wav2Vec2ConformerForCTC.from_pretrained(model_id_hf)
                    info = {
                        "artifact": None,
                        "artifact_bytes": meta.get("artifact_bytes"),
                        "kind": "fp32",
                    }
                else:
                    if artifact_path is None:
                        raise ServingError(
                            f"Packed artifact for {model_id} is not present. "
                            "Download the Git LFS file or use the local v2 artifact."
                        )
                    processor = Wav2Vec2Processor.from_pretrained(model_dir)
                    model, info = load_packed_model(
                        model_dir, artifact_path, self.device,
                        cache_weights=self.cache_packed_weights,
                    )
                    info["kind"] = "packed"
                chunkwise_cfg = meta.get("chunkwise")
                env_frames = os.environ.get("ONEBIT_CHUNKWISE_FRAMES", "").strip()
                if not chunkwise_cfg and env_frames:
                    chunkwise_cfg = {"chunk_frames": int(env_frames), "chunk_conv": True}
                if chunkwise_cfg:
                    from onebit_asr.models.chunkwise import enable_chunkwise_causal
                    enable_chunkwise_causal(
                        model,
                        chunk_frames=int(chunkwise_cfg.get("chunk_frames", 16)),
                        causal_conv=bool(chunkwise_cfg.get("causal_conv", False)),
                        chunk_conv=bool(chunkwise_cfg.get("chunk_conv", False)),
                    )
                model.to(self.device).eval()
                self._model = model
                self._processor = processor
                self._loaded_id = model_id
                self._load_info = info
                self._load_time_s = time.perf_counter() - t0
                return {
                    "model_id": model_id,
                    "cached": False,
                    "load_time_s": self._load_time_s,
                    "device": str(self.device),
                    **info,
                }
            except torch.cuda.OutOfMemoryError as exc:
                self.unload()
                raise ServingError(
                    "GPU memory exhausted while loading the model. "
                    "Try CPU or close other GPU jobs."
                ) from exc
            except ServingError:
                raise
            except Exception as exc:  # noqa: BLE001
                self.unload()
                raise ServingError(f"Model load failed: {exc}") from exc

    def tokenizer(self):
        with self._lock:
            if self._processor is None:
                raise ServingError("Load a model before requesting its tokenizer.")
            return self._processor.tokenizer

    @property
    def model(self):
        """Loaded encoder/CTC model, or ``None`` (used by two-pass finalize)."""
        with self._lock:
            return self._model

    @property
    def processor(self):
        """Loaded processor, or ``None`` (used by two-pass finalize)."""
        with self._lock:
            return self._processor

    @contextlib.contextmanager
    def _rotary_position_offset(self, offset: int):
        """Temporarily shift rotary positions to absolute encoder frames."""
        if not offset or self._model is None:
            yield
            return
        encoder = getattr(self._model, "wav2vec2_conformer", None)
        encoder = getattr(encoder, "encoder", None) if encoder is not None else None
        embed = getattr(encoder, "embed_positions", None) if encoder is not None else None
        if embed is None or not hasattr(embed, "inv_freq"):
            yield
            return
        original = embed.forward

        def shifted_forward(hidden_states):
            sequence_length = hidden_states.shape[1]
            time_stamps = torch.arange(
                int(offset), int(offset) + int(sequence_length),
                dtype=embed.inv_freq.dtype, device=hidden_states.device,
            )
            freqs = torch.einsum("i,j->ij", time_stamps, embed.inv_freq.to(hidden_states.device))
            embeddings = torch.cat((freqs, freqs), dim=-1)
            cos_embeddings = embeddings.cos()[:, None, None, :]
            sin_embeddings = embeddings.sin()[:, None, None, :]
            return torch.stack([cos_embeddings, sin_embeddings]).type_as(hidden_states)

        embed.forward = shifted_forward
        try:
            yield
        finally:
            embed.forward = original

    @contextlib.contextmanager
    def _batched_rotary_offset(self, offsets: list[int]):
        """Per-batch rotary positions: cos/sin shaped [T, B, 1, head_dim]."""
        if self._model is None:
            yield
            return
        encoder = getattr(self._model, "wav2vec2_conformer", None)
        encoder = getattr(encoder, "encoder", None) if encoder is not None else None
        embed = getattr(encoder, "embed_positions", None) if encoder is not None else None
        if embed is None or not hasattr(embed, "inv_freq"):
            yield
            return
        if not any(int(o) for o in offsets):
            yield
            return
        original = embed.forward
        inv_freq = embed.inv_freq

        def shifted_batched(hidden_states):
            seq_len = hidden_states.shape[1]
            device = hidden_states.device
            dtype = inv_freq.dtype
            off = torch.tensor(offsets, device=device, dtype=dtype)
            stamps = torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(1) + off.unsqueeze(0)
            freqs = torch.einsum("tb,j->tbj", stamps, inv_freq.to(device))
            embeddings = torch.cat((freqs, freqs), dim=-1)
            cos_embeddings = embeddings.cos()[:, :, None, :]
            sin_embeddings = embeddings.sin()[:, :, None, :]
            return torch.stack([cos_embeddings, sin_embeddings]).type_as(hidden_states)

        embed.forward = shifted_batched
        try:
            yield
        finally:
            embed.forward = original

    def _forward_single(self, audio: np.ndarray, model_id: str,
                        position_offset: int) -> dict:
        with self._lock:
            if self._loaded_id != model_id or self._model is None:
                self.load(model_id)
            inputs = self._processor(
                audio, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            try:
                with torch.no_grad(), self._rotary_position_offset(position_offset):
                    logits = self._model(inputs.input_values.to(self.device)).logits
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
            except torch.cuda.OutOfMemoryError as exc:
                self.unload()
                raise ServingError(
                    "GPU memory exhausted during streaming inference. Try CPU."
                ) from exc
            elapsed = time.perf_counter() - t0
            return {
                "model_id": model_id,
                "logits": logits[0].detach().float().cpu().numpy(),
                "latency_s": elapsed,
                "share_s": elapsed,
                "batch_size": 1,
                "audio_duration_s": len(audio) / SAMPLE_RATE,
                "device": str(self.device),
            }

    def _forward_batch(self, key, payloads: list[dict]) -> list[dict]:
        model_id, _length = key
        with self._lock:
            if self._loaded_id != model_id or self._model is None:
                self.load(model_id)
            audios = [p["audio"] for p in payloads]
            offsets = [int(p.get("position_offset", 0)) for p in payloads]
            inputs = self._processor(
                audios, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            try:
                with torch.no_grad(), self._batched_rotary_offset(offsets):
                    logits = self._model(inputs.input_values.to(self.device)).logits
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
            except torch.cuda.OutOfMemoryError as exc:
                self.unload()
                raise ServingError(
                    "GPU memory exhausted during streaming inference. Try CPU."
                ) from exc
            elapsed = time.perf_counter() - t0
            logits_np = logits.detach().float().cpu().numpy()
            count = len(payloads)
            shared = elapsed / count
            return [
                {
                    "model_id": model_id,
                    "logits": logits_np[i],
                    "latency_s": elapsed,
                    "share_s": shared,
                    "batch_size": count,
                    "audio_duration_s": len(audios[i]) / SAMPLE_RATE,
                    "device": str(self.device),
                }
                for i in range(count)
            ]

    def logits_array(self, audio, model_id: str,
                     sample_rate: int = SAMPLE_RATE,
                     position_offset: int = 0) -> dict:
        """Run the encoder and return frame logits without decoding.

        This is the primitive used by the stateful bounded-context session. It
        keeps the loaded model and processor across calls. With
        ``max_batch_size > 1`` concurrent calls are grouped by (model id, audio
        length) and encoded in one forward pass; ``share_s`` is the elapsed
        time divided by the batch size (used for per-session RTF).
        """
        if sample_rate != SAMPLE_RATE:
            audio = resample_mono(audio, sample_rate)
        audio = np.asarray(audio, dtype="float32")
        offset = int(position_offset or 0)
        if self.max_batch_size <= 1:
            return self._forward_single(audio, model_id, offset)
        with self._lock:
            if self._loaded_id != model_id or self._model is None:
                self.load(model_id)
        return self._get_batcher().submit(
            (model_id, len(audio)),
            {"audio": audio, "position_offset": offset},
        )

    def feature_encoder(self):
        """Return the loaded model's raw feature encoder (eval mode)."""
        with self._lock:
            if self._model is None:
                raise ServingError("Load a model before requesting its feature encoder.")
            return self._model.wav2vec2_conformer.feature_extractor

    def logits_from_features(self, features, model_id: str,
                             position_offset: int = 0) -> dict:
        """Run feature projection + encoder + CTC head on pre-extracted frames.

        ``features`` is [frames, conv_dim] and must come from the same model's
        feature encoder. This avoids re-running the convolutional front end.
        """
        with self._lock:
            if self._loaded_id != model_id or self._model is None:
                self.load(model_id)
            tensor = torch.as_tensor(features, dtype=torch.float32, device=self.device)
            if tensor.dim() == 2:
                tensor = tensor.unsqueeze(0)
            if tensor.dim() != 3 or tensor.shape[0] != 1:
                raise ServingError(f"expected [1, frames, channels], got {tuple(tensor.shape)}")
            base = self._model.wav2vec2_conformer
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            try:
                with torch.no_grad(), self._rotary_position_offset(position_offset):
                    hidden, _ = base.feature_projection(tensor)
                    encoded = base.encoder(hidden)
                    logits = self._model.lm_head(self._model.dropout(encoded.last_hidden_state))
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
            except torch.cuda.OutOfMemoryError as exc:
                self.unload()
                raise ServingError(
                    "GPU memory exhausted during streaming inference. Try CPU."
                ) from exc
            elapsed = time.perf_counter() - t0
            return {
                "model_id": model_id,
                "logits": logits[0].detach().float().cpu().numpy(),
                "latency_s": elapsed,
                "frames": int(logits.shape[1]),
                "device": str(self.device),
            }

    def feature_frame_index(self, samples: int) -> int:
        """Absolute feature-frame index at a raw-sample offset.

        ``feat_frames`` returns frame *counts*; using it as an index is off by
        one at the 320-sample Conformer stride. Feature frame j starts at
        ``j * product(conv_stride)`` samples for this feature extractor.
        """
        with self._lock:
            if self._model is None:
                raise ServingError("Load a model before querying feature frames.")
            product = 1
            for stride in self._model.config.conv_stride:
                product *= int(stride)
            return max(0, int(samples) // product)

    def feat_frames(self, samples: int) -> int:
        """Number of encoder frames for a raw-sample count (current model)."""
        with self._lock:
            if self._model is None:
                raise ServingError("Load a model before querying feature frames.")
            return max(0, int(
                self._model._get_feat_extract_output_lengths(
                    torch.tensor([int(samples)])
                ).item()
            ))

    def transcribe_array(self, audio, model_id: str,
                         sample_rate: int = SAMPLE_RATE) -> dict:
        """Transcribe an in-memory 16 kHz mono waveform."""
        with self._lock:
            if self._loaded_id != model_id or self._model is None:
                self.load(model_id)
            if sample_rate != SAMPLE_RATE:
                audio = resample_mono(audio, sample_rate)
            audio = audio.astype("float32", copy=False)
            inputs = self._processor(
                audio, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            try:
                with torch.no_grad():
                    logits = self._model(inputs.input_values.to(self.device)).logits
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                hyp = self._processor.batch_decode(logits.argmax(dim=-1))[0]
            except torch.cuda.OutOfMemoryError as exc:
                self.unload()
                raise ServingError(
                    "GPU memory exhausted during inference. Try CPU."
                ) from exc
            elapsed = time.perf_counter() - t0
            audio_s = len(audio) / SAMPLE_RATE
            return {
                "model_id": model_id,
                "transcript": normalize_text(hyp),
                "audio_duration_s": audio_s,
                "latency_s": elapsed,
                "rtf": elapsed / audio_s if audio_s else None,
                "device": str(self.device),
                "artifact_bytes": self._load_info.get("artifact_bytes"),
                "quantization": self._metadata[model_id].get("quantization"),
            }

    def status(self) -> dict:
        with self._lock:
            return {
                "loaded_model_id": self._loaded_id,
                "device": str(self.device),
                "cuda_available": torch.cuda.is_available(),
                "models": self.available_models(),
                "batching": self.batch_stats(),
            }


class PartialModelProxy:
    """Route streaming partial encoder calls to a second model manager.

    The final offline decode (``model`` / ``processor`` / ``device``) stays on
    the primary manager (the canonical model), while bounded-context window
    logits are produced by the auxiliary partial model (e.g. the chunkwise-
    causal fine-tune). Tokenization is shared from the primary model.
    """

    def __init__(self, primary, partial, partial_model_id: str) -> None:
        self.primary = primary
        self.partial = partial
        self.partial_model_id = str(partial_model_id)

    def tokenizer(self):
        return self.primary.tokenizer()

    def feature_frame_index(self, samples: int) -> int:
        return self.partial.feature_frame_index(samples)

    def feat_frames(self, samples: int) -> int:
        return self.partial.feat_frames(samples)

    def logits_array(self, audio, model_id: str, sample_rate: int = SAMPLE_RATE,
                     position_offset: int = 0) -> dict:
        return self.partial.logits_array(
            audio, self.partial_model_id, sample_rate=sample_rate,
            position_offset=position_offset,
        )

    @property
    def model(self):
        return self.primary.model

    @property
    def processor(self):
        return self.primary.processor

    @property
    def device(self):
        return self.primary.device
