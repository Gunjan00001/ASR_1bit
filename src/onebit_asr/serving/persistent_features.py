"""Bounded-context streaming with an exact persistent feature encoder."""

from __future__ import annotations

import numpy as np
import torch

from onebit_asr.serving.audio import SAMPLE_RATE
from onebit_asr.serving.incremental_features import IncrementalFeatureEncoder
from onebit_asr.serving.stateful_streaming import StatefulStreamingSession


class PersistentFeatureStreamingSession(StatefulStreamingSession):
    """Reuse the exact convolutional front end across chunks.

    The Conformer attention layers remain bounded-window; this class only
    removes feature-extractor recomputation and preserves exact front-end
    state. It is not a claim of full encoder state reuse.
    """

    mode_name = "persistent-features-bounded-context"
    limitation = (
        "Persistent feature-encoder state with bounded-context bidirectional "
        "Conformer attention. The front end is numerically equal to offline "
        "feature extraction; attention and convolution modules inside the "
        "encoder are still evaluated over a finite window. The front end "
        "processes an online-normalized stream, not the offline whole-utterance "
        "normalization. Exact full-encoder KV-cache equivalence is not claimed."
    )

    def __init__(self, manager, model_id: str, tokenizer, normalize: bool = True, **kwargs) -> None:
        super().__init__(manager, model_id, tokenizer, **kwargs)
        self.normalize = bool(normalize)
        self._norm_count = 0
        self._norm_sum = 0.0
        self._norm_sumsq = 0.0
        self.manager.load(model_id)
        self.feature_encoder = IncrementalFeatureEncoder(
            self.manager.feature_encoder(), self.manager.device
        )
        self.features = torch.empty(
            (0, int(self.manager.feature_encoder().conv_layers[-1].conv.out_channels)),
            dtype=torch.float32, device=self.manager.device,
        )

    def _on_audio_appended(self, chunk: np.ndarray) -> None:
        if self.normalize:
            chunk = np.asarray(chunk, dtype=np.float64)
            self._norm_count += int(chunk.size)
            self._norm_sum += float(np.sum(chunk, dtype=np.float64))
            self._norm_sumsq += float(np.dot(chunk, chunk))
            mean = self._norm_sum / self._norm_count
            variance = max(self._norm_sumsq / self._norm_count - mean * mean, 1e-8)
            chunk = ((chunk - mean) / np.sqrt(variance)).astype(np.float32)
        with torch.no_grad():
            new_features = self.feature_encoder.process(
                torch.from_numpy(chunk.copy()).to(self.manager.device)
            )
        if new_features.numel():
            self.features = torch.cat([self.features, new_features], dim=0)

    def _window_logits(self, window, window_start: int, window_end: int,
                       frame_offset: int) -> dict:
        frame_offset = max(0, frame_offset)
        if frame_offset >= self.features.shape[0]:
            raise RuntimeError("feature encoder has not produced the requested window")
        end = self.manager.feature_frame_index(window_end)
        end = min(end, int(self.features.shape[0]))
        selected = self.features[frame_offset:end]
        return self.manager.logits_from_features(
            selected, self.model_id, position_offset=frame_offset
        )
