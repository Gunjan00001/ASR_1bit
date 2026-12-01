"""Exact incremental Wav2Vec2-Conformer feature extraction.

The feature encoder is a stack of valid (no-padding) Conv1d layers followed by
channel LayerNorm and activation. Each layer can be advanced with only the
unconsumed input tail. This prototype reuses those tails across chunks and is
numerically equivalent to the offline feature encoder.
"""

from __future__ import annotations

import torch
from torch import nn


class IncrementalFeatureEncoder:
    def __init__(self, feature_encoder: nn.Module, device: torch.device | str = "cpu") -> None:
        self.feature_encoder = feature_encoder
        self.device = torch.device(device)
        self.buffers: list[torch.Tensor | None] = [
            None for _ in self.feature_encoder.conv_layers
        ]
        self.frames_emitted = 0
        self.samples_received = 0

    def reset(self) -> None:
        self.buffers = [None for _ in self.feature_encoder.conv_layers]
        self.frames_emitted = 0
        self.samples_received = 0

    def _advance_layer(self, layer, hidden_states: torch.Tensor, index: int) -> torch.Tensor:
        conv = layer.conv
        kernel = int(conv.kernel_size[0])
        stride = int(conv.stride[0])
        buffer = self.buffers[index]
        if buffer is None:
            combined = hidden_states
        else:
            combined = torch.cat([buffer, hidden_states], dim=-1)
        outputs = []
        while combined.shape[-1] >= kernel:
            window = combined[:, :, :kernel]
            out = torch.nn.functional.conv1d(
                window, conv.weight, conv.bias, stride=stride, padding=0
            )
            out = layer.layer_norm(out.transpose(-2, -1)).transpose(-2, -1)
            out = layer.activation(out)
            outputs.append(out)
            combined = combined[:, :, stride:]
        self.buffers[index] = combined if combined.shape[-1] else None
        if not outputs:
            return hidden_states.new_empty((hidden_states.shape[0], conv.out_channels, 0))
        return torch.cat(outputs, dim=-1)

    def process(self, audio: torch.Tensor) -> torch.Tensor:
        """Consume new raw samples; return newly available feature frames."""
        audio = audio.detach().to(self.device, dtype=torch.float32)
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        if audio.dim() != 2 or audio.shape[0] != 1:
            raise ValueError(f"expected [1, samples], got {tuple(audio.shape)}")
        self.samples_received += int(audio.shape[1])
        x = audio.unsqueeze(1)  # [1, 1, samples]
        for index, layer in enumerate(self.feature_encoder.conv_layers):
            x = self._advance_layer(layer, x, index)
            if x.shape[-1] == 0:
                return x.new_empty((0, int(layer.conv.out_channels)))
        self.frames_emitted += int(x.shape[-1])
        return x.transpose(1, 2).squeeze(0)
