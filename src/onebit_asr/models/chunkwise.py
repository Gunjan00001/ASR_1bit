"""Chunkwise-causal ("block-causal") attention + causal Conformer conv.

The released Wav2Vec2-Conformer is fully bidirectional. For streaming partial
decoding, P3 adapts it to a chunkwise-causal model:

- Attention (all 24 self-attention layers): query frame ``i`` may attend keys
  in *past chunks* and *its own chunk* (chunk size ``chunk_frames``), never in
  future chunks. At 20 ms feature frames, ``chunk_frames=16`` gives at most
  15 frames = 0.30 s of right context (matching the streaming ``right_s=0.32``).
- The depthwise convolution in every Conformer convolution module is made
  causal (left padding only) so future frames cannot leak through the conv
  path across layers.

The weights are unchanged structurally: ``enable_chunkwise_causal`` patches
the encoder forward and each conv module forward in place; ``save_pretrained``
still writes a normal checkpoint. Re-enable after loading. With chunkwise
attention + causal conv, output frames in chunk ``c`` depend only on input
frames in chunks ``<= c``.
"""

from __future__ import annotations

import contextlib
import types

import torch
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutput


def build_chunkwise_mask(seq_len: int, chunk_frames: int,
                         padding_mask: torch.Tensor | None,
                         dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Additive attention mask [B, 1, T, T]; 0 allowed, dtype-min blocked.

    ``padding_mask`` is 1 for valid frames / 0 for pad (2-D [B, T]).
    """
    t = int(seq_len)
    c = max(1, int(chunk_frames))
    idx = torch.arange(t, device=device)
    chunk = idx // c
    allowed = chunk.unsqueeze(1) >= chunk.unsqueeze(0)  # [query, key]: key chunk <= query chunk
    allowed = allowed.unsqueeze(0)  # [1, T_q, T_k]
    batch = 1 if padding_mask is None else int(padding_mask.shape[0])
    allowed = allowed.expand(batch, -1, -1)
    if padding_mask is not None:
        valid_keys = padding_mask.to(device=device).bool().unsqueeze(1)  # [B,1,T]
        allowed = allowed & valid_keys
    mask = torch.zeros((batch, 1, t, t), dtype=dtype, device=device)
    mask.masked_fill_(~allowed.unsqueeze(1), torch.finfo(dtype).min)
    return mask


def _causal_conv_forward(module, hidden_states):
    if not getattr(module, "_onebit_causal_conv_active", True):
        return module._onebit_original_forward(hidden_states)
    hidden_states = module.layer_norm(hidden_states)
    hidden_states = hidden_states.transpose(1, 2)
    hidden_states = module.pointwise_conv1(hidden_states)
    hidden_states = module.glu(hidden_states)
    conv = module.depthwise_conv
    kernel = int(conv.kernel_size[0])
    hidden_states = F.pad(hidden_states, (kernel - 1, 0))
    hidden_states = F.conv1d(
        hidden_states, conv.weight, conv.bias, stride=conv.stride,
        padding=0, groups=conv.groups,
    )
    hidden_states = module.batch_norm(hidden_states)
    hidden_states = module.activation(hidden_states)
    hidden_states = module.pointwise_conv2(hidden_states)
    hidden_states = module.dropout(hidden_states)
    return hidden_states.transpose(1, 2)


def _chunkwise_conv_forward(module, hidden_states):
    if not getattr(module, "_onebit_causal_conv_active", True):
        return module._onebit_original_forward(hidden_states)
    hidden_states = module.layer_norm(hidden_states)
    hidden_states = hidden_states.transpose(1, 2)
    hidden_states = module.pointwise_conv1(hidden_states)
    hidden_states = module.glu(hidden_states)
    batch, channels, length = hidden_states.shape
    chunk = max(1, int(module._onebit_chunk_frames))
    pad_len = (chunk - length % chunk) % chunk
    if pad_len:
        hidden_states = F.pad(hidden_states, (0, pad_len))
    n_chunks = (length + pad_len) // chunk
    hidden_states = hidden_states.reshape(batch, channels, n_chunks, chunk)
    hidden_states = hidden_states.permute(0, 2, 1, 3).reshape(
        batch * n_chunks, channels, chunk
    )
    hidden_states = module.depthwise_conv(hidden_states)
    hidden_states = hidden_states.reshape(batch, n_chunks, channels, chunk)
    hidden_states = hidden_states.permute(0, 2, 1, 3).reshape(
        batch, channels, length + pad_len
    )
    if pad_len:
        hidden_states = hidden_states[:, :, :length]
    hidden_states = module.batch_norm(hidden_states)
    hidden_states = module.activation(hidden_states)
    hidden_states = module.pointwise_conv2(hidden_states)
    hidden_states = module.dropout(hidden_states)
    return hidden_states.transpose(1, 2)


def _chunkwise_encoder_forward(encoder, hidden_states, attention_mask=None,
                               output_attentions=False, output_hidden_states=False,
                               return_dict=True):
    if not getattr(encoder, "_onebit_chunkwise_enabled", True):
        return encoder._onebit_original_forward(
            hidden_states, attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
    all_hidden_states = () if output_hidden_states else None
    all_self_attentions = () if output_attentions else None
    padding = None
    if attention_mask is not None:
        padding = attention_mask
        valid = padding.unsqueeze(-1).bool()
        hidden_states = hidden_states.masked_fill(~valid, 0.0)
    seq_len = hidden_states.shape[1]
    mask4d = build_chunkwise_mask(
        seq_len, int(encoder._chunkwise_chunk_frames), padding,
        hidden_states.dtype, hidden_states.device,
    )
    hidden_states = encoder.dropout(hidden_states)
    if getattr(encoder, "embed_positions", None) is not None:
        relative_position_embeddings = encoder.embed_positions(hidden_states)
    else:
        relative_position_embeddings = None
    for i, layer in enumerate(encoder.layers):
        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)
        skip_the_layer = (
            encoder.training
            and getattr(encoder.config, "layerdrop", 0.0) > 0.0
            and torch.rand([]).item() < float(encoder.config.layerdrop)
        )
        if skip_the_layer:
            layer_outputs = (None, None)
        else:
            layer_outputs = layer(
                hidden_states,
                attention_mask=mask4d,
                relative_position_embeddings=relative_position_embeddings,
                output_attentions=output_attentions,
            )
            hidden_states = layer_outputs[0]
        if output_attentions:
            all_self_attentions = all_self_attentions + (layer_outputs[1],)
    hidden_states = encoder.layer_norm(hidden_states)
    if output_hidden_states:
        all_hidden_states = all_hidden_states + (hidden_states,)
    if not return_dict:
        return tuple(
            v for v in [hidden_states, all_hidden_states, all_self_attentions] if v is not None
        )
    return BaseModelOutput(
        last_hidden_state=hidden_states,
        hidden_states=all_hidden_states,
        attentions=all_self_attentions,
    )


def _encoder_and_convs(model):
    base = getattr(model, "wav2vec2_conformer", model)
    encoder = base.encoder
    convs = []
    for layer in encoder.layers:
        conv = getattr(layer, "conv_module", None)
        if conv is not None:
            convs.append(conv)
    return encoder, convs


def enable_chunkwise_causal(model, chunk_frames: int = 16,
                            causal_conv: bool = False,
                            chunk_conv: bool = False) -> dict:
    """Patch ``model`` in place; idempotent; returns a small summary.

    ``causal_conv`` applies a left-only cropping convolution (phase shift; kept
    for the prototype tests). ``chunk_conv`` is the P3 mode: same-padded
    convolution *inside each chunk* with zeros at chunk boundaries, preserving
    filter alignment while preventing cross-chunk future leak.
    """
    chunk_frames = int(chunk_frames)
    if chunk_frames < 1:
        raise ValueError("chunk_frames must be >= 1")
    if causal_conv and chunk_conv:
        raise ValueError("choose either causal_conv or chunk_conv, not both")
    encoder, convs = _encoder_and_convs(model)
    if not getattr(encoder, "_onebit_chunkwise_patched", False):
        encoder._onebit_original_forward = encoder.forward
        encoder._onebit_chunkwise_patched = True
    encoder._chunkwise_chunk_frames = chunk_frames
    encoder._onebit_chunkwise_enabled = True
    encoder.forward = types.MethodType(_chunkwise_encoder_forward, encoder)
    patched_convs = 0
    mode = "chunk" if chunk_conv else ("causal" if causal_conv else "none")
    encoder._onebit_conv_mode = mode
    if mode != "none":
        fn = _chunkwise_conv_forward if chunk_conv else _causal_conv_forward
        for conv in convs:
            if not getattr(conv, "_onebit_causal_conv_patched", False):
                conv._onebit_original_forward = conv.forward
                conv._onebit_causal_conv_patched = True
            conv._onebit_causal_conv_active = True
            conv._onebit_chunk_frames = chunk_frames
            conv.forward = types.MethodType(fn, conv)
            patched_convs += 1
    return {
        "chunk_frames": chunk_frames,
        "chunk_seconds_at_20ms": chunk_frames * 0.02,
        "causal_conv": bool(causal_conv),
        "chunk_conv": bool(chunk_conv),
        "conv_mode": mode,
        "conv_modules_patched": patched_convs,
        "encoder": type(encoder).__name__,
    }


def disable_chunkwise_causal(model) -> None:
    encoder, convs = _encoder_and_convs(model)
    if getattr(encoder, "_onebit_chunkwise_patched", False):
        encoder.forward = encoder._onebit_original_forward
        encoder._onebit_chunkwise_patched = False
    for conv in convs:
        if getattr(conv, "_onebit_causal_conv_patched", False):
            conv.forward = conv._onebit_original_forward
            conv._onebit_causal_conv_patched = False


@contextlib.contextmanager
def chunkwise_causal(model, enabled: bool = True):
    """Temporarily enable/disable the chunkwise-causal path (if patched).

    Useful for evaluation: partial windows run with the block-causal mask,
    while the offline final pass can be compared with bidirectional inference
    on the same fine-tuned weights.
    """
    encoder, convs = _encoder_and_convs(model)
    if not getattr(encoder, "_onebit_chunkwise_patched", False):
        yield
        return
    prev_encoder = getattr(encoder, "_onebit_chunkwise_enabled", True)
    prev_convs = [getattr(c, "_onebit_causal_conv_active", True) for c in convs]
    encoder._onebit_chunkwise_enabled = bool(enabled)
    for conv in convs:
        conv._onebit_causal_conv_active = bool(enabled)
    try:
        yield
    finally:
        encoder._onebit_chunkwise_enabled = prev_encoder
        for conv, prev in zip(convs, prev_convs):
            conv._onebit_causal_conv_active = prev
