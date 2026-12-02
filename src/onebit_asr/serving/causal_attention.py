"""Causal KV-cache prototype for Conformer self-attention.

This is deliberately separate from the default bidirectional model. It proves
that persistent K/V state is mechanically possible for a causal mask; it does
not make the trained bidirectional checkpoint causal or equivalent to offline
inference.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class CausalAttentionState:
    key: torch.Tensor | None = None
    value: torch.Tensor | None = None
    length: int = 0

    def reset(self) -> None:
        self.key = None
        self.value = None
        self.length = 0


def _rotary_for_positions(attn, start: int, length: int, device, dtype):
    dim = attn.head_size
    inv_freq = attn.inv_freq if hasattr(attn, "inv_freq") else None
    if inv_freq is None:
        # Wav2Vec2ConformerSelfAttention does not own inv_freq; derive it from
        # the encoder module when available through the caller's attached value.
        raise ValueError("attn.inv_freq is required for the rotary prototype")
    positions = torch.arange(start, start + length, dtype=inv_freq.dtype, device=device)
    freqs = torch.einsum("i,j->ij", positions, inv_freq.to(device))
    embeddings = torch.cat((freqs, freqs), dim=-1)
    cos = embeddings.cos()[:, None, None, :]
    sin = embeddings.sin()[:, None, None, :]
    return torch.stack([cos, sin]).type_as(torch.empty((), dtype=dtype, device=device))


def causal_attention_step(attn, hidden_states: torch.Tensor,
                          state: CausalAttentionState,
                          position_offset: int = 0) -> torch.Tensor:
    """Consume one chunk with causal attention and return its output.

    ``attn`` must be a Wav2Vec2ConformerSelfAttention configured for rotary
    embeddings and with ``inv_freq`` attached by the caller.
    """
    batch, sequence_length, hidden_size = hidden_states.shape
    if batch != 1:
        raise ValueError("prototype supports batch size 1")
    if attn.position_embeddings_type != "rotary":
        raise ValueError("prototype supports rotary positions only")

    embeddings = _rotary_for_positions(
        attn, position_offset, sequence_length, hidden_states.device, hidden_states.dtype
    )
    query_key_states = attn._apply_rotary_embedding(hidden_states, embeddings)
    query = attn.linear_q(query_key_states).view(batch, -1, attn.num_heads, attn.head_size)
    key = attn.linear_k(query_key_states).view(batch, -1, attn.num_heads, attn.head_size)
    value = attn.linear_v(hidden_states).view(batch, -1, attn.num_heads, attn.head_size)
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)

    if state.key is None:
        all_key = key
        all_value = value
    else:
        all_key = torch.cat([state.key, key], dim=2)
        all_value = torch.cat([state.value, value], dim=2)

    scores = torch.matmul(query, all_key.transpose(-2, -1)) / (attn.head_size ** 0.5)
    query_positions = torch.arange(
        position_offset, position_offset + sequence_length, device=hidden_states.device
    )
    key_positions = torch.arange(all_key.shape[2], device=hidden_states.device)
    future = key_positions.unsqueeze(0) > query_positions.unsqueeze(1)
    scores = scores.masked_fill(future.unsqueeze(0).unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    output = torch.matmul(probs, all_value)
    output = output.transpose(1, 2).reshape(batch, sequence_length, hidden_size)
    output = attn.linear_out(output)
    state.key = all_key.detach()
    state.value = all_value.detach()
    state.length += sequence_length
    return output
