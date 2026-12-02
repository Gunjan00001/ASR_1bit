import torch
from transformers import Wav2Vec2ConformerConfig
from transformers.models.wav2vec2_conformer.modeling_wav2vec2_conformer import (
    Wav2Vec2ConformerRotaryPositionalEmbedding,
    Wav2Vec2ConformerSelfAttention,
)

from onebit_asr.serving.causal_attention import (
    CausalAttentionState,
    causal_attention_step,
)


def _modules():
    config = Wav2Vec2ConformerConfig(
        hidden_size=32,
        num_attention_heads=4,
        position_embeddings_type="rotary",
        attention_dropout=0.0,
    )
    attn = Wav2Vec2ConformerSelfAttention(config).eval()
    rotary = Wav2Vec2ConformerRotaryPositionalEmbedding(config).eval()
    attn.inv_freq = rotary.inv_freq
    return attn, rotary


def test_causal_kv_cache_matches_causal_reference_across_chunks():
    torch.manual_seed(3)
    attn, rotary = _modules()
    x = torch.randn(1, 20, 32)
    causal_mask = torch.full((20, 20), float("-inf"))
    causal_mask = torch.triu(causal_mask, diagonal=1)[None, None]
    with torch.no_grad():
        reference, _ = attn(
            x,
            attention_mask=causal_mask,
            relative_position_embeddings=rotary(x),
        )

    state = CausalAttentionState()
    outputs = []
    start = 0
    for length in [7, 5, 8]:
        with torch.no_grad():
            outputs.append(
                causal_attention_step(attn, x[:, start:start + length], state, start)
            )
        start += length
    result = torch.cat(outputs, dim=1)
    torch.testing.assert_close(result, reference, atol=1e-5, rtol=1e-5)


def test_causal_cache_reset_is_isolated():
    torch.manual_seed(9)
    attn, _ = _modules()
    x = torch.randn(1, 6, 32)
    state = CausalAttentionState()
    with torch.no_grad():
        a = causal_attention_step(attn, x, state)
    state.reset()
    with torch.no_grad():
        b = causal_attention_step(attn, x, state)
    torch.testing.assert_close(a, b)
