"""Tests for the chunkwise-causal Conformer patch (P3)."""

from __future__ import annotations

import torch
from transformers.models.wav2vec2_conformer.configuration_wav2vec2_conformer import (
    Wav2Vec2ConformerConfig,
)
from transformers.models.wav2vec2_conformer.modeling_wav2vec2_conformer import (
    Wav2Vec2ConformerModel,
)

from onebit_asr.models.chunkwise import (
    build_chunkwise_mask,
    chunkwise_causal,
    disable_chunkwise_causal,
    enable_chunkwise_causal,
)


def _tiny_model():
    torch.manual_seed(0)
    cfg = Wav2Vec2ConformerConfig(
        hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=24, conv_depthwise_kernel_size=5,
        position_embeddings_type="rotary", attention_dropout=0.0,
        hidden_dropout=0.0, feat_proj_dropout=0.0, conformer_conv_dropout=0.0,
        layerdrop=0.0,
    )
    return Wav2Vec2ConformerModel(cfg).eval()


def test_chunkwise_mask_pattern():
    mask = build_chunkwise_mask(8, 4, None, torch.float32, torch.device("cpu"))
    allowed = mask[0, 0] == 0
    # Query 0 (chunk 0) sees keys 0..3 only; query 5 (chunk 1) sees keys 0..7.
    assert allowed[0, :4].all() and not allowed[0, 4:].any()
    assert allowed[3, :4].all() and not allowed[3, 4:].any()
    # Queries in chunk 1 see all of chunk 0 plus their own chunk (future <= chunk end).
    assert allowed[4].all() and allowed[5].all() and allowed[7].all()


def test_chunkwise_mask_blocks_padding_keys():
    pad = torch.tensor([[1, 1, 1, 0, 0, 1, 1, 1]])
    mask = build_chunkwise_mask(8, 4, pad, torch.float32, torch.device("cpu"))
    assert (mask[0, 0, :, 3] < 0).all()  # padded frame is never a key
    assert (mask[0, 0, 0, 5] < 0).all()  # query in chunk 0 cannot see chunk 1
    assert (mask[0, 0, 7, 5] == 0).all()  # later-chunk query can attend valid key 5


def test_chunk_isolation_and_restore():
    model = _tiny_model()
    enc = model.encoder
    x = torch.randn(1, 12, 16)
    with torch.no_grad():
        ref = enc(x).last_hidden_state
    info = enable_chunkwise_causal(model, chunk_frames=4, causal_conv=True)
    assert info["conv_modules_patched"] == 2
    x2 = x.clone()
    x2[:, 4:] = torch.randn_like(x2[:, 4:])
    with torch.no_grad():
        a = enc(x).last_hidden_state
        b = enc(x2).last_hidden_state
    # Outputs in chunk 0 depend only on input frames in chunk 0.
    torch.testing.assert_close(a[:, :4], b[:, :4], atol=1e-5, rtol=1e-4)
    # Outputs in chunk 1 may change.
    assert (a[:, 4:] - b[:, 4:]).abs().max() > 1e-4
    disable_chunkwise_causal(model)
    with torch.no_grad():
        restored = enc(x).last_hidden_state
    torch.testing.assert_close(restored, ref, atol=1e-6, rtol=1e-5)


def test_chunkwise_attention_has_no_future_chunk_dependency_even_without_conv():
    model = _tiny_model()
    enc = model.encoder
    enable_chunkwise_causal(model, chunk_frames=4, causal_conv=False)
    # With non-causal conv the conv path would leak a little; use zero conv
    # weights to isolate attention chunk masking.
    for layer in enc.layers:
        layer.conv_module.depthwise_conv.weight.data.zero_()
        layer.ffn1.intermediate_dense.weight.data.zero_()
        layer.ffn1.output_dense.weight.data.zero_()
        layer.ffn2.intermediate_dense.weight.data.zero_()
        layer.ffn2.output_dense.weight.data.zero_()
        layer.conv_module.pointwise_conv2.weight.data.zero_()
    x = torch.randn(1, 8, 16)
    x2 = x.clone()
    x2[:, 4:] = torch.randn_like(x2[:, 4:])
    with torch.no_grad():
        a = enc(x).last_hidden_state
        b = enc(x2).last_hidden_state
    torch.testing.assert_close(a[:, :4], b[:, :4], atol=1e-5, rtol=1e-4)


def test_chunkwise_context_manager_toggles_and_gradients_flow():
    model = _tiny_model()
    enc = model.encoder
    x = torch.randn(1, 8, 16)
    with torch.no_grad():
        off = enc(x).last_hidden_state
    enable_chunkwise_causal(model, chunk_frames=4, causal_conv=True)
    with torch.no_grad():
        on = enc(x).last_hidden_state
    assert (on - off).abs().max() > 1e-4
    with chunkwise_causal(model, False), torch.no_grad():
        off2 = enc(x).last_hidden_state
    torch.testing.assert_close(off2, off, atol=1e-6, rtol=1e-5)
    with torch.no_grad():
        on2 = enc(x).last_hidden_state
    torch.testing.assert_close(on2, on, atol=1e-6, rtol=1e-5)
    model.train()
    x.requires_grad_(True)
    out = enc(x).last_hidden_state
    loss = out.square().mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_chunk_conv_matches_original_within_one_chunk_and_isolates_chunks():
    model = _tiny_model()
    enc = model.encoder
    x = torch.randn(1, 4, 16)
    with torch.no_grad():
        ref = enc(x).last_hidden_state
    info = enable_chunkwise_causal(model, chunk_frames=4, chunk_conv=True)
    assert info["conv_mode"] == "chunk" and info["conv_modules_patched"] == 2
    with torch.no_grad():
        padded = enc(torch.cat([x, torch.zeros(1, 4, 16)], dim=1)).last_hidden_state
        same = enc(x).last_hidden_state
    # Within the first (only) chunk, chunk-local conv matches original conv
    # semantics (right zero padding is identical to same-padded boundary).
    torch.testing.assert_close(padded[:, :4], same, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(same, ref, atol=1e-5, rtol=1e-4)
    x2 = torch.randn(1, 8, 16)
    x2b = x2.clone()
    x2b[:, 4:] = torch.randn_like(x2b[:, 4:])
    with torch.no_grad():
        a = enc(x2).last_hidden_state
        b = enc(x2b).last_hidden_state
    torch.testing.assert_close(a[:, :4], b[:, :4], atol=1e-5, rtol=1e-4)
