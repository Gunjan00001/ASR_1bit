import torch
from transformers import Wav2Vec2ConformerConfig
from transformers.models.wav2vec2_conformer.modeling_wav2vec2_conformer import (
    Wav2Vec2ConformerFeatureEncoder,
)

from onebit_asr.serving.incremental_features import IncrementalFeatureEncoder


def _encoder() -> Wav2Vec2ConformerFeatureEncoder:
    config = Wav2Vec2ConformerConfig(
        conv_dim=[16] * 7,
        conv_stride=[5, 2, 2, 2, 2, 2, 2],
        conv_kernel=[10, 3, 3, 3, 3, 2, 2],
        feat_extract_norm="layer",
    )
    encoder = Wav2Vec2ConformerFeatureEncoder(config).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder


def test_incremental_feature_encoder_matches_offline():
    torch.manual_seed(7)
    encoder = _encoder()
    audio = torch.randn(1, 16000)
    with torch.no_grad():
        offline = encoder(audio).transpose(1, 2).squeeze(0)
    streaming = IncrementalFeatureEncoder(encoder)
    pieces = []
    start = 0
    for size in [1, 7, 64, 511, 1000, 2048, 3000, 4096, 5273]:
        end = min(start + size, audio.shape[1])
        with torch.no_grad():
            pieces.append(streaming.process(audio[:, start:end]))
        start = end
        if start == audio.shape[1]:
            break
    if start < audio.shape[1]:
        with torch.no_grad():
            pieces.append(streaming.process(audio[:, start:]))
    result = torch.cat(pieces, dim=0)
    assert result.shape == offline.shape
    torch.testing.assert_close(result, offline, atol=1e-5, rtol=1e-5)


def test_incremental_feature_encoder_reset_and_short_chunks():
    torch.manual_seed(11)
    encoder = _encoder()
    audio = torch.randn(1, 16000)
    with torch.no_grad():
        offline = encoder(audio).transpose(1, 2).squeeze(0)
    streaming = IncrementalFeatureEncoder(encoder)
    outputs = []
    for start in range(0, 16000, 997):
        with torch.no_grad():
            outputs.append(streaming.process(audio[:, start:start + 997]))
    result = torch.cat([x for x in outputs if x.numel()], dim=0)
    torch.testing.assert_close(result, offline, atol=1e-5, rtol=1e-5)
    streaming.reset()
    with torch.no_grad():
        again = streaming.process(audio)
    torch.testing.assert_close(again, offline, atol=1e-5, rtol=1e-5)
