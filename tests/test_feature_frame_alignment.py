import numpy as np
import torch
from transformers import Wav2Vec2ConformerConfig
from transformers.models.wav2vec2_conformer.modeling_wav2vec2_conformer import (
    Wav2Vec2ConformerFeatureEncoder,
)

from onebit_asr.serving.incremental_features import IncrementalFeatureEncoder


def _encoder():
    config = Wav2Vec2ConformerConfig(
        conv_dim=[16] * 7,
        conv_stride=[5, 2, 2, 2, 2, 2, 2],
        conv_kernel=[10, 3, 3, 3, 3, 2, 2],
        feat_extract_norm="layer",
    )
    module = Wav2Vec2ConformerFeatureEncoder(config).eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


def test_window_feature_frame_zero_maps_to_stride_product_index():
    torch.manual_seed(17)
    encoder = _encoder()
    audio = torch.randn(1, 16000)
    product = 1
    for layer in encoder.conv_layers:
        product *= int(layer.conv.stride[0])
    with torch.no_grad():
        full = encoder(audio)[0].transpose(0, 1)
    for offset in (0, 3200, 8000, 12800):
        window = audio[:, offset:offset + 12800]
        with torch.no_grad():
            local = encoder(window)[0].transpose(0, 1)
        index = offset // product
        n = min(len(local), len(full) - index)
        assert n > 0
        torch.testing.assert_close(
            local[:n], full[index:index + n], atol=1e-5, rtol=1e-5
        )


def test_incremental_feature_tail_matches_full_frame_index():
    torch.manual_seed(19)
    encoder = _encoder()
    audio = torch.randn(1, 16000)
    with torch.no_grad():
        full = encoder(audio)[0].transpose(0, 1)
    incremental = IncrementalFeatureEncoder(encoder)
    with torch.no_grad():
        first = incremental.process(audio[:, :8000])
        second = incremental.process(audio[:, 8000:])
    result = torch.cat([first, second], dim=0)
    torch.testing.assert_close(result, full, atol=1e-5, rtol=1e-5)
