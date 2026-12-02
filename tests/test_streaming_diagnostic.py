import numpy as np

from scripts.streaming_diagnostic import _compare, _time_axis


def test_compare_aligns_hidden_time_axis_and_reports_first_frame():
    offline = np.zeros((1, 5, 3), dtype=np.float32)
    stream = np.zeros((1, 5, 3), dtype=np.float32)
    stream[0, 2, 1] = 1.5
    result = _compare(offline, stream, "layer_0")
    assert result["common_shape"] == [1, 5, 3]
    assert result["max_abs_diff"] == 1.5
    assert result["first_differing_frame"] == 2
    assert _time_axis("layer_0") == 1


def test_compare_aligns_feature_extractor_channel_time_layout():
    offline = np.zeros((1, 4, 6), dtype=np.float32)
    stream = np.zeros((1, 4, 6), dtype=np.float32)
    stream[0, :, 3] = 0.25
    result = _compare(offline, stream, "feature_extractor")
    assert result["common_shape"] == [1, 4, 6]
    assert result["first_differing_frame"] == 3
    assert result["cosine_similarity"] is None


def test_compare_trims_misaligned_common_region_without_claiming_equality():
    offline = np.ones((1, 7, 2), dtype=np.float32)
    stream = np.ones((1, 4, 2), dtype=np.float32)
    result = _compare(offline, stream, "encoder")
    assert result["common_shape"] == [1, 4, 2]
    assert result["max_abs_diff"] == 0.0
    assert result["shape_offline"] == [1, 7, 2]
    assert result["shape_streaming"] == [1, 4, 2]
