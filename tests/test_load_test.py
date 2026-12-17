"""CPU-only unit tests for the P4 load-test harness pure helpers.

No network, server, model, dataset, or audio files are touched: synthetic tiny
arrays and fabricated session rows only.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from scripts.load_test import (
    SESSION_REQUIRED_FIELDS,
    aggregate_sessions,
    aggregate_stats,
    audio_timeline_latency,
    build_result,
    build_stream_url,
    iter_audio_chunks,
    new_session_row,
    pacing_offsets,
    percentile,
    tile_or_trim,
)


# ---------------------------------------------------------------------------
# Percentile / aggregation
# ---------------------------------------------------------------------------


def test_percentile_linear_interpolation_and_empty():
    assert percentile([], 50) is None
    assert percentile([None, float("nan"), float("inf")], 95) is None
    assert percentile([7.0], 95) == 7.0
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([1, 2, 3, 4], 95) == pytest.approx(3.85)
    assert percentile([4, 1, 3, 2], 100) == 4.0
    assert percentile([1, 2, 3, 4], 0) == 1.0
    with pytest.raises(ValueError):
        percentile([1.0], 101)


def test_aggregate_stats_count_p50_p95_max():
    stats = aggregate_stats([None, 0.1, 0.2, 0.3, 0.4, float("nan"), True])
    assert set(stats) == {"count", "p50", "p95", "max"}
    assert stats["count"] == 4
    assert stats["p50"] == pytest.approx(0.25)
    assert stats["p95"] == pytest.approx(0.385)
    assert stats["max"] == pytest.approx(0.4)

    empty = aggregate_stats([])
    assert empty == {"count": 0, "p50": None, "p95": None, "max": None}


def test_aggregate_sessions_flattens_update_intervals():
    rows = [
        {
            "first_partial_wall_s": 1.0,
            "first_partial_audio_timeline_s": 1.2,
            "update_intervals_s": [0.2, 0.4],
            "finalization_latency_s": 0.5,
            "rtf": 0.1,
            "e2e_rtf": 0.3,
            "ready_latency_s": 2.0,
        },
        {
            "first_partial_wall_s": 3.0,
            "first_partial_audio_timeline_s": 3.2,
            "update_intervals_s": [0.6],
            "finalization_latency_s": 1.5,
            "rtf": 0.5,
            "e2e_rtf": 1.1,
            "ready_latency_s": 4.0,
        },
        # Failed session only contributes nothing to metric aggregates.
        new_session_row(2, "utt", "synthetic"),
    ]
    agg = aggregate_sessions(rows)
    for key in (
        "first_partial_wall_s",
        "first_partial_audio_timeline_s",
        "update_interval_s",
        "finalization_latency_s",
        "rtf",
        "e2e_rtf",
        "ready_latency_s",
    ):
        assert set(agg[key]) == {"count", "p50", "p95", "max"}

    assert agg["first_partial_wall_s"]["count"] == 2
    assert agg["first_partial_wall_s"]["p50"] == pytest.approx(2.0)
    assert agg["first_partial_wall_s"]["max"] == 3.0
    assert agg["finalization_latency_s"]["p50"] == pytest.approx(1.0)
    assert agg["rtf"]["max"] == pytest.approx(0.5)
    # Update intervals are flattened across sessions: [0.2, 0.4, 0.6].
    assert agg["update_interval_s"]["count"] == 3
    assert agg["update_interval_s"]["p50"] == pytest.approx(0.4)
    assert agg["update_interval_s"]["p95"] == pytest.approx(0.58)
    assert agg["update_interval_s"]["max"] == pytest.approx(0.6)


# ---------------------------------------------------------------------------
# Audio tiling / trimming / chunking
# ---------------------------------------------------------------------------


def test_tile_or_trim_tiles_short_audio():
    audio = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    out = tile_or_trim(audio, 6)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, np.array([1, 2, 3, 4, 1, 2], dtype=np.float32))


def test_tile_or_trim_trims_long_audio():
    audio = np.arange(10, dtype=np.float32)
    out = tile_or_trim(audio, 4)
    assert out.shape == (4,)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, np.array([0, 1, 2, 3], dtype=np.float32))


def test_tile_or_trim_exact_and_validation():
    audio = np.arange(8, dtype=np.float32)
    np.testing.assert_array_equal(tile_or_trim(audio, 8), audio)
    with pytest.raises(ValueError):
        tile_or_trim(np.array([], dtype=np.float32), 4)
    with pytest.raises(ValueError):
        tile_or_trim(audio, 0)
    with pytest.raises(ValueError):
        tile_or_trim(np.zeros((2, 4), dtype=np.float32), 4)


def test_iter_audio_chunks_includes_final_remainder():
    audio = np.arange(10, dtype=np.float32)
    chunks = list(iter_audio_chunks(audio, 4))
    assert [len(c) for c in chunks] == [4, 4, 2]
    assert all(c.dtype == np.float32 for c in chunks)
    np.testing.assert_array_equal(np.concatenate(chunks), audio)
    with pytest.raises(ValueError):
        list(iter_audio_chunks(audio, 0))


# ---------------------------------------------------------------------------
# Pacing schedule and audio-timeline math
# ---------------------------------------------------------------------------


def test_pacing_offsets_realtime_and_fast_feed():
    assert pacing_offsets(0, 320, True) == []
    realtime = pacing_offsets(4, 320, True)
    assert realtime == pytest.approx([0.0, 0.32, 0.64, 0.96])
    fast = pacing_offsets(4, 320, False)
    assert fast == [0.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        pacing_offsets(-1, 320, True)
    with pytest.raises(ValueError):
        pacing_offsets(1, 0, True)


def test_audio_timeline_latency_fast_feed_and_realtime():
    # Fast-feed: all chunks sent at ~t=0; partial arrives 0.96 s later for the
    # segment ending at 1.0 s -> ~1.96 s on the audio timeline.
    fast_send = [0.0, 0.0, 0.0, 0.0, 0.0]
    assert audio_timeline_latency(1.0, 320, fast_send, 0.96) == pytest.approx(1.96)

    # Realtime: chunk 3 (covering audio end 1.0 s) was sent at 0.96 s; partial
    # arrives at 2.24 s -> response delay 1.28 s added to 1.0 s = 2.28 s.
    rt_send = pacing_offsets(5, 320, True)
    assert audio_timeline_latency(1.0, 320, rt_send, 2.24) == pytest.approx(2.28)

    # Exact chunk boundary (0.64 s -> chunk index 1 sent at 0.32 s).
    assert audio_timeline_latency(0.64, 320, rt_send, 0.72) == pytest.approx(1.04)

    # Missing inputs / degenerate values return None cleanly.
    assert audio_timeline_latency(None, 320, rt_send, 1.0) is None
    assert audio_timeline_latency(1.0, 320, [], 1.0) is None
    assert audio_timeline_latency(0.0, 320, rt_send, 1.0) is None
    assert audio_timeline_latency(1.0, 320, rt_send, None) is None


# ---------------------------------------------------------------------------
# URL builder / result schema
# ---------------------------------------------------------------------------


def test_build_stream_url_includes_protocol_query_params():
    url = build_stream_url(
        "ws://127.0.0.1:7860/",
        model="ffn2bit",
        device="cuda",
        chunk_ms=320,
        current_s=0.5,
        left_s=0.8,
        right_s=0.32,
        streaming_version="stateful",
        seq_header=True,
    )
    assert url.startswith("ws://127.0.0.1:7860/ws/stream?")
    assert "model_id=ffn2bit" in url
    assert "device=cuda" in url
    assert "chunk_ms=320" in url
    assert "current_s=0.5" in url
    assert "left_s=0.8" in url
    assert "right_s=0.32" in url
    assert "streaming_version=stateful" in url
    assert "seq_header=1" in url
    # Passing a full /ws/stream URL does not duplicate the path.
    same = build_stream_url(url, model="ffn2bit", seq_header=False)
    assert same.count("/ws/stream") == 1
    assert "seq_header=0" in same


def test_new_session_row_and_result_schema():
    row = new_session_row(0, utterance_id="1988-24833-0026", source="librispeech_dev_clean")
    for field in SESSION_REQUIRED_FIELDS:
        assert field in row
    assert row["status"] == "running"
    assert row["update_intervals_s"] == []
    assert row["partial_updates"] == 0

    ok_row = new_session_row(0, "utt-a", "synthetic")
    ok_row.update(
        {
            "status": "ok",
            "device": "cuda:0",
            "ready_latency_s": 1.5,
            "first_partial_wall_s": 2.0,
            "first_partial_audio_timeline_s": 2.2,
            "update_intervals_s": [0.32, 0.33],
            "partial_updates": 3,
            "finalization_latency_s": 0.4,
            "rtf": 0.15,
            "e2e_rtf": 0.6,
            "final_text_len": 12,
            "server_finalization_latency_s": 0.2,
        }
    )
    timeout_row = new_session_row(1, "utt-a", "synthetic")
    timeout_row.update({"status": "timeout", "error": "overall duration limit exceeded"})

    config = {"model": "ffn2bit", "n_streams": 2, "chunk_ms": 320, "realtime": True}
    provenance = {
        "platform": "Linux-test",
        "python": "3.13",
        "git_head": "abc123",
        "git_dirty": False,
        "device": "cuda:0",
    }
    audio = {"source": "synthetic", "utterance_id": "utt-a", "audio_seconds": 5.0}
    result = build_result(
        config=config,
        rows=[ok_row, timeout_row],
        wall_time_s=4.2,
        provenance=provenance,
        audio=audio,
        timestamp_utc="2026-12-17T00:00:00+00:00",
    )
    for key in (
        "schema_version",
        "timestamp_utc",
        "config",
        "audio",
        "n_streams",
        "sessions",
        "aggregates",
        "error_counts",
        "wall_time_s",
        "provenance",
    ):
        assert key in result
    assert result["schema_version"] == 1
    assert result["timestamp_utc"] == "2026-12-17T00:00:00+00:00"
    assert result["config"] == config
    assert result["audio"] == audio
    assert result["n_streams"] == 2
    assert result["sessions"][0]["utterance_id"] == "utt-a"
    assert result["sessions"][1]["error"] == "overall duration limit exceeded"
    assert result["wall_time_s"] == pytest.approx(4.2)
    assert result["provenance"] == provenance
    assert result["error_counts"] == {
        "total": 2,
        "failed": 1,
        "by_status": {"ok": 1, "timeout": 1},
    }
    assert result["aggregates"]["first_partial_wall_s"]["count"] == 1
    assert result["aggregates"]["first_partial_wall_s"]["p50"] == pytest.approx(2.0)
    assert result["aggregates"]["update_interval_s"]["count"] == 2
    assert math.isclose(result["aggregates"]["rtf"]["max"], 0.15)
