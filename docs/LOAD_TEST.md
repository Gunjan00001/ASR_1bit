# P4 Streaming WebSocket Load Test

`scripts/load_test.py` is an async, CPU-client-only harness that connects N
concurrent sessions to the live `WS /ws/stream` endpoint and reports latency,
throughput, and error metrics per session plus aggregate p50/p95/max values.

It uses the real streaming protocol (`status` → `ready` → sequence-numbered
float32 PCM chunks → `partial` events → `stop` → `final`). It does not change
the server and needs no GPU on the client side.

## 1. Start the server

From the repository root, with demo dependencies installed (notably
`websockets`, which uvicorn requires for WebSocket upgrades):

```bash
cd "/home/jiit_992401210050/Desktop/ASR WaveTransformer/ASR_1bit"
# One-time if needed:
# pip install -r requirements-demo.txt
PYTHONPATH=src ~/miniconda3/bin/python scripts/run_streaming_app.py \
  --host 127.0.0.1 --port 7860 --device cuda --log-level info
```

Wait for uvicorn to report `Application startup complete`. The first session
pays the cold model load; later concurrent sessions get the cached model.

## 2. Run the load test

The harness selects `websockets` if installed and falls back to `aiohttp`
otherwise (`--backend auto|websockets|aiohttp`).

Default audio: the first pinned LibriSpeech dev-clean utterance from
`load_dev_subset(subset_size=1, seed=42)` with `ONEBIT_AUDIO_DECODER=soundfile`,
tiled/trimmed to `--audio-seconds`. The utterance id is stored in
`audio.utterance_id` (and per-session `sessions[].utterance_id`). Use
`--wav PATH` (repeatable, cycled across streams if fewer paths than streams)
to stream local files instead.

Single stream (1x):

```bash
PYTHONPATH=src ~/miniconda3/bin/python scripts/load_test.py \
  --url ws://127.0.0.1:7860 --model ffn2bit --device cuda \
  --current-s 0.5 --chunk-ms 320 --left-s 0.8 --right-s 0.32 \
  --n-streams 1 --audio-seconds 5 --realtime \
  --duration-s 180 --out results/load_test_n1.json
```

Run 1 / 4 / 8 / 16 concurrent streams:

```bash
for n in 1 4 8 16; do
  PYTHONPATH=src ~/miniconda3/bin/python scripts/load_test.py \
    --url ws://127.0.0.1:7860 --model ffn2bit --device cuda \
    --current-s 0.5 --chunk-ms 320 --left-s 0.8 --right-s 0.32 \
    --n-streams "$n" --audio-seconds 5 --realtime \
    --duration-s 180 --out "results/load_test_n${n}.json"
done
```

Useful options:

- `--no-realtime`: send chunks as fast as possible (no 1x pacing) instead of
  pacing according to the audio timeline (default is real-time pacing on).
- `--out PATH`: output JSON path relative to the repo root; default is
  `results/load_test_<tag>.json` (`--tag` defaults to `n<N>`).
- `--duration-s`: overall wall limit for the whole run; sessions still running
  at the limit are cancelled and recorded as `timeout`.
- Timeouts (sensible defaults, tune with `--*-timeout`): connect 15 s, ready
  (cold model load) 180 s, per-message 60 s, per-session 180 s. A hung session
  fails cleanly with `status: "error"` or `"timeout"` and an `error` message
  instead of blocking forever.

The harness prints the full JSON report to stdout and writes it to `--out`.

## 3. Metrics

All times are seconds on `time.perf_counter()` clocks.

| Field | Definition |
|---|---|
| `ready_latency_s` | Wall time from starting the WebSocket connection attempt to receiving the server's `ready` event (connect + queueing + model load/cache wait). |
| `connect_s` | Wall time to complete the WebSocket handshake. |
| `server_load_time_s` | Server-reported `ready.load.load_time_s` (0.0 when `cached: true`). |
| `first_partial_wall_s` | From sending the first PCM chunk to receiving the first `partial` event. Includes real-time pacing wait when `--realtime` is on. |
| `first_partial_audio_timeline_s` | Audio-timeline latency: `seg_end_s + max(0, t_partial - t_send_chunk)` where `t_send_chunk` is when the chunk covering `seg_end_s` was sent. Fast-feed: ≈ segment audio position + compute delay (matches the server's audio-timeline estimate). Real-time pacing: close to the wall latency. |
| `first_partial_audio_position_s` | `seg_end_s` (or legacy `window_end_s`) reported by the first partial event: how much audio the partial covers. |
| `update_intervals_s` | Wall gaps between consecutive `partial` event receipts within a session. |
| `finalization_latency_s` | From the last PCM chunk being sent to receiving `final` (includes `stop` round trip and server two-pass finalize). |
| `server_finalization_latency_s` | Server-reported `final.finalization_latency_s` (finalize call only). |
| `rtf` | Server-reported `final.rtf` (`processing_s / audio_duration_s`, compute-only). |
| `e2e_rtf` | Client-side end-to-end wall time from first chunk send to `final`, divided by streamed audio duration. Includes pacing, network, lock contention, and finalize; most useful for throughput comparison with `--no-realtime`. |
| `final_text_len` | Character length of the final transcript (`final_text` also stored). |
| `status` / `error` | `ok`, `error`, or `timeout`, with an explanatory `error` string on failure. |
| `partial_updates` | Number of `partial` events received. |

Aggregates are computed with linear-interpolation percentiles (same convention
as `numpy.percentile`). `aggregates.update_interval_s` flattens all partial
intervals across all sessions; other aggregate keys aggregate per-session
values. Each aggregate key has `{count, p50, p95, max}` (nulls when `count` is
0).

## 4. JSON schema

```jsonc
{
  "schema_version": 1,
  "timestamp_utc": "2026-12-17T00:00:00+00:00",
  "config": {
    "tag": "n1",
    "url": "ws://127.0.0.1:7860/ws/stream?model_id=ffn2bit&...",
    "base_url": "ws://127.0.0.1:7860",
    "model": "ffn2bit",
    "device_query": "cuda",
    "n_streams": 1,
    "chunk_ms": 320,
    "current_s": 0.5,
    "left_s": 0.8,
    "right_s": 0.32,
    "streaming_version": "stateful",
    "seq_header": true,
    "audio_seconds": 5.0,
    "audio_source": "librispeech_dev_clean",   // or "wav"
    "wav": null,                               // or list of paths
    "realtime": true,
    "duration_s": 180.0,
    "timeouts": {"connect_s": 15.0, "ready_s": 180.0, "message_s": 60.0, "session_s": 180.0},
    "backend": "auto",
    "out": "results/load_test_n1.json",
    "sample_rate": 16000
  },
  "audio": {
    "source": "librispeech_dev_clean",
    "utterance_id": "1988-24833-0026",
    "utterance_ids": ["1988-24833-0026"],
    "sources": ["librispeech_dev_clean"],
    "audio_seconds": 5.0,
    "sample_rate": 16000,
    "n_samples": 80000
  },
  "n_streams": 1,
  "sessions": [
    {
      "stream_index": 0,
      "utterance_id": "1988-24833-0026",
      "source": "librispeech_dev_clean",
      "status": "ok",                        // ok | error | timeout
      "error": null,
      "device": "cuda:0",                    // from ready.load.device
      "ready_latency_s": 1.0,
      "connect_s": 0.01,
      "server_load_time_s": 0.0,
      "ready_cached": true,
      "first_partial_wall_s": 1.9,
      "first_partial_audio_timeline_s": 1.95,
      "first_partial_audio_position_s": 1.0,
      "update_intervals_s": [0.32, 0.32],
      "partial_updates": 3,
      "finalization_latency_s": 0.4,
      "rtf": 0.02,
      "e2e_rtf": 1.05,
      "server_finalization_latency_s": 0.2,
      "final_text_len": 42,
      "final_text": "...",
      "reference": "...",
      "chunks_sent": 16,
      "events_seen": 8,
      "status_events": ["loading_model"]
    }
  ],
  "aggregates": {
    "first_partial_wall_s": {"count": 1, "p50": 1.9, "p95": 1.9, "max": 1.9},
    "first_partial_audio_timeline_s": {"count": 1, "p50": 1.95, "p95": 1.95, "max": 1.95},
    "update_interval_s": {"count": 2, "p50": 0.32, "p95": 0.32, "max": 0.32},
    "finalization_latency_s": {"count": 1, "p50": 0.4, "p95": 0.4, "max": 0.4},
    "rtf": {"count": 1, "p50": 0.02, "p95": 0.02, "max": 0.02},
    "e2e_rtf": {"count": 1, "p50": 1.05, "p95": 1.05, "max": 1.05},
    "ready_latency_s": {"count": 1, "p50": 1.0, "p95": 1.0, "max": 1.0}
  },
  "error_counts": {
    "total": 1,
    "failed": 0,
    "by_status": {"ok": 1}
  },
  "wall_time_s": 5.8,
  "provenance": {
    "platform": "Linux-...",
    "system": "Linux",
    "release": "...",
    "machine": "x86_64",
    "python": "3.13.x",
    "git_head": "<sha via git rev-parse HEAD subprocess>",
    "git_dirty": false,
    "device": "cuda:0",                      // from ready message (first session)
    "ready_devices": ["cuda:0"]
  }
}
```

## 5. GPU results (to be filled by the main agent)

Model: `ffn2bit`; `current_s=0.5`, `chunk_ms=320`, `left_s=0.8`,
`right_s=0.32`, `streaming_version=stateful`, `seq_header=1`; default dev-clean
utterance (id: TBD after run), `audio_seconds=5`, `--realtime`, GPU device from
`ready` message (TBD).

| N streams | Wall (s) | Ready p50 (s) | First partial wall p50 / p95 / max (s) | First partial audio-timeline p50 / p95 / max (s) | Update interval p50 / p95 / max (s) | Finalization p50 / p95 / max (s) | RTF p50 / p95 / max | Errors / timeouts | Output file |
|---:|---:|---:|---|---|---|---|---|---|---|
| 1  | TBD | TBD | TBD / TBD / TBD | TBD / TBD / TBD | TBD / TBD / TBD | TBD / TBD / TBD | TBD / TBD / TBD | TBD | `results/load_test_n1.json` |
| 4  | TBD | TBD | TBD / TBD / TBD | TBD / TBD / TBD | TBD / TBD / TBD | TBD / TBD / TBD | TBD / TBD / TBD | TBD | `results/load_test_n4.json` |
| 8  | TBD | TBD | TBD / TBD / TBD | TBD / TBD / TBD | TBD / TBD / TBD | TBD / TBD / TBD | TBD / TBD / TBD | TBD | `results/load_test_n8.json` |
| 16 | TBD | TBD | TBD / TBD / TBD | TBD / TBD / TBD | TBD / TBD / TBD | TBD / TBD / TBD | TBD / TBD / TBD | TBD | `results/load_test_n16.json` |

Notes / caveats (fill after run): GPU model, `ONEBIT_CACHE_PACKED_WEIGHTS`
setting, `ONEBIT_RESCORE_LM` setting, cold vs cached model load, any shared-GPU
contention, `git_head`, and whether `--no-realtime` was also measured.

## 6. Tests

CPU-only unit tests for the pure harness pieces (no network/server/model):

```bash
PYTHONPATH=src ~/miniconda3/bin/python -m pytest tests/test_load_test.py -q
```
