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

## 5. GPU results (measured)

A100-SXM4-80GB, `ffn2bit`, `current_s=0.5`, `chunk_ms=320`, `left_s=0.8`,
`right_s=0.32`, stateful, 5 s dev-clean utterance `1988-24833-0026` (tiled),
`--realtime`, cached packed weights **on** (default; the earlier uncached run
was a CLI default bug, now fixed), LM rescoring off. One server process;
`logits_array` serializes model forwards behind a lock, so concurrency is
admission-controlled rather than parallel. Job `20356`, git `a01436a`.

| N streams | Wall (s) | Ready p50 (s) | First partial wall p50 / p95 / max (s) | First partial audio-timeline p50 / p95 / max (s) | Update interval p50 / p95 / max (s) | Finalization p50 / p95 / max (s) | Server RTF p50 / p95 / max | Errors / timeouts |
|---:|---:|---:|---|---|---|---|---|---|
| 1 | 19.4 | 14.26 | 1.30 / 1.30 / 1.30 | 1.47 / 1.47 / 1.47 | 0.48 / 0.65 / 0.65 | 0.34 / 0.34 / 0.34 | 0.27 / 0.27 / 0.27 | 0 / 0 |
| 4 | 5.8 | 0.01 | 0.88 / 0.95 / 0.96 | 1.06 / 1.12 / 1.14 | 0.56 / 0.91 / 1.02 | 0.96 / 0.96 / 0.96 | 0.17 / 0.17 / 0.17 | 0 / 0 |
| 8 | 8.7 | 0.01 | 1.08 / 1.36 / 1.39 | 1.25 / 1.53 / 1.56 | 0.53 / 1.53 / 2.04 | 3.32 / 3.78 / 3.82 | 0.17 / 0.25 / 0.27 | 0 / 0 |
| 16 | 15.6 | 0.01 | 1.35 / 2.04 / 2.48 | 1.52 / 2.21 / 2.65 | 1.27 / 2.40 / 3.50 | 9.25 / 10.60 / 10.74 | 0.17 / 0.22 / 0.22 | 0 / 0 |

Reading:

- **Zero errors/timeouts up to 16 streams.**
- **Real-time capacity on one A100 is ~4 streams** (n=4 wall 5.8 s for a 5 s
  stream). At n=8 the wall is 1.7× real time and at n=16 3.1×, because forward
  passes are serialized behind the manager lock.
- First-partial latency stays near the audio timeline (1.5 s p95 at n=8,
  2.2 s at n=16).
- **Finalization latency grows under load** (0.34 s at n=4, 3.8 s p95 at n=8,
  10.6 s at n=16). For a local single-user product, **n ≤ 4** is the safe
  operating point; 8 is usable for batch-like use; 16 needs a scheduler /
  batched inference (future work).
- The n=1 run pays a 14.3 s cold model load (ready p50); subsequent runs have
  the model cached (ready ~0.01 s). The first run of a fresh server pays this
  once.
- These numbers replace an earlier run that (a) had the cache disabled by a CLI
  default bug (RTF ~3.3, first partial 3.4 s) and (b) errored at n ≥ 8 due to
  the client's fixed duration limit under that slower path.

Artifacts: `results/load_test_n{1,4,8,16}.json`, `logs/load_test_gpu.log`.

## 6. Tests

CPU-only unit tests for the pure harness pieces (no network/server/model):

```bash
PYTHONPATH=src ~/miniconda3/bin/python -m pytest tests/test_load_test.py -q
```

## 7. CPU path (job 20361)

Server-equivalent session on CPU (`eval_stateful.py --models ffn2bit --n 2
--device cpu --cache-weights`, 8 threads, Intel Xeon Gold 6338, 64-core workq
node, 2026-12-17):

| metric | value |
|---|---:|
| RTF (server processing / audio) | **0.43** |
| first partial compute latency | 0.33 s |
| two-pass finalization latency | 0.50 s |
| final WER | 8.33% (n=2); equals offline WER on the same 2 utterances |

So the edge/CPU path is real-time at ~2.3× audio speed with the cache on and
8 threads, on this machine class. The earlier RTF ~16 figure was an uncached
CPU smoke on the heavily loaded login node, not representative. A smaller
core budget, the uncached path, or a lower-end edge CPU will be slower; measure
on the target before committing to an SLA. `results/stateful_cpu_2.json`,
`logs/cpu_timing.log`, `cluster/cpu_timing.pbs`.

## 8. Batched inference (job 20472)

`ModelManager` now runs a micro-batch worker (`src/onebit_asr/serving/batching.py`,
`ONEBIT_MAX_BATCH_SIZE` default 8, `ONEBIT_BATCH_WAIT_MS` default 2 ms). Requests
from concurrent streaming sessions are grouped by `(model_id, audio length)`
and encoded in one forward pass; per-item absolute rotary offsets are applied
with a batched rotary embedding (`[T, B, 1, head_dim]`), so batched logits match
single-item logits (tiny-model equivalence test: max abs diff < 1e-4). Results
are mapped back to each request; `share_s = elapsed / batch_size` is used for
per-session RTF while the reported encoder latency is the batch wall time. Set
`ONEBIT_MAX_BATCH_SIZE=1` to restore the old serialized path.

Same load test (`ffn2bit`, A100-SXM4-80GB, cached weights, 5 s utterance,
realtime pacing, `ONEBIT_MAX_STREAMS=16` so n=16 is admitted), compared with
the original serialized run:

| N | path | Wall (s) | First partial p95 (s) | Update interval p95 (s) | Finalize p50 / p95 (s) | Server RTF p50 | E2E RTF p50 | Errors |
|---:|---|---:|---:|---:|---|---:|---:|---:|
| 1 | serialized | 19.4 | 1.30 | 0.65 | 0.34 / 0.34 | 0.272 | 1.03 | 0 |
| 1 | **batched** | 14.9 | 1.11 | 0.65 | 0.19 / 0.19 | 0.179 | 1.00 | 0 |
| 4 | serialized | 5.8 | 0.95 | 0.91 | 0.96 / 0.96 | 0.166 | 1.15 | 0 |
| 4 | **batched** | 5.4 | 0.68 | 0.69 | 0.33 / 0.39 | 0.065 | 1.03 | 0 |
| 8 | serialized | 8.7 | 1.36 | 1.53 | 3.32 / 3.78 | 0.166 | 1.63 | 0 |
| 8 | **batched** | **5.9** | 0.89 | 0.74 | 0.52 / 0.62 | 0.068 | 1.06 | 0 |
| 16 | serialized | 15.6 | 2.04 | 2.40 | 9.25 / 10.60 | 0.170 | 2.81 | 0 |
| 16 | **batched** | **7.0** | 1.43 | 0.86 | **1.21 / 1.57** | **0.045** | **1.20** | **0** |

Reading:

- Zero errors/timeouts at all sizes including 16 streams with the cap raised.
- Batching lifts the single-A100 operating point: n=8 is now ~real time
  (wall 5.9 s for 5 s audio, e2e RTF 1.06 vs 1.63) and n=16 completes in
  7.0 s instead of 15.6 s (e2e RTF 1.20 vs 2.81; finalize p95 1.57 s vs
  10.60 s). Useful real-time capacity is now **≥8 concurrent streams**
  (n=4 has headroom: RTF 0.065, finalize 0.39 s).
- The n=1 difference (RTF 0.18 vs 0.27) also reflects GPU co-tenancy on the
  shared node (the batched run picked a less-loaded GPU and had 1 CPU vs 4
  for the client); the n≥8 scaling is the batching effect (group sizes up to 8).
- Cost: a 2 ms collection window adds negligible latency; queue depth is
  bounded by `ONEBIT_MAX_STREAMS`.

Artifacts: `results/load_test_batched_n{1,4,8,16}.json`,
`logs/load_test_batched.log`, `cluster/load_test_gpu_batched.pbs`.
