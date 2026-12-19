# Live Streaming ASR Demo

## What this is

A browser-based research interface for the selected Wav2Vec2-Conformer CTC
models. Microphone audio is captured with an **AudioWorklet**, sent as
sequence-numbered float32 PCM over a **WebSocket**, decoded by a persistent
incremental CTC decoder, and streamed back as provisional and committed words.

The encoder is **not** a stateful streaming encoder. Wav2Vec2-Conformer uses
bidirectional self-attention; exact KV-cache streaming would change its trained
semantics. The default path is the best justified bounded-context approximation:

- a **current segment** is emitted once;
- the segment is encoded with persistent **left** and **right** audio context;
- the encoder is not re-run over the full history;
- the CTC decoder and audio/context state persist across chunks;
- streamed partials are the incremental decoder output; the final transcript is
  refined by one offline full-utterance pass at finalize (two-pass finalize).
  The partials remain bounded-context approximations.

The browser labels both the mode and its limitation.

## Architecture

```text
Browser microphone
  → AudioWorklet (320 ms float32 PCM; 4-byte sequence header)
  → WebSocket /ws/stream?streaming_version=stateful
  → ModelManager (lazy model; serialized inference)
  → StatefulStreamingSession
       current segment: 1.0 s
       left context:    0.8 s
       right context:   0.32 s
       encoder call per non-overlapping current segment
       monotonic feature-frame offset selection
       IncrementalCTCDecoder (previous frame token, blank/repeat state,
         current word, committed words, flush at end)
  → partial / final_segment / eou / final JSON events
  → UI: committed words dark; provisional chars amber
```

The model receives a bounded left/current/right window. It does not receive the
full history, but it also does not have exact stateful attention. The measured
corrected encoder recomputation ratio is **1.96×** the current audio for the default
settings, versus repeated full-history recomputation.

### Included context

| Boundary | Required context | State |
|---|---|---|
| Feature extractor | short convolution context | bounded raw window |
| Conformer attention | bidirectional over the window | left/current/right |
| Conformer convolution | local temporal context | same window |
| CTC decoder | previous frame token | persistent |
| Word commitment | tokenizer `|` delimiter | persistent |
| Final flush | last partial word | at stop |

An **exact** KV-cache implementation would require a causal/chunkwise attention
mask or a retrained streaming-compatible encoder. Neither is claimed here.
The layer-by-layer audit and two prototypes are in
[PERSISTENT_CONFORMER.md](PERSISTENT_CONFORMER.md); the measured root-cause and
performance reports are in
[STREAMING_ROOT_CAUSE_REPORT.md](STREAMING_ROOT_CAUSE_REPORT.md) and
[STREAMING_PERFORMANCE_REPORT.md](STREAMING_PERFORMANCE_REPORT.md). The feature encoder is
exactly streamable, but the status quo bounded encoder is not; the persistent
feature-only session's earlier 7.14% result was a feature-frame off-by-one;
after the fix it matches the four-utterance default and remains un-promoted
because attention context is unchanged.

## Models

The backend uses the selected standalone v2 artifacts:

- 2-bit FFN: 1,131,269,460 B, 79 FFN layers 2-bit, 17 FP32 FFN exclusions.
- Strategy A: 989,716,588 B, 36 attention + 79 FFN 2-bit; 60 attention + 17
  FFN FP32.
- FP32 reference: external `facebook/wav2vec2-conformer-rope-large-960h-ft`.

Packed weights are expanded to FP32 before `F.linear`; this is storage
compression, not an inference accelerator. The serving manager has an opt-in
`ONEBIT_CACHE_PACKED_WEIGHTS=1` cache that expands each layer once to avoid the
per-forward device/host copies; it increases memory and measured RTF to
0.021/0.020 on A100, but it is not the default.

## Launch

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e .
pip install -r requirements-demo.txt
# Install PyTorch/torchaudio for the target CUDA or CPU platform if needed.
python scripts/run_streaming_app.py --host 127.0.0.1 --port 7860 --device auto
```

Open `http://127.0.0.1:7860`, choose a model, click **Start recording**, allow
microphone permission, and speak. Chrome/Edge/Firefox with AudioWorklet and
microphone support are required.

The optional legacy `streaming_version=chunked` path remains available for
comparison; the UI uses `stateful`.

### Local model resolution

The demo looks for `deploy/models/<id>/model_packed.safetensors`; if absent it
uses the verified local v2 artifact under `checkpoints/`. For a clean clone,
place the LFS files in `deploy/models/` (see `deploy/models/README.md`). It never
silently substitutes a different model.

## Controls and privacy

- Start/stop microphone, reset, copy, export TXT, export metrics JSON.
- Session timer, live RMS meter, audio duration.
- Committed vs provisional words; first-partial/current update latency; RTF;
  encoder recomputation ratio.
- Optional reference transcript → WER/CER and S/D/I via the research
  normalization (`lowercase`, punctuation stripped, whitespace collapsed).
- Optional local feedback preview; no feedback is transmitted or persisted.
- Audio and transcripts are held in memory only for the active session.
- Both `/` and `/app` request raw microphone audio (AEC/NS/AGC disabled),
  downmix all input channels in the AudioWorklet, expose a persisted microphone
  selector, default to `ffn2bit_robust_v3` when installed, and accept an
  optional API key (`?api_key=` or UI field).

## API

- `GET /api/models`
- `GET /api/health`, `GET /api/status`
- `POST /api/transcribe` (WAV/FLAC/OGG/Opus/MP3/M4A/M4B/MP4/AAC/3GP/3GA/AMR/WebM/WMA/AIFF;
  M4A/AAC decodes via the PyAV `av` fallback installed with `serve`)
- `POST /api/metrics`
- `WS /ws/stream?model_id=...&device=...&chunk_ms=320&current_s=1.0&left_s=0.4&right_s=0.16&streaming_version=stateful&seq_header=1`
- HTTP streaming fallback (for HTTP-only tunnels/reverse proxies; same stateful
  two-pass pipeline and API-key middleware):
  - `POST /api/stream/start?model_id=...&chunk_ms=320&current_s=1.0&left_s=0.4&right_s=0.16&...` →
    `{"type": "ready", "session_id": ..., "config": ...}`
  - `POST /api/stream/chunk?session_id=...&seq=N` with raw little-endian
    float32 PCM body → `{"events": [...], "audio_duration_s": ...}`
    (optional `segment_final` when pause auto-segmentation fires)
  - `POST /api/stream/stop?session_id=...` with JSON `{"reference": "..."}` →
    final two-pass event (identical offline-refined transcript)
  - Browser `/app?transport=http` selects this transport automatically; the
    WebSocket path remains the default.

Binary frames are `uint32 little-endian sequence` + float32 PCM. Missing,
duplicate, or out-of-order chunks are rejected with an explicit error. Final
events are flushed by the incremental decoder.

## Measured stateful evaluation

Four dev-clean utterances on CPU, 320 ms chunks, current 1.0 s / left 0.8 s /
right 0.32 s (`results/stateful_eval_cpu_absolute_positions.json`):

| Model | Final WER | Partial WER | Stable-prefix WER | Offline WER | First partial | Avg / p95 update | Finalization | RTF | Encoder ratio | Frame agreement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2-bit FFN | 3.57% | 28.57% | 32.14% | 3.57% | 2.51 s | 4.02 / 4.26 s | 4.60 s | 3.61 | 1.85× | 95.6% |
| Strategy A | 3.57% | 28.57% | 32.14% | 3.57% | 3.48 s | 2.61 / 3.04 s | 2.88 s | 3.34 | 1.85× | 96.1% |

- Final transcript WER equals the offline reference on this four-utterance
  sample; it is **not** a statistically powered result.
- Partial/stable WER is still poor and is reported separately. The UI does not
  label the final text as a streaming partial.
- Max absolute logit differences are large (up to 10.23/8.68) because the
  bounded-context encoder is not offline-equivalent; frame argmax agreement is
  95.5–96.1%. Exact stateful equivalence is not claimed.
- CPU RTF is >1; this is not a real-time claim.

### GPU measurement (256 dev-clean utterances)

A CUDA A100 run completed with `device=cuda` on both selected models
(`results/stateful_gpu_256_fixed.json`; 256 utterances, 320 ms chunks, same
context):

| Model | Final WER | Final CER | Partial WER | Stable-prefix WER | Offline WER | First partial | Avg / p95 update | Finalization | RTF | Frame agreement | Peak GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2-bit FFN | 6.17% | 2.06% | 12.78% | 14.40% | 2.46% | 0.96 s | 0.96 / 0.97 s | 1.08 s | 1.02 | 90.9% | 1.89 GB |
| Strategy A | 4.36% | 1.27% | 11.07% | 12.65% | 2.73% | 1.16 s | 1.16 / 1.17 s | 1.30 s | 1.23 | 92.7% | 1.89 GB |

The GPU path is real CUDA inference, but it misses the latency targets: final
WER is well above offline, RTF is **>1**, updates and finalization are
**>500 ms**. The batch first-partial compute is 0.96/1.16 s, but audio-timeline
latency is ~1.96/2.16 s and the browser measured 2.51 s for FFN. No real-time
claim is made. The single-
utterance CUDA WebSocket E2E (`results/stateful_websocket_gpu.json`) passed with
exact final text, 2 partial updates, first partial 1.76 s, RTF 1.64, and peak
1.21 GB; it validates the protocol, not browser microphone accuracy.

The real WebSocket/AudioWorklet path was exercised with Chrome's fake microphone
(not an accuracy result) and with a direct dev-utterance stream; the direct
2.595 s stream returned the exact transcript for both models.

## Legacy comparison

The old overlapping-window session remains in `src/onebit_asr/serving/streaming.py`
and is selectable with `streaming_version=chunked`. It re-runs the encoder on
each overlapping window and performs a full-utterance refinement on stop. It is
not the default and is not described as stateful.

## Logging and errors

`scripts/run_streaming_app.py` writes all application and Uvicorn logs to
`logs/app.log` (console output is kept as well). Every `/api/transcribe`
request records filename, content type, size, model, decode fallbacks,
transcript, and failures with full tracebacks. WebSocket failures are logged
with tracebacks too. Documented incidents are kept in
[`ERRORS.md`](../ERRORS.md).

## Troubleshooting

- **Microphone permission denied:** allow microphone access; `https` or
  `localhost` is required by browser media APIs.
- **No AudioWorklet:** use a current Chrome, Edge, or Firefox.
- **Model not available:** fetch the LFS file or restore the local v2 artifact;
  the backend will not substitute another model.
- **Very slow live updates:** CPU fallback; packed weights expand to FP32. CUDA
  helps but measured RTF is still 1.02–1.23 on an A100, so it is not real-time.
- **M4A file rejected:** the soundfile path cannot read M4A/AAC, but PyAV
  (`av`, in the `serve` extra) bundles FFmpeg and decodes it automatically.
  Ensure `pip install -e ".[serve]"` completed; check `logs/app.log` for the
  soundfile/torchcodec/pyav reasons, or convert to WAV/FLAC/OGG/MP3.
- **Final text differs from provisional:** expected; the incremental decoder
  commits only delimited words and flushes the final word at stop.
- **LFS download fails:** the selected pair is ~2.12 GB, above GitHub's free 1 GB
  allowance; use a paid data pack or a documented release fallback.
