# Deployment notes

The live demo is launched with:

```bash
.venv/bin/python scripts/run_streaming_app.py --host 127.0.0.1 --port 7860 --device auto
```

The model package directories are in `models/`. Large packed weights are LFS
tracked, not ordinary Git blobs. If LFS is unavailable, local development uses
the verified v2 artifacts under `checkpoints/` as a fallback.

GitHub free-tier LFS capacity is 1 GB storage / 1 GB monthly bandwidth. The two
selected artifacts total ~2.12 GB, so a paid data pack or an explicitly
documented release-asset fallback is required for both. Do not commit partial
weights.

## Streaming behaviour and defaults (2026-12-17)

The live demo is **two-pass streaming**:

- **Partials** come from the incremental stateful CTC decoder over bounded
  left/current/right context.
- **The final transcript** is refined by one offline full-utterance decode at
  finalize (`finalize()`), so its WER equals the model's offline WER.
- Live defaults: `current_s=1.0` s, `left_s=0.4` s, `right_s=0.16` s, `chunk_ms=320`, default model `ffn2bit_robust_v3` (falls back to `ffn2bit` if robust v3 is not installed).
- The packed-weight cache is **on by default** (`ONEBIT_CACHE_PACKED_WEIGHTS=0`
  disables it): identical WER, serving RTF ~0.07 vs ~1.02 uncached, ~1.3 GB
  extra device memory.

Measured (256 dev-clean utts, seed 42):

| model | final WER | partial WER | finalization | RTF (cached) |
|---|---:|---:|---:|---:|
| ffn2bit (2-bit FFN) | 2.46% | 10.94% | 0.14 s | 0.069 |
| strategy_a | 2.73% | 8.48% | 0.13 s | 0.068 |

Full test-clean (2,620 utts): final **2.58%** (ffn2bit) / **2.74%** (strategy_a),
equal to offline; CER 0.73% / 0.76%.

### Optional LM rescoring of the final transcript

Set `ONEBIT_RESCORE_LM=artifacts/lm/librispeech_train100_trigram.json` (or pass
`rescore_lm=` to the WebSocket query) to rescore the final offline pass with
the 100 h word-trigram LM. Full test-clean: **2.58% -> 2.49%**. Cost ~1.9 s per
utterance (CPU beam search). Default is off. Do not use the 460 h 4-gram: it
overfit dev and did not transfer (documented in `docs/LM_RESCORING.md`).

### Smoke checks

```bash
curl -s http://127.0.0.1:7860/api/health
curl -s http://127.0.0.1:7860/api/models
```

Both must answer before a browser session; `/api/models` lists `ffn2bit`,
`strategy_a` and `fp32` (weights resolved from LFS or the local v2 fallback).

### Runtime logs and errors

`scripts/run_streaming_app.py` writes application and Uvicorn logs to
`logs/app.log`. File uploads accept WAV, FLAC, OGG/Opus, MP3, M4A/M4B/MP4/AAC,
3GP/3GA/AMR, WebM, WMA, and AIFF. M4A/AAC decodes on a fresh install via the bundled-FFmpeg
PyAV (`av`) fallback; torchcodec + FFmpeg DLLs and
`scripts/setup_windows_ffmpeg.ps1` are optional extras for datasets/torchcodec
streaming. Transcription requests,
decode fallback warnings, transcripts, and failures with tracebacks are logged
there. Documented incidents live in [`../ERRORS.md`](../ERRORS.md).

## Installing on a local machine (GPU or CPU)

See [`local_service.md`](local_service.md) for the full guide. Short version:

```bash
scripts/install_local.sh          # venv + [serve] deps + fetched, verified weights
.venv/bin/python scripts/run_streaming_app.py --host 127.0.0.1 --port 7860 --device auto
curl -s http://127.0.0.1:7860/api/health
curl -s http://127.0.0.1:7860/api/version
```

Weights are published as GitHub **release assets** (`v2.1.0`) — the packed
artifacts are 1.13 GB and 0.99 GB, under GitHub's 2 GiB per-file limit.
`scripts/fetch_models.py` downloads `ffn2bit_model_packed.safetensors` and
`strategy_a_model_packed.safetensors`, verifies the SHA-256 against
`deploy/models/<id>/SHA256SUMS`, and installs them as
`deploy/models/<id>/model_packed.safetensors`. The fp32 reference (2.37 GB) is
not a release asset; use a local checkpoint if needed. Container and systemd
assets: `deploy/Dockerfile`, `deploy/compose.yaml`, `deploy/onebit-asr.service`.
