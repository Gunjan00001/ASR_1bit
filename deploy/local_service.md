# Local deployment guide

Target: one machine with a GPU (CUDA) or CPU-only, single user or a small
number of concurrent streams. The service is the same FastAPI app the browser
demo uses; streaming is two-pass (incremental partials + one offline-refined
final transcript).

## 1. Install

```bash
git clone https://github.com/Gunjan00001/ASR_1bit.git /opt/onebit-asr
cd /opt/onebit-asr
scripts/install_local.sh            # venv, deps ([serve]), fetch+verify all weights
scripts/install_local.sh --minimal  # only ffn2bit + strategy_a + ffn2bit_robust_v3
scripts/install_local.sh --no-models  # skip weight download for now
```

Weights are stored in **Git LFS** at `deploy/models/<id>/model_packed.safetensors`
(and `artifacts/lm/word_lstm_lm_460h.pt`), so a clone made with Git LFS already
has every profile. If the clone omitted LFS objects, `install_local.sh` (or
`python scripts/fetch_models.py --all`) downloads them from the `v2.1.0` release
and verifies every SHA-256. After the first install, use `./start.sh` (macOS/Linux) or
`python start.py` / `.\start.ps1` (Windows) to start the server; the
cross-platform launcher creates `.venv` and fetches missing weights if needed.

`install_local.sh` requires Python >= 3.11 (3.12/3.13 tested; PyAV ships
abi3 Windows wheels that also work on Python 3.14), then
`.venv/bin/python scripts/fetch_models.py` downloads the two packed weight
assets from the GitHub release (`v2.1.0`) and verifies the SHA-256 from
`deploy/models/<id>/SHA256SUMS`.

Tested stack: Python 3.13, torch 2.11+cu126, transformers 4.57.6, fastapi
0.143, uvicorn 0.54, soundfile 0.14. CPU-only works with `torch` from PyPI.

## 2. Run

```bash
.venv/bin/python scripts/run_streaming_app.py --host 127.0.0.1 --port 7860 --device auto
```

- `--device auto` uses CUDA when available, else CPU.
- `ONEBIT_AUDIO_DECODER=soundfile` is recommended (avoids the optional
  torchcodec/FFmpeg dependency for audio decoding).
- Open `http://127.0.0.1:7860/app` for the simple end-user page (record/upload,
  live partials, two-pass final, copy/download) or `http://127.0.0.1:7860` for
  the research demo; or use the WebSocket
  `/ws/stream?model_id=ffn2bit_robust_v3&current_s=1.0&left_s=0.4&right_s=0.16&chunk_ms=320`.
  If a reverse proxy/tunnel does not forward WebSocket upgrades, open `/app?transport=http`
  (HTTP `/api/stream/start|chunk|stop` fallback, same two-pass final).
- Runtime logs (requests, decode fallback warnings, transcripts, errors with
  tracebacks, and Uvicorn output) are written to `logs/app.log`. Documented
  incidents are in [`../ERRORS.md`](../ERRORS.md).
- File uploads: WAV, FLAC, OGG/Opus, MP3, M4A/M4B/MP4/AAC, 3GP/3GA/AMR, WebM, WMA, AIFF.
  M4A/AAC uses the PyAV (`av`) fallback installed with the `serve` extra
  (bundled FFmpeg); torchcodec/system FFmpeg are optional extras.

Checks:

```bash
curl -s http://127.0.0.1:7860/api/health    # {"ok": true, ...}
curl -s http://127.0.0.1:7860/api/version   # version, git sha, defaults, models
curl -s http://127.0.0.1:7860/api/models    # ffn2bit, strategy_a, fp32 (if present)
```

## 3. Run as a service (systemd)

```bash
sudo cp deploy/onebit-asr.service /etc/systemd/system/onebit-asr.service
sudo systemctl daemon-reload
sudo systemctl enable --now onebit-asr
journalctl -u onebit-asr -f
```

Edit `WorkingDirectory`/`ExecStart` in the unit if the checkout is not
`/opt/onebit-asr`. Put a TLS reverse proxy (nginx/caddy) in front for any
non-loopback exposure; the demo has no built-in authentication.

## 4. Containers (optional)

```bash
# CPU-only torch (much smaller download): add
#   --build-arg PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu
podman build -f deploy/Dockerfile -t onebit-asr:local .
# weights bind-mounted, CPU run:
podman run --rm -p 7860:7860 \
  -v "$PWD/deploy/models:/app/deploy/models:ro" \
  -v "$PWD/checkpoints:/app/checkpoints:ro" \
  onebit-asr:local
# GPU (requires NVIDIA container toolkit):
podman run --rm --device nvidia.com/gpu=all -p 7860:7860 \
  -v "$PWD/deploy/models:/app/deploy/models:ro" onebit-asr:local
```

`deploy/compose.yaml` wires the same mounts for `podman compose` / `docker
compose`. Weight blobs are never baked into the image. On older kernels
(e.g. 4.18) where podman's default `runc` stalls in rootless mode, a static
`crun` binary passed as `--runtime /path/to/crun` works; if the checkout lives
on a network filesystem that cannot be bind-mounted in the user namespace,
copy `deploy/models` to local disk first (verified with podman 4.4 + crun 1.32).

## 5. Configuration (environment / WebSocket query)

| variable | default | meaning |
|---|---|---|
| `ONEBIT_AUDIO_DECODER` | datasets/torchcodec | `soundfile` avoids torchcodec for FLAC audio |
| `ONEBIT_CACHE_PACKED_WEIGHTS` | **1** (on) | expand packed weights once: RTF ~0.07, +1.3 GB GPU; `0` disables |
| `ONEBIT_RESCORE_LM` | unset | path to `artifacts/lm/librispeech_train100_trigram.json`: +0.09 pp on the final, ~1.9 s/utt |
| `ONEBIT_RESCORE_ALPHA` / `ONEBIT_RESCORE_BETA` | 0.15 / 0.5 | rescoring weights tuned on dev |
| `ONEBIT_RESCORE_NEURAL_LM` | unset | optional word-LSTM checkpoint (`scripts/fetch_models.py --lm`); full test-clean 2.577% vs greedy 2.585%, behind the trigram — prefer `ONEBIT_RESCORE_LM` |
| `ONEBIT_VAD` | `auto` | end-of-utterance/pause detector: `auto` (Silero neural JIT/ONNX if installed, else energy), `silero`, `energy` |
| `ONEBIT_VAD_THRESHOLD` | 0.5 | Silero speech probability threshold |
| `ONEBIT_PARTIAL_MODE` | `incremental` | `full` refreshes partials from the whole received prefix (more accurate partials, slower for long audio) |
| `ONEBIT_PARTIAL_MODEL` | unset | optional auxiliary model id whose logits drive live partials while the primary/canonical model still performs the final offline pass (e.g. `ffn2bit_causal`; doubles loaded model memory) |
| `ONEBIT_CHUNKWISE_FRAMES` | unset | optional override to enable block-causal attention on any loaded model (research/tests; normally set by model metadata `chunkwise`) |
| `ONEBIT_MAX_BATCH_SIZE` | 8 | concurrent sessions batched per encoder forward (`1` disables batching) |
| `ONEBIT_BATCH_WAIT_MS` | 2.0 | microbatch collection window |
| `ONEBIT_GIT_SHA` | git rev-parse | shown by `/api/version` in containers |

Streaming defaults (query overridable): `chunk_ms=320`, `current_s=1.0`,
`left_s=0.4`, `right_s=0.16`, `vad=auto`, `partial_mode=incremental`, and
model `ffn2bit_robust_v3` when installed (otherwise `ffn2bit`). Both `/app`
and the `/` research demo capture raw microphone audio with browser
AEC/NS/AGC disabled, downmix all channels, and expose a microphone selector.
The end-user page `/app` exposes the VAD backend and accurate-partials option
under **Options**.

## 6. Resource expectations (A100-SXM4-80GB, cached weights)

- GPU: ~3.2 GB peak with cache; ~0.12-0.22 s finalization; cached RTF 0.069.
- CPU/edge: measured real-time with cached weights on 8 threads of an Intel
  Xeon Gold 6338 (64-core node): **RTF 0.43**, first partial 0.33 s, two-pass
  finalization 0.50 s on 2 dev utterances (job 20361, `results/stateful_cpu_2.json`).
  Without the cache (per-forward FP32 expansion) CPU is much slower (RTF ~16 on
  a loaded login node in an early smoke). No bitwise low-bit kernel is included.
- Memory grows with one accumulated audio buffer per active session
  (`full_audio_chunks`, kept for the two-pass final pass); sessions should be
  finalized/reset between utterances (the browser client does this).

## 7. Troubleshooting

- **`model_packed.safetensors` missing** → run `scripts/fetch_models.py`; the
  manager falls back to `checkpoints/` when present locally.
- **`torchcodec` ImportError on audio load** → `ONEBIT_AUDIO_DECODER=soundfile`
  for dataset loading; serving uploads no longer need torchcodec (the `av`
  PyAV fallback is installed with `serve` and bundles FFmpeg).
- **M4A/AAC upload fails to decode** → ensure `av` is installed
  (`pip install -e ".[serve]"`); check `logs/app.log` for the
  soundfile/torchcodec/pyav reasons, or convert to WAV/FLAC/OGG/MP3.
- **CUDA not available inside a container** → install/configure the NVIDIA
  container toolkit and pass the GPU device; use `--device cpu` otherwise.
- **`/api/models` shows fp32 unavailable** → fp32 reference weights are 2.37 GB
  and are not a release asset; they need a local checkpoint.

## 8. Security, limits and metrics (P6)

All opt-in via environment variables (zero-config local demo unchanged):

| variable | default | meaning |
|---|---|---|
| `ONEBIT_API_KEY` | unset | require `X-API-Key` header or `?api_key=`; `/`, `/api/health`, `/api/version`, `/metrics`, `/static/*` stay open. WebSocket closes with 4401 on mismatch. |
| `ONEBIT_MAX_STREAMS` | 8 | maximum concurrent streaming WebSocket sessions; excess get a JSON error and close 4429. |
| `ONEBIT_WS_IDLE_TIMEOUT` | 300 s | close a session that sends no message for this long (0 disables). |
| `ONEBIT_MAX_WS_BYTES` | 8 MiB | reject oversized binary WebSocket frames. |

`/metrics` exposes Prometheus text metrics: `onebit_http_requests_total`,
`onebit_transcribe_seconds`, `onebit_streams_total`, `onebit_active_streams`,
`onebit_stream_duration_seconds`, `onebit_stream_finalize_seconds`,
`onebit_stream_errors_total`.

The WebSocket query also accepts `auto_segment=1` (stateful mode): when the
energy end-of-utterance hint fires, the server finalizes the segment (two-pass
final), emits the `final` event, resets the session, and sends
`{"type": "segment_reset"}`; this bounds memory on long recordings and emits a
final per segment. Default off.

Put a TLS reverse proxy in front for non-loopback exposure; the API key is
sent in headers/query and needs TLS to be meaningful.

## 9. Model profiles: clean vs noisy audio

`deploy/models/` ships clean and noise-robust profiles (all load as `model_id`
on `/ws/stream` and `/api/transcribe`):

| model id | clean dev-256 WER | noise / babble / reverb | use when |
|---|---:|---|---|
| `ffn2bit` | **2.46%** (full test-clean 2.58%) | white10 11.3%, white5 30.4%, babble10 18.3%, babble5 52.0%, reverb03 5.79%, reverb06 22.0% | clean or near-field speech |
| `ffn2bit_robust` (v1) | 2.63% (full test-clean 2.73%) | white10 7.9%, white5 17.9%, babble10 7.6%, babble5 28.3%, reverb03 5.75%, reverb06 15.3% | noisy audio, small fine-tune |
| **`ffn2bit_robust_v2`** (20k train.360) | **2.364%** (full test-clean streaming **2.43%** / 0.68% CER) | white10 5.58%, white5 10.0%, babble10 7.98%, babble5 21.7%, babble0 65.9%, reverb03 4.31%, reverb06 9.65%, telephone 2.50% | noisy/reverberant audio |
| **`ffn2bit_robust_v3`** (40k continuation, **default for live UI/API when installed, recommended for noise**) | **2.345%** (full test-clean streaming **2.423%** / 0.67% CER) | white10 **5.40%**, white5 **9.92%**, babble10 **7.92%**, babble5 **21.22%**, babble0 **65.53%**, reverb03 **4.13%**, reverb06 **9.52%**, telephone **2.441%** (+0.10 pp) | noisy/reverberant audio; best accuracy across all conditions |
| `strategy_a` (sub-1 GB) | 2.73% (full test-clean 2.74%) | white10 14.7%, white5 35.1%, babble10 32.6%, reverb06 31.8%, telephone 4.23% | smallest clean profile |
| `strategy_a_robust` (sub-1 GB) | 2.94% (full test-clean fast **2.80%** / 0.78% CER) | white10 **7.63%**, white5 **16.0%**, babble10 **11.19%**, babble5 **34.0%**, reverb03 **5.59%**, reverb06 **13.2%**, telephone **3.31%** | noisy audio with the sub-1 GB profile |

Robust v2 was fine-tuned on 20k train.360 utterances for 4,000 steps (best
state step 3,000); v3 continues it for 4,000 more steps on 40k train.360
utterances (best step 2,000), same raw K=8 babble + white/reverb/telephone
augmentation. V3 dominates v2 on every streaming dev condition slightly and
improves full test-clean to 2.42%; strict noise gates still fail (clean and
telephone pass; see `docs/ROBUSTNESS.md`). Strategy A robust applies
the same recipe to the 115-layer 2-bit A model (clean +0.21 pp dev / +0.06 pp
full test-clean; telephone gate passes) while preserving canonical A.

Fetch profiles with `python scripts/fetch_models.py --models ffn2bit,ffn2bit_robust_v3`
(or `ffn2bit_robust_v2`, `strategy_a_robust`); assets in `v2.1.0`:
`ffn2bit_robust_v3_model_packed.safetensors` (SHA-256 `137f82a3…0af6a`),
`ffn2bit_robust_v2_model_packed.safetensors` (SHA-256 `d7d4ff73…d52d15b`),
`strategy_a_robust_model_packed.safetensors` (SHA-256 `fc78be14…39def94`),
`ffn2bit_robust_model_packed.safetensors` (SHA-256 `1704ae40…a6d43a8`).
