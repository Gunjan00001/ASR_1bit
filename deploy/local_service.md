# Local deployment guide

Target: one machine with a GPU (CUDA) or CPU-only, single user or a small
number of concurrent streams. The service is the same FastAPI app the browser
demo uses; streaming is two-pass (incremental partials + one offline-refined
final transcript).

## 1. Install

```bash
git clone https://github.com/Gunjan00001/ASR_1bit.git /opt/onebit-asr
cd /opt/onebit-asr
scripts/install_local.sh            # venv, deps ([serve]), fetch+verify weights
# or, without the download now:
scripts/install_local.sh --no-models
```

`install_local.sh` requires Python >= 3.11 (3.12/3.13 tested), then
`.venv/bin/python scripts/fetch_models.py` downloads the two packed weight
assets from the GitHub release (`v2.0.0`) and verifies the SHA-256 from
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
- Open `http://127.0.0.1:7860` in a browser, or use the WebSocket
  `/ws/stream?model_id=ffn2bit&current_s=0.5&chunk_ms=320`.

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
compose`. Weight blobs are never baked into the image.

## 5. Configuration (environment / WebSocket query)

| variable | default | meaning |
|---|---|---|
| `ONEBIT_AUDIO_DECODER` | datasets/torchcodec | `soundfile` avoids torchcodec for FLAC audio |
| `ONEBIT_CACHE_PACKED_WEIGHTS` | **1** (on) | expand packed weights once: RTF ~0.07, +1.3 GB GPU; `0` disables |
| `ONEBIT_RESCORE_LM` | unset | path to `artifacts/lm/librispeech_train100_trigram.json`: +0.09 pp on the final, ~1.9 s/utt |
| `ONEBIT_RESCORE_ALPHA` / `ONEBIT_RESCORE_BETA` | 0.15 / 0.5 | rescoring weights tuned on dev |
| `ONEBIT_GIT_SHA` | git rev-parse | shown by `/api/version` in containers |

Streaming defaults (query overridable): `chunk_ms=320`, `current_s=0.5`,
`left_s=0.8`, `right_s=0.32`.

## 6. Resource expectations (A100-SXM4-80GB, cached weights)

- GPU: ~3.2 GB peak with cache; ~0.12-0.22 s finalization; cached RTF 0.069.
- CPU: works but slow (packed runtime expands to FP32); expect far above
  real time on a single stream. No bitwise low-bit kernel is included.
- Memory grows with one accumulated audio buffer per active session
  (`full_audio_chunks`, kept for the two-pass final pass); sessions should be
  finalized/reset between utterances (the browser client does this).

## 7. Troubleshooting

- **`model_packed.safetensors` missing** → run `scripts/fetch_models.py`; the
  manager falls back to `checkpoints/` when present locally.
- **`torchcodec` ImportError on audio load** → `ONEBIT_AUDIO_DECODER=soundfile`.
- **CUDA not available inside a container** → install/configure the NVIDIA
  container toolkit and pass the GPU device; use `--device cpu` otherwise.
- **`/api/models` shows fp32 unavailable** → fp32 reference weights are 2.37 GB
  and are not a release asset; they need a local checkpoint.
