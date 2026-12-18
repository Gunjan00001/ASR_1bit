# Real-world readiness report — One-Bit ASR streaming service

**Date:** 2026-12-18 · **Branch:** `main` · **Release:** `v2.0.0` (three weight assets: `ffn2bit`, `strategy_a`, `ffn2bit_robust`).

## Verdict in one paragraph

The service is **deployable on a local machine (GPU or CPU) for clean English
speech**, with zero-config install, verified weight distribution, CI, auth,
metrics, bounded streams and real-time CPU/GPU serving. A user-facing page is
at `/app`; the serving path now includes neural VAD (Silero, automatic
fallback to energy), request micro-batching for concurrent sessions, an opt-in
accurate-partials mode and opt-in neural-LM rescoring. Noise/reverb robustness
remains the open weakness: the clean-trained model degrades sharply in noise,
and a noise/reverb-augmented fine-tune (`ffn2bit_robust`, full test-clean
2.73%) recovers 22-58% relative under noise but still misses the strict pre-set
gates and costs +0.15 pp on clean. Ship `ffn2bit` for clean audio,
`ffn2bit_robust` for noisy audio; do not claim general far-field/noisy
robustness yet.

## Gate scorecard

| area | gate | measured | status |
|---|---|---|---|
| accuracy (clean) | full test-clean final = offline | 2.58% FFN / 2.74% A, `final==offline` on all 2,620 | **pass** |
| accuracy (final pass) | opt-in LM rescoring | trigram full test-clean 2.58% -> 2.49% (recommended); word-LSTM neural LM dev-256 2.31% vs greedy 2.46%, full test-clean 2.577% vs greedy 2.585% (does not beat trigram) | pass (opt-in, trigram recommended) |
| accuracy (robust profile) | full test-clean final = offline | `ffn2bit_robust` 2.73% / CER 0.78%, equals offline (+0.15 pp vs clean model) | measured |
| distribution | fresh checkout -> weights -> run | release `v2.0.0` assets fetched + SHA verified (5 min; optional `word_lstm_lm_460h.pt` LM asset via `--lm`); local install script; `/api/version` | **pass** |
| CI | tests + lint on push | 250 tests locally; CI green (pytest + ruff) | **pass** |
| packaging | local install, container, systemd | `install_local.sh`, `Dockerfile`, `compose.yaml`, `onebit-asr.service` | **pass**: image builds with rootless podman (2.82 GB, all 16 steps); full container smoke passed on this login node with static **crun 1.32** and models on local disk (`/` xfs): `/api/health` 200, `/app` 200, `/api/version`, `/api/models`, and `POST /api/transcribe` 200 with mounted `ffn2bit` packed weights. Default `runc` stalls on kernel 4.18 and beegfs bind mounts hang under crun; use crun + local-disk weights on this login node, normal docker/podman elsewhere |
| latency (GPU) | cached RTF <= 0.1, finalize <= 0.35 s | batched n=1: RTF 0.179, finalize 0.19 s; eval cached RTF 0.069 | **pass** |
| capacity | >=4 concurrent real-time streams per A100 | n=4 batched: wall 5.4 s for 5 s audio, finalize p95 0.39 s, 0 errors | **pass** |
| capacity | n=8/n=16 graceful | **batched**: n=8 wall 5.9 s, e2e RTF 1.06, finalize p95 0.62 s; n=16 0 errors, wall 7.0 s, finalize p95 1.57 s (was 3.8/10.6 s serialized) | **pass (improved)** |
| CPU/edge | real-time on 8 threads | RTF 0.43, first partial 0.33 s, finalize 0.50 s (Xeon Gold 6338) | **pass** |
| long-form | split without unbounded memory, WER +<=0.5 pp | 131 s -> 20 auto-segments, WER 3.51% vs 3.19% (+0.32 pp), RSS flat; Silero VAD recovers 4/4 segments at 10 dB noise where energy fires 0 (1 segment) | **pass** |
| partials | opt-in accurate partials | `partial_mode=full` dev-256: partial WER 10.94% -> **7.80%**, final unchanged 2.46%, RTF 0.149 | measured |
| VAD | neural VAD available/default | Silero VAD v6 (`vad=auto`, JIT or ONNX backend), energy fallback; clean control identical; noise gaps detected | **pass** |
| robustness (clean model) | 10 dB <=1.5x clean, 5 dB <=2x clean, reverb03 <=1.5x | white10 4.6x, babble10 7.4x, babble5 21x, reverb03 2.35x | **fail** |
| robustness (fine-tuned) | same gates + clean <=2.60% | white10 3.0x, babble10 2.9x, reverb03 2.18x, clean 2.63% | **fail (much better, not all gates)** |
| security/ops | opt-in auth, limits, metrics, timeouts | `ONEBIT_API_KEY`, `ONEBIT_MAX_STREAMS`, idle timeout, frame limit, `/metrics`, `auto_segment` | **pass** |
| test suite | all green | **250 passed** | **pass** |

## What was added in the hardening pass

- **P1 packaging/distribution:** GitHub release `v2.0.0` with both weight assets
  (1.13 GB + 0.99 GB, under the 2 GiB asset limit), `scripts/fetch_models.py`
  (download + SHA-256 verify; verified end-to-end from the real URLs),
  `scripts/install_local.sh`, `serve` extra, `deploy/Dockerfile`,
  `deploy/compose.yaml`, `deploy/onebit-asr.service`, `deploy/local_service.md`,
  `/api/version`, GitHub Actions CI (`pytest` + scoped `ruff`).
- **P2 robustness:** `scripts/robustness_eval.py` (9 conditions x 2 models,
  deterministic synthesis, paired bootstrap, leakage-guarded babble bank) and
  `docs/ROBUSTNESS.md`; noise/reverb-augmented fine-tune (`WaveformAugmenter`,
  collator hook, `configs/qat_ffn_2bit_robust.yaml`) and `ffn2bit_robust`.
- **P4 performance:** `scripts/load_test.py` + `docs/LOAD_TEST.md`; cached CLI
  default fix; CPU/edge timing.
- **P5 long-form:** `auto_segment=1` in the WebSocket server, `scripts/long_form_eval.py`,
  `docs/LONG_FORM.md`.
- **P6 hardening:** `src/onebit_asr/serving/hardening.py` (API key, Prometheus
  `/metrics`, stream cap, idle timeout, max frame size), tests, docs.
- **User frontend:** `frontend/user.html` served at `/app` (record/upload,
  live partials + two-pass final, copy/download, audio profile/device picker,
  VAD and accurate-partials options, optional API key).
- **Final hardening pass (2026-12-18):** neural VAD (`src/onebit_asr/serving/vad.py`,
  Silero optional dependency, `vad=auto` default), request micro-batching
  (`batching.py`, per-item rotary offsets, `ONEBIT_MAX_BATCH_SIZE=8`), accurate
  partials (`partial_mode=full`), word-LSTM neural LM rescoring
  (`neural_lm.py`, `train_word_lm.py`, `lm_rescore.py --neural-lm`), optional
  LM release asset.
- **Baseline preserved:** `ffn2bit` / `strategy_a` / fp32 metadata, checksums,
  and the canonical 2.58%/2.74% full test-clean results are unchanged.

## Measured numbers (where to look)

| item | result | artifact |
|---|---|---|
| clean streaming final (full test-clean) | 2.58% FFN / 2.74% A, equals offline | `results/stateful_gpu_testclean_twopass.json` |
| partials @0.5 s | 10.94% / 8.48% | `results/stateful_gpu_256_current050.json` |
| clean model robustness (9 conditions) | fails noise gates | `results/robustness_dev.json`, `docs/ROBUSTNESS.md` |
| robust profile (9 conditions) | noise −22…−58% relative, clean +0.17 pp (full test-clean 2.73%), strict gates still fail | `results/robustness_dev_robust.json`, `results/stateful_gpu_testclean_robust.json` |
| load 1/4/8/16 streams (A100, batched) | 0 errors; ≥8 real-time streams; finalize p95 0.19/0.39/0.62/1.57 s | `results/load_test_batched_n*.json`, `docs/LOAD_TEST.md` |
| accurate partials dev-256 | partial WER 7.80% (vs 10.94%), final 2.46%, RTF 0.149 | `results/stateful_gpu_256_partial_full.json` |
| neural VAD noise check | 10 dB noise: energy 0 EOU/1 segment, Silero 4 EOU/4 segments | `results/long_form_noise10_{energy,silero}.json` |
| container smoke | static crun 1.32, local-disk models, CPU: health/app/version/models 200, transcribe 200 (ffn2bit packed) | `logs` container run log (this pass) |
| neural LM rescoring | dev-256 2.307% vs greedy 2.461%; full test-clean 2.577% vs greedy 2.585% (trigram 2.492%) | `results/lm_rescore_ffn2bit_dev256_neural_lstm.json`, `results/lm_rescore_ffn2bit_testclean_neural_lstm.json` |
| CPU session | RTF 0.43, finalize 0.50 s on 8 threads | `results/stateful_cpu_2.json` |
| long-form 131 s | 20 segments, WER 3.51% vs 3.19% | `results/long_form_dev.json`, `docs/LONG_FORM.md` |

## Known gaps / not done

1. **Robustness gates** are still not met even after one fine-tune; the robust
   profile is a trade-off (clean +0.15 pp full test-clean) and has now been
   evaluated on full test-clean (2.73%). Strategy A has no robust variant.
   Telephone 8 kHz is mild for FFN (+0.42 pp) but +1.5 pp for Strategy A.
   Meeting 10 dB ≤1.5× clean / 5 dB ≤2× clean needs more than one 1,500-step
   fine-tune (next levers: stronger/longer augmentation, noise-conditioned
   selection or distillation).
2. **Batching** now covers concurrent sessions grouped by exact `(model_id,
   audio length)`; there is no priority/eviction scheduler, no FP16/quantized
   kernel, and sessions with different window lengths do not share a batch.
   Capacity is measured on an A100; re-measure on the target CPU/GPU.
3. **VAD** defaults to Silero when installed (energy fallback). Segmentation
   works in noise now; recognition WER in noise is still bounded by the
   acoustic model, and the fine-grained EOU threshold was not tuned per domain.
4. **Container runtime on this login node** required a static `crun` binary
   (podman 4.4's `runc` stalls on kernel 4.18) and weights copied off beegfs
   (bind-mounting `/home` hangs in crun); with those, health/app/version/
   models/transcribe all returned 200 on CPU. Standard Docker / newer rootless
   podman on a normal host does not need the workaround.
5. **Punctuation/casing:** output is normalized lowercase English (by design).
6. **LM rescoring** is opt-in (trigram 2.49% full test-clean, ~1.9 s/utt;
   neural word-LSTM dev-256 2.307%, full test-clean 2.577% — only −0.008 pp vs
   greedy and behind the trigram). The 460 h 4-gram also did not transfer.
   The trigram stays the recommended rescoring config; a stronger neural LM or
   n-gram+LSTM interpolation is the remaining lever.
7. **P3 chunkwise-causal fine-tune** was not launched (research; ~6 h GPU and
   new attention recipe). The measured serving-side alternative is
   `partial_mode=full`: partial WER 10.94% → 7.80% on dev-256 with final
   unchanged, at 2.2× encoder cost. Live partials are still provisional.
8. **Language/domain:** English LibriSpeech read speech; no low-resource
   languages, accents, custom vocabulary or speaker diarization.

## How to deploy

```bash
git clone https://github.com/Gunjan00001/ASR_1bit.git /opt/onebit-asr
cd /opt/onebit-asr
scripts/install_local.sh                 # venv + deps + fetch/verify v2.0.0 weights
.venv/bin/python scripts/run_streaming_app.py --host 127.0.0.1 --port 7860 --device auto
curl -s http://127.0.0.1:7860/api/health
curl -s http://127.0.0.1:7860/api/version
```

For the noise-robust profile, place its packed weights at
`deploy/models/ffn2bit_robust/model_packed.safetensors` and connect with
`model_id=ffn2bit_robust`. See `deploy/local_service.md` for systemd,
containers, auth/metrics env vars and the model trade-off table.
