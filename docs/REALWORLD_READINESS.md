# Real-world readiness report — One-Bit ASR streaming service

**Date:** 2026-12-18 · **Branch:** `main` · **Release:** `v2.0.0` (three weight assets: `ffn2bit`, `strategy_a`, `ffn2bit_robust`).

## Verdict in one paragraph

The service is **deployable on a local machine (GPU or CPU) for clean English
speech**, with zero-config install, verified weight distribution, CI, auth,
metrics, bounded streams and real-time CPU/GPU serving. Noise and reverb
robustness remain the open weakness: the clean-trained model degrades sharply
in noise, and a noise/reverb-augmented fine-tune (`ffn2bit_robust`) recovers
22-58% relative under noise but still misses the strict pre-set gates and costs
+0.17 pp on clean. Ship `ffn2bit` for clean audio, `ffn2bit_robust` for noisy
audio; do not claim general far-field/noisy robustness yet.

## Gate scorecard

| area | gate | measured | status |
|---|---|---|---|
| accuracy (clean) | full test-clean final = offline | 2.58% FFN / 2.74% A, `final==offline` on all 2,620 | **pass** |
| accuracy (final pass) | opt-in LM rescoring | full test-clean 2.58% -> 2.49% | pass (opt-in) |
| accuracy (robust profile) | full test-clean final = offline | `ffn2bit_robust` 2.73& / CER 0.78%, equals offline (+0.15 pp vs clean model) | measured |
| distribution | fresh checkout -> weights -> run | release `v2.0.0` assets fetched + SHA verified (5 min); local install script; `/api/version` | **pass** |
| CI | tests + lint on push | 232 tests locally; CI green (pytest + ruff) | **pass** |
| packaging | local install, container, systemd | `install_local.sh`, `Dockerfile`, `compose.yaml`, `onebit-asr.service` | pass for install/systemd; **container build not verifiable on this login node** (no docker; rootless podman lacks a subuid range: `lchown /etc/gshadow: invalid argument`) |
| latency (GPU) | cached RTF <= 0.1, finalize <= 0.35 s | n=1 session RTF 0.27 (load-test), finalize 0.34 s | pass |
| capacity | >=4 concurrent real-time streams per A100 | n=4: wall 5.8 s for 5 s audio, finalize p95 0.96 s, 0 errors | **pass** |
| capacity | n=8/n=16 graceful | 0 errors; finalize p95 3.8 s / 10.6 s; not real-time overall at n>=8 | partial |
| CPU/edge | real-time on 8 threads | RTF 0.43, first partial 0.33 s, finalize 0.50 s (Xeon Gold 6338) | **pass** |
| long-form | split without unbounded memory, WER +<=0.5 pp | 131 s -> 20 auto-segments, WER 3.51% vs 3.19% (+0.32 pp), RSS flat | **pass** |
| robustness (clean model) | 10 dB <=1.5x clean, 5 dB <=2x clean, reverb03 <=1.5x | white10 4.6x, babble10 7.4x, babble5 21x, reverb03 2.35x | **fail** |
| robustness (fine-tuned) | same gates + clean <=2.60% | white10 3.0x, babble10 2.9x, reverb03 2.18x, clean 2.63% | **fail (much better, not all gates)** |
| security/ops | opt-in auth, limits, metrics, timeouts | `ONEBIT_API_KEY`, `ONEBIT_MAX_STREAMS`, idle timeout, frame limit, `/metrics`, `auto_segment` | **pass** |
| test suite | all green | **232 passed** | **pass** |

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
- **Baseline preserved:** `ffn2bit` / `strategy_a` / fp32 metadata, checksums,
  and the canonical 2.58%/2.74% full test-clean results are unchanged.

## Measured numbers (where to look)

| item | result | artifact |
|---|---|---|
| clean streaming final (full test-clean) | 2.58% FFN / 2.74% A, equals offline | `results/stateful_gpu_testclean_twopass.json` |
| partials @0.5 s | 10.94% / 8.48% | `results/stateful_gpu_256_current050.json` |
| clean model robustness (9 conditions) | fails noise gates | `results/robustness_dev.json`, `docs/ROBUSTNESS.md` |
| robust profile (9 conditions) | noise −22…−58% relative, clean +0.17 pp (full test-clean 2.73%), strict gates still fail | `results/robustness_dev_robust.json`, `results/stateful_gpu_testclean_robust.json` |
| load 1/4/8/16 streams (A100) | 0 errors; ~4 real-time streams; finalize p95 0.34/0.96/3.78/10.6 s | `results/load_test_n*.json`, `docs/LOAD_TEST.md` |
| CPU session | RTF 0.43, finalize 0.50 s on 8 threads | `results/stateful_cpu_2.json` |
| long-form 131 s | 20 segments, WER 3.51% vs 3.19% | `results/long_form_dev.json`, `docs/LONG_FORM.md` |

## Known gaps / not done

1. **Robustness gates** are not met even after one fine-tune; the robust profile
   is a trade-off (clean +0.17 pp) and has **not** been run on full test-clean.
   Strategy A has no robust variant. Telephone 8 kHz is bounded for FFN but
   +1.5 pp for A.
2. **No batching / parallel inference:** `logits_array` serializes forward passes
   behind a lock; real-time capacity is ~4 streams per A100. n=8/16 complete
   without errors but finalization latency grows (3.8 s / 10.6 s p95).
3. **VAD:** segmentation uses the energy EOU hint; a neural VAD (e.g. Silero)
   is the next improvement, especially in noise.
4. **Container build** was not executed on this node (no docker; podman present,
   no NVIDIA container toolkit). The Dockerfile/compose/systemd files are
   provided and CI validates install/test; a fresh container smoke is recommended
   on the target.
5. **Punctuation/casing:** output is normalized lowercase English (by design).
6. **LM rescoring** is opt-in (2.49% full test-clean, ~1.9 s/utt); the 460 h
   4-gram did not transfer. A neural LM is the untested next lever.
7. **Language/domain:** English LibriSpeech read speech; no low-resource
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
