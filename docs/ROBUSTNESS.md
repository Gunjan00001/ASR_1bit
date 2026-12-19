# P2 robustness evaluation (streaming ASR under realistic audio)

Status: harness implemented (`scripts/robustness_eval.py`), CPU unit tests,
and measured 256-utterance GPU results for both `ffn2bit` (below) and
`ffn2bit_robust` (see the fine-tune and full test-clean sections).

## What is measured

Every `(model, condition, utterance)` runs through the **same production
streaming path** as `scripts/eval_stateful.py`:

- `StatefulStreamingSession` with `chunk_ms=320`, `current_s=0.5`,
  `left_s=0.8`, `right_s=0.32`, `expect_sequence=True`.
- PCM is appended as little-endian float32 in 320 ms chunks (5,120 samples).
- `finalize(reference)` uses the two-pass offline-refined final transcript
  (`final_text`); the last streamed partial (`last_partial_text`) is taken from
  the `partial` event emitted during `append_pcm`.
- Audio is 16 kHz mono; utterance length is preserved by every condition so
  streaming timelines remain comparable.

Per condition the harness records corpus final/partial WER and CER, counts of
utterances whose hypothesis changed vs `clean`, and paired utterance bootstrap
CIs vs `clean` (10,000 resamples, seed 0). The `clean` condition is always
evaluated first, even if not requested, and is the paired baseline.

## Conditions

| name | definition |
|---|---|
| `clean` | unmodified audio |
| `white10`, `white5` | additive white Gaussian noise at 10 / 5 dB SNR |
| `babble10`, `babble5`, `babble0` | mix of K=8 random **training** utterances at 10 / 5 / 0 dB SNR |
| `reverb03`, `reverb06` | synthetic exponentially decaying-noise RIR, T60 = 0.3 / 0.6 s |
| `telephone8k` | 16 kHz → 8 kHz → 16 kHz round trip (narrow-band) |

All synthesis is numpy-only and deterministic from `--seed` plus a stable
SHA-256 derivation of `(condition family, utterance index, utterance id)`.
Within an utterance the white-noise and babble realizations are shared across
their SNR ladder (only the scaling changes), so 10/5/0 dB comparisons are
paired on the same noise.

### SNR definition

SNR is defined over the whole utterance:

```
SNR_dB = 10 * log10( mean(signal^2) / mean(added_noise^2) )
```

`mix_at_snr(signal, noise, snr_db)` tiles/crops the noise to the signal
length and scales it to hit the target exactly (units tests verify < 1e-4 dB
error). Inputs with zero energy are rejected loudly rather than silently
producing invalid audio.

### Reverb and telephone

- `synthetic_rir(sr, t60_s, seed)` generates `round(sr * t60_s)` samples of
  Gaussian noise multiplied by `10^(-3 t / T60)` (60 dB decay at `T60`),
  normalized to unit energy. `apply_reverb` convolves by FFT (`rfft`/`irfft`)
  and truncates to the original utterance length.
- `telephone_roundtrip` reuses the serving resampler
  (`onebit_asr.serving.audio.resample_mono`) to go 16 kHz → 8 kHz → 16 kHz
  and trims/pads to the original sample count (torchaudio can return one extra
  sample for odd-length inputs; length is forced to match).

## Leakage rule (babble)

Babble must never contain an evaluation utterance:

1. `--split dev` loads the pinned validation subset (`load_dev_subset`), and
   `--split test` loads test-clean (`load_test_subset`), both with seed 42.
2. The babble bank is loaded **only** from `train.100` via
   `load_train_subset` (the existing leakage guard rejects validation/test
   splits).
3. `build_babble_bank(train_samples, eval_ids, k=8)` additionally filters out
   any utterance whose ID is in the current evaluation subset and raises if
   fewer than K=8 non-eval training utterances remain. It can therefore never
   silently fall back to eval audio.
4. `select_babble_sources` deterministically picks K=8 distinct bank
   utterances per `(seed, utterance key)`; `synthesize_babble` averages them
   after a deterministic random offset crop/tile to the target length, and
   `mix_at_snr` scales the mixture to the requested SNR.
5. The JSON config records `babble.k=8`, `pool_size=32`,
   `source_split="train.100"`, and `excludes_eval_ids=true`; every row records
   the eval sample `id`.

`test-other` is not part of this harness: the cached LibriSpeech `clean`
config only contains `validation`, `test`, `train.100`, and `train.360`
(`test-other` lives in the separate `other` config, which is not cached). No
existing loader/source file was modified.

## How to run

CPU unit tests (fast, no model loaded):

```bash
PYTHONPATH=src ONEBIT_AUDIO_DECODER=soundfile \
  ~/miniconda3/bin/python -m pytest tests/test_robustness_noise.py -q
```

GPU evaluation (main agent; use the same environment as `eval_stateful.py`):

```bash
PYTHONPATH=src ONEBIT_AUDIO_DECODER=soundfile python scripts/robustness_eval.py \
  --model ffn2bit,strategy_a \
  --split dev --n 256 --seed 42 \
  --device cuda --cache-weights \
  --conditions clean,white10,white5,babble10,babble5,babble0,reverb03,reverb06,telephone8k \
  --out results/robustness_dev.json
```

Use `--split test --out results/robustness_test.json` for test-clean.
`--conditions` accepts any comma-separated subset of the names above;
`clean` is always added as the first condition. `--n 1 --device cpu` is a
functional smoke check (slow on CPU; measured ~6 minutes for clean+white10
with cached weights).

## Expected JSON schema (`schema_version: 1`)

```json
{
  "schema_version": 1,
  "phase": "P2 robustness evaluation (stateful streaming)",
  "timestamp_utc": "ISO-8601 UTC",
  "git_head": "commit sha or null",
  "platform": "platform.platform()",
  "python": "3.11.x",
  "device": "cuda|cpu",
  "device_name": "GPU name or cpu",
  "split": "dev|test",
  "n": 256,
  "seed": 42,
  "test_used": false,
  "model_ids": ["ffn2bit"],
  "conditions": ["clean", "..."],
  "condition_specs": { "<name>": { "kind": "...", "...": "..." } },
  "config": {
    "chunk_ms": 320, "current_s": 0.5, "left_s": 0.8, "right_s": 0.32,
    "sample_rate": 16000,
    "streaming_session": "StatefulStreamingSession",
    "two_pass_finalize": true,
    "cache_packed_weights": true,
    "babble": {"k": 8, "pool_size": 32, "source_split": "train.100",
               "excludes_eval_ids": true, "seed": 42},
    "bootstrap": {"repeats": 10000, "seed": 0}
  },
  "elapsed_s": 0.0,
  "models": {
    "<model_id>": {
      "load": {"model_id": "...", "cached": false, "device": "...", "...": "..."},
      "conditions": {
        "<condition>": {
          "n": 256,
          "final_wer": 0.0, "final_cer": 0.0,
          "partial_wer": 0.0, "partial_cer": 0.0,
          "changed_final_vs_clean": 0,
          "changed_partial_vs_clean": 0,
          "bootstrap_vs_clean": {
            "repeats": 10000, "seed": 0,
            "final_wer": {
              "n": 256, "repeats": 10000, "seed": 0,
              "delta_pp": 0.0, "mean_pp": 0.0,
              "ci95_pp": [0.0, 0.0], "p_not_worse": 1.0
            },
            "final_cer":   {"delta_pp": 0.0, "ci95_pp": [0.0, 0.0], "...": "..."},
            "partial_wer": {"delta_pp": 0.0, "ci95_pp": [0.0, 0.0], "...": "..."},
            "partial_cer": {"delta_pp": 0.0, "ci95_pp": [0.0, 0.0], "...": "..."}
          },
          "rows": [
            {
              "id": "1988-24833-0026",
              "reference": "normalized reference",
              "final_text": "normalized final",
              "last_partial_text": "normalized last partial",
              "final_text_source": "offline_refined|incremental",
              "rtf": 0.0, "processing_s": 0.0, "finalization_latency_s": 0.0
            }
          ]
        }
      }
    }
  }
}
```

`bootstrap_vs_clean.*.delta_pp` is `condition - clean` in percentage points
(positive = degradation), computed by resampling utterance indices with
replacement and keeping the same indices for both systems. `p_not_worse` is
the fraction of bootstrap deltas `<= 0` (small values indicate the condition
is reliably worse than clean). Delta and CI are in percentage points; headline
WER/CER fields are fractions (`0.0–1.0`).

## Measured results (job 20354, 256 dev-clean utts, seed 42)

`ffn2bit` and `strategy_a`, production streaming session (current 0.5 s, left
0.8 s, right 0.32 s, chunk 320 ms, cached weights, two-pass finalize). WER/CER
in percent. `Δ` is the paired final-WER delta vs `clean`, percentage points
with a 95% bootstrap CI (10k resamples, seed 0). A positive Δ is worse.

| model | condition | n | final WER | final CER | partial WER | partial CER | changed utts | Δ final pp [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---|
| ffn2bit | clean | 256 | 2.46 | 0.68 | 10.94 | 4.63 | 0 | +0.00 [0.00, 0.00] |
| ffn2bit | white10 | 256 | 11.30 | 4.87 | 36.83 | 18.49 | 166 | +8.84 [7.37, 10.45] |
| ffn2bit | white5 | 256 | 30.35 | 17.01 | 57.75 | 34.06 | 228 | +27.89 [24.46, 31.61] |
| ffn2bit | babble10 | 256 | 18.26 | 10.29 | 51.25 | 30.14 | 224 | +15.80 [13.72, 18.14] |
| ffn2bit | babble5 | 256 | 52.00 | 32.19 | 83.14 | 54.01 | 251 | +49.54 [45.43, 53.76] |
| ffn2bit | babble0 | 256 | 91.96 | 64.45 | 109.40 | 77.37 | 255 | +89.50 [85.79, 93.20] |
| ffn2bit | reverb03 | 256 | 5.79 | 2.23 | 32.08 | 15.27 | 125 | +3.33 [2.59, 4.17] |
| ffn2bit | reverb06 | 256 | 22.05 | 11.04 | 62.71 | 34.99 | 232 | +19.59 [17.48, 21.92] |
| ffn2bit | telephone8k | 256 | 2.88 | 0.86 | 13.96 | 5.95 | 37 | +0.42 [0.18, 0.69] |
| strategy_a | clean | 256 | 2.73 | 0.77 | 8.48 | 3.54 | 0 | +0.00 [0.00, 0.00] |
| strategy_a | white10 | 256 | 14.71 | 6.69 | 32.85 | 16.04 | 186 | +11.98 [10.33, 13.75] |
| strategy_a | white5 | 256 | 35.12 | 19.37 | 54.63 | 31.15 | 236 | +32.39 [29.44, 35.55] |
| strategy_a | babble10 | 256 | 32.60 | 19.93 | 51.90 | 31.63 | 243 | +29.87 [27.18, 32.80] |
| strategy_a | babble5 | 256 | 71.36 | 45.61 | 84.06 | 54.78 | 255 | +68.63 [64.23, 73.09] |
| strategy_a | babble0 | 256 | 102.11 | 70.86 | 108.65 | 76.36 | 256 | +99.38 [96.18, 102.83] |
| strategy_a | reverb03 | 256 | 7.48 | 2.78 | 22.91 | 10.44 | 146 | +4.75 [3.87, 5.72] |
| strategy_a | reverb06 | 256 | 31.81 | 16.79 | 59.02 | 32.20 | 239 | +29.08 [26.68, 31.59] |
| strategy_a | telephone8k | 256 | 4.23 | 1.33 | 12.32 | 5.32 | 85 | +1.50 [1.03, 2.04] |

### What this says

- **Clean is reproduced exactly** (2.46% / 2.73%; zero changes vs itself).
- **Noise is the dominant weakness**: at 10 dB white noise the FFN model goes
  from 2.46% to **11.30%** (4.6×), at 10 dB babble to **18.26%** (7.4×); at
  5 dB babble 52.0%, at 0 dB babble 92.0%. Strategy A is consistently worse
  under noise (e.g. babble10 32.6%).
- **Reverberation** hurts: T60 0.3 s -> 5.79%, T60 0.6 s -> 22.05% (FFN).
- **Telephone 8 kHz is mild** for FFN (+0.42 pp, 2.88%) and larger for A
  (+1.50 pp, 4.23%).
- Ladders are monotonic (white10<white5, babble10<5<0, reverb03<06) for both
  models. No rows were skipped; all n=256.
- Partial WER degrades similarly and stays above final WER as expected.

## Gates (after measurement)

| gate | threshold | measured | status |
|---|---|---|---|
| clean final WER matches reference `eval_stateful.py` (2.461 / 2.730) | exact | 2.461 / 2.730 | pass |
| clean changed utterances vs itself | 0 | 0 / 0 | pass |
| white10 < white5 monotonic | yes | 11.30 < 30.35 / 14.71 < 35.12 | pass |
| babble 10 < 5 < 0 dB monotonic | yes | 18.26 < 52.00 < 91.97 / 32.60 < 71.36 < 102.12 | pass |
| reverb 0.3 < 0.6 s monotonic | yes | 5.79 < 22.05 / 7.48 < 31.82 | pass |
| telephone8k degradation | <= +0.5 pp (FFN) | +0.42 / +1.50 | pass (FFN), fail (A) |
| **10 dB noise degradation** | **<= 1.5× clean** | **white10 4.6×, babble10 7.4× (FFN)** | **fail** |
| **5 dB noise degradation** | **<= 2× clean** | **white5 12.3×, babble5 21.1× (FFN)** | **fail** |
| reverb T60 0.3 s | <= 1.5× clean | 2.35× (FFN) | fail |

**Verdict: the clean baseline fails the robustness gates.** The next step is
noise/reverb-augmented fine-tuning of the 2-bit FFN (the accuracy winner) and
re-running this exact matrix; promote the hardened model only if it recovers
the noise conditions without regressing clean beyond 2.60%. Strategy A is the
sub-1 GB variant and would need its own fine-tune if it is to ship.

Artifacts: `results/robustness_dev.json` (per-utterance rows, provenance,
paired bootstrap), `logs/robustness_dev.log`.

## Unit test coverage

`tests/test_robustness_noise.py` (12 tests, CPU-only) checks:

- `mix_at_snr` actually hits 0/5/10 dB SNR, handles short noise, rejects
  zero-energy inputs.
- deterministic condition synthesis; white-noise SNR ladder is paired;
  `clean` returns an unchanged copy.
- babble bank excludes eval IDs, raises if fewer than K=8 remain, selection is
  deterministic and never returns eval IDs; babble condition hits target SNR.
- RIR length = `round(sr * T60)`, unit energy, deterministic seeds, decay
  direction; `apply_reverb` preserves length and is deterministic.
- telephone round-trip preserves length for even and odd inputs.
- corpus metric aggregation, per-utterance error counts, changed counts,
  paired bootstrap determinism/point estimate/CI vs clean, and condition
  parsing (clean always first).

## Robust fine-tune: `ffn2bit_robust` (job 20360 train, 20367 re-eval)

Started from `checkpoints/qat_ffn_mixed_2bit_full`; 1,500 steps at lr 1e-5
with on-the-fly waveform augmentation (50% clean, 20% white 0-15 dB, 20%
train-speaker babble 0-15 dB, 10% synthetic reverb T60 0.1-0.6 s; babble bank
64 train utterances, seed +17). Packed and verified bit-exact (0 logit diff,
2/2 decoded match) and registered as `deploy/models/ffn2bit_robust`.

Dev-256 clean trajectory: step 500 2.83%, step 1000 2.73%, step 1500 **2.61%**
(best state = final; the original model is 2.46%). Same 256 dev-clean
utterances and conditions as the baseline:

| condition | `ffn2bit` | `ffn2bit_robust` | delta (pp) | relative |
|---|---:|---:|---:|---:|
| clean | 2.46% | 2.63% | +0.17 | +7% |
| white10 | 11.30% | **7.92%** | −3.38 | −30% |
| white5 | 30.35% | **17.94%** | −12.42 | −41% |
| babble10 | 18.26% | **7.61%** | −10.65 | −58% |
| babble5 | 52.00% | **28.26%** | −23.74 | −46% |
| babble0 | 91.96% | **71.88%** | −20.09 | −22% |
| reverb03 | 5.79% | 5.75% | −0.04 | −1% |
| reverb06 | 22.05% | **15.34%** | −6.71 | −30% |
| telephone8k | 2.88% | 2.90% | +0.02 | +1% |

**Gate verdict:** strict pre-set gates (10 dB ≤1.5× clean, 5 dB ≤2× clean,
reverb03 ≤1.5× clean, clean ≤2.60%) are **not all met**: white10 is 3.0×
clean, babble10 2.9× clean, reverb03 2.18× clean, and clean is 0.03 pp over
2.60%. But every noise condition except telephone improves materially (up to
−58% relative), so the model is a **useful noise-robust profile**, not a
drop-in replacement for the accuracy winner.

**Recommendation (documented, not forced):**
- `ffn2bit` (clean-profile canonical; live UI/API default is `ffn2bit_robust_v3` when installed): accuracy winner for clean/near-field English
  (full test-clean final 2.58%, equals offline).
- `ffn2bit_robust`: choose when audio is noisy or reverberant (white/babble/
  reverb gains 22-58% relative) and a +0.17 pp clean cost is acceptable. It
  was subsequently measured on full test-clean (2.73% WER, equals offline;
  see the section below).
- Next levers if more noise robustness is needed: stronger/longer
  augmentation, lower clean weight, or a noise-conditioned selection between
  the two checkpoints; a neural VAD for segmentation.

Artifacts: `results/qat_ffn_2bit_robust.json`, `results/robustness_dev_robust.json`,
`results/robust_pack_size.json`, `results/robust_packed_verify.json`,
`deploy/models/ffn2bit_robust/`.

## Full test-clean check of `ffn2bit_robust` (job 20458, 2,620 utts)

| model | full test-clean final WER | CER | partial WER | offline WER |
|---|---:|---:|---:|---:|
| `ffn2bit` | 2.58% | 0.73% | 13.15% | 2.58% |
| `ffn2bit_robust` | **2.73%** | 0.78% | 12.69% | 2.73% |

`final == offline` again. The full-split clean cost of the robust fine-tune is
**+0.15 pp** (2.58% -> 2.73%), consistent with the dev-256 delta (+0.17 pp).
Artifacts: `results/stateful_gpu_testclean_robust.json`,
`logs/eval_stateful_testclean_robust.log`.

## Large-data robust push (2026-12-18/19): `ffn2bit_robust_v2`

A second push changed the augmentation to match the evaluation noise exactly
(raw train-utterance babble bank mixed from K=8 distinct utterances, plus
optional discrete SNR grids) and scaled the data to train.360. Runs are
compared on the pinned dev-256 conditions with the fast offline-batched
screening harness (`scripts/fast_robustness_eval.py`), which was validated
against the authoritative streaming harness on `ffn2bit_robust` to within
0.31 pp (clean identical; all final outputs are the same offline decode).

| run | data / steps | clean | white10 | white5 | babble10 | babble5 | babble0 | reverb03 | reverb06 | telephone |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean canonical `ffn2bit` | — | 2.46 | 11.30 | 30.35 | 18.26 | 52.00 | 91.96 | 5.79 | 22.05 | 2.88 |
| `ffn2bit_robust` (v1) | 10k/1500 | 2.63 | 7.92 | 17.94 | 7.61 | 28.26 | 71.88 | 5.75 | 15.34 | 2.90 |
| `robust_v2` | 10k/3000 | 2.58 | 6.23 | 11.92 | 10.94 | 26.34 | 73.14 | 5.00 | 11.11 | 2.90 |
| `robust_v2b` (raw babble refresh) | 10k/1500 | 2.50 | 6.09 | 11.19 | 9.63 | 24.20 | 69.65 | 4.56 | 10.61 | 2.83 |
| `robust_v4` | 10k/5000 | 2.52 | 6.00 | 11.46 | 8.96 | 24.03 | 68.99 | 4.54 | 10.09 | 2.67 |
| `robust_v3` (raw from v1) | 10k/3000 | 2.85 | 7.23 | 15.90 | — | — | — | — | — | 3.21 |
| **`ffn2bit_robust_v2` (`big`)** | **20k train.360 / 4000 (best step 3000)** | **2.44** | **5.50** | **10.00** | **8.55** | **21.86** | **66.36** | **4.36** | **9.96** | **2.58** |
| `big` + canonical soup (70/30) | no training | 2.36 | 6.09 | 12.09 | 10.38 | 27.89 | 75.24 | 4.46 | — | — |
| soup big step3000+4000 (80/20) | no training | 2.44 | 5.52 | 10.13 | 8.42 | 21.91 | 66.63 | 4.34 | 10.00 | 2.56 |

Reading:

- **Clean gate passes** for `ffn2bit_robust_v2`: 2.44% dev fast / 2.36% dev
  single-utterance QAT eval; **streaming two-pass 2,620-utterance test-clean 2.43% WER / 0.68% CER**
  (final == offline 2.43%; fast batched 2.45%; partial 11.50%, RTF 0.080), i.e. also
  better than canonical `ffn2bit` (2.58%) on clean.
- **Noise/reverb are roughly 2x better than v1** under white noise and reverb
  (white5 17.9 → 10.0%, reverb06 15.3 → 9.96%, white10 7.9 → 5.5%) and babble
  also improves substantially over v1 on 5 dB (28.3 → 21.9%) and 0 dB
  (71.9 → 66.4%), while 10 dB babble is slightly worse than v1 (8.55 vs 7.61)
  but better than v2/v2b/v4 (8.96-10.94).
- **Strict gates still fail** for the promoted model: white10 2.25x clean
  (gate 1.5x), babble10 3.50x (1.5x), white5 4.10x (2.0x), babble5 8.96x
  (2.0x), reverb03 1.79x (1.5x); clean <=2.60% passes and telephone +0.14 pp
  passes (+0.5 pp gate). No gate was relaxed or forced.
- The v1 `ffn2bit_robust` asset/checksum is preserved unchanged. `big` is
  published as the new optional profile `ffn2bit_robust_v2`
  (`ffn2bit_robust_v2_model_packed.safetensors`, SHA-256
  `d7d4ff732c77f3b8b69339d42d90a04355ac33395a2d47a5c1c49a463d52d15b`),
  packed from the checkpoint and verified (argmax agreement 1.000, decoded
  matches 2/2; max logit diff 4.2e-3).
- **Authoritative streaming dev-256 sign-off (job 20606):** clean **2.364%**
  (QAT eval), white10 **5.575%**, white5 **9.996%**, babble10 **7.978%**,
  babble5 **21.684%**, babble0 **65.917%**, reverb03 **4.306%**, reverb06
  **9.650%**, telephone **2.499%** (+0.135 pp). Ratios: white10 2.36x,
  babble10 3.37x, white5 4.23x, babble5 9.17x, reverb03 1.82x; clean and
  telephone gates pass, noise gates fail. The fast screening differed by up to
  0.57 pp (babble10) on this profile; the streaming artifact
  `results/robustness_dev_robust_v2.json` is authoritative. Partial WER:
  clean 10.65%, white10 25.38%, white5 39.93%, babble10 41.66%, babble5 69.13%,
  reverb03 26.49% (partials still provisional; final unchanged).
- Model soups of step3000+4000 and big+clean were mixed-to-worse on the noise
  conditions and are not promoted (artifacts in `results/fast_robustness_dev_soup_*`).
- Robust **Strategy A** (`strategy_a_robust`) was also produced: 3000 steps
  lr 1e-5 from `attn_2bit_on_2bitffn_A_full`, raw K=8 babble + telephone
  augmentation. Dev-256 baseline A → robust A (fast, then authoritative streaming in
  parentheses): clean 2.73 → 2.94, white10 14.71 → 7.55 (7.63), white5 35.12 →
  16.01 (16.01), babble10 32.60 → 11.34 (11.19), babble5 71.36 → 34.60 (34.01),
  reverb03 7.48 → 5.65 (5.59), reverb06 31.81 → 13.32 (13.21), telephone 4.23 →
  3.36 (3.31; +0.365 pp delta, passes the telephone gate). Ratios vs clean:
  white10 2.59x, babble10 3.80x, white5 5.44x, babble5 11.56x, reverb03 1.90x —
  clean and noise gates fail. Artifact: `results/robustness_dev_strategy_a_robust.json`. Full test-clean clean 2.80%
  (+0.06 pp vs A 2.74%). Packed/verified (989,716,588 B, SHA-256
  `fc78be1436173ae2bd71f1220d6d2281bc4666741d1031bc29a3945f939def94`).

Artifacts: `results/fast_robustness_dev_robust_{v2,v2b,v3,v4,big}.json`,
`results/qat_ffn_2bit_robust_{v2,v2_babble,v3,v4,big}.json`,
`results/fast_testclean_robust_big.json`,
`results/fast_robustness_dev_strategy_a_robust.json`,
`results/fast_testclean_strategy_a_robust.json`,
`results/ffn2bit_robust_big_packed_verify.json`,
`results/strategy_a_robust_packed_verify.json`.


### v3 continuation and final profile choice (2026-12-19)

Three continuations from `ffn2bit_robust_v2` (`big`) finished:

| continuation (from big) | data / steps | dev clean (QAT) | dev-256 fast clean / white10 / white5 / babble10 / babble5 / reverb03 / reverb06 / telephone |
|---|---|---:|---|
| `big_low` (0–10 dB augmentation) | 20k / 4000 | 2.345% | 2.36 / 5.32 / 10.23 / 8.29 / 21.13 / 4.34 / 10.21 / 2.56 |
| `big_gate` (0/5/10 dB SNR grids) | 20k / 4000 | 2.288%* | 2.40 / 5.46 / 10.32 / 8.44 / 21.34 / 4.44 / 9.88 / 2.54 |
| **`big2` → `ffn2bit_robust_v3`** | **40k / 4000 (best step 2000)** | **2.345%** | **2.40 / 5.34 / 9.98 / 8.30 / 21.57 / 4.31 / 9.59 / 2.50** |

*`big_gate` dev single-utterance 2.288% but fast dev clean 2.40 and slightly
worse noise ratios; `big_low` and `big2` are near-ties in screening, so no
further profile was made from them.

**Authoritative streaming dev-256 for `ffn2bit_robust_v3` (job 20618):**

| condition | final WER | CER | ratio vs clean | gate | pass |
|---|---:|---:|---:|---|---|
| clean | **2.345%** | 0.616% | 1.00x | <=2.60% | **yes** |
| white10 | 5.402% | 1.991% | 2.30x | <=1.5x | no |
| white5 | 9.919% | 4.332% | 4.23x | <=2.0x | no |
| babble10 | 7.920% | 3.796% | 3.38x | <=1.5x | no |
| babble5 | 21.223% | 11.171% | 9.05x | <=2.0x | no |
| babble0 | 65.532% | 39.922% | 27.9x | — | — |
| reverb03 | 4.133% | 1.487% | 1.76x | <=1.5x | no |
| reverb06 | 9.516% | 4.091% | 4.06x | — | — |
| telephone8k | 2.441% | 0.695% | +0.096 pp | <=+0.5 pp | **yes** |

V3 beats v2 on every absolute streaming dev condition (clean 2.345 vs 2.364,
white10 5.402 vs 5.575, white5 9.919 vs 9.996, babble10 7.920 vs 7.978,
babble5 21.223 vs 21.684, babble0 65.532 vs 65.917, reverb03 4.133 vs 4.306,
reverb06 9.516 vs 9.650, telephone 2.441 vs 2.499); ratios improve except
babble10 (3.38 vs 3.37). Full test-clean streaming two-pass (job 20619):
**2.423% WER / 0.670% CER**, final == offline 2.423%, partial 11.36%, RTF
0.040, finalize 0.086 s. **Strict noise gates are still not met.** V3 is packed
(1,131,269,460 B, SHA-256 `137f82a3…0af6a`), verified (argmax agreement 1.000,
2/2 decoded) and published as `ffn2bit_robust_v3_model_packed.safetensors`;
v1/v2 and canonical assets remain unchanged. Artifacts:
`results/robustness_dev_robust_v3.json`,
`results/stateful_gpu_testclean_robust_v3.json`,
`results/fast_robustness_dev_big_{low,gate}_final.json`,
`results/fast_robustness_dev_big2_final.json`,
`results/ffn2bit_robust_v3_packed_verify.json`.
