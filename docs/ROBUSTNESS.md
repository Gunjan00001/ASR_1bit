# P2 robustness evaluation (streaming ASR under realistic audio)

Status: harness implemented (`scripts/robustness_eval.py`), CPU unit tests and
a 1-utterance CPU smoke pass. **Measured 256-utterance results are pending GPU
runs**; the table below is intentionally empty.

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

## Measured results (pending GPU run)

| model | condition | n | final WER | final CER | partial WER | partial CER | changed (final/partial) | ΔWER vs clean pp (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ffn2bit | clean | — | pending | pending | pending | pending | — | — |
| ffn2bit | white10 | — | pending | pending | pending | pending | — | — |
| ffn2bit | white5 | — | pending | pending | pending | pending | — | — |
| ffn2bit | babble10 | — | pending | pending | pending | pending | — | — |
| ffn2bit | babble5 | — | pending | pending | pending | pending | — | — |
| ffn2bit | babble0 | — | pending | pending | pending | pending | — | — |
| ffn2bit | reverb03 | — | pending | pending | pending | pending | — | — |
| ffn2bit | reverb06 | — | pending | pending | pending | pending | — | — |
| ffn2bit | telephone8k | — | pending | pending | pending | pending | — | — |
| strategy_a | (all) | — | pending | pending | pending | pending | — | — |

## Gates (to be filled after measurement)

Thresholds/status are intentionally left pending until the GPU measurements
land; record pass/fail and the supporting JSON artifact for each gate here.

| gate | threshold | measured | status |
|---|---|---|---|
| clean final WER matches reference `eval_stateful.py` result | pending | pending | pending |
| clean condition has zero changed utterances vs itself | 0 / 0 | pending | pending |
| white10/white5 monotonic degradation | pending | pending | pending |
| babble ladder (10/5/0 dB) monotonic degradation | pending | pending | pending |
| reverb03/reverb06 monotonic degradation | pending | pending | pending |
| telephone8k degradation bounded | pending | pending | pending |
| no skipped/failed utterances (all `n=256` rows present) | 256/256 | pending | pending |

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
