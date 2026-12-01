# Streaming robustness validation: near-periodic and EOS-aware guards

**Date:** 2026-11-04  
**Status:** final validation of candidate decode-chunk guards; no promotion.  
**Frozen artifact:** `artifacts/stage1/base3_b12_step1600_canonical.a3p`,
SHA-256 `f212ee4b3912397be310f21d68f4abc9b810cadd3027589a5ed39d7c85cce4bb`,
1,539,710,262 bytes.  
**Frozen checkpoint:** `data/checkpoints/qat_stream_aligned17b12/step1600.pt`,
SHA-256 `0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345`.
Neither was modified.

## 1. Evidence split and manifests

| role | split | seed | n | manifest |
|---|---|---:|---:|---|
| dev | `validation` clean/other | 0 | 50 each | `artifacts/stage1/base3_dev_manifest.json` |
| held-out-50 | `validation` clean/other | 1 | 50 each | `artifacts/stage1/base3_heldout_manifest.json` |
| held-out-250 | `validation` other | 2, excluding the 100 dev/held-out-50 IDs | 250 | `artifacts/stage1/base3_exclude_dev_heldout50.json` |

All three sets are disjoint. Thresholds were fixed from the token-trace mechanism
analysis before the held-out runs; no WER threshold tuning was performed on the
test split.

## 2. Failure taxonomy

`artifacts/stage1/base3_repetition_taxonomy.json` classifies 54 unique looping
utterances:

| primary category | count |
|---|---:|
| near-periodic repetition | 17 |
| legitimate repeated speech | 8 |
| EOS collapse | 4 |
| exact periodic repetition | 1 |
| other/noisy repetition | 24 |

Only four traced cases have EOS/onset labels; the text-only labels cover all 54.
The 8 “legitimate” cases are repeats present in the reference (`NO NO NO`,
`COME COME`, `DARK DARK`, `I I`, `EN EN ...`).

## 3. Detectors and preregistered thresholds

- **A approx**: token autocorrelation ≥0.4, character autocorrelation ≥0.4,
  repeated token run ≥4 repeats covering ≥6 tokens; cut at run onset.
- **B EOS**: chunk hit `max_new_tokens` without EOS and max EOS probability
  ≥0.2; cut at first token with EOS ≥0.2.
- **C state**: repeated token run in a max-token chunk with a prior no-EOS
  streak or a short/rolled-back prompt.
- **D combined**: B, else A with a max-token/no-EOS state.
- Baseline: canonical LSP (`margin=3`, exact-period truncation) with no guard.
- All guards truncate the returned continuation only; logits, weights, and the
  canonical quantization are untouched.

## 4. Offline detector comparison

Text-only, all 101 loop rows and 4,048 normal hypotheses:

| detector | loop hits | recall | normal false positives | precision |
|---|---:|---:|---:|---:|
| exact-period LSP | 1 | 0.9% | 0 | 100% |
| A approx | 42 | 41.6% | 0 | 100% |
| diversity guard | 44 | 43.6% | 0 | 100% |
| A or diversity | 46 | 45.5% | 0 | — |
| A and diversity | 40 | 39.6% | — | — |

Trace replay (13 looping path-cases, not online WER):

| guard | detected cases | recall | false-positive trace cases | latency median/max |
|---|---:|---:|---:|---:|
| A approx | 13/13 | 100% | 0 | 1 / 2 chunks |
| B EOS | 8/13 | 61.5% | 0 | 0 / 0 chunks |
| C state | 13/13 | 100% | 0 | 2 / 19 chunks |
| D combined | 13/13 | 100% | 0 | 0 / 1 chunk |

B misses the low-EOS loops (`237`, `533`); C is too late for `1320`
(19 chunks). D is the only candidate with early detection and no trace false
positives.

## 5. Online dev-50, 320 ms

| guard | clean WER/CER | clean trunc | clean events | other WER/CER | other trunc | other events | harmful utterances |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 16.52 / 9.77 | 1 | 0 | 22.93 / 11.79 | 8 | 0 | — |
| A approx | 16.52 / 9.77 | 1 | 0 | **21.36 / 9.96** | **2** | 4 | 0 |
| B EOS | **12.79 / 5.74** | **0** | 2 | 22.93 / 11.79 | 8 | 0 | 0 |
| C state | 16.52 / 9.77 | 1 | 0 | 22.93 / 11.79 | 8 | 0 | 0 |
| D combined | **12.79 / 5.74** | **0** | 2 | **21.36 / 9.96** | **2** | 4 | 0 |

The clean improvement and the other improvement are each **one outlier**:

- clean `2902-9006-0014`: 96.49 → 35.09 WER (EOS cut 36 tokens from a noisy
  repeated tail); this utterance is not caught by the exact/approx detector.
- other: one looping utterance 191.67 → 66.67 WER (approx cut 5 tokens).

Paired bootstrap deltas vs baseline:

| guard | clean delta (95% CI) | other delta (95% CI) |
|---|---:|---:|
| A approx | 0.00 (0.00, 0.00) | −1.57 (−5.26, 0.00) |
| B EOS | −3.73 (−11.28, 0.00) | 0.00 (0.00, 0.00) |
| C state | 0.00 (0.00, 0.00) | 0.00 (0.00, 0.00) |
| D combined | −3.73 (−11.28, 0.00) | −1.57 (−5.26, 0.00) |

The corpus improvements are real for those outliers but the confidence intervals
include zero and the median utterance is unchanged. This is not broad loop
prevention.

## 6. Online held-out-50, 320 ms

| split | guard | WER | CER | LSP trunc | guard events | harmful |
|---|---|---:|---:|---:|---:|---:|
| clean | baseline | 11.62 | 4.65 | 0 | 0 | — |
| clean | A approx | 11.62 | 4.65 | 0 | 0 | 0 |
| clean | D combined | 11.62 | 4.65 | 0 | 0 | 0 |
| other | baseline | 21.06 | 9.35 | 0 | 0 | — |
| other | A approx | 21.06 | 9.35 | 0 | 0 | 0 |
| other | D combined | 21.06 | 9.35 | 0 | 0 | 0 |

Held-out-50 contains no detected loops or guard events; the guard is neutral.
The baseline `other` run was unusually slow (RTF 15.7 vs 2.8–12.1 on repeat
runs with identical text); runtime differences here are environmental and are
not evidence of a guard speedup.

### Held-out-250 other, 320 ms

| guard | WER | CER | LSP truncations | detector loops | events | changed | helpful | harmful |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 20.70 | 10.15 | 16 | 3 | 0 | — | — | — |
| D combined | **20.49** | **9.85** | **16** | **2** | 2 | 1 | 1 | 0 |

The paired WER delta is −0.20 (95% CI −0.63 to 0.00). Exactly one utterance
changed (`7601-175351-0026`: 53.66 → 31.71, loop cleared), and no utterance was
harmed. The number of LSP loop truncations is unchanged (16), so this is one
outlier correction, not a reduction in loop frequency.

## 7. Chunk-size behavior (dev-50)

| chunk | split | baseline WER/CER | A approx WER/CER | D combined WER/CER | baseline trunc | guard events |
|---:|---|---:|---:|---:|---:|---:|
| 160 | clean | 17.06 / 10.03 | 17.06 / 10.03 | 17.06 / 10.03 | 0 | 0 |
| 160 | other | 21.78 / 9.84 | 21.78 / 9.84 | 21.78 / 9.84 | 0 | 0 (A/D) |
| 320 | clean | 16.52 / 9.77 | 16.52 / 9.77 | 12.79 / 5.74 | 1 | 2 (D) |
| 320 | other | 22.93 / 11.79 | 21.36 / 9.96 | 21.36 / 9.96 | 8 | 4 (D) |
| 1000 | clean | 13.65 / 7.12 | not run | 13.65 / 7.12 | 0 | 0 |
| 1000 | other | 22.93 / 14.54 | not run | 22.93 / **11.13** | 7 | 3 (D) |
| 250 held-out | other | 20.70 / 10.15 | not run | 20.49 / 9.85 | 16 | 2 (D) |

At 160 ms the guard never fires on this validation sample. At 1000 ms the
combined guard changes one other utterance, leaves WER at 22.93, improves CER
from 14.54 to 11.13, and leaves all 7 LSP truncations. It is not a consistent
cross-chunk win. The 160 ms other combined result is also WER/CER neutral.

## 8. Runtime and memory

- Guard evaluation adds token/logit bookkeeping but not model memory; peak GPU
  allocation is unchanged.
- Event-free runs show no measurable overhead beyond run-to-run GPU noise:
  dev-other 320 RTF 2.881 baseline vs 2.851 A / 2.886 B / 2.874 C / 2.853 D;
  dev-clean 7.176 vs 7.264 / 7.151 / 7.264 / 7.153; 160 clean 4.998 vs 4.980.
- Duplicate runs with identical text varied from RTF 2.8 to 15.7 on held-out
  other, so no speedup is claimed.
- The guards reduce generation length only when they cut; the 36-token EOS cut
  is the largest observed.

## 9. False positives and legitimate speech

- Text-only A: 0/4,048 normal false positives; 8 reference-repeat utterances are
  not flagged (the run/coverage floor rejects `NO NO NO`, `COME COME`, etc.).
- Trace replay: 0 false-positive cases for A/B/C/D.
- Online dev: 0 harmful utterances for A/B/C/D; only one changed utterance per
  effective guard.
- The `state` guard is too late for `1320` and had no online effect on dev.

## 10. Promotion decision

**NO-GO on promotion.** The combined guard is safe on the completed evidence
(no false positives, no WER/CER degradation, exact B/C parity, all tests pass),
but it does not satisfy the robustness criterion:

- improvements are single-outlier corrections with confidence intervals that
  include zero;
- held-out-50 is completely neutral (0 events);
- 160 ms is neutral and never fires;
- 1000 ms changes CER but not WER and leaves all 7 LSP truncations;
- held-out-250 other changes one loop but leaves all 16 LSP truncations; the
  corpus delta is −0.20 WER with a CI that includes zero.

The guard remains **default-off and unpromoted**. Retain the current 320 ms
provisional baseline.

## 11. Recommended next research direction

1. Close the text-truncation branch as a negative result; do not promote it.
2. Investigate an **EOS-aware stopping policy** rather than text truncation:
   the model often has EOS as the second choice before the loop. A calibrated
   stopping rule on EOS probability/rank could stop at the correct point without
   deleting legitimate repeated speech.
3. Collect token traces on validation/dev loops (not test) and re-calibrate the
   EOS threshold on dev only.
4. Keep the canonical artifact, B/C parity, and exact-period LSP unchanged; do
   not promote a guard from a small diagnostic subset.

## 12. Provenance

- GPU: A100 nodes via PBS; jobs are recorded in `artifacts/stage1/*/guards_metadata.json`.
- Python 3.13, torch 2.11, transformers Qwen3-ASR wrapper.
- Full test suite: **491 passed, 2 skipped**; Ruff clean.
- Canonical artifact/checkpoint hashes verified unchanged.
