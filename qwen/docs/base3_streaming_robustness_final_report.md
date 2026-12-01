# Base-3 streaming robustness: near-periodic and EOS-aware repetition research

**Date:** 2026-11-04  
**Scope:** diagnose the autoregressive repetition-loop failure and evaluate
lightweight decode-chunk guards without changing canonical quantization.  
**Verdict:** **NO-GO on promotion.** The combined guard is safe but does not
materially reduce pathological looping across held-out data and chunk sizes.
320 ms remains the provisional operating point.

## 1. Frozen state

| item | value |
|---|---|
| checkpoint | `data/checkpoints/qat_stream_aligned17b12/step1600.pt` |
| checkpoint SHA-256 | `0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345` |
| canonical artifact | `artifacts/stage1/base3_b12_step1600_canonical.a3p` |
| artifact SHA-256 | `f212ee4b3912397be310f21d68f4abc9b810cadd3027589a5ed39d7c85cce4bb` |
| artifact bytes | 1,539,710,262 |
| B/C parity | exact, unchanged |
| tests | 491 passed, 2 skipped; Ruff clean |

The guards only truncate the *returned continuation* of a decode chunk. They do
not modify logits, weights, scales, the packed artifact, or the canonical
quantization semantics.

## 2. Failure taxonomy

54 unique looping utterances; machine-readable:
`artifacts/stage1/base3_repetition_taxonomy.json`.

| primary category | count |
|---|---:|
| near-periodic repetition | 17 |
| legitimate repeated speech | 8 |
| EOS collapse | 4 |
| exact periodic repetition | 1 |
| other/noisy repetition | 24 |

The exact-period LSP catches 1/101 flagged loop rows. Approximate token/char
periodicity catches 42/101 with 0/4,048 normal false positives; the existing
diversity guard catches 44/101 with 0 false positives. Their union is 46/101;
they overlap heavily (40), so they are not independent wins.

## 3. Token-level causal analysis

The mechanism is a low-margin token flip followed by EOS suppression:

- `61-70970-0000`: A picks `AS` (0.502) over ` AS` (0.490), then EOS (0.409).
  B/C pick ` AS` (0.541); EOS is second at token 8 (0.305), then collapses to
  0.0004 and `ON` repeats.
- `1320-122612-0012`: A picks `ING` (0.256) over `N` (0.251), then EOS (0.967).
  B/C pick `N`; `'T` (EOS 0.057) repeats and EOS collapses.
- `237-126133-0010`: A/B/C all loop on ` TO`; EOS at onset is only 0.053.
- `533-131564-0006`: A/B/C loop on `LE` from the first content chunk; EOS at
  onset is 0.0084.
- `61` loops immediately after an EOS-terminated chunk; `1320`/`533` loop in
  the first content chunk after early rollback.

Loops are near-periodic, not exactly periodic, so exact trailing-period
truncation catches only one. The B/C weight difference is enough to flip a
near-tie; the failure is an EOS-suppression cascade, not a loader/packing defect.

## 4. Candidate detectors

- **A approx**: token autocorrelation ≥0.4, character autocorrelation ≥0.4,
  repeated token run ≥4 repeats / ≥6 tokens; cut at run onset.
- **B EOS**: max-token chunk without EOS and max EOS probability ≥0.2; cut at
  first token with EOS ≥0.2.
- **C state**: token loop in a max-token chunk after a no-EOS streak or short
  rolled-back prompt.
- **D combined**: B, else A with max-token/no-EOS state.

Offline text-only comparison:

| detector | loop hits | recall | normal FP | precision |
|---|---:|---:|---:|---:|
| exact-period LSP | 1 | 0.9% | 0 | 100% |
| A approx | 42 | 41.6% | 0 | 100% |
| diversity guard | 44 | 43.6% | 0 | 100% |
| A or diversity | 46 | 45.5% | 0 | — |

Trace replay (13 looping path-cases):

| guard | recall | false-positive trace cases | latency median/max |
|---|---:|---:|---:|
| A approx | 13/13 | 0 | 1 / 2 chunks |
| B EOS | 8/13 | 0 | 0 / 0 chunks |
| C state | 13/13 | 0 | 2 / 19 chunks |
| D combined | 13/13 | 0 | 0 / 1 chunk |

B misses the low-EOS loops (`237`, `533`); C is 19 chunks late for `1320`.
D is the only candidate with early detection and no trace false positives.

## 5. WER/CER results

### Dev-50, 320 ms

| guard | clean WER/CER | clean trunc | other WER/CER | other trunc | events | harmful |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 16.52 / 9.77 | 1 | 22.93 / 11.79 | 8 | 0 | — |
| A approx | 16.52 / 9.77 | 1 | **21.36 / 9.96** | **2** | 4 | 0 |
| B EOS | **12.79 / 5.74** | **0** | 22.93 / 11.79 | 8 | 2 | 0 |
| C state | 16.52 / 9.77 | 1 | 22.93 / 11.79 | 8 | 0 | 0 |
| D combined | **12.79 / 5.74** | **0** | **21.36 / 9.96** | **2** | 4 | 0 |

Each improvement is one outlier: clean `2902-9006-0014` 96.49→35.09 (EOS cut
36 tokens of a noisy repeated tail); other one loop 191.67→66.67 (approx cut 5
tokens). Paired CIs include zero (clean −3.73 [−11.28, 0.00], other −1.57
[−5.26, 0.00]); median utterance WER is unchanged.

### Held-out-50, 320 ms

| split | baseline | A approx | D combined | events |
|---|---:|---:|---:|---:|
| clean | 11.62 / 4.65 | 11.62 / 4.65 | 11.62 / 4.65 | 0 |
| other | 21.06 / 9.35 | 21.06 / 9.35 | 21.06 / 9.35 | 0 |

No loops or guard events; neutral.

### Held-out-250 other, 320 ms

| guard | WER | CER | LSP trunc | detector loops | events | helpful | harmful |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 20.70 | 10.15 | 16 | 3 | 0 | — | — |
| D combined | **20.49** | **9.85** | **16** | **2** | 2 | 1 | 0 |

Delta −0.20 WER (95% CI −0.63 to 0.00). One utterance changed
(`7601-175351-0026`, 53.66→31.71); no harms. LSP truncations remain 16, so loop
frequency is not materially reduced.

## 6. Chunk-size behavior

| chunk | split | baseline WER/CER | D combined WER/CER | baseline trunc | combined trunc | events |
|---:|---|---:|---:|---:|---:|---:|
| 160 | clean | 17.06 / 10.03 | 17.06 / 10.03 | 0 | 0 | 0 |
| 160 | other | 21.78 / 9.84 | 21.78 / 9.84 | 0 | 0 | 0 |
| 320 | clean | 16.52 / 9.77 | 12.79 / 5.74 | 1 | 0 | 2 |
| 320 | other | 22.93 / 11.79 | 21.36 / 9.96 | 8 | 2 | 4 |
| 1000 | clean | 13.65 / 7.12 | 13.65 / 7.12 | 0 | 0 | 0 |
| 1000 | other | 22.93 / 14.54 | 22.93 / 11.13 | 7 | 7 | 3 |
| 250 held-out | other | 20.70 / 10.15 | 20.49 / 9.85 | 16 | 16 | 2 |

The 160 ms guard never fires on the validation sample. At 1000 ms it improves
CER on one other utterance but leaves WER and all truncations unchanged. The
behavior is not consistent across chunk sizes.

## 7. False positives and legitimate speech

- Text-only A: 0/4,048 normal false positives; 8 reference-repeat cases
  (`NO NO NO`, `COME COME`, `DARK DARK`, `I I`, `EN EN ...`) are preserved.
- Trace replay: 0 false-positive cases for A/B/C/D.
- Online: 0 harmful utterances across dev/held-out; changed utterances are
  single outlier corrections.
- No aggressive token deletion or sequence suppression is used.

## 8. Latency, memory, and runtime

- Peak GPU memory is unchanged; the guard only reads generated scores/tokens.
- Event-free runs show no measurable overhead beyond GPU noise. Dev-other 320
  RTF: baseline 2.881, A 2.851, B 2.886, C 2.874, D 2.853; dev-clean 7.176,
  7.264, 7.151, 7.264, 7.153.
- Duplicate held-out runs with identical text varied from RTF 2.8 to 15.7;
  runtime differences are environmental, so **no speedup is claimed**.
- Largest observed cut: 36 tokens (EOS clean outlier).

## 9. Decision

**NO-GO on promotion.** A guard can only be promoted if it materially reduces
pathological looping without accuracy loss and behaves consistently. D is safe
and preserves legitimate repeats, but:

- held-out-250 leaves 16/16 LSP truncations and changes one loop;
- held-out-50 and 160 ms are neutral;
- 1000 ms leaves 7/7 truncations and does not change WER;
- dev improvements are single-outlier corrections with CIs including zero.

The guard remains **default-off and unpromoted**. Keep the canonical artifact,
B/C parity, exact-period LSP, and 320 ms provisional operating point.

## 10. Recommended next direction

1. Treat text truncation as a diagnostic, not a solution.
2. Build an **EOS-aware stopping policy** from EOS probability/rank: the model
   often has EOS as the second choice just before the loop.
3. Calibrate on validation/dev traces only; do not tune on the final test set.
4. Require replicated reduction in loop truncations, not just corpus WER, and
   paired confidence intervals excluding zero.
5. Preserve negative results (`eos`/`state` zero-event behavior, 160/1000
   neutrality, single-outlier corrections).

## 11. Artifacts

- `artifacts/stage1/base3_repetition_taxonomy.json` / `.csv`
- `artifacts/stage1/base3_detector_offline_comparison.json`
- `artifacts/stage1/base3_guard_trace_summary.json`
- `artifacts/stage1/base3_streaming_robustness_validation.json`
- `artifacts/stage1/base3_decode_guards_*/*.json` and `analysis*.json`
- `artifacts/stage1/base3_dev_manifest.json`,
  `base3_heldout_manifest.json`, `base3_exclude_dev_heldout50.json`
