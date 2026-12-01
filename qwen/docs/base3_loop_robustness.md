# Base-3 repetition-loop robustness

**Date:** 2026-11-04  
**Artifact:** `artifacts/stage1/base3_b12_step1600_canonical.a3p`  
**SHA-256:** `f212ee4b3912397be310f21d68f4abc9b810cadd3027589a5ed39d7c85cce4bb`

This phase diagnoses autoregressive repetition loops. It does not change the
canonical quantizer or weights. The test set is not used to select decoding
parameters; intervention selection uses the LibriSpeech `validation` split.

## 1. Method

- All completed evaluation JSONs are scanned with
  `scripts/analyze_base3_loops.py`.
- Exact LibriSpeech utterance IDs and references are preserved.
- A loop is flagged by either:
  - a word n-gram of 1–5 words repeated three or more times, or
  - a character substring of 2–64 characters repeated three or more times.
- The detector is conservative: it sees the **final** text after the LSP
  emission policy. Loops already truncated by LSP may not appear in the final
  hypothesis, so the LSP `loop_truncations` count is reported separately.
- Loop statistics are reported next to ordinary WER/CER; no row is hidden.

Artifacts: `artifacts/stage1/base3_loop_audit.json` and `.csv`.

## 2. Loop incidence by evaluation

| evaluation | n | config | chunk | WER | LSP truncations | detector-positive loops | loop rate |
|---|---:|---|---:|---:|---:|---:|---:|
| 50 same-GPU A | 50 | clean | 320 | 15.148 | 0 | 0 | 0% |
| 50 same-GPU B/C | 50 | clean | 320 | 13.877 | 0 | 0 | 0% |
| 50 same-GPU A | 50 | other | 320 | 18.977 | 4 | 0 | 0% |
| 50 same-GPU B/C | 50 | other | 320 | 19.318 | 4 | 0 | 0% |
| 100 A | 100 | clean | 320 | 15.755 | 0 | 0 | 0% |
| 100 B/C | 100 | clean | 320 | 26.092 | 6 | 1 | 1% |
| 100 A | 100 | other | 320 | 19.989 | 4 | 0 | 0% |
| 100 B/C | 100 | other | 320 | 20.555 | 4 | 0 | 0% |
| 250 A | 250 | clean | 320 | 17.967 | 7 | 1 | 0.4% |
| 250 B/C | 250 | clean | 320 | 23.320 | 12 | 3 | 1.2% |
| 250 A | 250 | other | 320 | 21.130 | 7 | 1 | 0.4% |
| 250 B/C | 250 | other | 320 | 23.326 | 45 | 4 | 1.6% |
| 500 A | 500 | clean | 320 | 13.925 | 2 | 2 | 0.4% |
| 500 B/C | 500 | clean | 320 | 21.357 | 41 | 7 | 1.4% |
| 500 A | 500 | other | 320 | 23.443 | 14 | 3 | 0.6% |
| 500 B/C | 500 | other | 320 | 24.198 | 74 | 6 | 1.2% |
| full C | 2620 | clean | 320 | 17.021 | **203** | 22 | 0.84% |
| full C | 2939 | other | 320 | 22.884 | **358** | 24 | 0.82% |
| C | 50 | clean | 160 | 16.949 | 0 | 0 | 0% |
| C | 50 | clean | 1000 | 17.373 | 0 | 1 | 2% |
| C | 50 | other | 160 | **73.750** | **58** | 3 | 6% |
| C | 50 | other | 1000 | 19.545 | 0 | 0 | 0% |

The LSP count is per-chunk truncation events, not a per-utterance rate; it is
the better indicator of how often the raw model tried to loop.

## 3. Loop contribution to corpus WER

Errors are computed with the repository normalizer; loop rows are identified by
the audit flags. Non-loop WER excludes the flagged utterances from both the
numerator and the reference-word denominator.

| evaluation | ordinary WER | non-loop WER | loop WER | loop contribution |
|---|---:|---:|---:|---:|
| 500 clean B/C | 21.36 | **15.15** | 317.3 | **6.51** |
| 500 other B/C | 24.20 | **20.51** | 202.7 | **4.10** |
| full clean C | 17.02 | **14.12** | 229.5 | **3.09** |
| full other C | 22.88 | **19.89** | 224.0 | **3.28** |

On the matched 500-utterance sets, A has 2 clean / 3 other detector-positive
loops and 2 / 14 LSP truncations; B/C has 7 / 6 detector-positive loops and
41 / 74 LSP truncations. The canonical paths therefore loop more often than A,
but the non-loop accuracy on other is similar (B/C 20.51 vs A 20.62) and on
clean is ~1.2 points worse (15.15 vs 13.93). The corpus regression is dominated
by rare long loops, not a uniform degradation.

## 4. Dominant loop examples

| utterance | paths | loop unit | repeats | max per-utterance WER |
|---|---|---|---:|---:|
| `533-131564-0006` | C (other) | `' LE'` | 99 | 1620 |
| `8463-294825-0002` | C (clean) | `' ON O'` | 40 | 1359 |
| `1320-122612-0012` | B/C (clean) | `'T HE'` | 113 | 943 |
| `61-70970-0000` | B/C (clean) | `'ON '` | 56 | 877 |
| `2609-169640-0010` | C (other) | `'E LEL'` | 27 | 784 |
| `8280-266249-0065` | C (other, 160 ms) | long phrase | 11 | 687 |
| `8188-269290-0008` | A (other) | `' LELE'` | 20 | 653 |
| `237-126133-0010` | A/B/C (clean) | `'O T'` | 61 | 491 |

The repeats are mostly **character-level within concatenated tokens**, not
clean word-level n-grams. This matters: word-level repetition penalties may
not see `ASONASONASON` as a repeated word.

### Exact-period LSP truncation misses noisy loops

The existing `truncate_trailing_loop` searches for an exact periodic trailing
unit (character period ≤64, word period ≤6) repeated at least three times.
Applied to the 101 final hypotheses flagged by the audit:

| result | count |
|---|---:|
| exact loop caught by LSP truncation | **1** |
| noisy/near-periodic loop missed | **100** |

The n=100 clean outlier is the clearest example. Its tail is not an exact
period:

```
NE ON O NE ON O NE ON O NE O NE ON O NE O NE O NE ON O ... UNO ON UNO ON ...
```

`truncate_trailing_loop` returns `looped=False` for this 201-word hypothesis.
The LSP layer therefore cannot stop this loop by exact-period matching. This is
a **mechanism-level defect in the loop guard**, not a canonical parity defect.
A robust guard would need approximate/near-periodic or diversity-based
detection, not exact repeated strings.

## 5. Token-level mechanism (320 ms trace)

Trace artifact: `artifacts/stage1/base3_loop_traces_320.json` (job `14119`).

| utterance | path | loop chunk | audio | first loop unit | onset EOS p (rank) |
|---|---|---:|---:|---|---:|
| `61-70970-0000` | A | none | — | — | — |
| `61-70970-0000` | B/C | 10 | 3.52 s | `ON` ×23 | 0.00039 (16) |
| `1320-122612-0012` | A | none | — | — | — |
| `1320-122612-0012` | B/C | 5 | 1.92 s | `'T` ×6 | 0.0569 (1) |
| `237-126133-0010` | A/B/C | 13 | 4.48 s | ` TO` ×22 | 0.053 (5) |
| `533-131564-0006` | A/B/C | 5 | 1.92 s | `LE` ×16 | 0.0084 (4) |
| `8280-266249-0065` | A/B/C | none at 320 | — | (loop at 160) | — |
| `6930-75918-0004` | A/B/C | none | — | control | — |

B and C traces are **identical token-for-token**, including loop onset and EOS
probabilities; canonical parity holds at the token level.

### Near-tie divergence and EOS collapse

`61-70970-0000`, chunk 10: A and B/C agree through
`'S CHAMBER SOON`. At the next token A chooses `AS` (p=0.502) over ` AS`
(p=0.490) and then emits EOS (p=0.409). B/C choose ` AS` (p=0.541) over `AS`
(p=0.455), then `ON`; at token 8 EOS is the second choice (p=0.305) but ` AS`
wins (p=0.385), and by token 9 EOS collapses to 0.0004. The repeated `ON`
sequence then locks in.

`1320-122612-0012`, chunk 5: A chooses `ING` (p=0.256) over `N` (p=0.251),
then EOS (p=0.967). B/C choose `N` (p=0.379) over `ING` (p=0.244), then `'T`
(p=0.791, EOS p=0.057); repeated `'T` follows and EOS collapses.

The failure is therefore a **near-tie token choice plus an EOS-suppression
cascade**, not a packing defect. Tiny canonical weight differences flip a
low-margin token, after which the model fails to stop and repeats. A also loops
on `237` and `533`, so the instability is model-level, not unique to B/C.

### Chunk boundary / decoder state

- `61` loops in the chunk immediately after a chunk that ended with EOS; the
  new chunk starts correctly, then the near-tie flips the continuation.
- `1320` and `533` loop in the first content chunk (1.92 s) after the early
  rollback leaves an empty prompt tail.
- Chunk size matters: 50-utterance other has 4 truncations at 320 ms, 0 at
  1000 ms, and **58 at 160 ms**. Shorter chunks create more restart/rollback
  opportunities and more loops.
- At the loop chunk, the model hits the 32-token cap without EOS. A's
  corresponding chunks end with EOS probability 0.37–1.0 and rank 0.

### Chunk-size trace (full 160/320/1000 run, job `14111`)

| utterance | 160 ms | 320 ms | 1000 ms |
|---|---|---|---|
| `61-70970-0000` | no loop | B/C loop, chunk 10 | no loop |
| `1320-122612-0012` | no loop | B/C loop, chunk 5 | no loop |
| `237-126133-0010` | A/B/C loop, chunk 27 | A/B/C loop, chunk 13 | no loop |
| `533-131564-0006` | A/B/C loop, chunk 11 | A/B/C loop, chunk 5 | no loop |
| `8280-266249-0065` | rambling (LSP trunc 10–7) | no loop | no loop |

The same audio content starts looping at the same **absolute audio time**
(e.g. 4.48 s for `237`, 1.92 s for `533`) but at different chunk indices; the
prompt/rollback state, not the chunk index per se, controls whether the
near-tie flips. 1000 ms avoids these selected loops but has worse corpus WER
(17.37 clean / 19.55 other at 50 utts vs 13.88 / 19.32 at 320); it is not a
free fix. 160 ms creates the most restart opportunities and the worst other
result.

### Decoding intervention: repetition penalty 1.1 is harmful

Validation split, 100 utterances, canonical C, 320 ms:

| split | baseline WER | rep1.1 WER | rep1.2 WER | baseline trunc | rep1.1 trunc | rep1.2 trunc |
|---|---:|---:|---:|---:|---:|---:|
| clean | 14.89 | **35.40** | **182.62** | 6 | 7 | 79 |
| other | 23.00 | **38.42** | **230.95** | 8 | 27 | 208 |

Both penalties perturb ordinary words and increase loops/truncations; they are
**rejected**. This confirms the earlier pre-canonical observation that
repetition penalties trade one failure for a larger one.

### Decoding intervention: no-repeat n-gram 4 is a split trade-off

Validation split, 100 utterances, canonical C, 320 ms:

| split | baseline WER | ngram4 WER | baseline trunc | ngram4 trunc | Δ WER |
|---|---:|---:|---:|---:|---:|
| clean | 14.893 | 15.186 | 6 | 5 | **+0.293** |
| other | 22.997 | 22.452 | 8 | **0** | **−0.545** |

Ngram4 eliminates the raw loop truncations on other and improves other WER,
but it regresses clean WER and roughly doubles RTF (5.10–5.24 vs 3.72–4.32).
It is a single-split trade-off, not a pair improvement; **rejected for
promotion**. Ngram3 also regresses clean (18.65 vs 14.89) and only marginally
improves other (22.72 vs 23.00); rejected.

### Emission intervention: diversity guard

The optional diversity guard (`--lsp-diverse-loop`) was selected on validation:

| evaluation | baseline WER | guard WER | baseline trunc | guard trunc | guard triggers |
|---|---:|---:|---:|---:|---:|
| dev clean (100) | 14.893 | **14.893** | 6 | 6 | 0 |
| dev other (100) | 22.997 | **22.180** | 8 | 8 | 7 |
| test clean (50) | 13.877 | **13.877** | 0 | 0 | 0 |
| test other (50) | 19.318 | **19.318** | 4 | 4 | 0 |

The guard is neutral on test-50 and costs ~2.1× wall time with the
unoptimized implementation (test clean 2095 s vs 995.9 s; test other 1817 s vs
864.2 s). A TTR pre-check before compression makes the guard function 5×
faster in a CPU microbenchmark, but the optimized end-to-end RTF was not
re-measured. The dev-other gain did not transfer to test-50, so the guard is
**not promoted**; it remains a candidate for a cheaper, larger-scale test.

### Robustness decision

- **Canonical representation/parity: GO** — unchanged and exact.
- **Loop understanding: GO** — near-tie token choice plus EOS collapse is
  reproduced at token level; B/C are identical.
- **Deployment/promotion: NO-GO** — 320 ms remains provisional; 160 ms other
  is unstable; no decoding intervention improves both splits without an
  unacceptable WER or runtime cost.
- **Next evidence needed:** a cheap near-periodic loop detector that catches
  the EOS-collapse cases and is validated on larger dev/test sets; not another
  quantizer change.

## 6. Mechanism questions and status

| question | status |
|---|---|
| Exact repeated token sequences and onset positions | complete (320 ms) |
| EOS probabilities / decoder stopping behavior | complete (320 ms): EOS collapses at onset |
| Chunk-boundary/decoder-state correlation | complete: loops start after chunk restart/rollback; 160 ms worst |
| A/B/C shared failure | B/C token-identical; some loops shared with A, some B/C-only |
| 160 vs 320 vs 1000 ms | 160 ms other catastrophic; 320 recommended; 1000 lower RTF but worse WER |
| Decoding interventions | complete: rep1.1/1.2 harmful; ngram3/4 split trade-offs; guard neutral on test-50 |

## 7. Preliminary interpretation

- The failure is a **model-level autoregressive collapse**, not a packing or
  canonical-parity bug: B and C are exactly equal on every completed scale,
  including the loop outliers.
- The loops occur in the raw streaming continuation and can survive the
  word-level LSP truncation because they are character-level repetitions inside
  a single token/word.
- The failure is not unique to the quantized path: A also loops on some
  utterances (e.g. `8188-269290-0008`), but B/C loops more often at matched N.
- 160 ms on other is a separate, severe instability (58 truncations in 50
  utterances); 320 ms is the provisional operating point.

No intervention is promoted. Repetition penalties are catastrophic, n-gram
trade-offs regress clean, and the diversity guard is neutral on test-50 with a
runtime cost. The next step is a cheaper near-periodic/EOS-aware stopping
policy, validated on larger dev/test sets before any promotion.
