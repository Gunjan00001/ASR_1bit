# Base-3 repetition failure taxonomy

**Date:** 2026-11-04  
**Evidence:** completed evaluations, 54 unique looping utterances, 320/160/1000
ms token traces.  
**Machine-readable:** `artifacts/stage1/base3_repetition_taxonomy.json`,
`artifacts/stage1/base3_repetition_taxonomy.csv`.

## 1. Definitions

| label | definition |
|---|---|
| `exact_periodic_repetition` | exact-period LSP (`truncate_trailing_loop`) catches the tail |
| `near_periodic_repetition` | token autocorrelation ≥0.4 and character autocorrelation ≥0.4 over the tail |
| `eos_collapse` | trace shows EOS probability collapsing at/after the loop onset |
| `near_tie_token_selection` | trace shows A/B divergence at a low-margin token |
| `chunk_boundary_repetition` | trace shows onset at a chunk restart/content chunk |
| `rollback_related_repetition` | trace shows onset after an empty/short rolled-back prompt |
| `legitimate_repeated_speech` | the repeated unit occurs at least twice in the reference and the hypothesis does not over-repeat it |
| `other_repetition` | text-only flag without sufficient trace evidence |

A hypothesis can carry multiple labels; `primary_category` applies the
precedence legitimate → exact → EOS → near-tie → near-periodic → other.

## 2. Counts

**54 unique looping utterances.**

| primary category | count |
|---|---:|
| near-periodic repetition | 17 |
| legitimate repeated speech | 8 |
| EOS collapse | 4 |
| exact periodic repetition | 1 |
| other repetition | 24 |

Multi-label counts:

| label | count |
|---|---:|
| near-periodic | 21 |
| legitimate repeated speech | 8 |
| near-tie token selection | 2 |
| EOS collapse | 4 |
| chunk-boundary | 4 |
| rollback-related | 2 |
| shared with A | 2 |
| exact periodic | 1 |
| other | 24 |

Only the traced cases have EOS/near-tie/chunk/rollback labels; the remaining
text-only flags are `other_repetition` or `near_periodic` and are not assigned
mechanistic labels without evidence.

## 3. Trace-backed failures

| utterance | labels | evidence |
|---|---|---|
| `61-70970-0000` | near-tie, EOS collapse, chunk restart, near-periodic | A chooses `AS` over ` AS` and emits EOS; B/C choose ` AS`, EOS falls from 0.305 to 0.0004, `ON` repeats |
| `1320-122612-0012` | near-tie, EOS collapse, rollback, near-periodic | A chooses `ING` over `N`, then EOS 0.967; B/C choose `N`, then `'T` (EOS 0.057) and repeat |
| `237-126133-0010` | EOS collapse, chunk restart, near-periodic, shared with A | A/B/C loop on ` TO`; EOS 0.053 at onset, then collapses |
| `533-131564-0006` | EOS collapse, chunk restart, rollback, near-periodic, shared with A | A/B/C loop on `LE` from the first content chunk; EOS 0.0084 |
| `8280-266249-0065` | chunk-boundary (160 ms only) | rambling at 160 ms; no loop at 320/1000 |

## 4. Legitimate repeated speech

The legitimate group is dominated by short repeats present in the reference:
`NO NO NO`, `COME COME`, `DARK DARK`, `I I`, `EN EN ...`. These must not be
deleted by a detector. The refined rule requires the unit to occur at least
twice in the reference **and** the hypothesis repetition count to be no more
than `max(3, 2 × reference count)`, with WER <50 and length ratio ≤1.5.

Examples:

| utterance | reference repeat | hypothesis repeats | WER |
|---|---|---:|---:|
| `1998-29454-0020` | `NO NO NO` | 3 | 37.5 |
| `2094-142345-0028` | `NO NO NO` | 3 | 18.8 |
| `237-134493-0002` | `DARK DARK` | 3 | 11.5 |
| `3575-170457-0032` | `COME COME` | 3 | 20.0 |
| `5142-33396-0025` | `COME COME` | 3 | 10.0 |
| `8131-117029-0021` | `I I` | 3 | 33.3 |

## 5. Detection implications

- Exact-period matching is insufficient: 1/101 final loop rows.
- Approximate periodicity (token ≥0.4, char ≥0.4) catches 42/101 loop rows
  with 0/4048 false positives on normal hypotheses; it is the strongest
  text-only candidate.
- The diversity guard catches 44/101 with 0/4048 false positives; the union
  catches 46/101. The two overlap heavily (intersection 40), so they are not
  independent wins.
- The remaining ~55 mild/noisy loops need EOS/state evidence; text-only
  detectors cannot separate them from legitimate repeats reliably.
- Both text-only detectors can cut the correct prefix if they scan from the
  start; onset logic must use chunk/EOS state, not just the final text.

## 6. Limitations

- The ground-truth labels are the audit's regex/periodicity flags, not human
  annotations of full LibriSpeech.
- EOS/near-tie labels exist only for the traced cases; the 24 `other` loops
  are not mechanistically labeled.
- LSP loop truncation counts are per-chunk events, not per-utterance.
- The taxonomy is diagnostic and does not promote a guard.
