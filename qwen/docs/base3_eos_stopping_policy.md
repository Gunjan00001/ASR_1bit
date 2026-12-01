# Base-3 EOS-aware stopping policy — design analysis

**Date:** 2026-11-30  
**Status:** design study, CPU-only trace replay; **no GPU validation launched**  
**Verdict:** the EOS-rank stopping signal does not project a gain. The guard
branch stays closed (NO-GO), the baseline stays promoted, and 320 ms remains
the provisional operating point.

**Frozen inputs (unchanged, hashes re-verified 2026-11-30):**

| item | value |
|---|---|
| checkpoint | `data/checkpoints/qat_stream_aligned17b12/step1600.pt` |
| checkpoint SHA-256 | `0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345` |
| canonical artifact | `artifacts/stage1/base3_b12_step1600_canonical.a3p` |
| artifact SHA-256 | `f212ee4b3912397be310f21d68f4abc9b810cadd3027589a5ed39d7c85cce4bb` |

**Evidence:** `artifacts/stage1/base3_loop_traces.json` (7 cases × 3 paths ×
3 chunk sizes; 319 looping chunks, 1,757 non-looping chunks, 22 looping
episodes). Machine-readable result:
`artifacts/stage1/base3_eos_stopping_analysis.json`; reproducible with
`scripts/analyze_eos_stopping.py`.

## 1. Why a stopping policy, not a text guard

The promoted candidate family in `src/asr1bit/qwen/guards.py` cuts the
*returned continuation text* at the detected loop onset. It cannot change the
chunk boundary: the looped tokens are discarded, but the next chunk still
re-decodes from the same prompt. The final report's recommended next direction
is different — use the model's EOS distribution to decide that the chunk has
reached a boundary, stop generation there, and let the next chunk re-decode
from a clean prefix. That is a decode-boundary policy, not token deletion.

The traces make the mechanism visible. Normal chunks end with an emitted EOS
(`<|im_end|>`, rank 0, probability 0.2–0.99). Loop-onset chunks hit the
32-token cap with no EOS, and at the first repeated unit the EOS candidate is
often rank 1 with a non-trivial probability, then collapses:

| case | path / chunk | onset token | EOS p at onset signal | EOS rank | behaviour |
|---|---|---:|---:|---:|---|
| `61-70970-0000` | C / 320 | 9 | 0.305 at token 8 | 1 | ` AS` beats `ON`, then `ON` repeats |
| `1320-122612-0012` | C / 320 | 12 | 0.242 at token 13 | 1 | `'T` repeats, EOS collapses |
| `533-131564-0006` | C / 320 | 6 | 0.158 at token 7 | 1 | `LE` repeats |
| `237-126133-0010` | C / 320 | 10 | 0.053 at token 10 | 5 | ` TO` repeats; EOS never competitive |

The fourth case is the important negative: `237` has no usable EOS signal at
loop onset (`rank 5`, `p=0.053`), so no EOS-rank rule can catch it.

## 2. Rule under test

At each generated token `i` of a chunk, stop the chunk when all hold:

```
eos_rank(i) <= R
eos_probability(i) >= tau
top1_probability(i) - eos_probability(i) <= margin
[optional] an immediate unigram or bigram repeat ends at i
```

`rank 0` is the argmax, so `R=1` means "EOS is the second choice". The rule is
causal and reads only the current token distribution; it adds no model call and
no logits modification. Sweep: `R ∈ {1,2,3}`, `tau ∈ {0.03,0.05,0.10}`,
`margin ∈ {0.2,0.5}`, repeat gate on/off.

## 3. Result

Scored on 22 looping episodes (first looping chunk only — catching it prevents
the remaining chunks) and 1,757 non-looping chunks.

| R | tau | margin | repeat gate | episodes caught before onset | normal early stops | early-stop rate |
|---:|---:|---:|---|---:|---:|---:|
| 3 | 0.05 | 0.5 | no | 15 / 22 | 348 / 1757 | 19.8% |
| 3 | 0.03 | 0.5 | no | 15 / 22 | 366 / 1757 | 20.8% |
| 2 | 0.10 | 0.5 | no | 10 / 22 | 290 / 1757 | 16.5% |
| 1 | 0.05 | 0.5 | **yes** | **4 / 22** | **0 / 1757** | **0.0%** |
| 2 | 0.05 | 0.5 | **yes** | **4 / 22** | **0 / 1757** | **0.0%** |

The trade-off has no useful operating point:

- **with the repeat gate**, precision is perfect on normal chunks but recall
  collapses to 4/22 (18%) — it catches `61` at both 320 ms paths and `533` at
  160/320 ms path A, and nothing else;
- **without the gate**, recall rises to 15/22 (68%) but one normal chunk in
  five would be stopped early. Those stops are at locally plausible EOS
  boundaries, but 20% of chunks is far too many boundary changes to accept
  without a WER measurement, and the policy would then be a different streaming
  algorithm, not a guard.

Per case at `R=2, tau=0.05, margin=0.5`:

| case | caught before onset (gated) | caught before onset (ungated) |
|---|---:|---:|
| `61-70970-0000` | 2 / 2 | 2 / 2 |
| `533-131564-0006` | 2 / 6 | 2 / 6 |
| `8463-294825-0002` | 0 / 6 | 6 / 6 |
| `1320-122612-0012` | 0 / 2 | 0 / 2 |
| `237-126133-0010` | 0 / 6 | 0 / 6 |

Two structural misses. `237` never has EOS above rank 4 at onset, and `1320`'s
EOS peak lands one token *after* the first repeated token, so a causal rule
that must fire at or before onset misses it (it can still truncate afterwards,
which `guard_combined` already does). `8463` is only reachable ungated, i.e. at
the 20% early-stop cost.

## 4. Why no GPU validation was launched

The promotion gate requires a candidate to materially reduce looping *and* not
degrade WER. Trace replay can measure the detection side but cannot measure the
WER effect of changing a chunk boundary — an early stop is only harmless if the
next chunk re-decodes the skipped audio without introducing insertions or
deletions. The measured detection trade-off (4/22 recall at 0% early stops, or
15/22 at 20% early stops) is strictly worse than the already-validated
`guard_combined`, which catches 13/13 trace cases at 0 trace false positives
and was still a NO-GO on held-out data. Spending a GPU job on a signal that is
dominated on its own offline evidence would violate the "no unvalidated
promotion / no duplicate jobs" rule.

## 5. What would reopen the branch

1. **A state-conditioned boundary signal.** EOS rank alone is not enough. A
   learned or calibrated boundary score over `(EOS rank, EOS probability
   trajectory, chunk position, rollback count, commit fraction)` would need to
   separate `237`-type low-EOS loops from normal mid-sentence chunks.
2. **A decode-level experiment, not a text guard.** Change the chunk boundary
   and measure WER on dev + held-out at 160/320/1000 ms with paired CIs; do not
   infer WER from trace replay.
3. **Replicated loop-truncation reduction**, not just corpus WER: the current
   LSP already truncates 203/358 loops on the full splits, so any candidate must
   reduce the truncation count materially, not just move one outlier.

## 6. Decision

**NO-GO.** Keep the canonical artifact, exact B/C parity, exact-period LSP, the
default-off `guard_*` code, and 320 ms. Record this as the negative result for
the EOS-stopping direction; the remaining WER gap is quantization damage
(full-split C 17.02/22.88 versus fp16 2.24/4.61), not loop handling.

## 7. Artifacts

- `artifacts/stage1/base3_eos_stopping_analysis.json` — full sweep, corpus
  counts, trace hash, caveat.
- `artifacts/stage1/base3_eos_stopping_analysis.csv` — the same sweep as a
  flat table.
- `scripts/analyze_eos_stopping.py` — CPU-only, dependency-free reproduction.
- `artifacts/stage1/base3_loop_traces.json` — unchanged input traces.
- Prior evidence: `docs/base3_streaming_robustness_final_report.md`,
  `docs/base3_near_periodic_detection.md`,
  `docs/base3_repetition_taxonomy.md`,
  `docs/base3_streaming_robustness_validation.md`.
