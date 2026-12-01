# EOS termination and streaming loop research

**Date:** 2026-11-04  
**Trace artifacts:** `artifacts/stage1/base3_loop_traces_320.json`,
`artifacts/stage1/base3_loop_traces.json`.  
**Machine-readable summary:** `artifacts/stage1/base3_loop_trace_summary_all.json`,
`artifacts/stage1/base3_guard_trace_summary.json`.

## 1. What was measured

For each generated token the trace records:

- token ID/text and probability,
- EOS probability and EOS rank (`0` = EOS is the top token, `1` = second),
- chunk index, audio time, prompt length/tail,
- the guard-relevant token n-gram loop.

All paths use the same greedy decoding and canonical C/B weights.

## 2. A vs B/C termination

| utterance | path | loop chunk | onset unit | EOS p at onset (rank) | chunk max EOS | chunk tokens |
|---|---|---:|---|---:|---:|---:|
| `61-70970-0000` | A | none | — | — | 0.409 | 8 (EOS) |
| `61-70970-0000` | B/C | 10 | `ON` ×23 | 0.00039 (16) | 0.305 | 32 (no EOS) |
| `1320-122612-0012` | A | none | — | — | 0.967 | 13 (EOS) |
| `1320-122612-0012` | B/C | 5 | `'T` ×6 | 0.0569 (1) | 0.242 | 32 (no EOS) |
| `237-126133-0010` | A/B/C | 13 | ` TO` ×22 | 0.053 (5) | 0.053 | 32 (no EOS) |
| `533-131564-0006` | A/B/C | 5 | `LE` ×16 | 0.0084 (4) | 0.158 | 32 (no EOS) |

A's corresponding chunks end with EOS probability 0.37–1.0 and rank 0. B/C
instead hit the 32-token cap and EOS probability collapses at/after the loop
onset. The model is often **one token away from stopping** before the loop:
`61` has EOS as the second choice (p=0.305) at token 8; `1320` has EOS as the
second choice (p=0.242) at token 13. The top-1 content token wins, then EOS
collapses.

## 3. Near-tie causal chain

`61-70970-0000`, chunk 10:

- A/B/C agree through `'S CHAMBER SOON`.
- A: `AS` (0.502) over ` AS` (0.490), then EOS (0.409) — stops.
- B/C: ` AS` (0.541) over `AS` (0.455), then `ON` (0.681); at token 8 EOS is
  second (0.305) but ` AS` wins (0.385); at token 9 EOS falls to 0.0004 and
  `ON` repeats.

`1320-122612-0012`, chunk 5:

- A: `ING` (0.256) over `N` (0.251), then EOS (0.967) — stops.
- B/C: `N` (0.379) over `ING` (0.244), then `'T` (0.791, EOS 0.057); `'T`
  repeats and EOS collapses.

The canonical weight difference (one ternary code plus the fp32-shadow STE
residual) is enough to flip a low-margin token; the failure is an
EOS-suppression cascade, not a packing/loader defect.

## 4. Chunk/rollback state

- `61` loops in the chunk immediately after an EOS-terminated chunk.
- `1320`/`533` loop in the first content chunk (1.92 s); the early rollback
  leaves an empty/short prompt tail.
- The same audio content loops at the same absolute audio time across 160/320
  ms (e.g. 4.48 s for `237`, 1.92 s for `533`), but different chunk indices.
- 1000 ms avoids these selected loops; 160 ms creates more restart/rollback
  opportunities and the worst other-split result.

## 5. Candidate B — EOS-transition-aware guard

Rule:

```
if generated_tokens == max_new_tokens
   and no EOS emitted
   and max(eos_prob) >= 0.2:
       cut at the first token with eos_prob >= 0.2
```

This does not alter logits or weights; it truncates the returned continuation
at the strongest EOS opportunity. On the traced cases it detects
`61`/`1320`/`8463`/`533` at the loop chunk with latency 0, but misses `237`
(max EOS 0.053 <0.2). It produced no false positives on the traced control or
non-loop chunks. The threshold is trace-derived; it requires validation WER
before any promotion.

## 6. Candidate C — decoder-state-aware guard

Rule: a repeated token run (≥4 repeats, ≥6 tokens) in a max-token chunk when a
prior no-EOS/max-token chunk or a short rolled-back prompt exists. It detects
all traced loops but is late: 1–4 chunks late for `61`/`237`/`533` and 19
chunks late for `1320`. It cannot repair a loop already committed to the
streaming prefix. Candidate C alone is not sufficient.

## 7. Candidate D — combined

Combined = EOS guard OR (approximate-periodicity plus max-token/no-EOS state).
On the traced cases it detects all loop chunks with 0–1 chunk latency and no
false positives. This is the candidate that goes to online WER/CER screening.

## 8. Limitations

- EOS labels exist only for the traced utterances; the full 54-loop taxonomy
  has mechanistic labels only where traces were collected.
- The EOS threshold 0.2 is calibrated from four traced loops, not from a large
  dev set; online validation must determine false positives.
- A guard that truncates the continuation does not force the decoder to emit
  EOS; the streamer may still re-decode the next chunk. The online WER/CER and
  loop counts are the deciding evidence.
