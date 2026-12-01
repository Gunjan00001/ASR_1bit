# Near-periodic repetition detection

**Date:** 2026-11-04  
**Evidence:** 101 flagged loop rows / 54 unique utterances, 4,048 normal
hypotheses, token traces at 160/320/1000 ms.  
**Machine-readable:** `artifacts/stage1/base3_repetition_taxonomy.json`,
`artifacts/stage1/base3_guard_trace_summary.json`.

## 1. Exact-period baseline

`truncate_trailing_loop` searches for an exact trailing period (character
period ≤64, word period ≤6). It catches **1 / 101** final looping hypotheses.
The dominant loops are near-periodic (`NE ON O … NE O … UNO ON …`), so exact
matching is not enough.

## 2. Approximate periodicity

For the last 80 words and 240 characters, compute token and character
autocorrelation:

```
match(p) = fraction of positions i where token[i] == token[i-p]
```

The best token and character match rates are the features. On the audit:

| threshold | loop rows caught | normal rows flagged |
|---|---:|---:|
| token ≥0.25, char ≥0.4 | 46 | 13 |
| token ≥0.25, char ≥0.5 | 39 | 1 |
| token ≥0.3, char ≥0.5 | 39 | 1 |
| **token ≥0.4, char ≥0.4** | **42** | **0** |
| token ≥0.5, char ≥0.5 | 37 | 0 |

The chosen operating point is **token ≥0.4 and char ≥0.4**: 42/101 loops, zero
false positives on 4,048 normal hypotheses. The candidate is intentionally
conservative; it does not attempt to catch short or mild repetitions.

## 3. Diversity/compression baseline

The existing diversity guard (type-token ratio <0.5 and zlib compression <0.4
over the last 40 words) catches 44/101 loops with zero false positives on the
same normal set. The two detectors overlap heavily:

| detector | loops | normal |
|---|---:|---:|
| exact period | 1 | 0 |
| approximate periodicity | 42 | 0 |
| diversity | 44 | 0 |
| union | 46 | 0 |
| intersection | 40 | 0 |

They are not independent wins: 40 of 42 approximate detections are also
diversity detections. The remaining ~55 flagged loops are short/mild or
need EOS/state evidence.

## 4. Onset problem

Text-only detection on the final hypothesis can cut the correct prefix. Both
periodicity and diversity can be high for a loop that dominates the whole
hypothesis; a scan from the start may select onset 0. This is unacceptable for
WER even if it removes the loop.

The online candidates therefore cut at a **token-level repeated run** onset
(≥4 repeats, ≥6 tokens), not at the first low-diversity window. On the traced
loops this preserves the prefix before the repeated run. For the pathological
`61` tail, the token run starts at token 9 of the loop chunk; the guard keeps
`'S CHAMBER SOON AS`.

## 5. Candidate detectors

| candidate | signal | traced-loop detection | false positives on trace controls | first-detection latency |
|---|---|---|---:|---:|
| exact LSP | exact trailing period | 1/4 traced loop groups | 0 | 0 |
| diversity | TTR + compression | 1 dev loop; 0 test-50 | 0 | — |
| **A approx** | token/char autocorrelation + token run | all traced loops | 0 | 0–2 chunks |
| **B EOS** | max-token no-EOS + strong EOS candidate | 4/5 traced loop groups; misses `237` | 0 | 0 chunks |
| **C state** | prior no-EOS/rollback + token run | all traced loops | 0 | 1–19 chunks (late) |
| **D combined** | EOS OR (approx + max-token/no-EOS) | all traced loops | 0 | 0–1 chunks |

“Traced-loop detection” is measured by replaying the original traced chunks
through the guard; it is not an online WER result. Candidate C cannot repair a
loop already committed to the prefix, which is why its latency is unacceptable
for `1320` (19 chunks).

## 6. Detector rules (pre-registered for online screening)

- **A approx**: token match ≥0.4, char match ≥0.4, repeated token run ≥4
  repeats covering ≥6 tokens; cut at the run onset.
- **B EOS**: chunk hit `max_new_tokens` without EOS and `max(eos_prob) ≥0.2`;
  cut at the first token with EOS ≥0.2.
- **C state**: repeated token run in a max-token chunk, with a prior no-EOS
  streak or a short/rolled-back prompt.
- **D combined**: B, else A when the chunk hit max tokens or the prior chunk
  was no-EOS/max-token.

All guards preserve runs shorter than 4 repeats and runs covering fewer than 6
tokens, so `NO NO NO`, `COME COME`, and `HA HA HA` are not removed.

## 7. Open questions for online validation

- Do text-only/EOS guards reduce online WER and LSP truncations, or merely
  move the loop?
- How often do they fire on legitimate long chunks and corrupt clean text?
- Does the guard add acceptable end-to-end latency?
- Does the behavior hold at 160/320/1000 ms and on held-out seeds?

These are answered by `docs/base3_streaming_robustness_validation.md`; no guard
is promoted from trace replay alone.
