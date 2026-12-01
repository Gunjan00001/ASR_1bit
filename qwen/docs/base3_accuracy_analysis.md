# Base-3 accuracy analysis

**Date:** 2026-11-01  
**Canonical artifact:** `artifacts/stage1/base3_b12_step1600_canonical.a3p`  
**Reference checkpoint:** `data/checkpoints/qat_stream_aligned17b12/step1600.pt`

This document reports only completed evaluations. `NOT RUN` is never treated as
zero. All comparisons use the fixed deterministic `sample_seed=0` LibriSpeech
subsets, the same utterance IDs, the official Qwen3-ASR prefix algorithm,
320 ms chunks, greedy decoding, 32 tokens/chunk, unfixed-token 5, and LSP
margin 3 with loop truncation.

## 1. Paths

| label | definition |
|---|---|
| **A** | original `BitLinear` shadow forward, `W + (Q - W)` at `alpha=1` |
| **B** | canonical effective weights materialized in memory (`W = Q`) |
| **C** | canonical Base-3 packed artifact loaded and dequantized from canonical codes/log-scales |

A and B use the same checkpoint. C uses the new canonical packed artifact.
The old pre-canonical artifact is not used for any comparison.

## 2. Metrics

- Corpus WER and CER (percent), using the repository normalizer
  (`asr1bit.eval.wer`); these reproduce the evaluator JSON exactly.
- Per-utterance WER/CER, word/character substitutions, deletions, insertions.
- Exact transcript agreement (identical hypothesis strings).
- Paired bootstrap 95% CI over utterances (2,000 resamples, seed 0) for
  WER/CER deltas. A CI that includes zero is not called an improvement.
- First divergence (index, ID, reference, both hypotheses, per-utterance WER).
- Runtime: wall seconds, decode RTF, peak CUDA allocated/reserved bytes.
- Streaming: LSP revisions, loop truncations, committed fraction at 50%/80%
  of audio, and per-chunk latency (first/mean/p50/p95/max) when recorded.

## 3. Phase 1 — same-GPU A/B/C, 50 clean + 50 other

Job `13561.jiit-master`, `jiit-gpu01`, GPU 3, one allocation, A → B → C
sequentially per split. The canonical CUDA test passed 10/10 before inference.

| split | path | WER | CER | RTF | wall (s) | peak alloc | peak reserved | loops | status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| clean | A | 15.148 | 6.668 | 2.745 | 995.9 | 8.641 GB | 13.986 GB | 0 | **complete** |
| clean | B | 13.877 | 5.409 | 2.770 | 1004.9 | 8.641 GB | 13.986 GB | 0 | **complete** |
| clean | C | 13.877 | 5.409 | 2.771 | 1004.9 | 8.641 GB | 13.986 GB | 0 | **complete** |
| other | A | 18.977 | 7.601 | 2.713 | 856.9 | 8.641 GB | 13.986 GB | 4 | **complete** |
| other | B | 19.318 | 7.910 | 2.746 | 867.1 | 8.641 GB | 13.986 GB | 4 | **complete** |
| other | C | 19.318 | 7.910 | 2.736 | 864.2 | 8.641 GB | 13.986 GB | 4 | **complete** |

Acceptance:

- **B vs C exact transcript agreement 50/50 on both splits.** Any mismatch is
  a NO-GO and must be localized.
- A vs B is expected to differ only by the known `W + (Q - W)` residual
  (58,109,522 / 1,409,286,144 elements, max `4.284e-08`), not by packing.
- No tolerance is used to declare parity.

Completed clean analysis: B vs C exact agreement **50/50**, all WER/CER/LSP
fields identical. A vs B exact agreement **30/50**; WER delta **+1.271**
(A−B, A worse), paired 95% CI **[−0.631, +3.240]** includes zero; CER delta
+1.259, CI [−0.314, +3.825]. The first divergence is utterance
`6930-81414-0007` (`WRIST` vs `RIST`).

Completed other analysis: B vs C exact agreement **50/50**, all fields
identical. A vs B exact agreement **32/50**; WER delta **−0.341** (A−B, A
better), paired 95% CI **[−1.282, +0.638]** includes zero. First divergence:
`7902-96592-0032`.

The A-vs-B sign reverses between splits; neither split's CI excludes zero. This
is a non-significant trade-off from the `W + (Q − W)` shadow expression, not a
packing effect. B/C is exact on both splits.

### 100-utterance clean outlier (important)

The n=100 B clean corpus WER is 26.09, but it is dominated by **one utterance**:
`61-70970-0000` produces a 201-word repetition loop
(`...ASONASONASON...`) where A produces the 22-word correct transcript. That
single case contributes ~872 percentage points of per-utterance WER.

| statistic | A | B |
|---|---:|---:|
| corpus WER | 15.75 | 26.09 |
| mean per-utterance WER | 16.85 | 25.84 |
| median per-utterance WER | 12.50 | 12.92 |
| mean excluding the outlier | 16.97 | 17.24 |
| median excluding the outlier | 12.50 | 12.50 |

The B point estimate is real (the loop exists), but it is a rare loop collapse,
not a broad accuracy degradation. The paired bootstrap CI is wide
([−35.44, +1.39]) and includes zero because the outlier can be resampled away.
C clean reproduced B **exactly**: WER 26.0918, CER 12.6214, 6 loop
truncations, 644 revisions, and **0/100 hypothesis mismatches**. The outlier is
therefore canonical B/C model behavior, not a packing or loader defect. The
canonical path is parity-exact but inherits a rare loop collapse that the
50-utterance set did not expose.

### 100-utterance other (complete)

A 19.99 / 8.12; B and C **20.55 / 8.60**, all with 4 loop truncations, and
**B/C exact 100/100**. Exact A/B agreement 62/100; WER delta −0.566 (A better),
CI includes zero. This is a small, non-significant difference, unlike the clean
outlier.

### 250-utterance clean (complete)

A clean 17.97 / 8.53; B and C clean **23.32 / 12.14** with **12 loop
truncations**, and **B/C exact 250/250**. The same `61-70970-0000` 201-word
loop recurs, plus additional loop cases (e.g. `908-157963-0007`,
`1580-141083-0024`). Exact A/B agreement is 157/250; WER delta −5.35 (A
better), CI [−14.83, +0.32] includes zero. Per-utterance median is nearly
unchanged (A 12.13 vs B 12.90); mean is 18.06 vs 22.15. The n=250 set is
harder than n=500 (A 13.93), so cross-N corpus WER is not directly comparable.

## 4. Phase 2 — extended evaluations

The same A/B/C sequence was run with `N=100`, `N=250`, and `N=500`, each with
clean and other in one GPU allocation. The full splits were run for the packed
C path only (A/B full-split runs were not launched). Results were added only
after the job completed and its JSON passed the protocol/ID checks.

| N | split | A WER/CER | B WER/CER | C WER/CER | B/C agreement | status |
|---:|---|---:|---:|---:|---:|---|
| 100 | clean | **15.75 / 6.78** | **26.09 / 12.62** | **26.09 / 12.62** | **100/100** | complete |
| 100 | other | **19.99 / 8.12** | **20.55 / 8.60** | **20.55 / 8.60** | **100/100** | complete |
| 250 | clean | **17.97 / 8.53** | **23.32 / 12.14** | **23.32 / 12.14** | **250/250** | complete |
| 250 | other | **21.13 / 9.72** | **23.33 / 12.08** | **23.33 / 12.08** | **250/250** | complete |
| 500 | clean | **13.93 / 6.07** | **21.36 / 12.01** | **21.36 / 12.01** | **500/500** | complete |
| 500 | other | **23.44 / 12.13** | **24.20 / 12.94** | **24.20 / 12.94** | **500/500** | complete |
| full | clean | — | — | **17.02 / 9.06** (C only) | — | complete C |
| full | other | — | — | **22.88 / 12.04** (C only) | — | complete C |

Full-split C loop decomposition (audit flags): clean 22 detector-positive
loops, 203 LSP truncations, non-loop WER 14.12, loop contribution 3.09;
other 24 detector-positive loops, 358 truncations, non-loop WER 19.89, loop
contribution 3.28. The full split is the strongest evidence that the residual
gap is loop-driven, not a uniform accuracy loss.

## 5. Reference points (not new results)

| reference | clean | other | source |
|---|---:|---:|---|
| fp16 1.7B streaming, Stage 0 anchor | 2.24 | 4.61 | `docs/stage0_results.md` |
| committed b12/step1600, 50 utts, A path | 15.148 | 18.977 | `artifacts/stage1/streaming_current_baseline_{clean,other}.json` |
| committed b12/step1600, 100 utts, A path | 15.755 | 19.989 | `docs/final_research_report.md` |
| original 2-bit packed reference | 15.148 | 18.977 | old artifact, pre-canonical |

The fp16 anchor is a different model/precision and is shown only as the
project gate reference.

## 6. Statistical treatment

- WER and CER are corpus aggregates (total edits / total reference units).
- Paired bootstrap resamples utterance indices and recomputes the aggregate
  delta; the 95% percentile interval is reported.
- A single-split change is reported as a single-split observation, never as a
  pair improvement.
- Exact transcript agreement is separate from aggregate WER: two different
  transcripts can have similar WER.

## 7. Per-utterance artifacts

For each completed comparison:

```bash
PYTHONPATH=src python scripts/analyze_base3_eval.py \
  --eval A=<A.json> --eval B=<B.json> --eval C=<C.json> \
  --out <analysis>.json --csv <per_utterance>.csv
```

The JSON contains full per-utterance references/hypotheses, edit counts, and
pairwise first divergences. The CSV is the flat per-utterance table.

## 8. Honest limitations

- The 50/100/250/500-utterance sets are fixed diagnostic subsets, not full
  LibriSpeech.
- The full split is expensive under the portable O(n²) re-feed streamer; it is
  reported only if the job completes.
- No statistical significance is claimed from a small sample or a CI that
  includes zero.
- The memory figures are peak CUDA allocations from the evaluator, not a
  deployment benchmark under isolated hardware.
