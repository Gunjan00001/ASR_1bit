# Base-3 ternary ASR: complete research report

**Date:** 2026-11-01  
**Branch:** `quant-methods`  
**Canonical artifact:** `artifacts/stage1/base3_b12_step1600_canonical.a3p`  
**SHA-256:** `f212ee4b3912397be310f21d68f4abc9b810cadd3027589a5ed39d7c85cce4bb`  
**Source checkpoint:** `data/checkpoints/qat_stream_aligned17b12/step1600.pt`  
**Source SHA-256:** `0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345`

This report is evidence-gated: a row is reported only after its GPU job
completes and its JSON passes protocol/ID checks. `NOT RUN` is never treated as
zero and no result is inferred from a partial job.

## 1. Executive summary

- **Canonical quantization is implemented and validated.** The B/C boundary
  discrepancy was caused by the FP32 evaluation of `exp(log_scale)` on
  different devices, not by packing. Canonical FP64 evaluation on CPU plus
  explicit ties-to-even produces one deterministic code stream.
- **Canonical B/C tensor parity is exact.** 196/196 ternary layers, 512/512
  non-ternary tensors, 0 code differences, 0 effective-weight differences,
  max weight error 0.0.
- **Base-3 is a modest storage win.** The complete same-layout artifact is
  1.540 GB vs 1.610 GB for 2-bit slots (**4.376% smaller**); the ternary field
  itself is 20.00% smaller. The file is 3.66× smaller than the FP32 checkpoint
  and 3.05× smaller than bf16. 81.7% of the artifact is still bf16 non-ternary
  state.
- **The loader is faster and exact.** A table-driven Base-3 decoder cuts
  ternary decode from 17.76 s to 5.26 s (3.38×) and total one-time loader time
  from 20.68 s to 8.30 s (2.49×).
- **Inference is not accelerated by packing.** The packed model is decoded
  into dense fp32 weights once at load; forward passes use ordinary matmul.
  No per-forward unpacking and no runtime-memory reduction are claimed.
- **B/C inference parity is exact at every completed scale:** 50/50 clean and
  other, 100/100 clean and other, 250/250 clean and other, and 500/500 clean
  and other.
- **The canonical path has a loop-robustness failure:** at n=100 clean, one
  201-word loop lifts B/C corpus WER to 26.09 vs A 15.75; at n=500 clean,
  B/C is 21.36 vs A 13.93 with 41 loop truncations. Full C is 17.02 / 22.88
  with 203 / 358 LSP truncations. Median per-utterance WER is nearly
  unchanged; the corpus metric is outlier-driven.
- **Streaming at 160 ms is not viable on other:** 73.75 WER with 58 loop
  truncations, versus 19.318 at 320 ms. 320 ms is the recommended setting.
- **Accuracy/streaming rows are filled only from completed jobs.** See
  `docs/base3_accuracy_analysis.md` and `docs/base3_inference_performance.md`.

## 2. What was implemented

### 2.1 Canonical ternary quantizer

`src/asr1bit/quant.py`:

- `canonical_ternary_scale`: CPU FP64 `exp(log_scale)`, target-dtype clamp,
  one cast to FP32.
- `round_half_to_even`: explicit nearest-integer, exact ties to even.
- `canonical_ternary_codes`: CPU FP64 `weight/gamma`, explicit rounding,
  clamp to `[-1,1]`, `int8` codes on the weight device.

### 2.2 Shared deployment path

`materialize_effective_weights`, `write_packed_checkpoint`,
`apply_packed_to_model`, `assert_parameter_parity`, and the diagnostics all
consume the canonical helpers. The training forward (`BitLinear._quantized_weight`)
keeps its FP32/STE and stochastic behavior.

### 2.3 Packed format

Deterministic uncompressed ZIP with one member per ternary tensor and one per
unique non-ternary tensor/alias group, a JSON manifest, raw FP32 log-scales,
strict checksums, code validation, padding validation, and the
`canonical-v1` code rule recorded in the manifest.

### 2.4 Loader optimization

The 256×5 base-3 digit table in `src/asr1bit/packed/base3.py` replaces five
strided div/mod passes. It is byte-exact and keeps all strict validation.

## 3. Canonical A/B/C parity

Path definitions: A = original shadow forward `W + (Q-W)`; B = canonical
materialized `Q`; C = canonical Base-3 packed `Q`.

Tensor-level results:

| check | result |
|---|---|
| canonical vs new packed codes | 0 / 1,409,286,144 |
| B vs C effective weights | 0 differences, max 0.0 |
| parameter parity | 196/196 ternary, 512/512 non-ternary |
| problematic index `[656,300]` | code -1, weight `-0.022422809153795242` |
| exact ±0.5 ties | 34, explicit ties-to-even |
| old CPU FP32 vs canonical | 1 code in 1.409B (gamma ULP case) |

GPU inference parity is the Phase 1 same-GPU job; completed rows are in
`docs/base3_accuracy_analysis.md`.

## 4. Accuracy

Full tables and per-utterance results: `docs/base3_accuracy_analysis.md`.

### Phase 1 — 50 clean + 50 other

| split | A | B | C | B/C exact agreement |
|---|---:|---:|---:|---:|
| clean | 15.148 / 6.668 | 13.877 / 5.409 | 13.877 / 5.409 | **50/50** |
| other | 18.977 / 7.601 | 19.318 / 7.910 | 19.318 / 7.910 | **50/50** |

A vs B is a split-dependent, non-significant trade-off: clean 30/50 agreement,
delta +1.271 (A worse), CI [−0.631, +3.240]; other 32/50 agreement, delta
−0.341 (A better), CI [−1.282, +0.638]. Both CIs include zero. B/C is exact
50/50 on both splits.

### Phase 2 — 100 / 250 / 500 / full

Completed so far (only finished jobs):

| N | split | A | B | C | B/C |
|---:|---|---:|---:|---:|---:|
| 100 | clean | 15.75 / 6.78 | 26.09 / 12.62 | 26.09 / 12.62 | **100/100** |
| 100 | other | 19.99 / 8.12 | 20.55 / 8.60 | 20.55 / 8.60 | **100/100** |
| 250 | clean | 17.97 / 8.53 | 23.32 / 12.14 | 23.32 / 12.14 | **250/250** |
| 250 | other | 21.13 / 9.72 | 23.33 / 12.08 | 23.33 / 12.08 | **250/250** |
| 500 | clean | 13.93 / 6.07 | 21.36 / 12.01 | 21.36 / 12.01 | **500/500** |
| 500 | other | 23.44 / 12.13 | 24.20 / 12.94 | 24.20 / 12.94 | **500/500** |
| full | clean | — | — | 17.02 / 9.06 (C only) | — |
| full | other | — | — | 22.88 / 12.04 (C only) | — |

The 100-utterance A clean result reproduces the prior committed 100-utterance
baseline (15.75 / 6.78). All planned A/B/C jobs through n=500 completed; the
full splits are C-only (no full-split A/B run). B/C exact agreement is
**50/50, 100/100, 250/250, and 500/500** on both splits.

The full-split C WER is 17.02 clean / 22.88 other, with 203/358 LSP loop
truncations. Detector-positive loop utterances contribute 3.09/3.28 WER points;
non-loop WER is 14.12/19.89. These are diagnostic subsets/full splits under the
portable O(n²) streamer, not a production benchmark.

## 5. Compression

Full analysis: `docs/base3_compression_analysis.md`.

| object | bytes | ratio vs canonical |
|---|---:|---:|
| FP32 QAT checkpoint | 5,637,272,841 | 3.661× |
| bf16 deployed reference | 4,699,000,000 | 3.052× |
| historical 2-bit total (tied embedding twice) | 2,232,271,152 | 1.450× |
| same-layout 2-bit total | 1,610,174,474 | 1.0458× |
| **canonical Base-3** | **1,539,710,262** | **1.000×** |

| field | bytes | share |
|---|---:|---:|
| non-ternary bf16 state | 1,257,532,672 | 81.67% |
| ternary Base-3 codes | 281,857,324 | 18.31% |
| metadata/manifest/scales/ZIP | 320,266 | 0.02% |

The codec is near the information-theoretic limit for ternary digits
(1.6 bits/trit vs `log2(3)=1.58496`). Further storage reduction requires
quantizing the non-ternary state, a separate accuracy experiment.

## 6. Runtime, memory, streaming

Full analysis: `docs/base3_inference_performance.md`.

- Loader: 8.30 s total after optimization (ternary 5.26 s, non-ternary 3.03 s,
  manifest 0.011 s).
- Ahead-of-time decode: no per-forward unpacking; C forward uses dense fp32
  weights.
- Phase 1 clean: A 995.9 s / RTF 2.745; B 1004.9 s / 2.770; C 1004.9 s / 2.771.
  Peak 8.641 GB allocated / 13.986 GB reserved for every path.
- Phase 1 other: A 856.9 s / 2.713; B 867.1 s / 2.746; C 864.2 s / 2.736.
- C is within ~1% of B; the only packing cost is the one-time loader.
- Chunk ablations (C): clean 160 ms 16.95 WER / RTF 5.588; 320 ms 13.877 /
  2.771; 1000 ms 17.37 / 1.461. Other 320 ms 19.318 / 2.736; 1000 ms
  19.55 / 1.288; **160 ms 73.75 / 6.302 with 58 loop truncations** (unstable).
  320 ms is the recommended operating point; 160 ms is not viable on other.
- Latency (C): clean 160 ms first 0.775 s / mean 0.884 / p95 1.372 / max 3.472;
  clean 1000 ms first 1.288 / mean 1.369 / p95 2.166 / max 4.809; other 160 ms
  first 0.644 / mean 0.998 / p95 1.594 / max 5.171.

## 7. Ablations

Full record: `docs/base3_ablation_studies.md`.

| ablation | result | decision |
|---|---|---|
| canonical vs legacy | 1 code / 1.409B; B/C exact | GO |
| Base-3 vs 2-bit | 20.00% field / 4.376% file | GO storage only |
| table decoder | 3.38× decode, exact | GO |
| chunk 160/320/1000 | pending | conditional |
| A/B/C semantics | pending | conditional |

Prior precision/config experiments (binary, 2-bit, 4-bit, PTQ, QEC,
co-training, mixed k-fp16) are not rerun; their rejections stand.

## 8. Final decision

**GO for the canonical Base-3 format as a correctness-preserving serialization
and a research artifact.** B/C tensor and inference parity are exact at 50 and
100 utterances, the packed file is 4.376% smaller than the same-layout 2-bit
representation, and the optimized loader is 2.49× faster.

**NO-GO for deployment or promotion as a robust streaming model.** Two
model-level failures are measured:

1. At n=100 clean, one utterance (`61-70970-0000`) produces a 201-word
   repetition loop in both B and C, inflating corpus WER to 26.09 vs A 15.75.
   B/C are exactly equal, so this is not a packing/parity bug; it is a rare
   canonical-model loop collapse. Median per-utterance WER is unchanged
   (12.50 A vs 12.92 B), and excluding the outlier the means are 16.97 vs
   17.24. At n=250 clean the same outlier recurs and B has 12 loop truncations
   (23.32 vs A 17.97); at n=500 clean B/C is 21.36 vs A 13.93 with 41
   truncations. Median per-utterance WER remains close (12.13 vs 12.90 at
   n=250); the corpus metric is outlier-driven. The canonical path is
   parity-exact but not robust at scale.
2. At 160 ms on test-other, C streams at 73.75 WER with 58 loop truncations,
   versus 19.318 at 320 ms. The 160 ms other setting is not viable.

Full-split C: 17.02 clean / 22.88 other, with 203/358 LSP truncations;
non-loop WER is 14.12/19.89 and detector-positive loops contribute 3.09/3.28
points. All planned A/B/C jobs through n=500 completed; the full splits are
C-only. No model is promoted. The canonical artifact remains the reference for
the format/parity result.

### Loop mechanism and interventions

Token-level traces (`docs/base3_loop_robustness.md`) show B/C are identical and
the failure is a **near-tie token choice plus EOS collapse**: A and B/C agree
until a low-margin token (`AS` vs ` AS`, `ING` vs `N`), A emits EOS, B/C choose
the alternative; EOS probability then collapses and the repeated token locks
in. The existing exact-period LSP loop detector catches only 1 of 101 final
looping hypotheses; noisy near-periodic loops survive.

Decoding interventions selected on validation:
- repetition penalty 1.1/1.2: catastrophic (validation WER 35–231);
- no-repeat ngram4: clean +0.293, other −0.545, RTF roughly doubled — a split
  trade-off, rejected; ngram3: clean +3.76, other −0.27 — rejected;
- diversity emission guard: neutral on test-50, dev-other −0.82; the TTR
  pre-check makes the guard 5× faster in a CPU microbenchmark, but end-to-end
  RTF was not re-measured. Not promoted.

The 320 ms configuration remains **provisional**. The next needed work is a
cheap near-periodic/EOS-aware stopping policy validated on larger dev/test
sets, not another quantizer change.

## 9. Reproduction

Full commands, hashes, and environment: `docs/base3_reproducibility.md`.

```bash
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python -m ruff check .
PYTHONPATH=src python scripts/verify_canonical_ternary.py \
  --packed artifacts/stage1/base3_b12_step1600_canonical.a3p \
  --out artifacts/stage1/base3_canonical_verification.json
```

Machine-readable validation: `artifacts/stage1/base3_final_validation.json`.
