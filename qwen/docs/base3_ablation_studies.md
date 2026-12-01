# Base-3 ablation studies

**Date:** 2026-11-01  
**Canonical artifact:** `artifacts/stage1/base3_b12_step1600_canonical.a3p`  
**Reference checkpoint:** `data/checkpoints/qat_stream_aligned17b12/step1600.pt`

Each ablation answers one question. Results that are not from a completed job
are marked `NOT RUN` and are never treated as zero.

## A1 — Canonical vs legacy FP32 quantization

**Question:** Did the canonical rule change the quantized model beyond the
device-dependent boundary cases?

| comparison | differing codes | fraction | max weight error |
|---|---:|---:|---:|
| old CPU FP32 packer vs canonical | 1 / 1,409,286,144 | 7.1e-10 | one code × gamma |
| canonical vs old packed artifact | 1 | 7.1e-10 | 0.0254227 |
| canonical vs new packed artifact | **0** | **0** | **0.0** |
| B vs C canonical effective weights | **0** | **0** | **0.0** |

The one changed code is layer 23 `mlp.up_proj[429,1358]`; the old CPU gamma was
`0.025422703474760056`, the canonical gamma is `0.025422701612114906`, and the
FP64 ratio moves from a tie-like value to `0.5000000366`. This is the correct
evaluation of the same `RoundClip(W/gamma)` definition, not a new quantizer.

**Finding:** canonicalization changes one weight of 1.409B and removes the
device-dependent boundary ambiguity. **GO.**

## A2 — Base-3 vs 2-bit slot packing

**Question:** How much does Base-3 actually save over the existing 2-bit
representation?

| representation | ternary weight bytes | bits/trit |
|---|---:|---:|
| 2-bit slots | 352,321,536 | 2.000 |
| Base-3, 5 trits/byte | **281,857,324** | **1.600** |

- Ternary field saving: **70,464,212 B (20.00%)**.
- Complete same-layout artifact saving: **70,464,212 B (4.376%)**.
- Historical 2.232 GB total included the tied embedding twice; it is not a
  like-for-like Base-3 comparison.

**Finding:** the codec is a real but modest storage win; the non-ternary state
is 81.7% of the file. **GO for serialization, NO-GO as a major compression
method.**

## A3 — Table-driven Base-3 decoding

**Question:** Is the decoder a meaningful loader bottleneck, and does a
lookup-table decoder preserve exactness?

| implementation | ternary decode time (1.409B codes) | total loader time |
|---|---:|---:|
| strided div/mod (5 passes) | 17.76 s | 20.68 s |
| 256-row digit table | **5.26 s** | **8.30 s** |

- Speedup: **3.38×** for ternary decode, **2.49×** for the one-time loader.
- Correctness: packing tests (including illegal bytes, padding, round-trip)
  pass; the decoded codes are byte-exact.
- After the optimization, non-ternary decode (3.03 s) is the largest loader
  component; it includes raw ZIP reads, SHA-256 verification, and tensor
  construction.

**Finding:** the optimization is supported by profiling and preserves
semantics. **GO.**

## A4 — Chunk size 160 / 320 / 1000 ms

**Question:** Does the packed path behave consistently across streaming chunk
sizes?

Protocol: canonical packed C, official prefix algorithm, LSP margin 3 + loop
truncation, fixed 50-utterance clean/other subsets.

| chunk | split | WER | CER | RTF | loops | status |
|---:|---|---:|---:|---:|---:|---|
| 160 | clean | **16.95** | **8.71** | **5.588** | 0 | **complete** |
| 320 | clean | **13.877** | **5.409** | **2.771** | 0 | **complete** |
| 1000 | clean | **17.37** | **10.48** | **1.461** | 0 | **complete** |
| 160 | other | **73.75** | **59.59** | **6.302** | **58** | **complete — unstable** |
| 320 | other | **19.318** | **7.910** | **2.736** | 4 | **complete** |
| 1000 | other | **19.55** | **8.88** | **1.288** | 0 | **complete** |

The launcher is `scripts/eval_base3_matrix.pbs` with `PATHS=C`,
`CHUNK_MS=160|320|1000`, and `CFG=clean|other`.

**Finding:** 320 ms is the best clean operating point (13.877 WER). 160 ms is
usable on clean (16.95, 0 loops) but **fails on other** (73.75 WER, 58 loop
truncations; raw 113.64). 1000 ms reduces RTF but is worse on WER for both
splits (17.37 clean, 19.55 other). The 160 ms other result is a genuine
streaming-robustness limitation of the quantized model, not a B/C parity
failure; it must be reported, not hidden by loop truncation.

## A5 — A/B/C inference semantics

**Question:** Do the original shadow forward (A), canonical materialization (B),
and canonical packed loading (C) produce the same transcripts?

| comparison | agreement | status |
|---|---:|---|
| 50 clean: A vs B | 30/50 | complete |
| 50 clean: **B vs C** | **50/50** | complete |
| 50 other: A vs B | 32/50 | complete |
| 50 other: **B vs C** | **50/50** | complete |
| 100 clean: A vs B | 59/100 | complete |
| 100 clean: **B vs C** | **100/100** | complete |
| 250 clean: A vs B | 157/250 | complete |
| 250 clean: **B vs C** | **250/250** | complete |
| 100 other: A vs B | 62/100 | complete |
| 100 other: **B vs C** | **100/100** | complete |
| 250 other: **B vs C** | **250/250** | complete |
| 500 clean: **B vs C** | **500/500** | complete |
| 500 other: **B vs C** | **500/500** | complete |
| full clean/other | C only; no A/B | complete C |

B/C is exact at every completed scale. A differs by the known
`W + (Q - W)` shadow expression (58,109,522 / 1,409,286,144 elements; max
`4.284e-08`), not by packing. At 100 and 250 clean, B/C's corpus WER is worse
than A because of rare repetition loops (one 201-word loop at n=100; 12 loop
truncations at n=250), while the per-utterance median is nearly unchanged.

**Finding:** B/C parity is **GO**; deployment robustness is **NO-GO** until the
loop collapse is fixed.

## A6 — Prior precision/config ablations (not rerun)

These decisions are already covered by committed experiments and are not
rerun here:

| configuration | prior result | decision |
|---|---|---|
| ternary 1.58 (baseline) | 15.148 / 18.977 at 50 utts | retained |
| binary 1.0 | 18.43 / 25.45 best streaming | rejected for this line |
| 2-bit four-level | 28.18 / 34.77 | rejected |
| 4-bit QAT | pilot unstable; full run not launched | no promotion |
| calibrated PTQ | reconstruction only; WER NOT_RUN | no promotion |
| QEC / co-training / mixed k-fp16 | no pair improvement | rejected |

Rerunning these would not answer a new question about the Base-3 format and
would consume GPU time without changing the decision.

## Ablation acceptance summary

| ablation | result | decision |
|---|---|---|
| A1 canonical vs legacy | 1 code in 1.409B; B/C exact | GO |
| A2 Base-3 vs 2-bit | 20.00% ternary field / 4.376% file | GO for storage only |
| A3 table decoder | 3.38× decode speedup, exact | GO |
| A4 chunk sizes | Phase 5 pending | conditional |
| A5 A/B/C semantics | Phase 1 pending | conditional |
| A6 prior configs | existing rejections retained | no rerun |
