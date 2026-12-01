# Strategy B completion report

**Experiment:** `base3_strategy_ab_20261028`  
**Date:** 2026-10-28  
**Status:** B completed; B-vs-C and B-vs-A transcript parity **FAIL**. The controlled same-GPU job 13230 also failed B/C, eliminating GPU-ID as the cause. The later B/C divergence remains unlocalized. No promotion.

## Objective and setup

Complete the fixed-code Q diagnostic (B), compare it with original A and packed C
on the identical fixed 50-utterance clean/other subsets, and determine whether
B faithfully reproduces C or changes A's behavior. This is a diagnostic, not a
claim of compression success.

Baseline checkpoint SHA-256:
`0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345`

Packed checkpoint SHA-256:
`6e4e1c2f0c4c4a023d688b59cf0e42e659e77e3aa4f92c1e7fca9da74f1d1ef5`

## Scheduler and devices

| path | job | host / GPU | GPU |
|---|---|---|---|
| A original | 12922 | `jiit-gpu01` GPU 7 | NVIDIA A100-SXM4-80GB |
| B fixed-Q | **13147** | `jiit-gpu01` GPU 3 | NVIDIA A100-SXM4-80GB |
| C packed | 12911 | `jiit-gpu01` GPU 0 | NVIDIA A100-SXM4-80GB |

All used the same host, Python 3.13, PyTorch 2.11.0+cu126 build, and the same
streaming configuration. The original A/B/C runs used different physical GPUs;
the controlled rerun **job 13230** then ran A/B/C sequentially on **GPU 6** in one
allocation. B/C still failed, so the device-ID confound is eliminated. GPU UUID
was not captured; the physical index was 6.

## Accuracy

| path | clean WER / CER | other WER / CER |
|---|---:|---:|
| A original shadow forward | **15.1483 / 6.6680** | **18.9773 / 7.6005** |
| B explicit Q, original model | **14.8305 / 6.5893** | **23.7500 / 13.3893** |
| C packed explicit Q | **13.6653 / 5.3698** | **19.4318 / 7.9540** |

B does not reproduce C. B changes A: clean improves by 0.318, other worsens by
4.773. No consistent improvement or preservation claim.

## Pairwise transcript agreement

All runs used the same IDs, references, chunking, token budget, prefix rollback,
LSP margin/truncation, and greedy settings; all protocol checks passed.

| pair | split | WER A/X | WER B/X | exact agreement | changed |
|---|---|---:|---:|---:|---:|
| A vs B | clean | 15.1483 | 14.8305 | 33/50 | 17 |
| A vs B | other | 18.9773 | 23.7500 | 26/50 | 24 |
| B vs C | clean | 14.8305 | 13.6653 | 34/50 | 16 |
| B vs C | other | 23.7500 | 19.4318 | 32/50 | 18 |
| A vs C | clean | 15.1483 | 13.6653 | 29/50 | 21 |
| A vs C | other | 18.9773 | 19.4318 | 32/50 | 18 |

B/C is not end-to-end equivalent in these measurements. B vs C also differs
substantially on `other`, with B's LSP loop truncations 8 vs C's 4.

Per-utterance references, hypotheses, first differing word index/examples, and
CER are in:

- `artifacts/stage1/base3_strategies_20261028/A_vs_B_clean.json`
- `artifacts/stage1/base3_strategies_20261028/A_vs_B_other.json`
- `artifacts/stage1/base3_strategies_20261028/B_vs_C_clean.json`
- `artifacts/stage1/base3_strategies_20261028/B_vs_C_other.json`
- `artifacts/stage1/streaming_current_parity_clean.json`
- `artifacts/stage1/streaming_current_parity_other.json`
- `artifacts/stage1/base3_strategies_20261028/pairwise_first_diffs.json`

## Numerical diagnostics

First quantized projection (`layer.0.self_attn.q_proj`), fixed input:

- A vs B: max abs **5.364e-7**, max rel **7.609e-4**, **5,025/8,192** outputs differ.
- B vs C: **0.0**, **0/8,192** differ.
- A vs Q weights: **307,506/4,194,304** differ, max **9.31e-9**.
- Codes/scales: exact; global shadow-expression difference: **57,973,198/1,409,286,144 (4.11%)**, max **4.284e-8**.

The first split occurs at the first quantized projection for A/B. B/C are exactly
equal there but diverge end to end, including in the controlled same-GPU run.
The first later B/C divergence is not localized. Model state, module attributes,
tied aliases, buffers, config, inputs, and IDs are identical on CPU; the remaining
difference is in the execution path or GPU-side code materialization, not yet
established.

## Runtime and memory

| path/split | wall | RTF | peak allocated | peak reserved |
|---|---:|---:|---:|---:|
| A clean | 1002.36 s | 2.763 | 8,641,133,568 B | 13,985,906,688 B |
| B clean | 1022.97 s | 2.819 | 8,641,181,696 B | 13,985,906,688 B |
| C clean | 5344.28 s | 14.740 | 8,641,085,440 B | 13,985,906,688 B |
| A other | 859.08 s | 2.719 | 8,641,180,160 B | 13,985,906,688 B |
| B other | 889.13 s | 2.815 | 8,641,132,032 B | 13,985,906,688 B |
| C other | 4716.46 s | 14.941 | 8,641,132,032 B | 13,985,906,688 B |

B and A have similar wall times; C was much slower on its GPU allocation. No
speedup or memory reduction is claimed; runtime is not a controlled comparison.

## Scientific limitations

- Same-GPU job 13230 eliminates the GPU-ID confound; B/C still fail.
- B/C are bit-identical at the first projection, but not end to end; the first
  later divergence is not localized.
- The loader is not proven to be the source of B/C divergence.
- Fixed-code Q is a new inference configuration, not preservation of A.
- The earlier C ~5× slowdown did not reproduce on the same GPU (C ~1012 s vs
  A ~1004 s clean; ~870 s vs ~860 s other), so it was contention-related.
- No 100-utterance confirmation was run.
- Packed C is not promoted.

## Decision

**B actually ran** (job 13147).  
**Same-GPU control ran** (job 13230, GPU 6).  
**B vs C end-to-end parity: FAIL** on the controlled same-GPU runs.  
**B vs A: not parity; B changes behavior.**  
**Fixed-code Q as a separate inference configuration: NOT VALIDATED**; no promotion.  
**Original baseline: preserved and unchanged.**

## Single next experiment

Add opt-in layer/logit instrumentation through the first downstream block and
compare B vs C on the same GPU, focusing on GPU-side code materialization versus
CPU-packed codes. Do not run 100 utterances and do not promote until the later
B/C divergence is localized and corrected.

## GPU code audit

A targeted audit (job 13462, GPU 4) found **zero** CPU-vs-GPU code differences
across all **1,409,286,144** ternary elements; packed codes equal both. Code
generation, scales, aliases, buffers, config, and inputs are ruled out. The
first later B/C divergence is still unlocalized; no fix is claimed.

## Hook localization

The first B/C divergence is `layer.2.self_attn.q_proj:output`: exact input,
exact k/v and exact q_proj weights/codes/scales, but **18/38,912** q_proj
outputs differ (max **0.007574**), cascading to layer-2 output. This is
consistent with ordinary GPU GEMM numerical variation, not a confirmed
packing/loader bug. No fix was applied.
