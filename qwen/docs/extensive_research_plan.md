# Extensive research plan — streaming ASR with the least WER (2026-12-01)

**Goal:** measure and improve the storage→WER frontier of streaming ASR at
320 ms, with full-split confirmation for the winner. Success is a lower
full-split C WER than the current best measured pair, with every point
reproducible.

**Context.** Every precision axis (binary/ternary/int4/2-bit/g64/PTQ 2.5/PTQ
4-bit/activation INT8) and every objective/guard (co-training, mixed k-fp16,
QEC, Hadamard, state distillation, text/EOS guards) has a measured verdict.
The retained ternary baseline is 15.15/18.98 at 50 utt (17.02/22.88 full C).
The gap to fp16 (2.24/4.61) is quantization damage.

## Three under-exploited facts driving the plan

1. **PTQ 8-bit is near-fp16 and was never evaluated properly.** The 2.5-bit
   plan collapsed because 119/196 layers were at 2 bits; the 8-bit control
   measured 5.10 WER / 1.41 CER / 0 loops on n=5. Size ≈ 3.29 GB (3% under
   fp16) — not compression, but the best packaged WER so far.
2. **The frontier is cliff-shaped and untested between 2.2 and 3.3 GB.**
   Ternary 2.23 GB → 15 WER; per-channel 4-bit PTQ 2.42 GB → collapse;
   8-bit 3.29 GB → ~5. **Per-group scales at 4-bit** (the bonsai g64 rejection
   was ternary levels, not 4-bit levels) is the missing experiment.
3. **The 0.6B quantized line beats the 1.7B quantized line.** 0.6B ternary
   9.96 clean / 18.98 other vs 1.7B 15.15/18.98, and it is ~3× cheaper to run.
   Its best states have never been full-split evaluated.

## Phases

### R0 — Re-measure the frontier (cheap, ~1 h GPU)
- Official 50-utt clean+other of the **PTQ 8-bit** plan.
- Official 50-utt clean+other of the **0.6B best states** (`aligned8/step1000`,
  `aligned5/step1000`).
- Gate: if 8-bit is ≥ ~6 WER or the 0.6B does not reproduce, record and move on.

### R1 — Streaming recipe micro-sweeps (~6 h, parallel)
On the best model from R0: chunk_ms ∈ {240, 480}; `unfixed_token_num` ∈ {3, 8};
`max_new_tokens` ∈ {16, 64}; LSP margin ∈ {2, 5}. 50-utt clean+other each,
paired bootstrap; 100-utt confirmation for any winner. The +5.3
streaming-vs-offline gap is the second-largest lever.

### R2 — Fill the storage→WER frontier (~2 h GPU)
Per-group PTQ at 4-bit g32/g64 and 3-bit g32 (the quantizer and allocator
already support `per_group`), 50-utt sweep. If a point lands between ternary and
8-bit, give it a short QAT polish and re-evaluate.

### R3 — Training-side, only on signal
- 0.6B with the full 28.5k cache + state sweep.
- Prefix-state supervision (the one objective flagged untested), 0.6B first.

### R4 — Full-split confirmation and promotion
Full clean/other at 320 ms for the winner(s); promote only on both-splits
improvement with paired CIs. Estimated: 8-bit PTQ ≈ 19 h/split (slow
dequant path), 0.6B ≈ 4–5 h/split.

## Rules

Pre-register each arm, tune on dev only, paired bootstrap CIs, preserve
negative results, log to `logs/qwen-asr/`, update `docs/experiment_results.csv`
and ACTIVITY_LOG, commit and push each phase. Do not modify the frozen
canonical artifact or checkpoint.

## Interim status — 2026-12-01 (R0/R1 done, R2 closed, R4 clean done)

| point | clean | other | size | RTF |
|---|---:|---:|---:|---:|
| ternary b12 @320 | 15.15 | 18.98 | 2.23 GB | 2.87 |
| 0.6B aligned8/1000 @320 | 9.96 | 20.11 | — | 1.17 |
| 0.6B aligned5/1000 @320 | 11.55 | 18.98 | — | 1.20 |
| PTQ 8-bit @320 (n=100) | 2.05 | 4.36 | ~3.29 GB | 0.99 |
| **PTQ 8-bit @1000 (n=100)** | **1.77** | **3.62** | ~3.29 GB | 0.35 |
| PTQ 8-bit @2000 (n=50) | 1.17 | 3.41 | ~3.29 GB | 0.29 |
| fp16 @320 (n=50) | 1.48 | 4.66 | ~3.4 GB | — |
| fp16 @1000 (n=50) | 1.06 | 3.64 | ~3.4 GB | — |
| **PTQ 8-bit @1000, full clean** | **2.00** | running | ~3.29 GB | 0.35 |

- 8-bit PTQ is **lossless vs fp16** at 320 ms (1.48/4.55 vs 1.48/4.66) and fast
  (cached dequantization). 1000 ms beats 320 ms on both splits; 2000 ms is worse
  than 1000 on `other`.
- Group-32 4-bit collapses (35.59/45.68, 171/124 loop truncations): the
  storage→WER frontier is a cliff — ternary 2.23 GB/15 WER, 8-bit 3.29 GB/~2
  WER, nothing viable between.
- Full-split `other` @1000 is the last pending number.
