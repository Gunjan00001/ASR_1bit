# Research consolidation — ASR-1-bit-Qwen (2026-12-01)

**Verdict: no candidate is promoted; the ternary `b12/step1600` pair is the
final measured operating point. The research line is closed on measured
evidence.**

This report consolidates the canonical Base-3 work, the streaming-robustness
study, the quantization matrix, the calibrated-PTQ pass, and the
streaming-state distillation matrix. It supersedes the 2026-10-25
[`final_research_report.md`](final_research_report.md) as the current account;
that report and the individual studies remain the detailed records.

## 1. Final result

| item | value |
|---|---|
| checkpoint | `data/checkpoints/qat_stream_aligned17b12/step1600.pt` |
| SHA-256 | `0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345` |
| canonical artifact | `artifacts/stage1/base3_b12_step1600_canonical.a3p` |
| artifact SHA-256 | `f212ee4b3912397be310f21d68f4abc9b810cadd3027589a5ed39d7c85cce4bb` |
| 50-utt clean / other WER | **15.1483 / 18.9773** |
| 50-utt CER | 6.6679 / 7.6005 |
| 100-utt clean / other | 15.7546 / 19.9887 |
| full-split C clean / other | **17.0211 / 22.8768** (2 620 / 2 939 utts) |
| packed size | 2.232 GB (2.10× vs bf16, 7.6016 effective bits/param) |
| base-3 storage | 2.1618 GB (7.3617 bits, 3.16% smaller; identical WER) |
| gate (320 ms, 1.7B fp16 anchors 2.24 / 4.61) | ≤ 3.74 / ≤ 6.11 — **unmet** |

## 2. The complete measured matrix

All WER values are the fixed 50-utt diagnostic subset (seed 0), official
Qwen3-ASR prefix algorithm, 320 ms, greedy, 32 tokens/chunk, LSP margin 3 +
loop truncation, unless labelled otherwise.

| arm | single variable / idea | clean | other | verdict |
|---|---|---:|---:|---|
| **b12 step1600** | ternary 1.58, 196 decoder projections | **15.15** | **18.98** | **retained** |
| CT 25% | fp every 4th step | 16.31 | 17.39 | reject (pair) |
| CT 12.5% | fp every 8th step | 16.53 | 18.30 | reject |
| mixed k-fp16 | 28 k layers fp16 | 37.71 | not run | reject (clean) |
| QEC λ=0.5 | output-error regularizer | 15.47 | 19.09 | reject |
| 2-bit (b20) | four-level quantizer | 28.18 | 34.77 | reject |
| g64 (b21) | group-64 scales | 15.68 | 21.48 | reject |
| **int4 (full)** | signed 4-bit, 2 000 steps | **19.28** | **26.14** | **reject** |
| **PTQ 2.5-bit** | calibrated fixed-code | **625.85** | **557.05** | **reject** |
| **activation INT8** | per-token absmax, ternary weights | **16.84** | **23.98** | **reject** |
| **state-distill F** | λ=0.05, layer 20 | **14.62** | **18.18** | 50-utt only |
| state-distill F (100 utt) | same arm | **14.98** | **20.05** | **reject** (other ties) |
| guard D (dev-50) | text guard, default-off | 12.79 | 21.36 | NO-GO |
| EOS stopping | EOS-rank chunk stop | — | — | NO-GO (design) |

Negative controls that validated the measurement paths:

| control | result |
|---|---|
| INT4 pilot vs ternary (100 steps) | max grad 711.6 vs 82.1; 16/16 levels; formal pass |
| PTQ 4.0-bit, 10 utts | 211.79 WER — collapse persists |
| PTQ 8.0-bit, 5 utts | **5.10 WER / 1.41 CER / 0 loops** — path valid |
| B/C canonical parity | 196 layers, 1 409 286 144 elements, 0 code and 0 weight differences |

## 3. Why each family failed

- **Canonical Base-3 (resolved, not a WER lever).** The B/C divergence was a
  one-ULP FP32 gamma evaluation at layer-2 `q_proj`, fixed with an FP64
  canonical quantizer. Codes and effective weights are now identical; storage
  is 3.16% smaller with inherited WER.
- **Streaming loops.** The mechanism is a low-margin token flip followed by
  EOS suppression and a near-periodic repeat. Exact-period truncation catches
  1/101 flagged loop rows; approximate periodicity 42/101; the diversity guard
  44/101. The combined guard detects 13/13 trace cases with 0 false positives,
  but online it only moves single outliers: held-out-250 `other` truncations
  stay 16/16, and 160/1000 ms are neutral. **Text truncation is a diagnostic,
  not a solution.** The EOS-stopping variant is worse: 4/22 loop episodes at
  0 early stops, or 15/22 at a 19.8% early-stop rate.
- **INT4.** Formally stable (max grad 713.8, no abort, 16/16 levels) but worse
  on both splits at every state and larger (2.585 GB). Its damage is a
  **boundary regression**: clean CER improves (4.52 vs 6.67) while WER worsens
  because word-boundary spaces are lost (`NOTHINGMORE`, `THEWHOLEPERCEATING`).
- **Calibrated PTQ.** Catastrophic at 2.5 bits (119/196 layers at 2 bits) and
  still 211.79 at 4 bits. The 8-bit control (5.10) and the `PTQLinear` parity
  check (0.4% output error) prove the path is valid, so the collapse is genuine
  sensitivity of the fp16 base without QAT. Larger artifact than ternary.
- **State distillation.** The state term is active and stable (state loss falls
  with λ; no NaN/Inf), and the late-layer arm F improves clean at 50 and 100
  utts. The `other` gain is sample-specific (18.18 at 50, 20.05 at 100 vs
  control 19.99; CI includes zero). Under the both-splits rule: **NO-GO**.

## 4. The gap, quantified

- Offline ternary 9.85 vs fp16 1.63 → **+8.2** from quantization alone.
- Streaming ternary 15.15 vs fp16 1.7B 2.24 → **+12.9**.
- Streaming-vs-offline gap for the same ternary model: **+5.3**.
- The fp16 0.6B streams at 2.54 / 6.27, close to the 1.7B's 2.24 / 4.61, so
  model size is not the limiting factor on the fp16 side.

The gap is quantization damage and the streaming recipe, not loop handling.
Every precision/allocation/objective lever in the pre-registered matrix has
been measured; none closes more than ~0.8 WER on one split.

## 5. What would be needed (not launched)

1. **Prefix-state supervision** — supervise the student's own generated-prefix
   states rather than teacher-forced target positions. This is the one
   objective the state-distillation study explicitly leaves untested.
2. **A different precision recipe** — activation INT8 is now measured and
   rejected (16.84/23.98; `other` CI [2.22, 7.98]); int4/2-bit/g64/PTQ say
   weight-only reallocation is exhausted. What remains is a different
   quantizer/architecture, not another allocation.
3. **Full-split evaluation** — ~110 GPU-hours per split at the measured RTF;
   required for a publication-grade claim, not for the promotion decision.
4. **More data/steps** — the aligned-set axis saturated (6k best clean, 8k best
   `other`, 12k capped; longer schedules tied clean and lost `other`).

## 6. Reproduction and provenance

- **Hardware:** 8 × NVIDIA A100-SXM4-80GB (80 GB, NVLink), driver 525.147.05,
  CUDA 12.6, PBS `gpu` queue.
- **Software:** Python 3.13.12, torch 2.11.0+cu126, transformers 4.57.6,
  datasets 5.0.1, numpy 2.5.3. RTF is contention-dependent; WER is the
  comparable quantity.
- **Lineage:** `next-experiments` @ `90979e9` → `quant-methods`
  (`75e6513`, `b0e6417`, `3bde5ef`, `38a649e`); state-distillation results from
  `state-distill` @ `2ad11ab` (code `2a84979`); earlier arms on `quant-recovery`.
- **Evaluation protocol:** 50/100-utt fixed IDs (`docs/eval_utterance_ids.json`,
  seed 0); 320 ms; `unfixed_token_num=5`; LSP margin 3 + loop truncation;
  greedy; 32 tokens/chunk.
- **Ledgers:** `docs/experiment_results.csv` (per-arm rows),
  `docs/quantization_pilot_results.md`, `docs/streaming_state_distillation_results.md`,
  `docs/base3_streaming_robustness_final_report.md`,
  `docs/quantization_research_decision.md`.
- **Logs:** `logs/qwen-asr/` (central transcript, PBS stdout mirrors, hashes);
  in-repo `artifacts/stage3/*.log`.
- **Untracked evidence:** `artifacts/stage1/EXCLUDED_LARGE_FILES.json` records
  the SHA-256 of the 3.33 GB of large artifacts intentionally kept off git.

## 7. Tooling caveat

`scripts/compare_wer.py` computes `candidate − control` but labels negative
deltas as "candidate better", so its `candidate_better_utterances` /
`candidate_worse_utterances` fields are inverted in every comparison it has
produced. WER, Δ WER, and the bootstrap CI are correct. The script was not
modified, to avoid rewriting prior artifacts; tables in this report use the
corrected counts.

## 8. Decision

**NO-GO for promotion.** Retain the canonical Base-3 artifact, exact B/C
parity, the default-off guards, and 320 ms. The research line is closed; the
remaining work is a different precision/objective recipe, not another
candidate arm in this one.
