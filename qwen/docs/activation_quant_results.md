# Activation-INT8 arm — results

**Date:** 2026-12-01 · **Status: REJECT.** The last untested precision axis is
now measured and closed.

## Setup

- Base: the b12 recipe from `b12/step1600` (2 000 steps, `lr 2.5e-6`, 40-step
  delay, frozen teacher KL 0.05, 6 000 aligned, mix 0.5).
- Single variable: `--activation-quant 1` — per-token absmax INT8 on every
  BitLinear input (196 layers), on top of the ternary weights.
- Evaluator: `scripts/eval_streaming.py --activation-quant 1` (flag added this
  pass; every result JSON records `activation_quant: true`, and the log
  confirms 196 layers).
- Jobs: `17143` (training), `17144` (sweep).

## Training

2 000/2 000 steps, no abort (max grad 621.9, zero steps above 1 000), loss
0.106 → 3.83 (batch-1 volatility), 1 292 s QAT, 47.8 GB peak.

## Official 50-utt sweep (320 ms, LSP on)

| step | clean WER / CER | other WER / CER | loops c/o |
|---|---:|---:|---:|
| 1200 | 31.89 / 22.97 | 32.50 / 19.31 | 1 / 10 |
| **1600** | **16.84 / 6.47** | **23.98 / 9.85** | 0 / 1 |
| 2000 | 68.33 / 29.50 | 23.64 / 10.91 | 20 / 1 |
| b12 baseline | **15.15 / 6.67** | **18.98 / 7.60** | 0 / 4 |

Paired at the best state (1600):

| split | Δ WER | 95% CI | worse | better | ties |
|---|---:|---:|---:|---:|---:|
| clean | +1.69 | [−0.88, 4.24] | 18 | 9 | 23 |
| other | **+5.00** | **[2.22, 7.98]** | 17 | 5 | 28 |

## Verdict

**REJECT.** `other` is significantly worse (CI excludes zero) and `clean` is
worse at the point estimate; the step-2000 clean state collapses to 68.33 with
20 loop truncations, so the arm is also less stable across states. The
pre-registered rule (both splits strictly below 15.148/18.977) fails.

This is consistent with the family record: every added precision constraint
(2-bit, int4, PTQ, activation INT8) has cost accuracy. **All precision axes in
the codebase are now measured.**

## Artifacts

`artifacts/stage1/streaming_qat_act8_step{1200,1600,2000}_{clean,other}.json`,
`artifacts/stage1/compare_act8_step1600_vs_b12_{clean,other}.json`,
`artifacts/stage1/activation_quant_summary.json`,
`artifacts/stage1/stage1_decoder_attn_ffn_bw1.58_gNone_lr2.5e-06_adamw_delay_ls1_n2400_act8_b12.json`.
