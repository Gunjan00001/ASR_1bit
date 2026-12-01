# Base-3 Strategy A/B report

**Experiment ID:** `base3_strategy_ab_20261028`  
**Date:** 2026-10-28  
**Baseline SHA-256:** `0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345`  
**Packed SHA-256:** `6e4e1c2f0c4c4a023d688b59cf0e42e659e77e3aa4f92c1e7fca9da74f1d1ef5`

## Executive summary

Neither strategy qualifies for promotion.

- **Strategy A (preserve original semantics): NO-GO for compression.**
  Raw fp32 shadows make the complete artifact **6,894,805,513 B**. A sparse exact
  residual is estimated at **2,003,495,683 B**, and the one-bit difference-mask
  lower bound is **1,715,870,867 B**. Both exceed the same-layout 2-bit artifact
  (**1,610,174,311 B**) before proving exact inference. No exact residual file or
  50-utterance parity was produced.
- **Strategy B (explicit fixed-code Q): new inference semantics, not preservation.**
  B completed on **GPU 3 / job 13147**: clean **14.8305**, other **23.75**.
  Packed C (GPU 0) is clean **13.6653**, other **19.4318**. B/C change 16/50 and
  18/50 hypotheses; B/C parity **FAIL**. B also changes A (17/50 clean, 24/50
  other). A controlled rerun (job 13230) then ran A/B/C on the same GPU; B/C
  still failed, so the device-ID confound is eliminated. The later B/C
  divergence remains unlocalized. No promotion.

The original baseline is preserved and continues to reproduce 15.1483/18.9773.

## Confirmed numerical cause

The original `BitLinear._quantized_weight` at alpha=1 evaluates:

```text
W + (Q - W),  Q = ternary_codes * gamma
```

The packed model stores only Q. At the first quantized projection
(`layer.0.self_attn.q_proj`), A-vs-B differs on **5,025/8,192** outputs (max abs
**5.364e-7**), while B-vs-C packed is exactly **0/8,192**. Globally the shadow
expression differs on **57,973,198/1,409,286,144 (4.11%)** elements, max
**4.284e-8**. This is the first divergence; block/logit instrumentation was not
added.

## Strategy A accounting

| item | bytes |
|---|---:|
| source QAT checkpoint | 5,637,272,841 |
| non-ternary state | 1,257,532,672 |
| raw shadow + non-ternary complete | **6,894,805,513** |
| base-3 packed file | 1,539,710,099 |
| same-layout 2-bit artifact | 1,610,174,311 |
| historical 2.232 GB reference | 2,232,271,152 |
| one-bit exact-difference mask | 176,160,768 |
| base-3 + mask lower bound | **1,715,870,867** |
| sparse index+float32 residual estimate | 463,785,584 |
| base-3 + sparse residual estimate | **2,003,495,683** |

A sparse exact residual therefore does not beat the same-layout 2-bit artifact;
a compressed residual has not been implemented or demonstrated. Raw shadows are
larger than every compressed reference. **Strategy A compression: NO-GO.**

## Strategy B semantics

The opt-in `materialize_effective_weights` path is implemented and unit-tested;
default baseline behavior is unchanged. B and C agree exactly at the first
projection, but B’s full 50-utterance evaluation completed on a different GPU
and does not match C end to end.

| path | clean WER | other WER | status |
|---|---:|---:|---|
| A original shadow forward | 15.1483 | 18.9773 | complete |
| B explicit Q (original model) | **14.8305** | **23.7500** | complete GPU 3/job 13147 |
| C packed fixed-Q | 13.6653 | 19.4318 | complete GPU 0/job 12911 |
| C vs A delta | -1.4831 | +0.4545 | new semantics, mixed |

Packed-vs-fixed 50 parity: **FAIL** on the controlled same-GPU runs (16/50 clean,
18/50 other hypotheses differ). Device ID is eliminated as the cause; the later
B/C implementation divergence is unresolved. C is a new inference configuration,
not preservation of the original model. **Strategy B packed promotion: NO-GO**
without localizing/correcting B/C divergence, acceptable accuracy, and explicit
acceptance of the semantic change.

## Runtime and memory (C path)

Baseline/packed clean 1002.36/5344.28 s, other 859.08/4716.46 s; peak allocated
8.641 GB, reserved 13.986 GB for both. The packed path was slower in that
uncontrolled run; no speed or memory claim.

## Tests and artifacts

- Full suite: **470 passed, 1 skipped**
- Ruff clean; `git diff --check` clean
- Baseline hash unchanged
- Machine-readable:
  - `artifacts/stage1/base3_strategies_20261028/strategy_A_storage.json`
  - `artifacts/stage1/base3_strategies_20261028/strategy_B_fixed_code.json`
  - `artifacts/stage1/base3_strategies_20261028/strategy_comparison.json`
- Existing A/C/B-layer evidence: `artifacts/stage1/base3_three_paths.json`,
  `base3_forward_parity.json`, `base3_parity_final.json`

## Decision and next action

- **Strategy A: NO-GO** (exact behavior cannot be compressed under the measured
  accounting; no exact residual artifact was validated).
- **Strategy B: NO-GO for promotion** (new semantics; fixed baseline B not run;
  accuracy mixed).
- **100-utterance confirmation: NOT RUN.**
- **Baseline: preserved unchanged.**

Do not run the 100-utterance confirmation. The single most useful next action is
to stop the packed-compression path unless the research owner explicitly chooses
to investigate a new fixed-code Q inference configuration as a separate research
question. If that separate question is chosen, complete the already queued B
50-utterance baseline first; it is not a compression-preservation result.
