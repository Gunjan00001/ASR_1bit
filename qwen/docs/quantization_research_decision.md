# Quantization research decision — 4-bit QAT and calibrated PTQ

_2026-10-26, branch `quant-methods`. Source of truth:
[`quantization_experiment_manifest.json`](quantization_experiment_manifest.json),
[`quantization_method_review.md`](quantization_method_review.md), and the
committed evaluation JSONs. All official WER values are the fixed 50-utt
diagnostic subset; nothing here is a full LibriSpeech result._

## Decision

**No promotion.** The ternary baseline remains the best measured
accuracy-compression pair. The gate **≤3.74 clean / ≤6.11 other** is unchanged
and unmet.

| track | status | evidence |
|---|---|---|
| **Base-3 ternary packing** | **GO for storage only** | Same ternary codes, **2.1618 GB / 7.3617 effective bits**, **3.16% smaller**; WER inherited; no packed runtime yet. |
| Native 4-bit QAT | **NO-GO for storage; accuracy pilot pending** | 2.585 GB > 2.232; corrected 25-step pilot unstable; 100-step LSQ+40-delay jobs pending. |
| Calibrated PTQ | **NO-GO for storage at 2.5 bits; inference now implemented** | 2.323 GB > 2.232; fixed-code inference tested; 8-utterance CPU calibration complete; WER **NOT_RUN**. |
| Baseline | **RETAINED** | 15.148 / 18.977, packed 2.232 GB, 7.60 effective bits. |

## Root cause of the corrected INT4 instability

The scale audit (`artifacts/stage1/int4_scale_audit.json`) measured weighted
relative weight error on the 196 b12 projections:

| scale rule | relative error | mean gamma |
|---|---:|---:|
| ternary learned reference | 0.5490 | — |
| **max/8 per tensor (corrected pilot)** | **0.6226** | **0.0702** |
| max/7 per tensor | 0.6855 | 0.0802 |
| mean\|W\| | 0.2249 | 0.0235 |
| **LSQ 2mean/sqrt(7) (new candidate)** | **0.1733** | **0.0177** |
| 99.9th-percentile/8 | 0.1472 | 0.0147 |
| per-channel max/8 | 0.1535 | — |

max/8 was **outlier-dominated and worse than the ternary representation** in
weight reconstruction. The corrected 25-step pilot also had only **one**
full-precision step (`max(1, 0.02*25)`), not the 40-step baseline delay. Both
are implicated. The evidence does **not** support blaming the learning rate
alone. The 100-step LSQ-init + 40-step-delay pair (jobs 12894/12895) is the
controlled follow-up; its result was pending at the time of writing.

## Storage-only result

The unchanged ternary codes can be serialized five trits per byte instead of
four 2-bit slots:

| packing | packed weights | total packed | effective bits | saving |
|---|---:|---:|---:|---:|
| 2-bit slots | 352,321,536 B | 2,232,271,152 B | 7.6016 | — |
| **base-3** | **281,857,324 B** | **2,161,806,940 B** | **7.3617** | **70,464,212 B / 3.16%** |

The official baseline WER is inherited because the decoded trits are identical;
there is no new ASR run. This is a **GO for serialization**, not a gate
promotion. No packed runtime/loader exists yet.

## What improved

- The int4 path is now a **real 16-level grid** (`-8..+7`) with a bit-exact
  nibble packer, STE gradients, checkpoint round-trip, and an actual packed
  size: **2.5846 GB / 8.8014 effective bits**, not a theoretical estimate.
- The scale audit identified max/8 as outlier-dominated and selected LSQ
  initialization (`2mean/sqrt(7)`) for the 100-step pilot; the first pilot's
  inherited ternary scale remains preserved as invalid evidence.
- The fixed-code PTQ inference path now exists and is tested: codes/scales are
  stored once and never re-quantized from original weights in forward. A dry
  run on the real Qwen3-ASR model replaced **196/196** decoder projections
  (2/3/4/8-bit plan); `ptq_state_dict` retains no original weight tensor.
- Base-3 ternary packing reduces the baseline serialization by **3.16%** with
  identical codes and WER.
- The CPU synthetic pilot trained both arms; int4 reached lower MSE (0.219 vs
  1.131) and used 16 codes on both layers. This is not ASR evidence.
- The PTQ prototype now has an affine quantizer, deterministic activation
  observer, sensitivity-guided allocation, real fp16 reconstruction, and a
  one-utterance activation calibration. It explicitly reports **WER NOT_RUN**.

## What failed

- **Corrected 4-bit QAT pilot:** numerically unstable at 25 steps; two
  max-grad spikes above 1,000 and a loss of 19.45. The 25-step pilot has only
  one full-precision step because the baseline 2% quantization delay is
  `max(1, 0.02*25)=1`; the full 2 000-step recipe would have 40. That is a
  confound to resolve, but it is not a green light to launch the full run.
- **First 4-bit pilot:** invalid because it inherited the ternary scale
  (preserved as job 12826 / `INVALID_SCALE_INIT`).
- **4-bit storage is not a compression win:** 2.585 GB vs 2.232 GB ternary;
  it is an accuracy experiment with a known size penalty.
- **PTQ 2.5-bit decoder-only plan is also larger than ternary** (2.323 GB), and
  reconstruction error is not WER. Fixed-code PTQ inference is now implemented
  and tested; official WER is still **NOT_RUN**.
- The 2-utterance offline readouts (control 29.41; corrected int4 611.76) are
  pilot diagnostics, not evaluations; they must not be compared to the 50-utt
  baseline or quoted as WER results.

## Genuinely executed experiments

| experiment | control | result | status |
|---|---|---|---|
| Baseline b12/step1600 | — | 15.148 / 18.977 | retained |
| QEC λ=0.5 | b12 | 15.466 / 19.091 | rejected |
| Co-training 25% | b12 | 16.314 / 17.386 | rejected |
| Co-training 12.5% | b12 | 16.525 / 18.296 | rejected |
| Mixed k-fp16 | b12 | 37.712 / **NOT RUN** | rejected |
| int4 QAT, 25-step control | b12 | ternary pilot: stable; 2-utt readout 29.41 (not official) | pilot control |
| int4 QAT, inherited scale | b12 | 2-utt readout 158.82 (not official); code util mean 15.99 | invalid |
| int4 QAT, corrected scale | b12 | max grad 2092.6/1212.5; 2-utt readout 611.76 (not official) | unstable; no full |
| Calibrated PTQ, weight-only | fp16 | recon 0.2803/0.1858/0.0931 at 2.5/3/4 bits; no WER | prototype |
| Calibrated PTQ, activation-weighted | fp16 | recon 0.1603/0.0649/0.0249 at 2.5/3/4 bits; no WER | prototype |

No row after the mixed-k experiment has an official 50-utt WER. The full
4-bit run is **NOT RUN**, and PTQ WER is **NOT RUN**.

### All genuinely executed official comparisons

All rows are the official 320 ms, 50-utt diagnostic protocol unless noted.
Sizes are measured packed serialization; `—` means not separately measured.

| run | model | clean | other | packed | verdict |
|---|---|---:|---:|---:|---|
| b12/step1600 | 1.7B ternary | **15.148** | **18.977** | 2.232 GB | retained baseline |
| QEC λ=0.5 | 1.7B ternary | 15.466 | 19.091 | 2.232 GB | rejected |
| CT 25% | 1.7B ternary | 16.314 | 17.386 | 2.232 GB | rejected pair |
| CT 12.5% | 1.7B ternary | 16.525 | 18.296 | 2.232 GB | rejected |
| mixed k-fp16 | 1.7B mixed | 37.712 | **NOT RUN** | 2.335 GB | rejected |
| b16 clean record | 1.7B ternary | 14.94 | 21.59 | — | rejected pair |
| b13 other record | 1.7B ternary | 21.72 | 17.95 | — | rejected pair |
| g64 step2000 | 1.7B ternary | 15.68 | 21.48 | — | rejected |
| 2-bit step2000 | 1.7B 4-level | 28.18 | 34.77 | — | rejected |
| FFN-only step2000 | 1.7B ternary | 69.28 | 107.27 | — | rejected |
| state-distill F | 1.7B ternary | 14.62 | 18.18 | — | clean-only; 100-utt other tied; not promoted |
| 0.6B binary | 0.6B binary | 18.43 | 25.45 | — | different model; rejected direction |

The **4-bit QAT** row is not in this table because it has **no official WER**:
the corrected 25-step pilot was unstable and stopped. The **PTQ** row is not
official WER either: fixed-code PTQ inference is implemented/tested, but no
PTQ evaluation was run. The 2-utterance readouts in the table above are pilot
diagnostics only.

## What should happen next

1. **Base-3 storage (recommended single next experiment):** implement a
   base-3 packed loader, decode the identical trits into the existing model,
   and run the official streaming parity check. This is the only storage win:
   3.16% smaller with no accuracy change by construction. No retraining.
2. **INT4 accuracy:** the 100-step pair (jobs 12894/12895) must pass with LSQ
   init and the 40-step absolute delay before any 2 000-step run. Reject if max
   grad remains >1 000 or loss does not recover. The 4-bit representation is
   still 2.585 GB, larger than ternary, so it cannot be a storage GO.
3. **PTQ:** the fixed-code inference path is ready and the 8-utterance CPU
   calibration is complete (8 training-cache IDs, 196 layers; disjoint from the
   50/100 test IDs). The 2.5-bit plan's activation-weighted reconstruction
   error is 0.734 (not WER). Official PTQ WER was not launched. The 2.5-bit
   decoder-only plan is 2.323 GB, larger than ternary; it can only be an
   accuracy trade-off, not a storage reduction.
4. **No full-scale run or promotion** until a paired candidate improves both
   splits with no loop increase and actual packed size reported. A single-split
   or 2-utt pilot result is not evidence.

## Artifacts

- 4-bit candidate checkpoint: `data/checkpoints/qat_4bit_pilot_scaled/last.pt`
  (25 steps; preserved, not promoted).
- 4-bit control: `data/checkpoints/qat_ternary_pilot/last.pt`.
- Invalid scale-inherited pilot: `data/checkpoints/qat_4bit_pilot/last.pt`.
- Pilot result JSONs: `artifacts/stage1/stage1_*_4bit_pilot*.json`,
  `..._ternary_pilot.json`; logs in `artifacts/stage3/`.
- Storage: `artifacts/stage1/packed_size_4bit_b12.json`,
  `artifacts/stage1/packed_size_4bit_candidate.json`.
- PTQ: `artifacts/stage1/ptq_calibration_cpu.json`,
  `artifacts/stage1/ptq_fp16_weight_only/`,
  `artifacts/stage1/ptq_fp16_calibrated/`.
- Synthetic pilot: `artifacts/stage1/quant_pilot_synthetic.json`.

## 2026-10-26 addendum: base-3 packed loader

The base-3 loader recommended above is now implemented and tested.  It stores
the **learned-gamma** ternary codes (not the old mean-derived helper), raw
log-scales, and the non-ternary model state in a deterministic ZIP; the reader
validates every length, code, scale, shape, name, member, checksum, and manifest
total before loading.

Actual artifacts:

- packed file: `artifacts/stage1/base3_b12_step1600.a3p`
- summary: `artifacts/stage1/base3_b12_step1600_summary.json`
- storage report: `artifacts/stage1/base3_b12_step1600_storage.json`

Parameter parity passed exactly: **196/196** effective ternary weights and
**512/512** non-ternary tensors, max abs difference **0.0**.  The packed file is
**1,539,710,099 bytes**; the ternary field is **281,857,324 B** versus
**352,321,536 B** for 2-bit slots, saving **70,464,212 B (20.00% of packed
weights)**.  The same-layout 2-bit total estimate is 1,610,174,311 B, so the
base-3 effect is **4.38% of the complete same-layout file**.  The historical
2.232 GB included the tied embedding twice; actual deduplication is a separate
692,561,053 B difference.

Official streaming parity is **NOT RUN**: the GPU queue has no free node, and
the two pre-existing INT4 jobs were not touched.  A CPU parameter parity check
is not a WER result.  No promotion or accuracy claim is made; the baseline WER
reference remains 15.148/18.977 on the fixed 50-utterance diagnostic subset.

## 2026-10-26 addendum: base-3 streaming parity FAILED

The base-3 packed path was evaluated on the fixed 50-utterance clean/other
diagnostic subset. The current-runtime baseline control was also rerun and
reproduced the committed baseline exactly (0/50 hypothesis differences on both
splits), ruling out a stale baseline artifact.

| split | baseline WER | packed WER | hypothesis differences |
|---|---:|---:|---:|
| clean | **15.1483** | **13.6653** | **21/50** |
| other | **18.9773** | **19.4318** | **18/50** |

IDs, references, chunking, token budget, prefix rollback, LSP settings, and
decoding settings matched. The packed path is **not behavior-preserving**: one
split improved and one worsened, with different transcriptions. Official
streaming parity: **FAIL**.

The only unpreserved state is the fp32 shadow `W` in the alpha=1 BitLinear
expression `W + (Q - W)`; the packed model evaluates exactly `Q`. The audit
found **57,973,198 / 1,409,286,144 (4.11%)** elements differ in this forward
expression, max abs **4.284e-8**. Exact parameter/effective-weight parity is
therefore insufficient for streaming parity.

The storage size result remains real (**1,539,710,099 B**, exact parameter
parity), but the storage optimization is **not successful** under the unchanged-
behavior criterion. No promotion; no 100-utterance run. Next is a design choice:
preserve fp32 shadows/residuals for bit-identical forward behavior, or
re-baseline a fixed-code `Q` inference path for both models; otherwise stop.

## 2026-10-26 addendum: cause confirmed; no safe correction under constraints

A/B/C diagnosis on the actual first quantized projection:

- A original shadow forward vs B materialized `Q`: max abs **5.36e-7**,
  **5,025/8,192** outputs differ.
- B vs C packed loader: **bit-identical (0/8,192)**.
- A vs Q weight: **307,506/4,194,304** elements differ (max 9.31e-9).
- Codes and scales: exact.
- Global shadow-expression audit: **57,973,198/1,409,286,144 (4.11%)**,
  max 4.284e-8.

The first divergence is the first quantized projection. Downstream, clean/other
transcripts differ on 21/50 and 18/50; LSP revisions 346→349 and 353→372.

No safe correction exists while preserving both the committed baseline and the
storage win: matching A requires raw `W`; materializing `Q` in A changes the
committed WER; a residual/fixed-code path would be a new, unvalidated inference
semantics. Do not promote. The 100-utterance run remains NOT RUN.

## 2026-11-01 addendum: canonical B/C parity

The B/C divergence is resolved at the deployment-quantization level. The stored
state is `log_scale`; the old paths evaluated `gamma = exp(log_scale)` in FP32
on different devices, and a one-ULP gamma difference at layer-2 `q_proj`
`[656,300]` moved the ratio across the `-0.5` boundary. A canonical quantizer
now evaluates gamma and the ratio in FP64 on the CPU, rounds with explicit
ties-to-even, and is shared by materialization, packing, loading, and parity
checking. The new artifact
`artifacts/stage1/base3_b12_step1600_canonical.a3p` has **0 code differences**
and **0 effective-weight differences** versus canonical materialization (max
0.0), and all 196 CPU layer outputs are identical. The old artifact is
preserved and is pre-canonical. This is a **GO** for the 50-utterance B/C
confirmation, not a WER result and not a Strategy-C promotion. Full report:
[`base3_canonical_quantization_report.md`](base3_canonical_quantization_report.md).

## 2026-12-01 addendum: INT4 full arm and calibrated PTQ measured — both NO-GO

The two open cells are closed with official 50-utt measurements.

- **Native int4 (full 2,000 steps, jobs 17140/17141).** Formally stable (no
  abort; max grad 713.8; 16/16 levels). Best state (step 2000) is **19.28
  clean / 26.14 other**, worse than the ternary baseline's 15.148/18.977
  (paired Δ +4.13 [0.00, 8.90] clean; +7.16 [2.95, 11.69] other). The
  artifact is larger (2.585 GB vs 2.232 GB). **REJECT.** The WER damage shows
  up as lost word-boundary spaces (CER 4.52 clean is better than baseline 6.67
  while WER is worse).
- **Calibrated 2.5-bit PTQ (job 17137).** **625.85 clean / 557.05 other**,
  Δ +610.70 / +538.07, CIs far from zero. Larger artifact (2.323 GB).
  **REJECT.** The inference path is valid: an 8-bit control scores 5.10 WER /
  1.41 CER / 0 loops, and `PTQLinear` matches `nn.Linear` (0.4% at 8-bit), so
  the collapse is genuine quantization sensitivity.

**The ternary `b12/step1600` pair remains the best measured accuracy/size
point.** No candidate is promoted; the gate (≤3.74/≤6.11) is unchanged. The
next lever is training-side state/boundary supervision
(`docs/streaming_state_distillation_design.md`), not another precision
allocation.
