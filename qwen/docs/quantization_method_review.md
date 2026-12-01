# Quantization method review: native 4-bit QAT vs calibrated PTQ

_2026-10-26, branch `quant-methods`. Baseline and all prior results are the
fixed 50-utt diagnostic subset (official 320 ms prefix algorithm), not full
LibriSpeech. This document separates upstream evidence from our measurements
and from hypotheses._

## 0. Current audit

### Authoritative control

| field | value |
|---|---|
| checkpoint | `data/checkpoints/qat_stream_aligned17b12/step1600.pt` |
| SHA-256 | `0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345` |
| weights | ternary 1.58, `decoder_attn_ffn`, 196 decoder projections, 1.409B params (60.0%) |
| packed | 2.232 GB, 2.10× vs bf16, 7.60 effective bits/param |
| clean / other | **15.148 / 18.977** (50 utt); 15.755 / 19.989 (100 utt) |
| gate | **≤3.74 clean / ≤6.11 other** — unmet |
| promotion | **none** |

The current matrix and prior negative results are in
[`experiment_results.csv`](experiment_results.csv),
[`next_experiment_results.md`](next_experiment_results.md), and
[`final_research_report.md`](final_research_report.md). QEC, 25%/12.5%
co-training, and mixed k-fp16 are rejected; the ternary baseline remains the
best measured accuracy-compression pair.

### Storage correction before comparing methods

The previous report's line "expected effective size ~5.5–6 bits/param" for a
4-bit decoder-only QAT run is arithmetically inconsistent with the existing
policy. If only the 196 decoder projections are quantized and the other 40.0%
of parameters stay bf16:

| representation | quantized decoder bytes | non-quantized bf16 | total packed | effective bits/param |
|---|---:|---:|---:|---:|
| ternary, 2-bit slots (baseline) | 0.352 GB | 1.880 GB | **2.232 GB** | **7.60** |
| signed int4, 4-bit nibbles | 0.705 GB | 1.880 GB | **2.585 GB** | **8.80** |
| mixed PTQ, 2.5-bit average on decoder | 0.440 GB | 1.880 GB | **2.320 GB** | **7.90** |
| mixed PTQ, 2.0-bit average on decoder | 0.352 GB | 1.880 GB | **2.232 GB** | **7.60** |

**4-bit on the existing policy is larger than ternary, not a compression
win.** It can only be justified as an accuracy experiment at a known size
penalty. A 4-bit model that also quantizes the encoder/non-decoder weights
would be a different policy and is outside this experiment. The PTQ plan is
also decoder-only in this prototype; a 2.5-bit target is slightly larger than
the ternary baseline.

## 1. Method A — native 4-bit QAT

### Original method and intended use

Ding et al., *4-bit Conformer with Native Quantization Aware Training for
Speech Recognition* (Interspeech 2022; arXiv:2203.15952). The paper targets
low-latency ASR with int4 weights and, optionally, int4/int8 activations. It
uses native integer operations so the training and serving forward pass are
the same ("what you train is what you serve"), not a post-training conversion.

### Mechanism

For signed int4 weights, use the 16-value codebook

```
Qn = -2^(b-1) = -8,  Qp = 2^(b-1) - 1 = +7
s = max|W| / 7              # per channel in the paper
q = clamp(round(W / s), -8, 7)
W_hat = q * s
```

No zero point is used; the distribution is assumed symmetric. The paper's
native implementation uses integer matmul; a "fake" QAT implementation with
dequantized float matmul has the same forward grid but not native integer
throughput. The codebook has 16 representable values.

### Reported evidence (upstream, not ours)

- LibriSpeech Conformer Large: float 2.0/4.4; **I4W 2.0/4.4**; I4WI8A 2.1/4.4;
  I4WA 3.1/8.2. Model 61 MB vs 472 MB float.
- LibriSpeech Conformer Small: float 2.5/6.1; I4W 2.7/6.3; I4WI8A 2.8/6.6.
- Large-scale production model: int4 **PTQ** collapsed (>100), while int4 QAT
  gave 8.5/6.2 vs int8 7.9/5.8 on the two passes; a mixed 4/8-bit allocation
  reduced the regression. The authors attribute the LibriSpeech-vs-production
  difference to LibriSpeech models being heavily over-parameterized.
- Training overhead: ~7% slower than float on hardware without integer ops.

The upstream result is **not** evidence that Qwen3-ASR will be lossless at
int4. The production result is the relevant warning.

### Compatibility with this repository

- The existing `BitLinear` already implements weight-grid QAT with fp32
  shadows and STE; int4 can be added as a fourth width without changing the
  architecture, data, 2 000-step fine-tune, or the streaming evaluator.
- The baseline leaves activations in fp32 (`--activation-quant 0`), so the
  closest upstream configuration is **I4W**, not I4WI8A/I4WA.
- There is no packed inference kernel in this repository. The prototype is a
  quantize-dequantize (fake) QAT forward, not native integer matmul. No
  throughput claim follows.
- The same 196-projection policy makes int4 **2× larger** than the ternary
  packed weights; see §0.

### Expected storage and compute

- Packed: **2.585 GB**, 8.80 effective bits/param (decoder-only); user-facing
  size is larger than the 2.232 GB ternary baseline.
- QAT checkpoint: the fp32 shadows are much larger than the deployed packed
  representation; both must be reported.
- Training: same model/data/teacher as the control; the 4-bit matmul is
  emulated, so expect similar GPU memory and no honest speed claim. A 2 000-step
  run is the same class of cost as the prior candidate arms; the full run is
  not launched without a pilot report.

### Main failure modes

1. The large-scale/production result may repeat: 4-bit is not automatically
   lossless on a less over-parameterized model.
2. The symmetric codebook clips positive values above `7s`. The scale audit
   rejected max/8: it is outlier-dominated (weighted relative error 0.6226 vs
   0.1733 for LSQ `2mean/sqrt(7)`). The candidate therefore uses LSQ
   initialization, not max/8; code utilization and clipping are measured.
3. The learnable `gamma` in this repository is not LSQ's step-size gradient;
   its update may be weaker. Do not call it LSQ.
4. The gate is far (15→3.74 clean). A 4-bit improvement may be real but still
   miss the gate; a single-split improvement is not a promotion.
5. Streaming loops may change even if average WER improves; the official
   protocol and loop counts are mandatory.
6. No int4 kernel; storage and latency are not interchangeable.

### Evidence that justifies testing

The paper's I4W result and our failed 2-bit run are adjacent points: 2-bit did
not predict 4-bit behavior, and int4 is the smallest untested representation
above ternary. The experiment is a single-variable representation change on
the existing QAT stack, with a known size penalty.

## 2. Method A′ — LSQ step-size training (not the first variable)

Esser et al., *Learned Step Size Quantization* (ICLR 2020; arXiv:1902.08153).

```
Qn = -2^(b-1), Qp = 2^(b-1)-1
q = clamp(round(v/s), Qn, Qp)
v_hat = q * s
```

The step size `s` is learned with a straight-through round; the LSQ gradient
through the step size is

```
d v_hat / d s = -v/s + round(v/s)     if Qn < v/s < Qp
               -Qn                    if v/s <= Qn
                Qp                    if v/s >= Qp
```

scaled by `1/sqrt(N Qp)`, with `s` initialised to `2<|v|>/sqrt(Qp)`.
ImageNet 4-bit models were near full precision; 3-bit reached full precision
with distillation. The method is not an ASR result and is not Qwen3-specific.

**Relevance:** the repository's `weight_scale` is a learnable dequantization
gain, not an LSQ step size. Implementing the LSQ gradient for int4 would be a
second quantizer change, so the first 4-bit prototype keeps the existing scale
path and calls the difference out. LSQ is the natural follow-up if int4 is
stable but the scale does not adapt.

## 3. Method B — calibrated post-training quantization (GenPTQ-style)

### Original method and intended use

Kang & Kim, *GenPTQ: Green Post-Training Quantization for Large-Scale ASR
Models with Mixed-Precision Bit Allocation* (Findings EMNLP 2025,
`aclanthology.org/2025.findings-emnlp.566`). It is **weight-only** PTQ with a
gradient-based sensitivity and a continuous search over per-layer bit widths.
The paper reports up to 89.1% size reduction at **2.5-bit average** with a
**0.8% WER increase** on Whisper/Conformer, and a 15-second allocation search.

### Mechanism

For a layer with weight `W` and quantized `W_q`, the public implementation
computes a sensitivity of the form

```
sensitivity_l = sum( | dL/dW_l  ⊙  (W_l - Q(W_l)) | )
```

(or a first-order variant using the output error), then optimizes continuous
per-layer precision variables `P_l` with

```
loss = λ1 * |mean(P_l) - target_avg_bit| + λ2 * Σ sensitivity_l * (max_bit - P_l)
P_l ← clamp(P_l, min_bit, max_bit)
```

and projects `P_l` to the available bit types (2/3/4/8 in the paper's search
space). It is a layer-wise reconstruction/sensitivity proxy; it does not
train the model.

### Reported evidence (upstream, not ours)

- Whisper/Conformer, multiple speech datasets: 2.5-bit average, 89.1% size
  reduction, +0.8% WER, 15 s search.
- The method is **not** Qwen3-ASR; transfer is not assumed.

### Public-code audit

The official repository is `github.com/IDSL-SeoulTech/GenPTQ`. Its `QLinear`
example uses a per-output-channel, two-group weight quantizer and a public
clamp range of `[-2^n, 2^n-1]`; for `n=4` that range contains 32 integer
values, not 16. This is a reproducibility issue in the public example, not
something we copy. Our prototype uses an explicit `2^b` code range
(`0..2^b-1`) with an affine zero point and reports actual packed bytes and
code utilization. The paper's and the public code's exact allocation results
are therefore not directly comparable to our prototype.

### Compatibility with this repository

- Weight-only PTQ leaves the streaming algorithm and architecture untouched.
- The decoder projections are the same 196 layers as the QAT policy; a
  mixed-bit plan can keep sensitive projections at 4/8-bit and compress less
  sensitive ones at 2/3-bit.
- Calibration needs audio-derived activations. The existing first-order screen
  is a task-aware sensitivity, but it was measured on the ternary QAT model,
  not on the fp16 PTQ target; a valid PTQ experiment must recalibrate on the
  fp16 model's activations using training audio disjoint from the 50/100 test
  IDs.
- There is no validated PTQ inference module. A WER number before such a
  module exists would be invalid. This pass therefore reports reconstruction,
  actual bytes, and a plan only.

### Expected storage and compute

For the decoder-only policy:

| target average | quantized bytes | total packed | effective bits/param |
|---:|---:|---:|---:|
| 2.0 | 0.352 GB | 2.232 GB | 7.60 |
| 2.5 | 0.440 GB | 2.320 GB | 7.90 |
| 3.0 | 0.528 GB | 2.408 GB | 8.20 |
| 4.0 | 0.705 GB | 2.585 GB | 8.80 |

These are **not** compression wins over ternary at 2.5+ bits; only a 2.0-bit
average matches the baseline size. A PTQ candidate must beat both splits at a
reported size, not just produce a good reconstruction.

Calibration cost: a few audio/feature batches through the model, no backward
for pure reconstruction; gradient sensitivity needs one backward per batch.
The paper's 15 s search is plausible on a GPU for the allocation step; our
1.7B activation calibration is not run in this CPU-only pass.

### Main failure modes

1. Reconstruction error is not WER; the project has already measured this
   disconnect (g64/2-bit).
2. Calibration on the wrong distribution or a single utterance can make the
   allocation overfit; keep calibration train disjoint from test.
3. The public code's bit-range ambiguity can overstate 4-bit levels; enforce
   `2^b` codes and measure actual byte counts.
4. Weight-only PTQ may preserve weights but still break streaming loops.
5. No inference implementation means no WER; do not infer a candidate result
   from reconstruction.
6. The decoder-only policy leaves 40% of params bf16, so a 2.5-bit plan is
   barely smaller than the ternary baseline.

## 4. Comparison

| dimension | native 4-bit QAT | calibrated PTQ | LSQ (follow-up) |
|---|---|---|---|
| representation | signed int4 `-8..7` | affine 2/3/4/8-bit per layer | signed int4 + learned step |
| training | QAT fine-tune (same recipe) | none | QAT fine-tune |
| calibration | none | audio-derived activation + task sensitivity | none |
| expected decoder-only size | 2.585 GB (8.80 eff) | 2.232–2.585 GB depending target | 2.585 GB + scale |
| compute | same order as baseline QAT; emulated fp matmul | calibration forwards + search; no training | same as QAT + scale gradient |
| compatibility | high (existing BitLinear) | high for weights; inference module missing | medium (new gradient) |
| main evidence | Ding et al. 2022: I4W lossless on LibriSpeech; production regression | GenPTQ 2025: 2.5-bit +0.8% WER on Whisper/Conformer | LSQ 2020: 4-bit near-fp on ImageNet |
| main risk | less compressed than ternary; large-scale regression | reconstruction ≠ WER; no PTQ inference | second variable; no ASR evidence |
| decision | implement and pilot | implement reconstruction prototype; no WER | document only |

## 5. Selected first tests

1. **4-bit QAT**: implement signed int4, verify 16 levels and STE, run unit
   tests and a **100-step paired pilot with the baseline's 40-step absolute
   fp-only delay and LSQ initialization** on the same init/data. The earlier
   25-step runs are historical: 12826 was scale-invalid and 12845 used max/8
   with only one fp step. Do not run the full 2 000 steps until the 100-step
   pilot is reported.
2. **Calibrated PTQ**: implement affine quantizer, deterministic activation
   observer, reconstruction diagnostics and a sensitivity-guided bit plan.
   Run weight reconstruction on real weights. The fixed-code PTQ inference
   path is implemented and tested; no official WER has been run.

## 6. Measured prototype results (2026-10-26)

### 4-bit storage and codebook audit

Measured from the actual packed representation of the baseline weights
(`artifacts/stage1/packed_size_4bit_b12.json`) and re-measured on the corrected
25-step candidate:

| quantity | value |
|---|---:|
| signed int4 codebook | `-8..+7` (16 levels) |
| packed weight bytes | 704,643,072 |
| compressed bytes | **2,584,592,688** |
| effective bits/param | **8.8014** |
| compression vs bf16 | 1.8179× |
| QAT checkpoint file | **5,637,261,841 bytes** (fp32 shadows) |
| per-tensor unique codes | min 9, mean 15.015, max 16 |
| baseline ternary packed | 2,232,271,152 bytes / 7.6016 effective |

The codebook is genuinely 16-level, but some real tensors use only 9 distinct
codes; the utilization range is reported rather than claiming every tensor
exercises all 16. The candidate is **larger** than the ternary baseline.

### Int4 scale audit and root-cause evidence

Weighted relative weight error on the authoritative b12 decoder projections
(196 layers, 1.409B params; `artifacts/stage1/int4_scale_audit.json`):

| step-size rule | weighted relative error | mean gamma | clipped fraction |
|---|---:|---:|---:|
| learned ternary (3-level reference) | 0.5490 | — | — |
| **max/8 per tensor** (corrected pilot) | **0.6226** | **0.0702** | 0.00000026 |
| max/7 per tensor (paper-style) | 0.6855 | 0.0802 | 0.000000003 |
| mean\|W\| per tensor | 0.2249 | 0.0235 | 0.00014 |
| **LSQ 2mean/sqrt(7)** (candidate) | **0.1733** | **0.0177** | 0.00063 |
| 99.9th-percentile/8 | 0.1472 | 0.0147 | 0.00193 |
| per-channel max/8 (audit only) | 0.1535 | — | 0.00079 |

The corrected 25-step run used max/8 and had only **one** full-precision step
(`max(1, 0.02*25)`). Its loss jumped to 19.45 at step 6 and max-grad reached
2092.6/1212.5. The audit shows max/8 is **worse than the ternary baseline in
weight reconstruction** and outlier-dominated; the missing 40-step delay is a
second confound. The evidence does **not** support blaming the learning rate.
The 100-step follow-up uses LSQ init and a 40-step absolute delay (jobs
12894/12895); its result is pending.

### CPU synthetic pilot (not ASR)

`scripts/quant_pilot_synthetic.py`, 150 full-batch steps, same seed/data/
optimizer for both arms:

| arm | initial MSE | final MSE | relative drop | int4 codes |
|---|---:|---:|---:|---:|
| ternary | 12.265 | 1.131 | 90.8% | — |
| int4 | 12.287 | **0.219** | **98.2%** | 16 levels on both layers |

This demonstrates that the int4 STE/optimizer path can optimize a small task.
It is **not** an ASR result and cannot promote a model.

### 1.7B paired 25-step pilot

All three jobs used b12/step1600, 6 000 aligned targets, the same data/teacher,
lr 2.5e-6 and 25 steps. The 2-utterance offline readouts below are **pilot
diagnostics, not official evaluations**.

| run | job | status | loss at step 6 / 16 / 25 | max grad | 2-utt readout | peak GPU |
|---|---:|---|---:|---:|---:|---:|
| ternary control | 12827 | complete | 0.199 / 0.477 / 0.231 | 12.6 / 11.4 | ternary 29.41 | 47.30 GB |
| int4, inherited ternary scale | 12826 | **INVALID** | 0.693 / 2.141 / 0.310 | 72.5 / 132.3 | quantized 158.82 | 47.29 GB |
| int4, scales reset to max/8 | 12845 | **UNSTABLE** | 19.446 / 13.931 / 8.143 | **2092.6 / 1212.5** | quantized 611.76 | 47.29 GB |

The first int4 run inherited the ternary checkpoint's learned `weight_scale`
because `load_checkpoint` restores every trainable tensor. That is not an int4
step; it was preserved as `INVALID_SCALE_INIT` and not used. The corrected run
reinitialized all 196 int4 scales to `max|W|/8` from the loaded weights (log
line: `reinitialized int4 scales on 196 layers`). It then crossed the pilot
safety threshold (max grad > 1 000 twice) and did not recover its loss in 25
steps. The 25-step pilot has only one full-precision step because the baseline
2% delay is `max(1, 0.02*25)=1`; the full 2 000-step recipe would have 40.
That is an important confound for the next pilot, but it is **not** evidence
that the corrected 4-bit arm is viable. The full 2 000-step run was **not**
launched.

### Calibrated PTQ reconstruction

Source: the real fp16 Qwen3-ASR-1.7B safetensors shards; 196 decoder
projections; per-output-channel affine PTQ; one training utterance
`374-180298-0000` for activation calibration (196 layers); task sensitivity is
the committed train-split first-order screen, not a fp16 recalibration.

| target avg bits | total packed | effective bits/param | weight-only error | activation-weighted error |
|---:|---:|---:|---:|---:|
| 2.5 | 2,322,644,904 B | 7.9094 | 0.2803 | 0.1603 |
| 3.0 | 2,410,725,288 B | 8.2093 | 0.1858 | 0.0649 |
| 4.0 | 2,586,886,056 B | 8.8092 | 0.0931 | 0.0249 |

The activation-weighted number is not directly comparable to the weight-only
number (it multiplies by the observed q0.99 input magnitude); both are
**reconstruction diagnostics, not WER**. A decoder-only 2.5-bit plan is still
larger than the 2.232 GB ternary baseline.

The fixed-code PTQ inference path is now implemented and tested: `PTQLinear`
stores codes/scales/zero-points, never reads the original weights in forward,
and round-trips through `state_dict`. A CPU dry run on the real Qwen3-ASR model
replaced **196/196** decoder projections (2/3/4/8-bit plan); the PTQ state
retains no original weight tensor. The 8-utterance CPU calibration is complete
(8 training-cache IDs, 196 layers; the IDs share the `374-180298` speaker
prefix, so this is not a speaker-stratified sample), and the plan was recomputed
with it; the 2.5-bit activation-weighted reconstruction error is 0.734. PTQ WER
is still **NOT_RUN**; no evaluation was launched.

### Base-3 storage-only result (GO for size, not accuracy)

The unchanged ternary codes can be packed as five base-3 trits per byte
(`3^5 = 243` states/byte) instead of four 2-bit slots. This is a serialization
change only; the codes and model are identical.

| packing | packed weights | total packed | effective bits/param | saving |
|---|---:|---:|---:|---:|
| 2-bit slots (baseline) | 352,321,536 B | 2,232,271,152 B | 7.6016 | — |
| base-3 (5 trits/byte) | **281,857,324 B** | **2,161,806,940 B** | **7.3617** | **70,464,212 B / 3.16%** |

The baseline official WER 15.148/18.977 is inherited by construction because
the decoded trits are identical. No packed inference runtime exists, so this is
a **storage-only GO**, not a new accuracy candidate and not a promotion. The
single recommended storage next step is a base-3 packed loader plus official
streaming parity check from the decoded trits.

## Sources

- [4-bit Conformer with Native QAT (arXiv)](https://arxiv.org/abs/2203.15952)
- [4-bit Conformer (ISCA)](https://www.isca-archive.org/interspeech_2022/ding22c_interspeech.html)
- [Learned Step Size Quantization (arXiv)](https://arxiv.org/abs/1902.08153)
- [GenPTQ (ACL Anthology)](https://aclanthology.org/2025.findings-emnlp.566/)
- [GenPTQ official repository](https://github.com/IDSL-SeoulTech/GenPTQ)
- [GenPTQ public QLinear implementation](https://github.com/IDSL-SeoulTech/GenPTQ/blob/main/quant/layers.py)

## Base-3 loader implementation (2026-10-26)

The production loader now exists in `src/asr1bit/packed/`.  Key facts:

- Codes are derived with each `BitLinear` module's **learned gamma**, not the
  historical `mean|W|` helper.  This changes **6,986,350 / 1,409,286,144 codes
  (0.496%)**; byte count is unchanged.
- The ZIP role includes one member per ternary tensor and one per unique
  non-ternary tensor/alias group.  Raw log-scales preserve reload bit-exactness.
- Strict validation: missing/extra members, bad magic/version, duplicate names,
  wrong shapes, illegal bytes >242, nonzero padding, non-finite scales, bad
  hashes, and inconsistent totals are rejected.
- Actual file: **1,539,710,099 B**; ternary field **281,857,324 B** vs
  **352,321,536 B**; saving **70,464,212 B (20.00% of packed weights; 4.38% of
  the same-layout complete file)**.
- Post-write parameter parity: **196/196** ternary layers and **512/512**
  non-ternary tensors, max abs diff **0.0**.
- Official 50/100 streaming parity and WER: **NOT RUN**; no free GPU.  A CPU
  one-utterance smoke is separate and is not an official benchmark.

See `docs/base3_packed_checkpoint.md` for the format and commands.

## Base-3 streaming parity result (2026-10-26)

The packed path was evaluated against a current rerun of the original ternary
checkpoint on the same fixed 50-utterance IDs and runtime:

| split | baseline | packed | hyp. differences |
|---|---:|---:|---:|
| clean | 15.1483 | 13.6653 | 21/50 |
| other | 18.9773 | 19.4318 | 18/50 |

Streaming parity: **FAIL**. The current baseline reproduced the committed
results exactly (0/50 differences), so this is not a stale artifact.

Root cause: `BitLinear` at alpha=1 computes the STE expression `W + (Q - W)`
from the fp32 shadow `W`; the packed model has only `Q` and evaluates `Q`.
Mathematically equal, not bit-identical. The audit measured 4.11% of elements
differing, max 4.284e-8. Exact parameter parity is not inference parity.

No 100-utterance confirmation was run. No promotion or accuracy claim.

## Follow-up diagnosis: first divergence and correction decision

The first divergence is the original `BitLinear` shadow expression at the first
quantized projection. A/B/C test on `layer.0.self_attn.q_proj`: A-vs-B max abs
5.36e-7 with 5,025/8,192 outputs differing; B-vs-C exact 0/8,192; A-vs-Q weight
307,506/4,194,304 differing; scales/codes exact. Global audit: 4.11% of weight
elements differ, max 4.284e-8.

No correction was applied because:
- preserving A requires raw fp32 `W`, removing the storage benefit;
- materializing `Q` in A changes the committed baseline WER (violates the
  baseline-preservation constraint);
- a residual/fixed-code workaround would be a new inference semantic, not
  evidence-supported by this experiment.

Baseline remains unchanged; parity FAIL; 100-utterance NOT RUN.
