# Next experiments — plan and pre-registration

_2026-10-26, branch `quant-methods` (off `next-experiments` @ `90979e9`).
This is the preregistration for the 4-bit QAT and calibrated-PTQ pass. The
2026-10-25 plan for the already-executed co-training/sensitivity/mixed-k
experiments is retained below as history._

## 0. Audit and correction

The control remains `qat_stream_aligned17b12/step1600.pt` (SHA-256
`0728fe2e…b1e345`): ternary, 196 decoder projections, **15.148 clean /
18.977 other** on the fixed 50-utt diagnostic subset; 100-utt reference
15.755/19.989. The gate is **≤3.74/≤6.11** and no candidate has been
promoted. QEC, 25%/12.5% co-training and mixed k-fp16 remain rejected.

A storage audit corrects the earlier 4-bit expectation: with only the 196
decoder projections quantized, int4 is **2.585 GB / 8.80 effective bits per
param**, versus the ternary baseline's **2.232 GB / 7.60**. The 4-bit run is
therefore an accuracy experiment with a known +0.353 GB size penalty, not a
compression win. A decoder-only 2.5-bit PTQ plan is also slightly larger than
the ternary baseline. These facts are preregistered, not reinterpreted after
the results.

The exact evaluation IDs are in `docs/eval_utterance_ids.json` (seed 0):
the 50-utt and 100-utt clean/other sets. Calibration data is always from the
training cache and must be disjoint from these IDs.

## 1. Experiment A — native 4-bit QAT

### Hypothesis

A genuine 16-level signed int4 weight representation, trained with the
unchanged b12 fine-tuning recipe, will improve both clean and other WER over
the ternary baseline enough to justify its larger packed size. If it does not
improve both splits, it is rejected regardless of a reconstruction gain.

### Single primary variable

Quantizer precision: ternary `{−1,0,+1}` (control) versus signed int4
`{−8,…,+7}` (candidate). Everything else is fixed: same initial checkpoint,
policy (`decoder_attn_ffn`), 6 000-utterance aligned targets, mix 0.5, 2 000
steps, lr 2.5e-6 cosine, fp32 AdamW, frozen teacher KL 0.05, 320 ms chunks,
no new objective, no precision schedule, no activation quantization.

### Configuration

- Control: `qat_stream_aligned17b12/step1600.pt`, official 50/100-utt records.
- Candidate initialization: the same b12/step1600 checkpoint, new phase at
  step 0 (as in the prior candidate arms).
- Codebook: signed int4 `−8..+7`, exactly 16 levels; per-tensor learnable
  scale LSQ-initialized to `2*mean|W|/sqrt(7)` independently of the ternary
  scales; no zero point; values outside the signed range clip. The max/8
  alternative was audited and rejected (outlier-dominated; weighted relative
  weight error 0.6226 vs 0.1733 for LSQ).
- Forward: quantize-dequantize (fake/native-grid) matmul with STE. This is not
  an integer inference kernel; no speed claim.
- Train data: `data/qat_clean_train.100_n8000.pt`, 6 000 aligned cache,
  `op_mix_frac 0.5`, `op_max_samples 2400`.
- Evaluation: official prefix algorithm, 320 ms, greedy, 32 tokens/chunk,
  LSP margin 3 + loop truncation; fixed 50-utt clean/other; 100-utt paired
  confirmation only if both 50-utt splits improve.

### Stages and stopping rule

1. **Numerical validation (CPU):** quantizer level count, grid values, STE
   gradients, optimizer update, checkpoint round-trip, packing/utilization.
2. **25-step paired pilot:** one ternary control and one int4 candidate, same
   init/data/teacher, no official WER; record loss, CE/KL, max gradient, finite
   checks, peak memory, step time, and int4 code utilization. Stop and report.
3. **Full 2 000-step run:** only after the pilot is reported and judged safe.
   This is not launched in the current pass.

Pilot abort criteria: non-finite loss/gradient, max grad > 1 000 for two
consecutive records, OOM, fewer than 16 representable levels in the quantizer,
or a checkpoint that cannot be reloaded.

### Measurements and acceptance

- Primary: official 50-utt clean and other WER; CER; loop truncations.
- Secondary: 100-utt paired confirmation if both 50-utt splits improve.
- Storage: actual packed 4-bit bytes (codes + scales) and the QAT checkpoint
  file size; code utilization min/mean/max; both reported separately.
- Resource: peak GPU memory and step time where available; RTF from the
  official evaluator, but only under the same contention caveat.
- **Accept (for the experiment, not automatically the gate):** both clean and
  other WER strictly below 15.148/18.977; loops not increased; stable training;
  size penalty disclosed. **Reject:** either split worse, a loop increase,
  unstable training, or a quantizer that is not genuinely 16-level.
- The gate ≤3.74/≤6.11 is unchanged. A 4-bit result that improves both splits
  but remains above the gate is a research checkpoint, not a promoted model.
  A single-split improvement is not a promotion.

## 2. Experiment B — calibrated PTQ

### Hypothesis

A weight-only, calibrated mixed-bit PTQ plan can preserve the task-sensitive
decoder projections (notably `k_proj`) while quantizing less sensitive
projections more aggressively, and can do so without training. This is a
reconstruction/allocation hypothesis first; it is not a WER claim.

### Single primary variable

The PTQ bit allocation/calibration policy, compared with the fp16 reference
and the ternary baseline. No QAT, no model training, no new objective.

### Calibration

- Training audio/features only, disjoint from the fixed 50/100 test IDs.
- Deterministic selection: seed 0, 8 training utterances × up to 16 streaming
  chunks (the same kind of set used by the committed first-order screen).
- Collect per-layer input activation absmax/quantiles with read-only hooks;
  calibration must not update parameters or read test data.
- Task-aware sensitivity: use the committed first-order screen as the initial
  proxy; a real PTQ experiment must recompute it on the fp16 target's
  activations. Do not silently substitute the ternary model's sensitivity.

### Quantization plan

- Weight-only affine grid, `2^b` codes with zero point; per-output-channel
  (and optionally group) scale; b ∈ {2,3,4,8}; no activation quantization.
- Per-layer reconstruction error at every width; actual code bytes + fp16
  scale/zero-point metadata; code utilization.
- Mixed allocation: a deterministic sensitivity-weighted greedy plan (the
  paper's continuous search is a reference, not claimed as reproduced) under
  target average bits 2.5/3.0/4.0. Report the bit histogram and total bytes.
- **No WER without a validated inference path.** The fixed-code `PTQLinear`
  path is implemented and tested; the remaining gates are 8-utterance
  calibration and the official evaluation. Reconstruction is not a substitute.

### Future acceptance

Only if a valid PTQ inference module exists: official 50-utt clean/other both
strictly below 15.148/18.977, loops not increased, actual packed size reported,
and a 100-utt paired confirmation. Reject if either split is worse, loops rise,
calibration leaks test data, or the reported size ignores scales/metadata.

## 3. Compute and stop points

- 4-bit pilot: one GPU per job, **100 steps with a 40-step absolute fp-only
  delay**, no official WER; two jobs (control and candidate) only after the
  numerical tests pass. The 100-step pilot is the current follow-up to the
  invalid 25-step scale-inherited run and the unstable 25-step max/8 run.
- 4-bit full run: same class as the prior candidate arms; **not launched here**.
- PTQ: reconstruction on CPU; activation calibration/search on GPU only when a
  valid inference plan exists. No full evaluation.
- Stop after the pilot/PTQ diagnostics and report measured outcomes, failures,
  and the next decision. Do not promote from a pilot or reconstruction.

## 4. Post-registration execution note (2026-10-26)

This note records deviations from the preregistration; it does not rewrite the
hypotheses.

- The first 4-bit pilot (job **12826**) inherited the ternary checkpoint's
  learned `weight_scale` because `load_checkpoint` restores every trainable
  tensor. It is preserved as `INVALID_SCALE_INIT`, not used as a 4-bit result.
- The corrected pilot (job **12845**) reinitialized the 196 int4 scales to
  `max|W|/8` from the loaded weights. It crossed the safety threshold (max grad
  2092.6 at step 6 and 1212.5 at step 16; loss 19.45 at step 6) and did not
  recover in 25 steps. The ternary paired pilot (job **12827**) was stable.
  The 25-step pilot has only one full-precision step (`max(1, 0.02*25)`), so the
  next diagnostic must use the full 40-step delay, not a shorter one. The full
  2 000-step 4-bit run was **not launched**.
- PTQ activation calibration now covers **8** training-cache utterances
  (`374-180298-0000..0007`), 196 layers, disjoint from the fixed 50/100 test
  IDs. Weight-only and activation-weighted reconstruction plans were produced;
  the 2.5-bit activation-weighted error is 0.734. The fixed-code `PTQLinear`
  inference path is implemented/tested and replaces **196/196** real Qwen
  decoder projections in a CPU dry run; **WER remains NOT_RUN** (no official
  evaluation launched). The 8 IDs share one speaker prefix, so calibration is
  not speaker-stratified.
- The scale audit rejected max/8 for the candidate: weighted relative weight
  error 0.6226 versus 0.1733 for LSQ `2mean/sqrt(7)` and 0.1472 for the
  99.9th-percentile scale. The current 100-step pair (jobs **12894/12895**)
  uses LSQ initialization and the 40-step absolute delay; results were still
  pending when this note was written.
- A storage-only result was found separately: packing the same ternary codes
  five trits per byte (base-3) gives **2,161,806,940 bytes** vs 2,232,271,152,
  saving **3.16%** with identical codes and WER. It is a GO for serialization,
  not for a new accuracy result; no packed inference runtime exists yet.
- No candidate is promoted. The gate is unchanged at ≤3.74/≤6.11.

---

## Historical preregistration (2026-10-25; already executed)

_2026-10-25, branch `next-experiments` (off `quant-recovery` @ `742b5d1`;
`stage-1` remains `bdcf58a`). This plan was written before the 12.5%
co-training and mixed-precision results were observed. The sensitivity screen
(Experiment B) was run first because Experiment C depends on it._

## 1. Authoritative baseline

| field | value |
|---|---|
| checkpoint | `data/checkpoints/qat_stream_aligned17b12/step1600.pt` |
| checkpoint SHA-256 | `0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345` |
| training launcher SHA-256 | `b288470f99c12f78ced18d16b7b987e4ba8a7d8a7b7257e16f31de7a8a65ba79` (`scripts/qat_stream_aligned17b12.pbs`) |
| results-JSON SHA-256 | `8a1c08599bc19b94311a25a847bd2feb9304ecd17cfd47ddee5af2a3f9544d45` |
| architecture | Qwen3-ASR-1.7B: text decoder 28 layers, hidden 2048, intermediate 6144, 16 heads / 8 KV heads, vocab 151 936; audio encoder 24 layers, d_model 1024, output 2048; 2.349B bf16-equivalent params total |
| quantization | ternary 1.58, `decoder_attn_ffn`, per-tensor learnable log-scale; 196 projections, **1.409B params = 60.0%** of the model |
| packed size | **2.232 GB**, 2.10× vs bf16, **7.60 effective bits/param** |
| evaluation | official Qwen3 prefix algorithm, 320 ms, greedy, 32 tokens/chunk, LSP margin 3 + loop truncation; 50-utt **15.1483 / 18.9773** (CER 6.668 / 7.6005; loops 0 / 4); 100-utt **15.7546 / 19.9887** |
| exact subset | `docs/eval_utterance_ids.json`: deterministic `sample_n` seed 0; 50-utt and 100-utt indices, LibriSpeech utterance IDs and texts |
| tests | **379 passed, 1 skipped**; `ruff check .` clean |

The 50/100-utterance sets are diagnostic subsets, not full LibriSpeech. Full
split cost remains ~110 GPU-hours/split at the measured streaming RTF.

## 2. Experiment A — 12.5% full-precision co-training

**Hypothesis.** The 25% fp schedule improved `other` (17.386) but degraded
`clean` (16.314 vs 15.148). A lower 12.5% dose may retain part of the `other`
gain while shrinking the clean regression.

**Single variable.** `--cotrain-fp-every 8`: after the baseline's 2% alpha
delay, every 8th step runs at `alpha=0`; the other 87.5% run at ternary
`alpha=1`. Everything else is the b12 recipe (init, data, 2 000 steps, lr
2.5e-6 cosine, fp32 AdamW, frozen teacher KL 0.05, 6 000 aligned, mix 0.5).

**Actual schedule accounting.** The trainer logs `cotrain_fp` on every
5-step record; the pilot's counts confirm the 1-in-8 pattern. The full run's
log records the same and the final results JSON records the config.

**Pilot safety.** 100 steps, no in-loop evals. Abort on non-finite loss, max
grad >1 000 for two consecutive logs, loss >10× the control for 50 steps, or
OOM.

**Evaluation.** Official prefix algorithm, 50 utts clean/other at step 1600
(primary) and step 2000 (secondary if the primary is within 2 points or
better). If both splits improve, a 100-utt paired confirmation.

**Acceptance.** Clean **and** other below 15.1483 / 18.9773; loops not
increased; stable training; paired bootstrap CI reported. **Reject** if either
split is worse at the primary state or the pilot is unsafe. Do not promote a
single-split winner.

## 3. Experiment B — task-aware layer sensitivity

**Method.** First-order loss impact of each ternary projection's output error
on real streaming chunk batches:

`impact_l = mean_tokens | grad_l · (Q(W_l)x_l − W_l x_l) |`

The gradient is taken to the layer output; the error is the ternary-vs-fp
output on the same activation-quantized input. This is a **screening** metric,
not WER. It is preferable to the invalid shadow-substitution screen (which
measured precision-switch mismatch) and to local reconstruction alone.

**Calibration.** 8 utterances × up to 16 aligned chunk examples at 320 ms from
the cached 8 000-utterance aligned set; baseline checkpoint; read-only.

**Staging.** Cheap per-layer screen → component ranking → one mixed-precision
candidate → full training + official WER. No hundreds of full evaluations.

## 4. Experiment C — sensitivity-guided mixed precision

**Candidate (fixed after the screen, before training).** Keep **all 28
`k_proj` layers at full precision** and all other decoder projections ternary.
Rationale: `k_proj` has the largest component task-impact share (28.0%) with
only 58.7M params (4.2% of the quantized parameters); keeping it fp16 adds
~103 MB to the packed model, a small compression cost. The alternative
`ffn_in` is 23.3% of impact but 56 layers / ~704M params, far more expensive.

**Allocation.** 28 × (1024 × 2048) = **58,720,256 fp16 params**; the other 168
projections (1.350B params) stay ternary; all non-decoder weights stay bf16.
Expected packed size ≈ **2.335 GB**, ≈2.01× vs bf16, ≈7.95 effective
bits/param (measured after training, not assumed).

**Training.** Initialize from the baseline `step1600` checkpoint: the 168
ternary shadows are restored; the 28 k layers keep their pretrained fp16
weights and are frozen (QAT-only protocol). Same recipe/data/teacher/steps as
b12. The mixed model is the only representation change.

**Evaluation.** Official protocol, 50 utts clean/other at step 1600 and 2000;
100-utt confirmation if both splits improve; packed size measured; RTF/peak
memory recorded where available.

**Acceptance.** Both splits below 15.1483 / 18.9773; loops not increased;
stable; compression overhead reported; paired uncertainty. **Reject** if
either split is worse or loops rise. Do not promote on a reconstruction metric.

## 5. Stopping rules

- Experiment A: if 12.5% fails the both-splits rule, close the co-training
  direction (no further dose sweep) unless the result shows a new,
  well-defined mechanism.
- Experiment B: if the impact distribution is flat and no component
  concentrates, do not build an elaborate mixed system; report the screen and
  stop.
- Experiment C: one candidate only. If it fails, do not launch a broad
  mixed-precision search; report the negative result and propose a materially
  different approach.
- `stage-1` is never modified; every run is isolated on `next-experiments`.

## 2026-10-26 post-run note: base-3 loader

The base-3 packed loader is implemented in `src/asr1bit/packed/`, with
deterministic container serialization, strict corruption checks, and a model
loader that uses learned scales.  The actual packed file is **1,539,710,099 B**
and exact parameter parity passed (196/196 ternary, 512/512 non-ternary, max
diff 0.0).  The ternary field saves **70,464,212 B** versus 2-bit slots.

The remaining gate is **official streaming parity**, not another implementation:
run the fixed 50-utterance clean/other pair through the baseline and packed
paths on the same IDs, then the 100-utterance confirmation if the 50 passes.
The GPU queue currently has no free node; the pre-existing queued INT4 jobs were
not touched.  Do not treat the CPU smoke or parameter parity as WER evidence.

## 2026-10-26 post-run note: base-3 parity failed

The 50-utterance clean/other parity comparison completed and **FAILED**:
baseline/packed clean 15.1483/13.6653 with 21/50 hypothesis differences; other
18.9773/19.4318 with 18/50. The current baseline rerun reproduced the committed
baseline exactly. The packed file and parameter parity are exact, but the
original alpha=1 STE expression uses the fp32 shadow `W` (`W + (Q-W)`), which
the packed model does not retain.

Do not run the 100-utterance confirmation. The next decision is to (a) preserve
the fp32 shadows/residuals, (b) re-baseline an exact fixed-code `Q` forward for
both paths and preregister the changed semantics, or (c) stop. No further packed
evaluation is justified before that choice.

## 2026-10-26 diagnosis closure

A/B/C confirms the first divergence is the first quantized projection's
`W + (Q-W)` shadow expression; B/C are bit-identical. No safe correction exists
under the dual constraints of preserving the committed baseline and the storage
win. Do not run the 100-utterance confirmation or promote the packed checkpoint.
The next decision is a design choice: retain fp32 shadows (no storage win),
re-baseline fixed-code `Q` inference for both paths (new semantics), or stop.

## 2026-12-01 — note: the state-distillation matrix is already complete

The design was implemented and run on the `state-distill` branch before this
branch's results doc was written (`2a84979`/`a598909`/`2ad11ab`). See
`docs/streaming_state_distillation_results.md` (now on this branch) and
`artifacts/stage1/streaming_sd_*.json`. Verdict: clean-only gain, `other` ties
at 100 utts — **NO-GO**. No new run was launched.

## 2026-12-01 — activation INT8 arm (last untested precision axis)

**Hypothesis.** Per-token absmax INT8 activation quantization on top of ternary
weights may reduce weight/activation covariance and recover some accuracy, or
it may compound the measured quantization damage. The axis is implemented and
unit-tested but has never been measured at scale.

**Single variable.** `--activation-quant`: **0** (b12 control, already measured)
versus **1**. Everything else is the b12 recipe from `b12/step1600`: 2 000
steps, `lr 2.5e-6` cosine, 40-step delay, frozen teacher KL 0.05, 6 000 aligned,
mix 0.5, checkpoints every 400.

**Accept.** Both 50-utt splits strictly below 15.148/18.977, loops not
increased, stable training. **Reject** if either split is worse or the model
does not train. Prior: negative (every added precision constraint so far —
2-bit, int4, PTQ — has hurt).

**Measurement.** `eval_streaming.py --activation-quant 1` (flag added
2026-12-01; the checkpoint does not carry the runtime flag, so the evaluator
must be told). Official 50-utt sweep at steps 1200/1600/2000.
