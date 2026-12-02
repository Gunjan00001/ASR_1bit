# Experiment log

This is the project's engineering lab notebook. It answers four questions for
every experiment:

1. **What did we do?**
2. **Why did we do it?**
3. **Did it work?**
4. **If not, why — and what did we do instead? What worked, and why?**

The forward-looking plan is `one_bit_asr_implementation_plan.md`; the scientific
history is `planning.md`; the measured tables are `RESULTS.md`; the teaching guide
is `deepdive.md`. This file is the *reasoning* log that connects them.

Status labels:

- **WORKED** — the hypothesis was supported by the measured metric.
- **PARTIAL** — it worked, but not enough / not in the way we hoped.
- **DID NOT WORK** — the experiment produced a negative result (kept on purpose).
- **INFRA FAILURE** — the run died for infrastructure reasons; the experiment may
  still be valid.
- **OPEN** — not answered yet.

---

## Timeline

| ID | Date | Experiment | Status |
|---|---|---|---|
| E0 | 2026-09-12 | Environment + dependencies | WORKED |
| E1 | 2026-09-12 | Model inspection / parameter map | WORKED |
| E2 | 2026-09-12 | Inference smoke test | WORKED |
| E3 | 2026-09-14 | FP32 baseline (256 dev) | WORKED (reference) |
| E4–E6 | 2026-09-14 | BitLinear, binarization, scaling, STE | WORKED (tests) |
| E7 | 2026-09-14 | Configurable layer replacement | WORKED |
| E8 | 2026-09-14 | 1-bit PTQ | DID NOT WORK (expected) |
| E9 | 2026-09-14 | PTQ collapse diagnostic | WORKED (found FFN) |
| E10 | 2026-09-15 | QAT infrastructure + CPU smoke | WORKED (pipeline only) |
| E11 | 2026-09-20 | Attention-only QAT (Kaggle T4) | WORKED (3.92%) |
| E12 | 2026-09-21 | Attention-only QAT reproduction | WORKED (4.08%) |
| E13 | 2026-10-25 | Attention-only QAT (A100) | WORKED (4.21%) |
| E14 | 2026-10-25 | FFN-only QAT (A100) | WORKED (11.90%) |
| E15 | 2026-10-25 | Attention+FFN QAT (A100) | PARTIAL (20.80%) |
| E16 | 2026-10-25 | Distillation λ_kd=0.5 | DID NOT WORK (22.32%) |
| E17 | 2026-10-25 | Distillation λ_kd=0.1 | PARTIAL (20.22%) |
| E18 | 2026-10-25 | PTQ sensitivity sweep | WORKED (confirmed) |
| E19 | 2026-10-25 | Inference benchmark | WORKED (negative speed result) |
| E20 | 2026-10-25 | Packed 1-bit inference | PARTIAL (storage yes, speed no) |
| E21 | 2026-10-25 | Chunked streaming | PARTIAL (prototype) |
| E22 | 2026-10-25 | Full test-clean evaluation | WORKED (ranking confirmed) |
| E23 | 2026-10-25 | Completion audit (v1.5.2) | WORKED |
| E24 | 2026-10-25 | Per-output-channel reconstruction screen | DID NOT WORK (below gate) |
| E25 | 2026-10-25 | FFN per-layer sensitivity screen | WORKED (screening) |
| E26 | 2026-10-25 | Mixed-precision FFN implementation + pilot | PARTIAL (pilot blocked) |
| E27 | 2026-10-26 | Controlled mixed-precision FFN pilot | WORKED (pilot; mixed wins) |
| E28 | 2026-10-26 | Full-run hardening + PBS preflight | WORKED (ready; full not run) |
| E29 | 2026-10-26 | Full mixed-precision FFN run + final test | WORKED (mixed wins) |
| E30 | 2026-10-26 | Attention sensitivity screen prep | BLOCKED (0 free CPUs; no job) |
| E31 | 2026-10-26 | Preliminary attention sensitivity screen + policies | WORKED (CPU16); pilot blocked |

---

## E0 — Environment and dependencies

**Question:** can a clean environment install everything, and can we detect the
hardware honestly?

**Why:** every later result depends on the versions and the compute profile. A
silent CPU/GPU mix-up would invalidate every benchmark.

**What:** created a venv, pinned `torch`, `transformers`, `datasets`, `jiwer`,
etc., wrote `scripts/check_env.py` to import everything and report versions/CUDA.

**Did it work?** **Yes.** `results/env.json` shows Python 3.14.3, torch 2.14.0
CPU, `cuda_available=false`, 8 threads.

**What we learned:** the local machine is CPU-only. Training-scale phases must be
cloud-GPU. This led to the two-profile (`local` / `cloud-gpu`) rule that every
result follows.

---

## E1 — Model inspection

**Question:** which linear layers exist, how big are they, and which are plausible
quantization candidates?

**Why:** the plan's first rule is "inspect before modifying." Guessing layer
names is how you quantize nothing and report a fake win.

**What:** `scripts/inspect_model.py` loaded the checkpoint read-only and produced
`results/model_inspection.json` + the shared taxonomy.

**Did it work?** **Yes.** 593,376,928 parameters; 24 Conformer layers; 194
`nn.Linear`; 504,218,656 linear parameters (84.97%). FFN = 402.9M (67.9%),
attention = 100.8M (17.0%).

**What we learned:** the FFN is the size prize. Attention-only compression cannot
shrink the model much. This directly motivated the later FFN experiments.

---

## E2 — Inference smoke test

**Question:** does the audio → processor → model → CTC decode pipeline work?

**Why:** a broken decode path would make every WER number meaningless.

**What:** `scripts/infer.py --demo` on a real LibriSpeech sample.

**Did it work?** **Yes.** The transcription matched the reference exactly.

---

## E3 — FP32 baseline

**Question:** what is the reference WER/CER/latency on a fixed subset?

**Why:** every 1-bit arm must be compared against a frozen, reproducible
reference. Without it, "3.9%" has no meaning.

**What:** 256-utterance dev-clean subset, seed 42, greedy CTC, lowercase/strip
punctuation, CPU.

**Did it work?** **Yes.** `results/baseline.json`: **WER 0.0202, CER 0.0049,
RTF 0.284**, peak RSS 3.5 GB. This matched the model card's 1.96% test-clean
reference closely, confirming a sane setup.

**What we learned:** the protocol is stable. The 256-utterance subset is the
reference for all local work; the full test-clean is the final check.

---

## E4–E6 — BitLinear, sign quantization, scaling, STE

**Question:** can we build a drop-in 1-bit layer that trains with normal
PyTorch?

**Why:** the custom low-bit parts are the project's actual contribution. Reusing
`nn.Linear` with `state_dict` compatibility lets the stock HF `Trainer` work.

**What:**

- `BinaryQuantize` custom autograd function: `sign` forward, straight-through
  backward.
- `alpha = mean(|W|)` per tensor, recomputed each forward, not learned.
- `Wq = alpha * sign(W)`.
- `BitLinear(nn.Linear)` keeps FP32 masters and quantizes inside `forward`.

**Did it work?** **Yes.** The test gate verifies ±1 weights, scaling, gradient
flow, optimizer updates, FP masters, save/load, and a toy task that reduces loss.
`sign(0)=0` is documented; the clipped STE is opt-in.

**What we learned:** keeping FP masters is the key design decision. It makes QAT,
checkpointing, and `from_pretrained` all work without custom Trainer code.

---

## E7 — Layer replacement

**Question:** can we swap `nn.Linear → BitLinear` by category without hard-coding
the architecture?

**Why:** the taxonomy must be shared by inspection, replacement, and reporting;
otherwise a typo silently quantizes nothing.

**What:** `conformer_utils.categorize` + `replace_linears`; unknown keys raise;
replacement is idempotent and weight-preserving.

**Did it work?** **Yes.** Applying the full selection swapped 192 layers /
503.3M params; the retained layers were feature projection + CTC head. Tests
cover naming, counts, weights, forward, and idempotency.

**What we learned:** `ffn_in`/`ffn_out` must be distinct keys. The old `ffn` key
would have silently matched nothing.

---

## E8 — 1-bit PTQ

**Question:** how much accuracy does binarization cost without retraining?

**Why:** this is the honest lower bound. The plan predicted severe degradation;
we needed to measure it, not tune around it.

**What:** loaded the FP32 checkpoint, replaced attention + FFN, evaluated the
pinned 256-utterance dev subset with no training.

**Did it work?** **No — and that was the expected result.** WER **1.0000**, CER
1.0000, hypotheses empty (`results/ptq_binary.json`).

**Why it failed:** the fine-tuned network was never adapted to ±alpha weights.
Every selected weight changes magnitude and sign; errors compound through 24
layers; the FFN is the most sensitive part. There is no mechanism in PTQ to
compensate.

**What we did instead:** the control experiment E9, then QAT.

---

## E9 — PTQ collapse diagnostic (the important control)

**Question:** is the 100% WER a real quantization effect or a code bug?

**Why:** a collapsed metric can hide a device/dtype/replacement bug. We needed a
control that must reproduce FP32 exactly.

**What:** same replacement + evaluation code path, four variants on 16 fixed
utterances:

| Variant | Replaced | WER | Non-empty | Agreement with FP32 |
|---|---:|---:|---:|---:|
| none (control) | 0 | 0.0256 | 16/16 | **1.000** |
| attention-only | 96 | 0.4441 | 16/16 | 0.125 |
| FFN-only | 96 | 1.0000 | 0/16 | 0.000 |
| full | 192 | 1.0000 | 0/16 | 0.000 |

**Did it work?** **Yes.** The control reproduces FP32 exactly, so the pipeline is
sound. The collapse tracks binarization, and **FFN-only is already fatal**.

**Why it matters:** it changed the next experiment. Instead of jumping to full
QAT, we first asked "can QAT recover attention?" (the less sensitive part).

---

## E10 — QAT infrastructure and CPU smoke

**Question:** can the QAT pipeline run end-to-end, and do gradients reach the
BitLinear masters?

**Why:** a full GPU run is expensive; a cheap pipeline check must come first.
The plan also required proving that the FP masters update and stay FP.

**What:** QAT assembly (`setup_qat_model`, freeze, gradient probe, stock
Trainer), CTC collator, leakage guard, FP32-master checkpointing. CPU smoke: 16
train.100 utterances, 8 steps.

**Did it work?** **Yes, as a pipeline check.** `192/192` BitLinear masters got
gradients; the frozen feature extractor got zero; the optimizer changed the
masters (digest changed); the masters stayed FP (fraction exactly ±1 = 0.0);
save/load verified; smoke WER 1.0000 (reported, not an accuracy experiment).

**What we learned:** the gradient probe must run **before** training, because the
Trainer zeroes gradients after each step. This became an explicit design note.

---

## E11 — Attention-only QAT on a Kaggle T4

**Question:** can QAT recover the attention-only PTQ collapse (44.4% → ?)? 

**Why:** attention-only was the conservative first step; it isolates the easier
half of the problem before touching the FFN.

**What:** 96 attention layers → BitLinear; FFN/heads FP; train.100, 10,000
utterances, 3 epochs, batch 4 × accum 4, lr 2e-5, fp16, 1875 steps. Mandatory
GPU probe with a 15% VRAM-headroom gate.

**Did it work?** **Yes.** WER **0.0392**, CER **0.0125** on 256 dev utts. The
first real 1-bit accuracy recovery: 44.4% → 3.92%, close to the 2.02% FP32.

**What went wrong along the way (infra):**

- Probe attempt 1 OOM'd at 14.55/15.64 GB. We treated an OOM as a gate failure
  and retried once with gradient checkpointing; attempt 2 passed at 16.9% free.
- The save/load check returned a false negative on GPU (exact logit equality),
  causing exit 1 and skipping the packing stage. The training/eval result was
  valid. This became a recurring lesson: **compare decoded output, not bits.**

**Size result:** 1.983 GB packed vs 2.374 GB FP32 (1.20×). Only 17% of the
parameters were binarized; the FP32 FFN dominates. This made the FFN experiment
the next priority.

---

## E12 — Attention-only QAT reproduction

**Question:** does the 3.92% result reproduce on a clean run?

**Why:** the first run had an infrastructure failure during packing; a clean
reproduction was needed to prove the result and the pipeline.

**What:** same config, same data, corrected save/load check.

**Did it work?** **Yes, mostly.** WER **0.0408**, CER 0.0124, +0.16 pp vs the
original. The run again ended `ERROR` because the first "corrected" check still
demanded exact per-frame argmax equality. The final clean Kaggle run was then
blocked by the weekly GPU quota (30.01/30.00 h).

**What we changed:** tolerant logit closeness + argmax agreement, and the runner
now proceeds to packing whenever training + evaluation produced a result. The
historical result is kept untouched; the reproduction is a separate file.

**What we learned:** packaging/verification failures should never invalidate a
scientific result. Separate "experiment failed" from "infrastructure failed" in
the result schema.

---

## E13 — Attention-only QAT on an A100

**Question:** can we reproduce the T4 result on a different GPU/profile?

**Why:** the Kaggle checkpoint was not in the repo; a like-for-like A100 arm was
needed for the final comparison, and the A100 gives room for FFN work.

**What:** `cluster/qat_attn_a100.pbs`, 4 CPUs, 1 GPU, fp16, no gradient
checkpointing, 1875 steps.

**Did it work?** **Yes.** Dev WER **0.0421**, full test-clean **0.0449**,
packed 1,983,557,856 B. The raw final loss (97.2) is much lower than the T4 run
(348.9) because the stacks differ; WER is the comparison.

**What we learned:** the conclusion is robust across T4/A100, but raw losses and
RTF are not comparable across profiles. Label them.

---

## E14 — FFN-only QAT

**Question:** can QAT recover the FFN-only PTQ collapse (100% → ?)? 

**Why:** the FFN is 68% of the parameters and the decisive PTQ sensitivity. The
project's compression target depends on it.

**What:** 96 FFN layers → BitLinear; attention/heads FP; same 10k/3-epoch
budget; 1 CPU because the per-user quota was the bottleneck.

**Did it work?** **Yes, surprisingly well.** Dev WER **0.1190**, full test-clean
**0.1134**, packed **0.813 GB** (2.9× smaller). Training loss 165.

**Why it worked:** the FFN is wide and over-parameterized; its FP masters have
enough redundancy to learn weights that survive sign quantization. The FFN-only
PTQ collapse was catastrophic because there was no adaptation, but QAT supplies
it.

**What it changed:** it made the combined attention+FFN result the key question,
because FFN-only alone is a useful 2.9× compression point.

---

## E15 — Attention+FFN QAT (the decisive experiment)

**Question:** can QAT recover the full 192-layer binarization that collapsed to
100% under PTQ?

**Why:** it reaches the 5.6× compression target and answers the project's core
question.

**What:** 192 layers → BitLinear; 10k train.100, 3 epochs, batch 4 × accum 4,
lr 2e-5, fp16, no gradient checkpointing, 1875 steps; packed deploy artifact.

**Did it work?** **Partially.** Dev WER **0.2080**, full test-clean **0.2050**,
packed **0.423 GB** (5.6×). It is a huge recovery from 100% PTQ, but ~10× worse
than FP32 and **worse than FFN-only** (0.1190/0.1134).

**Why it did not fully work:** the two binarizations interact. The combined
training loss (298.6) is not obviously worse than the isolated arms (97.2 /
165.4), so this is not simple underfitting. Hypotheses:

1. **Capacity:** removing both attention and FFN precision leaves too little.
2. **Conditioning:** the per-tensor scale/STE optimization is harder with 192
   quantized layers.
3. **Error compounding:** attention and FFN errors interact differently when both
   are present.
4. **Generalization/overfitting:** the train loss is lower but dev WER is worse.

We have **not** isolated the cause. That is the main open scientific question.

**What we did instead:** distillation (E16/E17), to see whether the FP32 teacher
could recover the lost accuracy.

---

## E16 — Distillation, λ_kd=0.5

**Question:** can an FP32 teacher improve the combined 1-bit student?

**Why:** distillation is the plan's fallback when QAT alone underperforms; the
teacher has exactly the information the student lost.

**What:** frozen FP32 teacher; one-shot precomputed teacher logits for the 10k
subset; student = attention+FFN 1-bit; loss
`0.5·CTC + 0.5·T²·KL(student/T ‖ teacher/T)`, T=2; same budget.

**Did it work?** **No.** Dev WER **0.2232**, full test-clean **0.2218** — slightly
worse than QAT alone (0.2080/0.2050).

**Why it failed:** the summed KL dominated the CTC term by ~8× (6107 vs 726). The
student optimized the teacher distribution almost exclusively. The teacher is
full-precision; the 1-bit student cannot match it, and the KL gradient is noisy.
The loss stayed high (~2500 at the end) instead of converging like QAT.

**What we did instead:** a controlled λ change (E17), reusing the cached teacher
logits.

---

## E17 — Distillation, λ_kd=0.1

**Question:** was λ_kd=0.5 simply too large? 

**Why:** a controlled experiment: change only λ_kd, reuse the same teacher
logits, data, layers, LR, and epochs. If the failure was the weight, this should
show it.

**What:** λ_kd 0.5 → 0.1; everything else identical.

**Did it work?** **Partially / yes.** Dev WER **0.2022**, full test-clean
**0.1998**, a consistent ~0.6 pp improvement over QAT alone at the same 0.423 GB.
Save/load verified (the new tolerance).

**Why it worked better:** the CTC term now has relatively more weight; the KL
still dominates (6385 vs 559), but less. The teacher acts as a regularizer rather
than the whole objective.

**Why it is still marginal:** the KL sum is still ~11× the CTC sum. Mean-normalized
KL or an even smaller λ might help more; not measured yet.

---

## E18 — PTQ sensitivity sweep (256 dev utterances)

**Question:** which components are sensitive under PTQ, on the full protocol?

**Why:** the E9 diagnostic used 16 utterances; we wanted the full 256-utterance
confirmation and extra variants.

**What:** PTQ with attention-only, FFN-only, attention+FFN, +feature_projection,
and all linears (including CTC head).

**Did it work?** **Yes, it confirmed the picture.**

| Selection | WER | CER | Packed size |
|---|---:|---:|---:|
| attention-only | 0.4454 | 0.2180 | 1.983 GB |
| FFN-only | 1.0000 | 1.0000 | 0.813 GB |
| attention+FFN | 1.0000 | 1.0000 | 0.423 GB |
| + feature_projection | 1.0000 | 1.0000 | 0.421 GB |
| + CTC head (all) | 1.0000 | 1.0000 | 0.421 GB |

**What we learned:** quantizing the tiny heads changes nothing once the model has
already collapsed; their size benefit is negligible. Attention is the only
component that survives PTQ partially.

---

## E19 — Inference benchmark

**Question:** does 1-bit storage make inference faster?

**Why:** the project must not claim a speedup it did not measure. The plan
explicitly warns that a runtime can expand weights back to FP.

**What:** warmed-up latency/RTF/throughput/VRAM on the A100, all arms, same
protocol. Separate from the WER evaluator.

**Did it work?** **Yes, and the answer is no speedup.** Every arm: RTF
≈0.006–0.007, p50 ≈0.035–0.045 s, VRAM ≈4.4 GB (dev 256). The difference between
arms is <10% and tracks model size, not precision.

**Why:** `BitLinear.forward` expands `alpha·sign(W)` to FP and calls `F.linear`.
The GPU still does FP matmuls. The model is smaller on disk, not faster in the
loop.

**What we did instead:** measured the packed path (E20) and the XNOR boundary.

---

## E20 — Packed 1-bit inference and the binary-compute boundary

**Question:** can we serve the model from packed 1-bit weights, and can a bitwise
kernel accelerate it?

**What:** `PackedBitLinear` stores `numpy.packbits(sign(W))` + alpha + bias; its
forward unpacks to ±1 floats and calls `F.linear`. A reference XNOR+popcount
kernel for 1-bit×1-bit matrices is benchmarked separately.

**Did it work?**

- **Storage: yes.** 192 packed layers, 62.9 MB packed weights for attention+FFN
  (vs 63.0 MB theoretical payload), and the artifact drops to 0.42 GB.
- **Speed: no.** Packed forward 1.826 s vs BitLinear 1.657 s on CPU (1.10×
  slower) because unpacking costs time.
- **XNOR kernel: yes, but scoped.** It exactly matches the ±1 dot product and is
  2.3× faster than float for 1-bit×1-bit. The ASR model has FP activations, so it
  cannot use that kernel without becoming a different model.

**What we learned:** 1-bit storage and 1-bit compute are separate engineering
problems. This repo solves the storage part and measures the boundary of the
compute part.

---

## E21 — Chunked streaming

**Question:** can we provide partial transcripts with a chunked interface?

**Why:** Phase 19 is optional but part of the plan; a real streaming encoder is a
much larger project.

**What:** overlapping 2 s windows (0.5 s overlap), full encoder per window,
greedy CTC, word-level suffix/prefix merge.

**Did it work?** **Partially.** On a 4.45 s sample: chunked WER **69.2%** vs
**15.4%** full-utterance, chunked RTF 0.175. The merge duplicates words when the
overlap does not cover a word.

**Why:** Wav2Vec2-Conformer is non-streaming; each window lacks the context of
the full utterance. The overlap merge is a heuristic, not an alignment model.

**What would work better:** cached convolution/attention state, a streaming
attention mask, and a proper incremental decoder. Not implemented.

---

## E22 — Full test-clean evaluation

**Question:** does the 256-utterance ranking hold on the full 2620-utterance
test-clean?

**Why:** the plan's final evaluation is full test-clean; a small subset can be
easier or biased.

**What:** accuracy-only evaluation of FP32, attention-only, FFN-only,
attention+FFN, KD 0.5, KD 0.1 on all 2620 test-clean utterances.

**Did it work?** **Yes.**

| Arm | Full test WER | CER |
|---|---:|---:|
| FP32 | 0.0193 | 0.0050 |
| QAT attention-only | 0.0449 | 0.0137 |
| QAT FFN-only | 0.1134 | 0.0325 |
| QAT attention+FFN | 0.2050 | 0.0639 |
| QAT + KD 0.5 | 0.2218 | 0.0709 |
| QAT + KD 0.1 | 0.1998 | 0.0636 |

**What we learned:** the ranking is identical; the 256 subsets are slightly
easier. The full test-clean is the number to quote.

---

## Infrastructure failure log

Each entry is a real failure that changed the code. This is deliberately kept.

| # | Symptom | Root cause | Fix | Commit |
|---|---|---|---|---|
| I1 | `torchvision::nms does not exist` on Kaggle | mismatched torch/torchvision CUDA wheels | pin matching `torch==2.14.0`, `torchvision==0.29.0`; remove stale torchaudio | `4ff384c` |
| I2 | Kaggle worker OOM-killed while building 10k features | materializing decoded audio as Python lists | stream features via `Dataset.from_generator` | `7933a48` |
| I3 | probe/eval crash on CUDA | inputs left on CPU | move inputs to the model device | `bb0e50d` |
| I4 | probe OOM before measuring | no gradient checkpointing | treat crash as gate failure; retry once with GC; abort otherwise | `60e4535` |
| I5 | Kaggle CLI crashes on Windows console | non-UTF-8 code page | force `PYTHONIOENCODING=utf-8` / `PYTHONUTF8=1` | `6b90094` |
| I6 | token-refresh churn in wrappers | non-interactive refresh | reverted | `fd662a5` |
| I7 | Kaggle disk exhausted | Trainer epoch checkpoints (~5 GB optimizer state) | `save_strategy: "no"` + cleanup | `d1927e4` |
| I8 | save/load false negative after a valid run | exact logit equality across GPU processes | argmax + tolerant logits | `9fa7bbb`, later 1e-1 |
| I9 | provenance recorded `baseline.yaml` instead of the leaf config | `setdefault` in `load_config` | assign the leaf path unconditionally | `20019c9` |
| I10 | Kaggle summary reported a null probe gate | read only attempt 1 (which crashed) | prefer whichever probe passed | `cd438a8` |
| I11 | final clean Kaggle run rejected | weekly GPU quota 30.01/30.00 h | deferred and documented | — |
| I12 | final-eval crashed on an in-progress checkpoint | `Trainer` creates `output_dir` before weights exist; `is_dir()` was too weak | require `model.safetensors`/`pytorch_model.bin`; catch per-arm errors | this checkpoint |
| I13 | distillation probe device mismatch | batch moved to CUDA, model still on CPU | derive device from the model; move the student before the probe | this checkpoint |
| I14 | two jobs selected the same A100 | simultaneous GPU selection race | atomic reservation directory + free-memory-first ordering | this checkpoint |
| I15 | jobs queued "Insufficient ncpus" while GPUs were idle | per-user CPU quota, not GPU availability | resize GPU-bound jobs to 1 CPU | this checkpoint |
| I16 | full test-clean with benchmark was too slow | two full passes per arm | `--no-benchmark` accuracy-only mode | this checkpoint |

---

## Decision log

| Decision | Alternatives considered | Why we chose it |
|---|---|---|
| `BitLinear` subclasses `nn.Linear` | wrapper module | preserves `state_dict` keys; stock HF Trainer works; lossless checkpoint load |
| FP32 master weights | binary parameters as state | SGD cannot update signs; masters accumulate small updates |
| `alpha = mean(|W|)` per tensor | per-channel, learned alpha | simple, differentiable, cheap, configurable; others are future work |
| Quantize inside `forward` | quantize once after loading | QAT needs current masters every step; Trainer needs no changes |
| Pure pass-through STE by default | clipped STE default | simple and standard; clipping is opt-in and visible |
| Shared taxonomy + raise unknown keys | free-form name matching | prevents a typo from silently matching nothing |
| PTQ first | QAT first | measures the raw cost; produces the negative result the plan predicted |
| Attention-only QAT first | full QAT first | conservative; FFN-only PTQ was fatal, so isolate the easier half |
| FFN-only and attention+FFN next | only one combined arm | completes the sensitivity matrix; found the interaction |
| Distillation as fallback | tune QAT longer first | teacher has the lost information; cheap because logits are precomputed |
| Profile-local results | merge T4/A100 numbers | hardware and library stacks differ; no cross-profile extrapolation |
| Accuracy-only full test | benchmark every arm on 2620 | accuracy is the question; latency is already measured on 256 |
| 1-CPU GPU jobs | 4–8 CPUs each | the CPU quota was the bottleneck; GPU-bound jobs run concurrently |
| Honest `n/a` / "not measured" | fill with estimates | the project's core rule: never fabricate |

---

## What worked, what didn't, and why

### Worked

- **Drop-in `BitLinear`:** state_dict compatibility + FP masters made QAT and
  checkpointing trivial. Tests caught every invariant.
- **QAT attention-only:** 44.5% PTQ → 4.21% dev / 4.49% full test.
- **QAT FFN-only:** 100% PTQ → 11.90% dev / 11.34% full test at 2.9× compression.
- **Bit packing and honest size accounting:** 0.423 GB attention+FFN artifact,
  measured from a real file.
- **Reproducibility:** fixed subsets, recorded IDs, config provenance, result
  JSONs with versions, 88 tests.

### Partial

- **QAT attention+FFN:** recovers to 20.80% dev / 20.50% full test — the 5.6×
  target, but ~10× the FP32 WER. The two binarizations interact.
- **Distillation λ_kd=0.1:** 20.22% dev / 19.98% full test; a real but marginal
  gain over QAT. KL still dominates CTC.
- **Packed inference:** storage win, but 1.10× slower on CPU because it expands
  bits. XNOR is fast only for 1-bit×1-bit.
- **Chunked streaming:** partial transcripts work, but chunked WER 69.2% vs
  15.4% full; it is not a streaming encoder.

### Did not work

- **1-bit PTQ:** 100% WER for attention+FFN. Expected and kept.
- **Distillation λ_kd=0.5:** 22.32% dev / 22.18% full test, worse than QAT. The
  KD term dominated.
- **Speedup from binarization:** measured; none. The runtime is FP.

### Open

- Why attention+FFN QAT is worse than FFN-only QAT.
- Whether layer-wise / sequential quantization fixes the interaction.
- True binary compute (1-bit activations + XNOR kernel).
- 2-bit / INT8 / per-channel / learned scaling.
- Full test-clean latency benchmark, LM decoding, true streaming encoder.

---

## E23 — Project completion audit (v1.5.2)

**Question:** are any required phases silently unrun, and what is the final
number to quote?

**Why:** a long research repository accumulates "in progress" markers. The
project should end with an explicit statement of what is complete, what is
optional, and what is blocked.

**What:** audited phases 0–19 against the original plan, the README status
table, `planning.md`, and the committed result JSONs.

**Did it work?** **Yes.** Every required phase has a measured artifact or an
explicitly scoped investigation:

- 0–10: complete (environment, inspection, inference, FP32 baseline, BitLinear,
  PTQ, size accounting).
- 11: complete on T4 and A100 (attention-only, FFN-only, attention+FFN).
- 12: complete on dev 256, test 256, and full test-clean 2620.
- 13: complete for λ_kd=0.5 and λ_kd=0.1.
- 14: complete for FP32/PTQ/QAT/QAT+KD; 2-bit/INT8 was optional and was not run.
- 15: complete for the PTQ and QAT component selections.
- 16: complete; measured packed artifacts for every trained arm.
- 17: complete on A100 dev 256 (warmed-up RTF/VRAM). The full-test run was
  accuracy-only and is labelled as such.
- 18: investigated (packed storage + XNOR/popcount boundary). A true integrated
  bitwise kernel is future work because the model has FP activations.
- 19: prototype measured (chunked pseudo-streaming). A true streaming encoder
  with cached state is future work.

**What is blocked:** the Kaggle T4 clean re-run. The Kaggle CLI/credentials are
not available in this environment, and the weekly GPU quota was exhausted
historically. The A100 re-run reproduces the attention-only result and the
packing pipeline, so the science is covered; the Kaggle artifact remains a
historical record.

**Final full test-clean WER (2620 utterances, greedy CTC):**

| Model | WER | CER | Deploy size |
|---|---:|---:|---:|
| FP32 reference | **0.0193** | 0.0050 | 2.374 GB |
| Best 1-bit accuracy: attention-only QAT | **0.0449** | 0.0137 | 1.983 GB |
| FFN-only QAT (2.9×) | 0.1134 | 0.0325 | 0.813 GB |
| Attention+FFN QAT (5.6×) | 0.2050 | 0.0639 | 0.423 GB |
| Attention+FFN + KD λ_kd=0.1 (5.6×) | **0.1998** | 0.0636 | 0.423 GB |

Dev-clean (256): 0.0202 / 0.0421 / 0.1190 / 0.2080 / 0.2022. The historical
Kaggle T4 attention-only run measured **0.0392** on the 256 dev subset; it is
kept as a separate result, but the final full-test number is 0.0449.

**Conclusion:** the project is complete at the scope of the original plan. The
open items above are explicitly future research, not missing required phases.

---

## E24 — Per-output-channel reconstruction screen

**Question:** does one scale per FFN output row (`alpha_i = mean_j |W[i,j]|`)
remove enough weight-reconstruction error to justify a QAT run?

**Why:** the current quantizer uses one scale per matrix; the FFN is 68% of the
parameters and the best compressed arm (11.34% full-test at 0.813 GB). This is
the cheapest test of whether the scale granularity is the bottleneck. A
pre-registered gate stopped the experiment if the improvement was below 10%
relative.

**What:** implemented `per_output_channel_mean_abs` and a CPU screen
(`scripts/analyze_quantization_error.py`) over all 96 FFN weight matrices of
(a) the FFN-only QAT masters and (b) the FP32 starting weights. Metrics:
relative Frobenius reconstruction error, row-norm CV, zero rows.

**Did it work?** **The screen worked; the quantizer did not clear the gate.**

| Source | Per-tensor error | Per-channel error | Improvement |
|---|---:|---:|---:|
| FFN-only QAT masters | 0.6458 | 0.6306 | **2.28%** |
| FP32 starting weights | 0.6508 | 0.6343 | **2.43%** |
| `ffn_in` (FP32) | 0.6404 | 0.6225 | 2.68% |
| `ffn_out` (FP32) | 0.6611 | 0.6460 | 2.18% |

Row CV was only 0.168–0.176: FFN rows have fairly similar magnitudes, so one
scale per row removes only ~2% of the reconstruction error. The gate required
≥10%.

**What we did instead:** did **not** run per-channel QAT (the planned gate
stopped it); pivoted to the per-layer sensitivity screen (E25).

**What worked, and why:** the cheap screen saved an expensive QAT run. The
per-channel plumbing itself is correct and validated: 96/96 BitLinear gradients,
save/load, and a packed-artifact reload with max logit diff **0**. Those
capabilities are kept for future work even though this particular quantizer was
rejected.

---

## E25 — FFN per-layer sensitivity screen

**Question:** which individual FFN layers are most damaged by isolated 1-bit
quantization?

**Why:** per-channel scaling failed the reconstruction gate; mixed precision
needs evidence about specific layers, not an assumption based on position.
The screen is cheap (no retraining) and distinguishes screening from QAT.

**What:** `scripts/screen_layer_sensitivity.py`, 32 fixed dev utterances, each of
the 96 FFN Linear layers replaced **one at a time** by BitLinear (per-tensor),
with the rest of the model FP32. Measured relative L2 logit change, mean
per-frame KL(reference‖variant), frame argmax agreement, and greedy WER/CER.

**Did it work?** **Yes, as a screening experiment.** FP32 reference WER on the
32 utterances was **0.0287**. The deliberately isolated single-layer damage is
small (≤1.28 pp WER), but the logit/KL ranking is informative:

| Layer | Category | Rel. L2 | KL | Argmax | ΔWER |
|---|---|---:|---:|---:|---:|
| `layers.18.ffn1.intermediate_dense` | ffn_in | 0.2823 | 0.2791 | 0.896 | +0.0128 |
| `layers.18.ffn1.output_dense` | ffn_out | 0.2388 | 0.2344 | 0.912 | +0.0080 |
| `layers.23.ffn1.intermediate_dense` | ffn_in | 0.2350 | 0.0361 | 0.969 | +0.0016 |
| `layers.17.ffn1.intermediate_dense` | ffn_in | 0.2325 | 0.2432 | 0.914 | −0.0016 |
| `layers.19.ffn1.intermediate_dense` | ffn_in | 0.2281 | 0.1840 | 0.926 | −0.0016 |
| `layers.17.ffn2.intermediate_dense` | ffn_in | 0.1815 | 0.1684 | 0.931 | +0.0096 |

Group summary: `ffn_in` mean ΔWER **0.00342**, `ffn_out` **0.00183** — the
intermediate (`ffn_in`) layers are ~1.9× more sensitive. The most sensitive
layers are middle/late (17–23), not simply the first or last.

**Why:** `ffn_in` is the 1024→4096 expansion; quantizing it changes a wider
activation basis. WER on 32 utterances is noisy (small deltas, some negative),
so the logit/KL metrics are the primary screening signal; WER is secondary.

**What we did instead:** encoded the measured policy as
`configs/qat_ffn_mixed.yaml`: keep **17** layers FP32 (union of top 12 by
relative L2 and top 8 by WER delta; 14 `ffn_in`, 3 `ffn_out`), quantize the
other 79. The 17 FP layers cost 285.2 MB, so the expected artifact is
~1.10 GB — still far below the 1.983 GB attention-only model.

**What worked, and why:** the screen identified specific layers from measured
output perturbation, not position, and did so in minutes. It is explicitly
labeled `screening_only: true`, `not_qat: true`; it is not a WER claim.

---

## E26 — Mixed-precision FFN implementation and pilot (pilot blocked)

**Question:** does keeping the 17 sensitive FFN layers FP32 while quantizing the
other 79 improve the FFN-only WER/size trade-off?

**Why:** E25 found that `ffn_in` is more sensitive and identified the specific
layers; the balanced gate wants <10% WER with materially smaller storage than
the 1.983 GB attention-only model.

**What:** added a per-layer exclusion policy to `replace_linears` (exact names,
validated; unknown names raise), plumbed it through QAT setup, checkpoint
manifests, loading, final evaluation, packing, and the artifact verifier.
`configs/qat_ffn_mixed.yaml` keeps 17 layers FP32. Added a dev-WER callback for
validation-based best-checkpoint selection; added an artifact sidecar manifest
and a loader that rebuilds from the artifact.

**Did it work?** **Implementation: yes. Training: not run.**

Validated on CPU and the real model:
- 79/79 BitLinear masters received gradients; the 17 excluded layers stayed FP32;
  the frozen feature extractor had zero gradient.
- Save/load verified; the packed artifact rebuilt with **max logit diff 0.0,
  argmax agreement 1.0, decoded match 1/1** (both per-channel and mixed smoke).
- 107 tests pass (19 new: per-channel scaling/broadcasting/zero rows/gradients,
  exclusion policy, manifest checks, artifact cases, callback selection).
- Mixed smoke WER 0.7105 (8 steps, 16 utterances) is a pipeline check, **not** an
  accuracy result.
- Artifact stats: 79 BitLinear layers, 17 FP FFN layers, ~1.10 GB expected
  (measured smoke artifact includes the FP layers), effective ~1.00 bit per
  quantized weight, ~14.7 bits per model parameter including all FP parameters.

**Why no pilot/WER:** the GPU node was fully allocated (`resources_assigned.ncpus
= 96`, all 8 GPU slots in use by 26 running jobs; PBS reported “not enough free
nodes”). The controlled pilot (control vs mixed, 2k utts × 500 steps, dev-eval
every 250) was queued and then canceled rather than left unattended. **No mixed
precision WER is claimed.**

**What to do next (exact command):**

```bash
qsub cluster/qat_ffn_pilot.pbs
```

It runs the per-tensor FFN control and the mixed arm sequentially, same seed,
budget, dev-eval cadence, and best-dev restoration. Promote to full only if the
mixed best dev WER ≤ control. If not, do not tune arbitrarily; move to the
attention-layer sensitivity screen (the combined attention+FFN arm is still worse
than FFN-only).

**What worked, and why:** the mixed policy is data-driven, fully testable, and
does not touch the evaluation protocol or historical results. The GPU pilot is
the only missing step; the node allocation, not the code, blocked it.

> **Resolution (2026-10-26):** the pilot ran successfully as job `12772`; see
> E27. The block was scheduling-only, not a code or experiment failure.

---

## E27 — Controlled mixed-precision FFN pilot (measured)

**Question:** at identical budget, does keeping the 17 measured-sensitive FFN
layers FP32 while quantizing the other 79 improve dev-clean WER over per-tensor
FFN-only QAT?

**Why:** E25 selected the layers from a one-layer screen; E26 implemented the
policy and validated the pipeline. The controlled pilot is the first actual
QAT comparison. The decision rule was pre-registered: promote only if mixed
precision is not worse than the control on the same dev subset.

**What:** job `12772` on `jiit-gpu01`, commit `0431519`, A100-SXM4-80GB,
torch 2.11.0+cu126 / transformers 4.57.6. Both arms:
2,000 `train.100` utterances, seed 42, 500 optimizer steps, batch 4 × grad-accum
4, lr 2e-5, warmup 50, fp16, no gradient checkpointing, no mid-run checkpoint
files. Dev evaluation at steps 250 and 500 on the same fixed **128**
utterances; the `DevWERCallback` kept the best state and restored it before the
final evaluation and checkpoint.

- Control: per-tensor FFN-only, 96 BitLinear, 0 excluded layers.
- Treatment: mixed FFN, 79 BitLinear + **17 FP32** FFN layers, 0 other changes.

The effective configs were generated by `cluster/qat_ffn_pilot.pbs`; the only
difference between arms is the layer policy.

**Did it work? Yes — the mixed pilot wins.**

| Arm | Dev-128 WER | CER | Best step | Final step | Restored best | Artifact (measured) |
|---|---:|---:|---:|---:|---|---:|
| FFN-only control (96 BitLinear) | **0.2303** | 0.0684 | 500 | 500 | True | **813,346,080 B** |
| Mixed FFN (79 BitLinear + 17 FP32) | **0.0900** | 0.0284 | 500 | 500 | True | **1,089,643,604 B** |

- Mixed minus control: **−0.1404 WER (−14.04 pp)** at the same step.
- Same 2,000 training IDs and same 128 evaluation IDs (verified byte-for-byte
  in the JSONs); same seed, batch size, gradient accumulation, LR, warmup, and
  step budget.
- Save/load: both `save_load_verified=true`, argmax agreement **1.000**;
  max |Δ logit| 0.0553 (control) / 0.0781 (mixed), within the pinned 1e-1
  tolerance. No failed evaluations or warnings beyond the known CUDA/ALSA
  environment messages.
- Packed-artifact reload: both passed with **max |Δ logit| 0.0, argmax 1.0,
  decoded 2/2** (`results/packed_verify_ffn_{control,mixed}_pilot.json`).
- Effective bits: control 1.0000 / quantized weight and 10.9657 / model
  parameter; mixed 1.0000 and 14.6907. FP32 is 2.374 GB; the mixed artifact is
  **2.18× smaller** than FP32, while the control is 2.92× smaller.
- Configs: `configs/cluster_effective_ffn_control_pilot.yaml` and
  `..._mixed_pilot.yaml` (generated by the PBS script); base configs
  `configs/qat_ffn.yaml` and `configs/qat_ffn_mixed.yaml`.
- Checkpoints: `checkpoints/qat_ffn_control_pilot`, `checkpoints/qat_ffn_mixed_pilot`.
- Results: `results/qat_ffn_control_pilot.json`,
  `results/qat_ffn_mixed_pilot.json`; size reports
  `results/qat_ffn_{control,mixed}_pilot_size_report.json`.

**Caveats (important):**

- This is **128 dev utterances, 2,000 training utterances, 500 steps**, not the
  full 256-dev / 10k / 1,875-step protocol. The pilot WER is not comparable to
  the historical 256-dev or full-test numbers.
- Both arms selected the final step as best; the callback restored it, but there
  was no earlier best checkpoint to demonstrate early-stop selection.
- The mixed model is **276.3 MB larger** than the control (1.0896 vs 0.8133 GB)
  because 17 FFN layers stay FP32. The pilot measures a trade-off, not a strict
  dominance: mixed is much more accurate, control is smaller.
- A pilot win is **not** a full-test win. No new full-test WER is claimed.

**Decision:** promote to the **full controlled run** (10,000 utterances,
1,875 steps, 256-dev selection, then test-256/full-test only after selection).
The pilot clears the pre-registered bar (mixed dev WER ≤ control and 2.18×
smaller than FP32). Keep both arms and the same seed/protocol; do not tune the
exclusion list after seeing the pilot. If the full run does not reproduce the
gain, the next diagnostic is attention-layer sensitivity, not arbitrary
hyperparameter tuning.

**What worked, and why:** the per-layer screen selected the right kind of
layers (`ffn_in` dominated), and keeping 17 of them FP32 removed the
quantization damage that the control accumulates. The artifact reload check
proves the gain is not a checkpoint-loading artifact.

---

## E28 — Full-run hardening and PBS preflight

**Question:** can the 10k/1,875-step control and mixed arms be run reproducibly,
resumed after interruption, and selected from the full 256-utterance dev set
without overwriting any existing result?

**Why:** the pilot used 500 steps and 128 dev utterances. A full run is long
enough to be interrupted, and the prior `DevWERCallback` would have skipped the
final 1,875th step (not on the 500-step cadence) and lost its best state on a
Trainer restart. The node was also fully allocated earlier; submission needed a
real PBS check, not an assumption from a free GPU.

**What:**

- `DevWERCallback` now evaluates the final state at `on_train_end` (even when the
  final step is not on the cadence), persists its history/best state atomically
  to `dev_best.pt`, and reloads it across a resume.
- `find_latest_checkpoint` selects the highest numeric `checkpoint-<step>` with
  a `trainer_state.json`; `train_qat.py --resume auto` uses it. Output and
  checkpoint directories are guard-railed against silent overwrite.
- The full job uses `save_strategy=steps`, `save_steps=250`,
  `save_total_limit=1`, full 256-dev selection, and unique `*_full` outputs.
- `scripts/check_cluster_resources.py` is a read-only preflight (PBS CPUs,
  GPUs, host memory, disk, duplicate jobs, existing outputs).
- `cluster/qat_ffn_full.pbs` runs both arms sequentially, skips completed arms,
  resumes partial arms, and packs/verifies both artifacts.
- 13 new tests (callbacks, resume, preflight); **130 total** pass.
- A CPU smoke of the updated mixed training path was started to validate the
  result/resume plumbing (pipeline check, not accuracy).

**Did it work?** **The hardening and preflight worked.** The preflight initially
blocked (96/96 CPUs assigned) and later reported ready with **2 free CPUs,
8 GPUs with ≥25 GB free, 1.75 TB free host RAM, and no duplicate jobs**. The
full job was not submitted in that window; no full result exists. The 17-layer
exclusion list and training budget were not changed.

**What is not claimed:** no full-run WER, no full-test WER, and no change to the
historical results. The pilot remains a pilot.

**Next action:** submit `cluster/qat_ffn_full.pbs` exactly once when the
preflight is ready; preserve completed arms on interruption.

---

## E29 — Full mixed-precision FFN run and final test

**Question:** does the pilot's mixed-precision win survive the full 10k/1,875-step
protocol with full 256-dev selection?

**Why:** the pilot used 500 steps and 128 dev utterances. A full comparison is
required before any test-set claim. The 17-layer FP32 exclusion list was fixed
before the pilot and was not changed for this run.

**What:** job `12848`, A100, commit `661d4f2`, 1 CPU (GPU-bound), 10,000
`train.100` utterances, 3 epochs / **1,875 steps**, seed 42, batch 4 × accum 4,
lr 2e-5, fp16, full **256**-utterance dev evaluation at steps 500/1000/1500 and
the final 1,875 state. Best state restored before final evaluation. Then job
`12899` evaluated both selected finalists on test-256 (with benchmark) and full
test-clean 2620 (accuracy-only), writing to new `results/full_arms_*` directories.

**Did it work? Yes. The mixed arm wins the full comparison.**

| Arm | Dev-256 WER | Test-256 WER | Full test WER | Artifact |
|---|---:|---:|---:|---:|
| FFN-only control (96 BitLinear) | 0.1163 | 0.1124 | **0.1132** | **813,346,080 B** |
| Mixed FFN (79 BitLinear + fixed 17 FP32) | **0.0527** | **0.0516** | **0.0546** | **1,089,643,604 B** |

- Full-test delta: **−5.86 pp** (control 11.32% → mixed 5.46%); relative WER
  reduction **51.8%**.
- Artifact: mixed is **2.18× smaller than FP32** (2.374/1.090); control is
  2.92× smaller. The mixed arm is **276.3 MB larger** than the control but
  substantially more accurate.
- Selected checkpoint: step **1,875** for both; `restored_best=true`; the final
  state was also the best. The 1,500 dev WER was 0.1180 (control) and 0.0532
  (mixed); the final 1,875 state improved both.
- Save/load: control `true`, argmax 1.000; mixed `true`, argmax 0.9922 (above
  the 0.99 criterion). Packed-artifact reload: both **max |Δ logit| 0.0, argmax
  1.0, decoded 2/2**.
- Effective bits: control 1.0000/quantized weight, 10.9657/all parameters;
  mixed 1.0000 and 14.6907.
- Test-256 benchmark: control RTF 0.0097, p50 0.066 s, VRAM 5.98 GB; mixed RTF
  0.0102, p50 0.071 s, VRAM 6.00 GB. The mixed arm is ~5% slower, not faster;
  storage compression is not inference acceleration.
- Training: control 3,768 s; mixed 3,729 s. Peak GPU allocated/reserved 32.7/38.1
  GB and 32.4/37.9 GB; peak host RSS 22.6/21.9 GB. One A100, one CPU.
- Sources: `results/qat_ffn_{control,mixed}_full.json`,
  `results/qat_ffn_{control,mixed}_full_size_report.json`,
  `results/full_arms_test_n256/`, `results/full_arms_test_n2620/`,
  `results/packed_verify_qat_ffn_{control,mixed}_full.json`.

**Honest reading:** the mixed arm is a **new Pareto point** (5.46% at 1.090 GB),
not a new absolute-WER winner. Attention-only remains the accuracy leader
(4.49% at 1.983 GB); the control remains the smallest FFN model (11.32% at
0.813 GB). The mixed arm is the best 2.18×-smaller-than-FP32 trade-off. Test
evaluation was run once after selection; no test tuning was performed. The
greedy CTC / no-LM / fixed-subset limitations still apply.

**Next direction:** the combined attention+FFN arm remains worse than
FFN-only, so the next controlled diagnostic is attention-layer sensitivity /
mixed precision, not another arbitrary KD sweep. Two-bit/INT8 and LM decoding
remain separate experiments.

---

## E30 — Attention sensitivity screen prepared (blocked)

**Question:** which individual attention projections are sensitive to isolated
1-bit quantization, so a future mixed-attention policy can be chosen from data?

**Why:** the full mixed FFN is 5.46% at 1.090 GB, but its attention is entirely
FP32. Attention-only QAT (all attention 1-bit, FFN FP32) is 4.49% at 1.983 GB;
a partial attention quantization could reduce the mixed artifact further. The
existing FFN screen showed that per-layer sensitivity is measurable and useful.

**What:** reused `scripts/screen_layer_sensitivity.py` with
`configs/qat_attn.yaml` (96 attention layers, FP32 reference, 32 fixed dev
utterances, seed 42, one layer at a time, no QAT, no test-clean). Extended the
screen to record weight reconstruction error, quantization configuration,
preliminary/test-set flags, and prepared
`cluster/screen_attention_sensitivity.pbs` with output
`results/layer_sensitivity_attention_v1.json`.

**Did it work?** **Preparation and tests: yes. The screen: not run.** The PBS
preflight reports `jiit-gpu01 state=job-busy`, **96/96 CPUs assigned**, 8 free
GPUs, no duplicate job, so a 1-CPU screen job would queue. Per the resource rule
I did not submit it. No attention layer has been measured; no policy is selected;
no pilot was launched. The existing 17-layer FFN exclusion list and v1.6.0
results are unchanged.

**Candidate policy templates (hypotheses only, pending the screen):**

- **A — category-conservative:** quantize the least-sensitive attention
  category (24 layers), keep the other attention categories FP32 and the 17 FFN
  FP. If the screen selects one category, the expected artifact is ~0.99 GB
  (saves ~97.6 MB).
- **B — sensitive-preserving:** quantize all attention except the top-sensitive
  layers (e.g. keep 24–48 FP32), keep the 17 FFN FP. Size would be ~0.80–0.90 GB,
  but the attention+FFN interaction is the known risk (the all-attention+FFN arm
  is 20.50%). Exact layers and any WER claim wait for the screen/pilot.

**Next action:** when at least one PBS CPU frees, run
`qsub cluster/screen_attention_sensitivity.pbs` once; analyze
`results/layer_sensitivity_attention_v1.json`; then propose one attention
policy and run the comparable 2k/500 pilot against the mixed FFN pilot. No full
QAT until the pilot is reviewed.

---

## E31 — Preliminary attention sensitivity screen and policies

**Question:** which attention projections are sensitive to isolated 1-bit
quantization, and can a mixed-attention policy reduce the 1.090 GB mixed FFN
artifact without losing its accuracy?

**Why:** the v1.6.0 mixed FFN keeps all attention FP32. The attention-only QAT
(4.49% at 1.983 GB) shows attention can be quantized with QAT, but all-at-once
attention+FFN is 20.50%, so layer selection matters.

**What:** reused `scripts/screen_layer_sensitivity.py` with
`configs/qat_attn.yaml` on CPU (PBS had 0 free CPUs), 16 fixed dev utterances,
seed 42, one of 96 attention layers at a time, FP32 reference, no QAT, no
test-clean. Extended it with weight reconstruction error and preliminary/test
flags. Then generated policies with `scripts/make_attention_mixed_config.py`.

**Did it work? Yes, as a preliminary screen.** FP32 reference WER **0.0256**
(CER 0.0059) on 16 dev utterances.

| Category | mean ΔWER | max ΔWER | mean rel-L2 | mean reconstruction |
|---|---:|---:|---:|---:|
| attention_q | +0.0064 | +0.0160 | 0.0528 | 0.817 |
| attention_k | +0.0069 | +0.0160 | 0.0617 | 0.834 |
| attention_v | +0.0056 | +0.0128 | 0.0608 | 0.753 |
| **attention_output** | **+0.0047** | +0.0128 | **0.0527** | **0.685** |

Most WER-sensitive single layers: 9.k, 17.q, 17.k (+0.0160); 5.v, 9.q, 10.q/k/v/out,
11.k, 16.k, 19.k (+0.0128). Highest logit perturbation: 18.q/k, 16.v, 18.v/out,
23.v/q/k/out, 19.k (rel-L2 0.09–0.16). These are preliminary 16-utterance
rankings, not QAT guarantees.

**Policies generated (no WER prediction):**

- **A — attention_output category**: quantize 24 `attention_output` layers; keep
  q/k/v and the 17 FFN exclusions FP32. Estimated 0.9921 GB (saves ~97.6 MB).
  Least-sensitive category on all three screen metrics; conservative choice.
- **B — sensitive-24**: keep the top-24 attention layers by relative L2 (mostly
  late layers 18/16/23/19/22), quantize the other 72; keep the 17 FFN
  exclusions. Estimated 0.7971 GB. Aggressive; the top WER-sensitive mid layers
  (9/10/17) are not all kept, and attention+FFN interaction is the known risk.

Configs: `configs/attention_v1_cpu16_category.yaml`,
`configs/attention_v1_cpu16_sensitive24.yaml`; metadata:
`results/attention_v1_cpu16_*.json`.

**Pilot:** the job `cluster/qat_attention_mixed_pilot.pbs` is prepared (training,
packing, and packed-artifact reload verification) for the same
2k/500/seed-42/dev-128 budget as the mixed FFN pilot (primary reference
0.0900 dev-128, 1.0896 GB). It was **not submitted**: 0 free PBS CPUs (8 GPUs
free). No attention QAT or WER result exists; the 17 FFN list and v1.6.0
results are untouched. The audit re-checked the GPU queue on the same day:
0/96 CPUs free, 8 GPUs free; `workq` has no GPUs, so the 1-CPU/1-GPU pilot is
still blocked. The pilot PBS now also packs and reloads the artifact; 130 tests pass.

**Next action:** when a 1-CPU/1-GPU slot is available, run the conservative
policy first:

```bash
CONFIG=configs/attention_v1_cpu16_category.yaml POLICY_ID=attention_v1_cpu16_category qsub cluster/qat_attention_mixed_pilot.pbs
```

Promote to full only if the pilot improves the dev accuracy/compression
trade-off; do not tune test.

---

## E32 — Both attention mixed-precision pilots (A/B), no promotion

**Question:** does quantizing attention on top of the established mixed FFN
policy improve the accuracy/compression trade-off at the comparable pilot
budget?

**What:** ran Strategy A (`attention_output` quantized) and Strategy B
(72 attention projections quantized; 24 sensitive attention layers FP32) with
the fixed 17 FFN exclusions, 2,000 `train.100` utterances, 500 steps, seed 42,
dev-128, fp16, A100-SXM4-80GB, best-dev checkpoint, packed artifact, and
packed reload verification. Test-clean was never used.

The first submission (jobs 12918/12919) failed before training for two
deterministic job-script reasons: the effective config's `extends` resolved to
`configs/configs/...`, and `qsub` did not pass `CONFIG`/`POLICY_ID`, so both
jobs ran A. No training occurred. After fixing both and adding regression
tests, jobs **12920 (A)** and **12921 (B)** completed successfully.

| Arm | WER | CER | Artifact bytes | ΔWER vs mixed | Size vs mixed | Best step | Train runtime | Peak GPU alloc | Reload |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Mixed FFN (historical) | 0.0900 | 0.0284 | 1,089,643,604 | — | — | 500 | N/A | N/A | pass 0.0/1.0 |
| A | 0.1079 | 0.0330 | 992,129,260 | +1.79 pp | −8.95% | 500 | 1,111.8 s | 30.85 GB | pass 0.0/1.0 |
| B | 0.1792 | 0.0617 | 797,100,884 | +8.92 pp | −26.85% | 500 | 839.4 s | 31.04 GB | pass 0.0/1.0 |

**Did it work? Both pilots ran; neither is promotable.** A is the better
attention strategy (B costs 7.13 pp more WER for 19.7% less size), but A still
costs +1.79 pp WER for only 8.95% size reduction versus mixed FFN. B costs
+8.92 pp for 26.85%. The mixed FFN model remains the best measured
accuracy/compression point. Per the established promotion rule, neither
candidate advances to the full 10k/1,875 run, and no test-256/test-clean
evaluation was performed.

**Artifacts:** `results/attention_mixed_strategy_{A,B}_pilot.json`,
`..._size_report.json`, `packed_verify_attention_mixed_strategy_{A,B}_pilot.json`;
comparison: `results/attention_pilots_comparison.json`. Failed logs:
`qat_attn_mixed_pilot.o12918`, `o12919`. **131 tests pass.**

**Next:** do not spend a full run on this 1-bit attention/FFN interaction.
Test a different quantization method (2-bit attention/FFN, or a properly
normalized KD loss), using the same pilot gate and fixed FFN list.

---

## E33 — Genuine 2-bit quantizer and pilot (gate passed)

**Question:** can a real 2-bit weight codebook improve the accuracy/compression
trade-off over the 1-bit mixed FFN at the same 79 FFN layers and fixed 17 FP32
exclusions?

**Implementation:** added a symmetric mid-rise 2-bit quantizer with explicit
signed levels `{-1.5,-0.5,+0.5,+1.5}*alpha`, codes 0..3 (four per uint8),
saturating clipping beyond ±2a, zero-scale safety, FP32 masters, STE gradients,
and exact packed serialization/reload. `bits` is configurable; 1-bit behavior
and historical artifacts are unchanged. Tests cover levels, boundaries,
reconstruction, shapes, zero scales, gradients, packing, state-dict and packed
artifact reload, checkpoint bit-width mismatch, and config isolation. **145
tests pass.**

**Config:** `configs/qat_ffn_mixed_2bit.yaml` differs from
`qat_ffn_mixed.yaml` only by `quantization.bits: 2`; the 17 FFN exclusions,
layers, data, seed, optimizer, LR, batch/accum, pilot/full budgets, and eval
protocol are identical.

**Pilot (job 12923, A100-SXM4-80GB):** 2,000 train.100, 500 steps, seed 42,
dev-128, best-dev step 500. **WER 0.0299 / CER 0.0093**; dev history 0.0328 at
250, 0.0299 at 500. Artifact **1,131,062,436 B**, payload 82,837,504 B,
**2.0000 effective bits/quantized weight**, 79 BitLinear / 17 FP32 exclusions.
Packed reload passed: max |Δlogit| 0.0, argmax 1.0, 2/2 decoded. GPU peak
30.81 GB; train runtime 1,274 s; eval RTF 0.00641. Mixed 1-bit reference:
0.0900 / 0.0284 at 1,089,643,604 B. The 2-bit pilot gains **6.01 pp WER for
+3.80% size** and **passes the pilot gate.**

**Full run:** `cluster/qat_ffn_2bit_full.pbs` is prepared for 10,000
utterances / 1,875 steps / 256-dev selection / fixed 17 exclusions; the
one-shot watcher `scripts/wait_for_ffn_2bit_full.sh` will submit it and the
final test-256/full-test job when a 1-CPU/1-GPU slot is available. At the time
of this entry the node had 0 free CPUs. **No full or test result is claimed.**

**Next:** full 2-bit run, then test-256 and full test-clean once. Do not tune
on test.

---

## E34 — 2-bit full run and final evaluation (promoted)

**Question:** does the 2-bit pilot gain survive the full 10k/1,875-step protocol
and hold on test-clean?

**What:** job 12932, `configs/qat_ffn_mixed_2bit.yaml` (only `bits: 2` differs
from the mixed FFN baseline), 10,000 train.100, 3 epochs / 1,875 steps, seed 42,
256-dev selection, fixed 17 FP32 FFN exclusions, A100-SXM4-80GB. The selected
best-dev state was restored and packed; job 12935 evaluated test-256 and full
test-clean once. Test was never used for selection or tuning.

| Split | WER | CER | Artifact bytes |
|---|---:|---:|---:|
| Dev-256 (selected step 1500) | **0.0244** | **0.0067** | 1,131,062,436 |
| Test-256 | **0.0245** | **0.0071** | 1,131,062,436 |
| Full test-clean (2620) | **0.0258** | **0.0073** | 1,131,062,436 |

**Integrity:** 79 2-bit BitLinear layers + 17 FP32 exclusions; packed payload
82,837,504 B; **2.0000 effective bits/quantized weight**; packed reload max
|Δlogit| 0.0, argmax 1.0, 2/2 decoded. Train runtime 2,961.9 s; peak allocated
32.43 GB (reserved 38.16 GB); test-256 RTF 0.01288, p50 0.088 s.

**Promotion:** PASS. Against the mixed 1-bit FFN (5.46% full test at
1,089,643,604 B), 2-bit improves full-test WER by **2.88 pp** for +3.8% size.
Against FP32 (1.93% at 2.374 GB), it is **+0.65 pp WER at 47.6% smaller size**.
The 2-bit model is the new best compressed point. Packing is storage-only; the
runtime expands codes to FP weights, so this is not a compute acceleration.

**Next:** test 2-bit attention on top of this 2-bit FFN (fixed 17 exclusions),
using the same pilot gate, to target <1.0 GB without sacrificing the new
accuracy level.

---

## E35 — 2-bit attention on 2-bit FFN: sensitivity and A/B pilots

**Question:** can selected attention projections be quantized to 2-bit on top of
the promoted 2-bit FFN model, reaching <1.0 GB while staying near the 2.58%
full-test baseline?

**Screen:** the existing one-layer FP32 screen was not appropriate because the
base model already has 2-bit FFN weights. Added
`scripts/screen_attention_2bit_on_2bit_ffn.py`, which loads the selected 2-bit
FFN full checkpoint, keeps its FFN/exclusions fixed, and perturbs exactly one
attention projection to 2-bit. Fixed dev-16, seed 42, no test. Base 2-bit FFN:
3.19% WER / 0.70% CER; FP32 reference 2.56% / 0.59%. All 96 layers screened.
`attention_k` had the lowest mean degradation (+0.09 pp); the most sensitive
projections were in layers 11, 14, 16, and 17.

**Policies (from the measured ranking):** A = 36 least-sensitive attention
projections 2-bit, 60 FP32; B = 72 least-sensitive, 24 most-sensitive FP32. Both
use `qat.init_checkpoint=checkpoints/qat_ffn_mixed_2bit_full`, keep 79 FFN
2-bit and 17 FP32 FFN exclusions, and change only attention precision.

**Pilots (A100, jobs 13155/13156):** 2k/500/seed 42/dev-128.

| Arm | WER | CER | Artifact | ΔWER vs baseline | Size vs baseline | Replaced/excluded | Best step | Reload |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 2-bit FFN baseline (dev-128) | 0.0243 | 0.0071 | 1,131,062,436 | — | — | 79 / 17 | 1500 | pass |
| A | 0.0299 | 0.0088 | **989,509,572** | +0.56 pp | −12.52% | 115 / 77 | 500 | pass 0.0/1.0 |
| B | 0.0448 | 0.0139 | **847,956,932** | +2.05 pp | −25.03% | 151 / 41 | 250 | pass 0.0/1.0 |

**Gate:** A is the only viable candidate (<1.0 GB, +0.56 pp dev). B is rejected.
The 2-bit FFN baseline remains the measured winner. No full run or test
evaluation was launched; a full A run requires explicit approval. Test data was
never used for selection.

---

## E36 — Strategy A full run and final test evaluation

**Question:** does the 36-projection conservative attention policy retain
near-baseline accuracy at a <1.0 GB artifact when run at full budget?

**What:** initialized from `checkpoints/qat_ffn_mixed_2bit_full`; config
`configs/cluster_effective_attn_2bit_on_2bitffn_A_full.yaml`; 36 attention
projections 2-bit, 60 attention FP32, all 79 FFN 2-bit, fixed 17 FP32 FFN
exclusions. 10,000 train.100, 1,875 steps, seed 42, 256-dev selection, A100.
Best-dev step **1,000**, restored before test. Test-256 and full test-clean were
each run once after selection.

| Split | WER | CER | Artifact |
|---|---:|---:|---:|
| Dev-256 | 0.0273 | 0.0077 | 989,509,572 B |
| Test-256 | **0.0269** | **0.0074** | 989,509,572 B |
| Full test-clean (2620) | **0.0274** | **0.0076** | 989,509,572 B |

**Integrity:** 115 BitLinear layers (79 FFN + 36 attention); 77 FP32 exclusions
(17 FFN + 60 attention); packed reload max |Δlogit| 0.0, argmax 1.0. Training
3,909.3 s; peak allocated 32.59 GB; test-256 RTF 0.00808, p50 0.054 s.

**Gate:** A is **0.16 pp worse** than the 2-bit FFN full baseline on full
test-clean (2.74% vs 2.58%) while being **12.52% smaller** (989.5 MB vs
1,131.1 MB). It is a valid sub-1.0 GB trade-off. The 2-bit FFN remains the
absolute-accuracy winner. No test tuning; no B run.

---

## E37 — Policy C (category-balanced 34-layer attention) pilot

**Question:** does a category-balanced policy derived from the existing screen
(24 `attention_k` + the 10 least-sensitive `attention_output`, keeping 62
attention projections FP32) improve on Strategy A's 36-projection policy at a
similar artifact size?

**What:** config `configs/attn_2bit_C.yaml`, layer selection recorded in
`results/attn_2bit_C_policy.json`; initialized from
`checkpoints/qat_ffn_mixed_2bit_full`; all 79 FFN layers 2-bit with the fixed 17
FFN FP32 exclusions; 2,000 train.100 utterances, 500 steps, seed 42, batch 4 ×
accum 4, lr 2e-5, dev-128, A100-SXM4-80GB. Dev-only.

**Did it work?** No. Dev-128 **3.77% WER / 1.09% CER**, packed artifact
**997,373,612 B**, best step 500. A's pilot measured **2.99% / 0.88%** at
**989,509,572 B**, so C is **0.78 pp worse and 7.9 MB larger** — strictly
dominated. C is still 1.34 pp worse than the 2-bit FFN baseline (2.43%) for
11.8% smaller size.

**If not, why:** the category-level screen mean did not transfer to this
specific 34-layer set; replacing A's layer-wise selection with 10 low-sensitivity
output projections plus all K projections lost more accuracy than the four-module
saving recovered. This is a measured outcome; the mechanism is not isolated by
this pilot.

**What we did instead:** retained A (989,509,572 B, 2.74% full test-clean) as
the sub-1.0 GB model. No C full run and no test evaluation were launched.

**Integrity:** 113 BitLinear layers (79 FFN + 34 attention), 79 FP32 exclusions
(17 FFN + 62 attention); packed reload max |Δlogit| 0.0, argmax 1.0; peak
allocated 30.95 GB; training 843.3 s; eval RTF 0.00502.

---

## E38 — Per-output-channel scaling on Strategy A

**Question:** can per-output-channel scales improve Strategy A's dev accuracy
while keeping the packed artifact below 1.0 GB, with no other variable changed?

**Audit first:** A uses one FP32 `alpha = mean(|W|)` per 2-bit matrix (115
scalars, 460 B). The 2-bit codebook is mid-rise `{-1.5,-0.5,+0.5,+1.5}*alpha`,
with `code=clamp(floor(W/alpha)+2,0,3)` and saturation beyond ±2a. Four codes
occupy one byte; scales and all non-quantized FP parameters are included in the
measured artifact. Per-channel scales were already implemented and tested; A
had never used them. The A checkpoint audit showed pilot step 500 = 2.986%/0.877%
(dev-128), full step 1000 = 2.730%/0.767% (dev-256), and final step 1875 =
2.807%/0.760% (dev-256); all three pack to 989,509,572 B and reload exactly. The
final state was packed to a new artifact for this audit.

**Weight screen:** across all 115 quantized A matrices, per-channel reduced the
mean relative 2-bit reconstruction error by **4.92%** (median 3.30%); by group,
5.73% attention and 4.54% FFN. This is below the historical 10% reconstruction
gate, so the pilot was a test of WER, not an assumed win.

**What:** `configs/attn_2bit_A_per_channel.yaml` changes only
`quantization.scale` from `per_tensor_mean_abs` to
`per_output_channel_mean_abs`; all A layer selections, exclusions, initialization,
2,000-utterance train.100 subset, 500 steps, seed 42, batch 4 × accum 4, lr 2e-5,
dev-128, and best-dev selection were unchanged. A100-SXM4-80GB, job 13471.

**Did it work?** Marginally. Dev-128 **2.9115% WER / 0.8629% CER** versus A's
**2.9862% / 0.8769%** — **0.0747 pp** better WER and 0.0140 pp better CER.
Packed artifact **990,398,520 B** (+888,948 B, still 9.60 MB below 1.0 GB);
best step 500; peak allocated 30.94 GB; training 1,063.6 s; RTF 0.00500. Packed
reload exact (max |Δlogit| 0.0, argmax 1.0, 2/2 decoded); 222,208 FP32 scales
(888,832 B).

**Dev-256 confirmation:** re-evaluated the same two checkpoints on the full
seed-42 dev-256 slice (first 128 = selection slice, last 128 = fresh). A =
**2.8835% WER / 0.7923% CER** (150/5,202 errors); per-channel = **2.8066% /
0.7778%** (146/5,202), Δ **0.0769 pp**. The fresh-half delta was 0.0793 pp.
A paired utterance bootstrap (10,000 resamples, seed 42) gave a 95% interval of
**−0.113 to +0.260 pp**, p(Δ≤0)=0.235. This is not a statistically reliable
improvement. Source: `results/per_channel_confirm_dev256/`.

**Decision:** not promoted. The 4-word difference on 5,202 dev words is too
small to displace A, despite the positive direction and sub-1 GB artifact. A
remains selected; no full run and no test evaluation were launched.

**Tests:** **150 pass**, including a single-variable config regression and a
2-bit per-channel packed-artifact round trip.

---

## E39 — Error analysis and CTC decoding audit (A, dev-256)

**Question:** where does Strategy A's remaining WER come from, and can a
different CTC decoder improve it without changing the model artifact?

**What:** evaluated the selected A full checkpoint on the pinned dev-256
subset (seed 42) with one forward pass per utterance, then compared greedy,
blank-penalized greedy, and prefix beam search on the same logits. Added
`prefix_beam_search`/`greedy_decode` in `src/onebit_asr/decoding/decode.py`,
unit tests, and `scripts/analyze_ctc_decoding.py`. No test data, no training.

**Error findings:** 142 word errors: 114 substitutions (80.3%), 17 deletions
(12.0%), 11 insertions (7.7%). 169/256 utterances were perfect; the top 20
utterances contain 38.7% of errors. Reference length <10 words has 8.68% WER
(29/334 words; 29/142 errors), versus 2.05–2.64% for longer length bins.
Duration <3.65 s has 6.51% WER. Mean blank fraction is 57.8% and correlates
with per-utterance WER at r=+0.24 (forced-alignment r=+0.26); this is
association, not causation. Confusions are dominated by rare names, function
words, and spelling variants (`this`→`the`, `in`→`and`, `jean`→`jeahn`,
`bordeaux`→`bordeau`, `coloured`, `centre`).

**Decoder results:**

| Decoder | WER | CER | Errors | Mean decode latency |
|---|---:|---:|---:|---:|
| Greedy | **2.7297%** | **0.7706%** | 142 | 1.04 ms |
| Greedy blank 0.5 | 2.7105% | 0.7634% | 141 | 0.94 ms |
| Beam 10 | 2.8066% | 0.7742% | 146 | 234.5 ms |
| Beam 50 | 2.8066% | 0.7742% | 146 | 1,330 ms |

**Did it work?** No. The blank penalty saves one word error (0.019 pp; paired
bootstrap 95% CI −0.117..+0.161 pp, p=0.46). Beam search is four errors worse
(CI −0.185..0.000 pp) and is about 225–1,280× slower per utterance. Artifact remains
989,509,572 B. Forward RTF 0.01065; peak GPU 3.14 GB.

**Integrity:** an initial audit run double-applied CTC collapsing in the
tokenizer (`group_tokens=True`), deleting doubled letters. That result was
discarded. The final run uses `group_tokens=False` and aborts unless greedy
reproduces the pinned 0.027297193387158785 WER.

**Decision:** keep greedy decoding; no decoder is promoted. No compatible LM
was installed or tested.

**Recommended next:** short-utterance oversampling fine-tune of A, based on
the 8.68% WER on <10-word references. Training composition would be the only
changed variable; quantization, initialization, seed, optimizer/LR, dev
protocol, and greedy decoding stay fixed. **Not launched; requires approval.**

**Tests:** **155 pass**, including beam-search/blank-penalty unit tests and an
exhaustive small-vocabulary beam check.

---

## E40 — Short-utterance oversampling pilot (rejected)

**Approval scope:** one 500-step dev-only fine-tune; no full run; no test.

**Preflight:** A full checkpoint SHA-256
`fc9fb3dd3521809fe2d90b7150167f6a403dd72f3f69429142bea80e74b64358`
matches the manifest; selected state step 1000. Policy unchanged: 36 attention
2-bit, 60 attention FP32, 79 FFN 2-bit, 17 FFN FP32 exclusions, per-tensor 2-bit
scales. Init checkpoint is A full, not the FP32 base.

**Length audit:** train.100 = 3.55% short (<10 words) / 0.719% short words;
original 10k = 3.65% / 0.749%; dev-256 = 22.66% / 6.42% words and 20.42% of
errors. Short utterances are therefore not underrepresented by utterance count
versus train.100, but are underrepresented in word exposure versus dev. The
pilot plan uses 500 short + 1,500 long from the original 10k (25% short,
6.14% short words), weights 6.85× short / 0.778× long, 365 unique short rows
and 135 repeats. No dev overlap; test not read.

**Run:** job 13558, A100-SXM4-80GB, 500 steps, seed 42, batch 4 × accum 4,
lr 2e-5, dev-256 selection. Best step 500. Artifact 989,509,572 B; packed
reload exact (0.0 / 1.0); train 849.9 s; peak allocated 30.72 GB; eval RTF
0.00512.

| Metric | A | Pilot | Δ |
|---|---:|---:|---:|
| Dev WER | **2.7297%** | 2.7682% | +0.0384 pp |
| Dev CER | 0.7706% | 0.7598% | −0.0108 pp |
| Substitutions | 114 | 113 | −1 |
| Deletions | 17 | 16 | −1 |
| Insertions | 11 | 15 | +4 |
| Word errors | 142 | 144 | +2 |

Short slice worsened from 8.68% to 8.98% WER; long slice changed from 2.321% to
2.342% (+0.0205 pp, inside the 0.10 pp regression limit). Overall paired
bootstrap improvement −0.0369 pp, 95% CI −0.273..+0.191 pp, p=0.647. Slice
bootstrap: short −0.292 pp (CI −1.796..+0.857), long −0.021 pp (CI
−0.253..+0.209); negative means pilot worse.

**Decision:** rejected. Primary criterion (≥0.10 pp improvement) fails; short
slice also worsens. A remains selected. No full run or test evaluation.

**Tests:** **157 pass**, including plan composition, policy preservation, and
the 135-repeat sampler check.

---

## E41 — Research freeze, artifact correction, and final benchmark

**Scope:** finalization only; no training, no test evaluation, no quantization
changes.

**Artifact audit finding:** historical packed artifacts omitted `named_buffers()`
(BatchNorm running statistics and positional buffers). They verify only when the
QAT checkpoint supplies those buffers. The historical artifacts and sizes remain
unchanged. A corrected v2 packer includes buffers; v2 artifacts are standalone.

| Model | Historical artifact | Standalone v2 | Checkpoint |
|---|---:|---:|---|
| 2-bit FFN | 1,131,062,436 B | 1,131,269,460 B | `87005f36…42befdb` |
| Strategy A | 989,509,572 B | 989,716,588 B | `fc9fb3dd…b64358` |

**Controlled dev-256 benchmark** (A100-SXM4-80GB, seed 42, greedy, one process per
arm; full test WER historical only):

| Model | Dev WER | Dev CER | Full test WER | Load | Peak host | Peak GPU | Forward | E2E |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 2.0185% | 0.4934% | 1.93% | 2.31 s | 1,590 MB | 3.14 GB | 51.25 ms | 52.77 ms |
| 2-bit FFN | 2.4606% | 0.6770% | 2.58% | 7.87 s | 1,659 MB | 1.89 GB | 1,005.12 ms | 1,006.68 ms |
| Strategy A | 2.7297% | 0.7706% | 2.74% | 7.61 s | 1,643 MB | 1.75 GB | 1,126.61 ms | 1,128.18 ms |

Packed runtime expands weights to FP32: **no inference acceleration**. FFN v2
dev WER is one word above its QAT reference (+0.0192 pp); Strategy A matches.

**Audit:** selected checkpoint hashes, config/manifest bits/layers/exclusions,
historical packed reloads, v2 standalone WER guards, and rejected-result
presence all pass (`results/final_audit.json`). No test data used.

**Final selection:** FP32 reference 1.93%; 2-bit FFN accuracy winner 2.58%;
Strategy A compression winner 2.74% and sub-1 GB. Short oversampling, C,
per-channel, and beam decoding remain rejected.

**Tests:** **158 pass** (buffer-inclusive packing test added).

---

## E42 — Live streaming ASR demo and CPU streaming evaluation

**Question:** can the selected packed models power a live browser microphone
interface, and what is the streaming approximation's accuracy/latency?

**Architecture:** browser AudioWorklet (320 ms PCM) → FastAPI WebSocket →
`StreamingSession` → overlapping 2.0 s windows / 0.5 s overlap → greedy CTC →
word merge → stable-prefix events. Full encoder runs per window; this is **not**
stateful streaming. On stop, a full-utterance refinement is returned separately
from `streaming_text`. No training, no test data.

**UI:** responsive dark/light research interface with model selector, device
selection, live AudioWorklet level meter, provisional/finalized transcript,
timer, reset, copy/download, optional reference WER/CER, optional local-only
feedback, and optional offline file check. Screenshot:
`docs/frontend-streaming.png`.

**Real WebSocket validation (CPU, 2.595 s dev utterance):** both FFN and A
returned exact final text; first partial 2.47/2.85 s, finalization 4.44/5.82 s,
processing RTF 2.54/3.22; 9 chunks, 0 dropped. CPU is a functional fallback,
not real-time.

**CPU streaming sweep (4 dev utterances):**

| Model / window | Final WER | Streaming WER | First partial | Avg update | Finalization | RTF |
|---|---:|---:|---:|---:|---:|---:|
| FFN 2.0 s | 3.57% | 25.00% | 2.08 s | 2.43 s | 5.22 s | 2.77 |
| A 2.0 s | 3.57% | 21.43% | 2.67 s | 2.31 s | 5.18 s | 2.92 |
| FFN 320 ms | 3.57% | 117.86% | 4.91 s | 2.04 s | 7.81 s | 11.11 |
| A 320 ms | 3.57% | 150.00% | 4.05 s | 2.19 s | 3.03 s | 9.43 |

The 320 ms window is rejected. Final WER is full-utterance refinement, not a
pure streaming metric. The GPU streaming job was blocked by the account's
four-job GPU limit; no GPU streaming result is claimed. An uppercase/lowercase
normalization bug in the first aggregate was corrected from stored rows; no
invalid WER is retained.

**LFS/repository blocker:** the URL supplied in the latest mission
(`ASR-1-bit-qwen-R2T2-approach`) is a separate Qwen/R2T2 repository. It was not
overwritten. GitHub's free LFS capacity is 1 GB storage/bandwidth, while the two
selected artifacts total ~2.12 GB; no incomplete LFS upload was attempted.

**Tests:** **179 pass**, including audio validation, WebSocket/API, stable-prefix,
model-package, LFS-pattern, and frontend-asset tests.

---

## E43 — Stateful bounded-context streaming (not exact KV-cache)

**Audit:** Wav2Vec2-Conformer self-attention is bidirectional and relative-
positioned; its convolution modules use temporal context. Exact KV-cache
streaming would change trained semantics. The old app re-ran the encoder on
overlapping 2.0 s windows and merged word text heuristically.

**Implemented:** `StatefulStreamingSession` with persistent raw/context buffer,
non-overlapping 1.0 s current segments, 0.8 s left and 0.32 s right context,
one encoder call per current segment, and `IncrementalCTCDecoder` carrying the
previous frame token, blank/repeat state, current word, committed words, and
final flush. Sequence-numbered float32 PCM frames are validated; missing/out-of-
order chunks raise explicit errors. The legacy chunked path remains available.

**Measured (CPU, four dev utterances; GPU streaming blocked by the four-job
limit):**

| Model | Final WER | Partial WER | Stable-prefix WER | Offline WER | First partial | Avg/p95 update | Finalization | RTF | Encoder ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FFN | 3.57% | 28.57% | 32.14% | 3.57% | 2.65 s | 2.27/2.73 s | 2.58 s | 2.81 | 1.85× |
| A | 3.57% | 28.57% | 32.14% | 3.57% | 2.70 s | 2.23/2.45 s | 2.73 s | 2.76 | 1.85× |

Max abs logit difference vs offline: 10.73/8.68; frame argmax agreement
95.5%/96.1%. Exact equivalence is not claimed. Final WER matching offline on
four utterances is not a statistical claim; partial/stable WER is poor. The
direct 2.595 s WebSocket stream returned exact final text on both models; CPU
first partial 3.50/4.35 s, finalization 2.76/3.37 s.

**GPU:** no streaming benchmark was executed because the account's four-job GPU
limit was full. Offline A100 benchmark RTF 0.137/0.153 is not a streaming result.

**Tests:** incremental CTC repeated/blank/delimiter/flush, sequence validation,
state isolation/reset, stateful WebSocket protocol, and existing suite.

---

## E44 — Persistent-state Conformer audit and prototypes (no training)

**Question:** Can the internal Conformer encoder reuse attention/convolution state across chunks exactly, and would a persistent front end improve the streaming path?

**What:** Audited the installed 24-layer, 1024-hidden, 16-head rotary Conformer. Implemented and tested an exact incremental feature encoder with per-layer convolution tails (`IncrementalFeatureEncoder`), a session that reuses those features (`PersistentFeatureStreamingSession`), and a separate causal KV-cache attention prototype. Absolute rotary positions were supplied to bounded windows. No checkpoint was changed and no training was launched.

**Did it work?** Partially. The feature encoder is exact on identical normalized audio: 129/129 frames, 2.98e-6 max feature difference, 0.0 logit difference and 100% frame agreement when the same globally normalized features are fed to the encoder (`results/persistent_feature_encoder.json`). The full persistent-feature session was worse on four dev utterances: 7.14% final WER, 32.14% partial WER, 68.9% frame agreement, RTF 2.98, versus the default 3.57% final and 95.6% frame agreement (`results/persistent_features_eval_cpu.json`). The extra error was a duplicated character. The causal KV prototype matches a causal reference across chunk splits, but it is a different attention semantics and has no full-model WER.

**Why not full encoder state?** Self-attention is bidirectional over the full sequence and the rotary window positions alone do not remove future dependence. The convolution module can be buffered only after its attention input exists. Exact reuse therefore requires a causal/chunkwise attention mask or retraining; online waveform normalization also differs from the offline whole-utterance normalization.

**Decision:** Keep the bounded-context stateful path as the only measured default. Do not promote the feature-only session. No GPU streaming result: the scheduler showed four running GPU jobs (account limit). Exact stateful inference and real-time behavior remain unclaimed.

**Tests:** `tests/test_incremental_features.py` and `tests/test_causal_attention.py`.

---

---

## E45 — GPU streaming measurement (A100, 256 dev utterances)

**Question:** Does the default bounded-context stateful path meet the latency and accuracy targets on the available A100?

**What:** Submitted the saved `cluster/eval_stateful_gpu.pbs` job after the queue limit freed. It ran both selected v2 models with `device=cuda`, 320 ms chunks, 1.0 s current / 0.8 s left / 0.32 s right, 256 dev-clean utterances, and wrote `results/stateful_gpu_256.json`. A separate in-process CUDA WebSocket E2E used the real FastAPI endpoint (`results/stateful_websocket_gpu.json`).

**Did it work?** It ran, but the performance target failed. FFN: final WER 6.19%, partial 12.90%, stable 14.73%, offline 2.46%, first partial 1.32 s, updates 1.31/1.35 s, finalization 1.47 s, RTF 1.39, frame agreement 91.1%. Strategy A: final 4.21%, partial 11.05%, stable 12.76%, offline 2.73%, first partial 1.45 s, updates 1.44/1.48 s, finalization 1.61 s, RTF 1.53, frame agreement 92.9%. Peak GPU allocation 1.894 GB; no dropped chunks. The CUDA WebSocket E2E returned the exact transcript on one utterance, 2 partials, first partial 1.76 s, RTF 1.64, peak 1.21 GB.

**Why not real-time?** The bounded-context encoder still evaluates a 1.96× window per current segment; the model is FP32-expanded packed inference, and the GPU is shared. The four-utterance CPU final-WER match did not generalize: on 256 utterances the bounded path loses 2.5–3.7 pp WER versus offline.

**What we did not do:** No training and no checkpoint changes; exact stateful attention remains unclaimed. We did complete a real Chrome AudioWorklet browser run against the CUDA server (`results/browser_gpu_e2e.json`): first partial 2.51 s, updates 1.25/1.28 s, finalization 1.29 s, RTF 1.30. Chrome's fake microphone loops the 2.6 s WAV, so the repeated transcript is not an accuracy result. The stateful finalizing label was corrected from "full-utterance refinement" to "Finalizing streaming session…".

**Decision:** Keep the bounded path as the measured default, document the failed targets, and retain the exact feature encoder and causal KV prototypes as separate research artifacts.

**Tests:** Existing 183-test suite remains green; new GPU result is a measurement, not a training run.

---

---

## E46 — Streaming root-cause diagnostic and feature-frame alignment fix

**Question:** Where do offline and streaming first diverge, and is normalization, feature extraction, attention, convolution, or the CTC decoder responsible?

**What:** Added `scripts/streaming_diagnostic.py` with forward hooks on the feature extractor, feature projection, rotary positions, positional convolution, all 24 Conformer layers, attention, convolution, final encoder, and CTC head. It compares actual bounded streaming with offline, globally normalized windows, and globally extracted features on identical audio. Added `scripts/streaming_ablation.py` for one-variable context/chunk tests and `scripts/streaming_profile.py` for CUDA component timing. Ran a 32-utterance CUDA diagnostic and a corrected 256-utterance streaming benchmark.

**Did it work?** The first numerical divergence is window-local waveform normalization: max 2.3904, mean 0.1209 on the detailed window. After controlling normalization, feature extraction and projection match offline (0.0007/0.0088 max), but layer-0 attention differs by 4.84 and convolution by 12.97. Final WER on 32 utterances: offline 2.87%, actual 5.74%, globally normalized 5.58%, exact global features 5.90%. The full corrected 256-utterance run is 6.17% FFN / 4.36% A; RTF 1.02/1.23; first partial 0.96/1.16 s.

**Root cause:** bounded bidirectional attention context, not the decoder. Window normalization is the earliest divergence but not the main final-WER cause. Partial/stable WER is inflated by finalization and word holdback: last partial equals final in only 28.1% of the 32-utterance diagnostic.

**Alignment defect:** `feat_frames(offset)` returns a frame count, not an index. The correct absolute index is `offset // 320`. The incorrect index was used for rotary positions and logit slicing. Fixing it changed persistent-feature four-utterance WER from 7.14% to 3.57% and the 32-utterance exact-feature control from 6.54% to 5.90%. It did not materially change the full-set gap (6.19%→6.17% FFN, 4.21%→4.36% A). The fix is justified by the direct feature-index test, not by a WER gain.

**Tests:** `tests/test_streaming_diagnostic.py`, `tests/test_feature_frame_alignment.py`, extended stateful long/silence/variable-chunk tests. No checkpoint was changed; no training.

**Artifacts:** `results/streaming_diagnostic_gpu_fixed.json`, `results/stateful_gpu_256_fixed.json`, `docs/STREAMING_ROOT_CAUSE_REPORT.md`.

---

## E47 — Corrected context ablation and performance profile

**Question:** Does changing current/left/right context or chunk size improve the bounded path, and where is CUDA time spent?

**What:** Ran `cluster/ablation_gpu_fixed_short.pbs` (FFN, 64 dev utterances, one variable at a time, paired bootstrap) and `cluster/profile_gpu_v2.pbs` (CUDA events and torch profiler for one real 1.32 s window). The cached-weight profile and 256-utterance run completed after the queue freed (`cluster/profile_gpu_cache.pbs`, `cluster/eval_stateful_cached.pbs`).

**Did it work?** Partially. The corrected 256-utterance end-to-end numbers are in E46. The 64-utterance FFN ablation completed: baseline 5.76% final, current 1.5 s 4.85% (paired delta −1.00 pp, CI includes zero), right 0.64 s 4.85% (delta −1.05 pp, CI −1.95 to −0.15), left/right removal catastrophic (33.41%/17.88%). The CUDA component profile completed: encoder 0.947 s of a 0.952 s window; feature extraction/CTC/decode negligible. It found 79 host-to-device copies (81.7 ms) and 85.8 ms `aten::copy_` from per-forward packed expansion. An opt-in cached-weight path was implemented and tested bit-identical. The cached profile and full 256-utterance run completed: identical WER/CER, RTF **0.021/0.020**, first-partial compute **0.019/0.017 s**, peak GPU **3.22/3.26 GB**. The audio-timeline first partial is still ~1.02 s because of the 1.0 s current segment. The cache is opt-in, not the default. No unexecuted benchmark is treated as complete.

**Tests:** Full suite and command checks; see final summary.


---

## How to add a new log entry

When you run a new experiment, append:

```markdown
## E23 — <short title>

**Question:** ...
**Why:** ...
**What:** config, data, steps, hardware.
**Did it work?** Yes / No / Partially. Quote the JSON path and the metric.
**If not, why:** the measured or hypothesized cause.
**What we did instead:** ...
**What worked, and why:** ...
```

Then update `RESULTS.md` (via `scripts/summarize_results.py`), `README.md` if the
headline changes, and tag a new version. Never delete a negative result.

---
