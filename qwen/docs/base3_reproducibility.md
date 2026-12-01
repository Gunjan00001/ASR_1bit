# Base-3 reproducibility record

**Date:** 2026-11-01  
**Branch:** `quant-methods`  
**Repository:** `ASR 1bit qwen`

This document records the exact environment, hashes, commands, and job
identifiers needed to reproduce the canonical Base-3 result. It does not
contain WER values that were not produced by a completed job.

## 1. Environment

| item | value |
|---|---|
| login node | `jiit-master` |
| GPU node | `jiit-gpu01`, 8 × NVIDIA A100-SXM4-80GB |
| scheduler | PBS (`/opt/pbs/bin/qsub`), queue `gpu` |
| Python | 3.13.12 (`/home/jiit_992401210050/miniconda3/bin/python`) |
| PyTorch | 2.11.0+cu126 |
| CUDA build | 12.6 |
| transformers | 4.57.6 |
| model | `Qwen/Qwen3-ASR-1.7B` (HF cache; no tokenizer.json) |
| evaluation data | LibriSpeech test-clean / test-other, `sample_seed=0` |
| protocol | official prefix algorithm, greedy, 320 ms chunks, 32 tokens/chunk, unfixed-token 5, LSP margin 3 + loop truncation |

The login node has no GPU driver; all inference jobs run through PBS. The
canonical quantizer itself is CPU-only and can be tested without a GPU.

## 2. Frozen hashes

| object | SHA-256 |
|---|---|
| source QAT checkpoint | `0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345` |
| canonical packed artifact | `f212ee4b3912397be310f21d68f4abc9b810cadd3027589a5ed39d7c85cce4bb` |
| pre-canonical artifact (preserved) | `6e4e1c2f0c4c4a023d688b59cf0e42e659e77e3aa4f92c1e7fca9da74f1d1ef5` |

The source checkpoint is never modified. The pre-canonical artifact is
preserved but is not valid for canonical B/C parity.

## 3. Canonical code path

`src/asr1bit/quant.py`:

- `canonical_ternary_scale(log_scale)`: CPU FP64 `exp`, clamp with target-dtype
  bounds, cast once to FP32.
- `round_half_to_even(values)`: explicit nearest-integer, ties to even.
- `canonical_ternary_codes(weight, log_scale, group_size)`: CPU FP64 ratio,
  explicit rounding, clamp `[-1,1]`, `int8` codes on the weight's device.

Used by:

- `src/asr1bit/bitlinear.py::materialize_effective_weights` (B)
- `src/asr1bit/packed/checkpoint.py::write_packed_checkpoint` (C packing)
- `src/asr1bit/packed/loader.py::apply_packed_to_model` (C loading gamma)
- `src/asr1bit/packed/loader.py::assert_parameter_parity`
- `scripts/verify_canonical_ternary.py`
- the B/C diagnostic scripts

The training forward (`BitLinear._quantized_weight`) is intentionally unchanged
and keeps the FP32/STE and stochastic-rounding path.

## 4. Build the canonical artifact

```bash
HF_HUB_OFFLINE=1 PYTHONPATH=src python scripts/pack_base3_checkpoint.py \
  --checkpoint data/checkpoints/qat_stream_aligned17b12/step1600.pt \
  --out artifacts/stage1/base3_b12_step1600_canonical.a3p \
  --summary artifacts/stage1/base3_b12_step1600_canonical_summary.json \
  --device cpu --verify
```

The packer checks post-write parameter parity. The expected result is:

```
quantized_layers_checked: 196
nonternary_tensors_checked: 512
ternary_code_mismatch_layers: 0
max_effective_weight_abs_diff: 0.0
max_nonternary_abs_diff: 0.0
```

## 5. Canonical tensor verification

```bash
PYTHONPATH=src python scripts/verify_canonical_ternary.py \
  --packed artifacts/stage1/base3_b12_step1600_canonical.a3p \
  --out artifacts/stage1/base3_canonical_verification.json

PYTHONPATH=src python scripts/check_packed_parity.py \
  --checkpoint data/checkpoints/qat_stream_aligned17b12/step1600.pt \
  --packed artifacts/stage1/base3_b12_step1600_canonical.a3p \
  --device cpu \
  --out artifacts/stage1/base3_canonical_parameter_parity.json
```

Expected key values: **0** canonical-vs-packed code differences, **0** B/C
effective-weight differences, maximum effective-weight error **0.0**.

## 6. Test suite

```bash
PYTHONPATH=src /home/jiit_992401210050/miniconda3/bin/python -m pytest -q
/home/jiit_992401210050/miniconda3/bin/python -m ruff check .
```

The canonical test file is `tests/test_canonical_ternary.py`. The CUDA test is
skipped on the login node and runs on the GPU node.

## 7. GPU evaluation

### Phase 1 — same-GPU A/B/C, 50 utts

```bash
qsub -v "PACKED=artifacts/stage1/base3_b12_step1600_canonical.a3p,OUTDIR=artifacts/stage1/base3_samegpu_20261101,EXPERIMENT=base3_samegpu_20261101" \
  scripts/eval_base3_samegpu.pbs
```

Job **13561.jiit-master** ran on `jiit-gpu01` GPU 3. Outputs:
`artifacts/stage1/base3_samegpu_20261101/{A,B,C}_{clean,other}.json`.

### Phase 2 — larger A/B/C evaluations

```bash
qsub -v "PACKED=artifacts/stage1/base3_b12_step1600_canonical.a3p,N=100,OUTDIR=artifacts/stage1/base3_samegpu_n100,EXPERIMENT=base3_samegpu_n100" \
  scripts/eval_base3_samegpu.pbs
```

Repeat with `N=250`, `N=500`. The same launcher evaluates clean then other in
one GPU allocation.

### Phase 5 — chunk-size ablation

```bash
qsub -v "PACKED=artifacts/stage1/base3_b12_step1600_canonical.a3p,N=50,CFG=clean,PATHS=C,CHUNK_MS=160,OUTDIR=artifacts/stage1/base3_chunk160_clean,EXPERIMENT=base3_chunk160_clean" \
  scripts/eval_base3_matrix.pbs
```

Repeat for `CHUNK_MS=1000` and `CFG=other`.

### Full split

```bash
qsub -v "PACKED=artifacts/stage1/base3_b12_step1600_canonical.a3p,N=2620,CFG=clean,PATHS=ABC,OUTDIR=artifacts/stage1/base3_full_clean,EXPERIMENT=base3_full_clean" \
  scripts/eval_base3_samegpu.pbs
```

For test-other, use `N=2939`, `CFG=other`. Full-split walltime is long; use the
matrix launcher with a single path per job if the 24-hour limit is binding.

## 8. Analysis

```bash
PYTHONPATH=src python scripts/analyze_base3_eval.py \
  --eval A=artifacts/stage1/base3_samegpu_20261101/A_clean.json \
  --eval B=artifacts/stage1/base3_samegpu_20261101/B_clean.json \
  --eval C=artifacts/stage1/base3_samegpu_20261101/C_clean.json \
  --out artifacts/stage1/base3_analysis_clean.json \
  --csv artifacts/stage1/base3_per_utterance_clean.csv
```

The script uses the project's normalizer and reproduces the evaluator's WER/CER
exactly. It reports per-utterance metrics, paired bootstrap CIs, exact
transcript agreement, and the first divergence.

## 9. Loop-robustness experiments

```bash
# Audit every completed evaluation for loops
PYTHONPATH=src python scripts/analyze_base3_loops.py \
  --out artifacts/stage1/base3_loop_audit.json \
  --csv artifacts/stage1/base3_loop_audit.csv

# Token-level traces (A/B/C, 160/320/1000 ms)
qsub scripts/diag_loop_traces.pbs
qsub scripts/diag_loop_traces_320.pbs

# Validation-only decoding interventions (refuses test without CONFIRM=1)
qsub -v "EVAL_GPU=1,CFG=clean,N=100,SPLIT=validation,OUTDIR=artifacts/stage1/base3_loop_interventions_clean" \
  scripts/eval_loop_interventions.pbs

# Diversity emission guard, dev then fixed test confirmation
qsub -v "EVAL_GPU=4,SPLIT=validation,N=100,OUTDIR=artifacts/stage1/base3_loop_guard_dev" \
  scripts/eval_loop_guard.pbs
qsub -v "EVAL_GPU=4,SPLIT=test,CONFIRM=1,N=50,OUTDIR=artifacts/stage1/base3_loop_guard_test50" \
  scripts/eval_loop_guard.pbs

PYTHONPATH=src:scripts python scripts/analyze_loop_interventions.py
```

The intervention launcher refuses `SPLIT=test` unless `CONFIRM=1`; parameter
selection was done on `validation`, and the test run is a fixed confirmation,
not a tuning pass.

## 10. Determinism notes

- Canonical decisions are made on the CPU in FP64; GPU inputs are copied to CPU
  for the decision and the `int8` codes are copied back.
- The evaluation uses greedy decoding and a fixed `sample_seed=0`.
- The packed loader verifies per-member SHA-256, code bytes, padding, scales,
  shapes, and aliases before loading.
- The CUDA canonical test checks CPU/GPU code and materialization equality on a
  small layer; the full-model B/C parity is checked by the same-GPU evaluation.
- No test or evaluation result is inferred from a partial or failed job.
