# Canonical ternary quantization and B/C parity

**Date:** 2026-11-01  
**Branch:** `quant-methods`  
**Status:** canonical path implemented and validated at tensor/layer level. B/C
codes and effective weights are identical on the fixed checkpoint and the new
packed artifact. GPU execution was not available on the login node; the CUDA
regression test is present and the 50-utterance confirmation is **GO** under
the conditions in §8.

## 1. Executive summary

The B/C discrepancy at `thinker.model.layers.2.self_attn.q_proj[656,300]` was
not a packing, GEMM, activation-quantization, or checkpoint-corruption bug. It
was a **floating-point evaluation** difference at a ternary decision boundary.
Two evaluations of the same mathematical rule `RoundClip(W / gamma, -1, 1)`
disagreed:

- `gamma` is stored only as `log_scale`; the FP32 `exp()` used to recover it
  differed by one ULP between the CPU packer and the GPU materialization path.
- FP32 division and rounding then placed the same weight on opposite sides of
  the `|W/gamma| = 0.5` boundary.

The fix is a single canonical deployment quantizer:

```
gamma = fp32(exp_fp64(log_scale)), clamped to [1e-8, 1.0]
ratio = fp64(weight) / fp64(gamma)
code  = clamp(round_half_to_even(ratio), -1, 1)
```

All decisions are made on the CPU in FP64; the returned codes are `int8` on
the weight's device. Materialization, Base-3 packing, packed loading, and the
parity checker all consume this same code stream. There are no numerical
tolerances and no special-cased indices.

Measured outcome:

| item | result |
|---|---|
| canonical vs old packed codes | **1 / 1,409,286,144** changed (layer 23 `mlp.up_proj`, `[429,1358]`) |
| canonical vs new packed codes | **0** |
| B vs C canonical effective weights | **0 differences, max abs error 0.0** |
| B vs C CPU layer outputs (196 layers) | **0 differences, max abs 0.0** |
| problematic index code | **-1** in both paths |
| exact ±0.5 ties under canonical gamma | **34**; explicit ties-to-even resolves them |
| tests | **479 passed, 2 skipped**; Ruff clean |

## 2. Audit

### 2.1 Stored state

`BitLinear` stores `weight_scale = log(gamma)` as an FP32 parameter, plus the
FP32 shadow weight. The deployed gamma is not stored. The old paths computed
it independently:

| path | old gamma computation | old code computation |
|---|---|---|
| B materialization (`GPU`) | `module.gamma()` = FP32 `exp` on the GPU | `quantize_ternary(...)` in FP32 on the GPU |
| C packing (`CPU`) | `module.gamma()` = FP32 `exp` on the CPU | `quantize_ternary(...)` in FP32 on the CPU |
| C loading (`GPU`) | `module.gamma()` = FP32 `exp` on the GPU | codes read from the packed file |
| parity check | `module.gamma()` on the baseline device | `quantize_ternary(...)` recomputed again |

There was no single canonical gamma and no single canonical code stream.

### 2.2 The failing index

Authoritative checkpoint:
`data/checkpoints/qat_stream_aligned17b12/step1600.pt`
(SHA-256 `0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345`).

| field | value |
|---|---|
| layer | `thinker.model.layers.2.self_attn.q_proj` |
| index | `[656, 300]`, flat `1,343,788` |
| `log_scale` | `-3.7976765632629395` |
| weight (FP32) | `-0.011211405508220196` |
| CPU FP32 `exp(log_scale)` | `0.022422809153795242` |
| GPU FP32 `exp(log_scale)` (prior artifact) | `0.02242281101644039` |
| canonical gamma (FP64 exp -> FP32) | `0.022422809153795242` |
| canonical FP64 ratio | `-0.5000000415346074` |
| canonical code | **-1** |
| canonical effective weight | `-0.022422809153795242` |
| old GPU ratio with the GPU gamma | exactly `-0.5` |
| old GPU code (ties-to-even) | **0** (stored as `-0.0`) |

The CPU/GPU ratio does not need to differ for this bug: the gamma ULP alone is
sufficient. The canonical rule agrees with the CPU packer here and changes the
materialized B code from `0` to `-1`.

### 2.3 Rounding semantics

`torch.round` (and the old quantizer) uses round-half-to-even. The canonical
path writes that rule out explicitly:

```
floor = floor(ratio)
frac  = ratio - floor
increment = frac > 0.5  or  (frac == 0.5 and floor is odd)
rounded = floor + increment
```

The mathematical definition is unchanged. Exact ties round to the even code;
for this ternary grid the only relevant tie is `±0.5 -> 0` (larger ties are
clipped to `±1`). Under canonical gamma there are **34 exact ±0.5 ratios** in
the 1.409B weights; the explicit rule handles them deterministically. The old
CPU FP32 path agreed on all but one code, and that one disagreement is the
gamma-ULP case in §4.

## 3. Implementation

### 3.1 New canonical helpers (`src/asr1bit/quant.py`)

- `canonical_ternary_scale(log_scale)`: CPU FP64 `exp`, clamp `[1e-8, 1.0]`,
  cast once to the requested dtype (normally FP32), optionally move to device.
- `round_half_to_even(values)`: explicit nearest-integer rounding with exact
  ties to even.
- `canonical_ternary_codes(weight, log_scale, group_size)`: CPU FP64 ratio
  against the FP32-canonical gamma, explicit rounding, clamp `[-1,1]`, return
  `int8` codes on `weight.device`.

The clamp bounds are interpreted in the target dtype, matching
`BitLinear.gamma()`'s FP32 `1e-8` literal. No baseline log-scale hits either
bound (the 196 scales span `-3.9906` to `-3.3987`), so the clamp choice does
not alter the current artifact.

The training forward in `BitLinear._quantized_weight` is deliberately
unchanged: it keeps the fast FP32/STE path and the optional stochastic
rounding. The canonical path is the deployment path used by B and C.

### 3.2 Before/after

| site | before | after |
|---|---|---|
| `materialize_effective_weights` | `quantize_ternary(weight, gamma=module.gamma())` | `canonical_ternary_codes(weight, weight_scale, group_size)` + `canonical_ternary_scale(weight_scale)` |
| `write_packed_checkpoint` | `gamma = module.gamma().cpu()`; `quantize_ternary(weight, gamma=gamma)` | `canonical_ternary_codes(weight, scale_log, group_size)` |
| `apply_packed_to_model` | `gamma = module.gamma()` (device FP32 `exp`) | `canonical_ternary_scale(scale_log)` |
| `assert_parameter_parity` | recomputed `quantize_ternary` + `module.gamma()` | canonical codes + canonical gamma, and compares packed codes directly |
| diagnostics (`audit_base3_forward`, `audit_gpu_ternary_codes`, `isolate_bc_qproj`, `compare_bc_qproj_same_process`) | independent `quantize_ternary` | canonical helpers |

The new packed manifest records the rule under
`format.ternary_code_rule = "canonical-v1: ..."`. The old artifact is preserved
and is **pre-canonical**; it should not be used for B/C parity.

## 4. Canonical code parity

Checkpoint and new packed artifact, all 196 ternary projections:

| comparison | differing codes | fraction |
|---|---:|---:|
| old CPU FP32 packer vs canonical | **1 / 1,409,286,144** | 7.1e-10 |
| canonical vs new packed artifact | **0** | 0 |
| canonical vs old packed artifact | **1** | 7.1e-10 |

The single changed code:

| field | value |
|---|---|
| layer | `thinker.model.layers.23.mlp.up_proj` |
| index | `[429, 1358]`, flat `879,950` |
| weight | `0.012711351737380028` |
| `log_scale` | `-3.6721127033233643` |
| old CPU FP32 gamma | `0.025422703474760056` |
| canonical gamma | `0.025422701612114906` |
| canonical FP64 ratio | `0.5000000366335013` |
| old CPU code | `0` |
| canonical code | **+1** |

This is the gamma-ULP correction, not a tie-rule change.

## 5. Weight reconstruction verification

The new artifact was built with:

```bash
HF_HUB_OFFLINE=1 PYTHONPATH=src python scripts/pack_base3_checkpoint.py \
  --checkpoint data/checkpoints/qat_stream_aligned17b12/step1600.pt \
  --out artifacts/stage1/base3_b12_step1600_canonical.a3p \
  --summary artifacts/stage1/base3_b12_step1600_canonical_summary.json \
  --device cpu --verify
```

| artifact | bytes | SHA-256 |
|---|---:|---|
| old `base3_b12_step1600.a3p` (preserved) | 1,539,710,099 | `6e4e1c2f0c4c4a023d688b59cf0e42e659e77e3aa4f92c1e7fca9da74f1d1ef5` |
| new `base3_b12_step1600_canonical.a3p` | 1,539,710,262 | `f212ee4b3912397be310f21d68f4abc9b810cadd3027589a5ed39d7c85cce4bb` |

| item | old | new |
|---|---:|---:|
| ternary packed weights | 281,857,324 B | **281,857,324 B** |
| non-ternary state | 1,257,532,672 B | **1,257,532,672 B** |
| manifest | 252,107 B | 252,270 B (+163 B rule metadata) |
| total | 1,539,710,099 B | 1,539,710,262 B |
| effective bits/param | 6.0438493 | **6.0438493** |

The +163 bytes are the new manifest rule string; the weight payload is
unchanged in size. No ternary or non-ternary tensor was deleted or reordered.

### 5.1 Parameter parity (new artifact)

`pack_base3_checkpoint.py --verify` and
`scripts/verify_canonical_ternary.py` results:

| check | result |
|---|---|
| quantized layers | **196 / 196** |
| non-ternary tensors | **512 / 512** |
| ternary code mismatch layers | **0** |
| max effective-weight absolute difference | **0.0** |
| max non-ternary absolute difference | **0.0** |
| aliases | 1 tied pair preserved |

### 5.2 B versus C effective weights

Using the checkpoint shadows for B (canonical materialization) and the new
packed codes/log-scales for C (canonical gamma):

| comparison | differing elements | max abs error |
|---|---:|---:|
| B vs C, canonical gamma | **0 / 1,409,286,144** | **0.0** |
| B vs legacy loader gamma (old FP32 `exp` path) | 18,706,785 | `1.862645149230957e-09` |

The second row is the ULP-scale gamma mismatch that the canonical scale
removes. It is not a weight-reconstruction error; it is the reason device-local
`exp` cannot be used for parity work.

### 5.3 Layer-by-layer outputs

A CPU check loaded the real 1.7B model twice: B after canonical
materialization, C from the new packed artifact. For every one of the 196
BitLinear modules, a deterministic input of shape `[2, in_features]` was run
through both modules:

| check | result |
|---|---|
| layers compared | **196** |
| layers with output differences | **0** |
| total differing output elements | **0** |
| max abs output difference | **0.0** |
| weight mismatch layers | **0** |
| scale mismatch layers | **0** |

Problematic layer:

| field | value |
|---|---|
| layer | `thinker.model.layers.2.self_attn.q_proj` |
| B/C weight equal | **True** |
| B/C scale equal | **True** |
| output differing elements | **0** |
| weight `[656,300]` | `-0.022422809153795242` |
| code `[656,300]` | **-1** |

This satisfies the layer-level parity requirement where exact comparison is
available. GPU execution was not run in this session (the login node has no
driver); the same comparison is the subject of the 50-utterance confirmation.

### 5.4 Remaining A-vs-B difference

The original `BitLinear` forward at `alpha=1` still evaluates
`W + (Q - W)` from the fp32 shadow, while materialized B evaluates exactly
`Q`. That residual is unchanged by canonicalization and remains a separate
semantic difference:

| item | value |
|---|---:|
| elements differing | 58,109,522 / 1,409,286,144 |
| fraction | 4.1233% |
| max abs difference | `4.284083843231201e-08` |

The canonical path fixes **B-vs-C** parity. It does not make B bit-identical to
the original shadow forward A; that is the known `W + (Q - W)` behavior
documented in `docs/base3_bc_divergence_report.md`.

## 6. Regression tests

New file `tests/test_canonical_ternary.py` covers:

- exact ties: `±0.5, ±1.5, ±2.5, ±3.5` with explicit ties-to-even;
- immediately above and below `+0.5` and `-0.5`;
- the real failing gamma/weight pair at layer 2 `q_proj[656,300]`;
- deterministic repeated quantization;
- CPU/GPU consistency and device-independent materialization (CUDA test
  skipped when no GPU is present);
- B/C materialization parity through the packed container;
- Base-3 packing round-trip of canonical codes;
- group-wise scale parity.

Existing packing and shadow-forward tests were updated to assert against the
canonical codes and gamma.

Final local run:

```
479 passed, 2 skipped
ruff check .: All checks passed
git diff --check: clean
```

The two skips are environment-dependent; one is the new CUDA canonical test,
which skips on the login node because no GPU driver is available there.

## 7. What did not change

- The training checkpoint was not modified.
- The old packed artifact `base3_b12_step1600.a3p` was not overwritten.
- The mathematical definition `RoundClip(W/gamma)` was not changed; only its
  floating-point evaluation was made deterministic.
- The training forward (`BitLinear._quantized_weight`) keeps its FP32/STE and
  stochastic-rounding behavior. Canonicalization is a deployment-path change.
- No WER optimization, no 100-utterance run, no Strategy-C promotion.
- `quant_pack.pack_ternary_base3` remains the historical mean-scale size helper;
  it is not an inference or packing path for the deployed model.

## 8. GO / NO-GO for the 50-utterance B/C confirmation

**GO**, subject to the following:

1. Use the new artifact
   `artifacts/stage1/base3_b12_step1600_canonical.a3p`
   (SHA-256 `f212ee4b...c85cce4bb`). Do not use the old pre-canonical artifact.
2. Run A/B/C sequentially in one GPU allocation, as in job 13230, on the same
   50-utterance clean/other IDs and the official 320 ms protocol.
3. Expected result: **0/50 B-vs-C hypothesis differences on both splits**,
   because B and C now share identical weights, scales, non-ternary state, and
   CPU-decided canonical codes. Any B/C difference is a real execution-level
   issue and must be localized before promotion.
4. Run the CUDA canonical test on the cluster:
   `pytest -q tests/test_canonical_ternary.py`.
5. Do **not** run the 100-utterance confirmation and do **not** promote C
   until the 50-utterance B/C parity passes and the research owner accepts the
   fixed-code `Q` inference semantics as a separate configuration.

The prepared launcher is env-overridable and keeps the historical defaults:

```bash
qsub -v "PACKED=artifacts/stage1/base3_b12_step1600_canonical.a3p,OUTDIR=artifacts/stage1/base3_samegpu_20261101,EXPERIMENT=base3_samegpu_20261101" \
  scripts/eval_base3_samegpu.pbs
```

It runs the CUDA canonical test, then A/B/C on clean and other in one GPU
allocation, and writes pairwise `compare_streaming_parity.py` JSONs.

NO-GO triggers: any B/C code or weight difference, any non-zero B/C hypothesis
mismatch on the 50-utterance protocol, a CUDA-vs-CPU canonical code difference,
or a failure of the new artifact's parameter-parity check.

## 9. Artifacts

| artifact | purpose |
|---|---|
| `artifacts/stage1/base3_b12_step1600_canonical.a3p` | new canonical packed checkpoint |
| `artifacts/stage1/base3_b12_step1600_canonical_summary.json` | pack summary + parameter parity |
| `artifacts/stage1/base3_canonical_verification.json` | canonical vs new packed codes/weights |
| `artifacts/stage1/base3_canonical_verification_oldpacked.json` | canonical vs old packed artifact (one legacy code) |
| `artifacts/stage1/base3_canonical_parameter_parity.json` | standalone `check_packed_parity.py` result |
| `artifacts/stage1/base3_canonical_layer_parity_cpu.json` | 196-layer CPU B/C parity |
| `artifacts/stage1/base3_forward_parity_canonical.json` | A-vs-B shadow-expression residual |
| `artifacts/stage1/base3_b12_step1600.a3p` | preserved pre-canonical artifact |

Verification commands:

```bash
PYTHONPATH=src python scripts/verify_canonical_ternary.py \
  --packed artifacts/stage1/base3_b12_step1600_canonical.a3p \
  --out artifacts/stage1/base3_canonical_verification.json

PYTHONPATH=src python scripts/check_packed_parity.py \
  --checkpoint data/checkpoints/qat_stream_aligned17b12/step1600.pt \
  --packed artifacts/stage1/base3_b12_step1600_canonical.a3p \
  --out artifacts/stage1/base3_canonical_parameter_parity.json
```
