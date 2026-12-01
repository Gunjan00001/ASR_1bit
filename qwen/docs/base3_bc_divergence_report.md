# B-versus-C downstream divergence report

**Experiment:** base-3 fixed-Q / packed-Q parity  
**Status:** B/C equivalence **not established**; first downstream B/C divergence **not localized**; no promotion.

## Setup and hashes

- Baseline checkpoint: `data/checkpoints/qat_stream_aligned17b12/step1600.pt`
- Baseline SHA-256: `0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345`
- Packed checkpoint: `artifacts/stage1/base3_b12_step1600.a3p`
- Packed SHA-256: `6e4e1c2f0c4c4a023d688b59cf0e42e659e77e3aa4f92c1e7fca9da74f1d1ef5`
- Fixed diagnostic subset: 50 clean and 50 other, `sample_seed=0`
- Protocol: 320 ms chunks, 32 tokens/chunk, unfixed-token 5, LSP margin 3,
  loop truncation on, greedy decoding, quantized condition only.

### Same-GPU control

Job **13230** ran A/B/C sequentially in one PBS allocation on `jiit-gpu01`,
physical **GPU index 6**, NVIDIA A100-SXM4-80GB. The GPU UUID was **not captured**
by the launcher. Python 3.13.12, PyTorch 2.11.0+cu126, CUDA 12.6; TF32 matmul
off, cuDNN TF32 on, float32 matmul precision `highest`.

## Results

| path | clean WER / CER | other WER / CER |
|---|---:|---:|
| A original shadow | **15.1483 / 6.6680** | **18.9773 / 7.6005** |
| B materialized Q | **14.8305 / 6.5893** | **23.7500 / 13.3893** |
| C packed Q | **13.6653 / 5.3698** | **19.4318 / 7.9540** |

Exact transcript agreement:

| pair | clean | other |
|---|---:|---:|
| A vs B | 33/50 | 26/50 |
| **B vs C** | **34/50** | **32/50** |
| A vs C | 29/50 | 32/50 |

All IDs and references matched. Protocol checks passed. B/C are not equivalent
on the controlled same-GPU runs.

## First divergence

At `layer.0.self_attn.q_proj`:

- A vs B: max abs **5.364e-7**, max rel **7.609e-4**, **5,025/8,192** outputs differ.
- B vs C: **0.0**, **0/8,192** differ.
- A-vs-Q weights: **307,506/4,194,304** differ, max **9.31e-9**.
- Global shadow expression: **57,973,198/1,409,286,144 (4.11%)**, max **4.284e-8**.

The A/B divergence is explained by the alpha=1 shadow expression
`W + (Q - W)`. **B/C do not diverge at that projection.** The first later B/C
divergence has **not** been localized; block/logit instrumentation was not run.

## Hypotheses tested

| hypothesis | evidence | status |
|---|---|---|
| Different physical GPUs | controlled job 13230 used one GPU allocation; B/C still differ | **rejected** |
| Different effective weights | CPU parity: 196/196 layers, 512/512 non-ternary, max diff 0.0 | **rejected** |
| Different scales/codes | scales exact; packed codes exact; GPU-vs-CPU code audit zero differences over 1,409,286,144 codes | **rejected** |
| Tied-alias / buffer mismatch | tied embed/lm_head storage and all buffers identical | **rejected** |
| Module attributes / config / generation config | identical | **rejected** |
| Input IDs/references/durations | identical for both splits | **rejected** |
| CPU-vs-GPU code generation | job 13462/GPU 4: **0** differing codes; packed exact both | **rejected** |
| Later execution-path / GPU numerical behavior | first B/C divergence not localized; state is identical | **open** |

GPU code audit: `artifacts/stage1/base3_gpu_code_audit.json`, all 196 layers
equal CPU/GPU/packed.

## Confirmed root cause

- **A vs B:** confirmed at the first quantized projection: original fp32 shadow
  term in the alpha=1 STE expression.
- **B vs C:** **not established**. State, weights, codes, scales, aliases,
  buffers, config, inputs, and GPU allocation match. The remaining difference is
  execution-path/numerical and must be localized with opt-in instrumentation.

## Correction

No code correction was applied. There is no confirmed B/C implementation bug;
forcing a fix would be a guess. Default inference is unchanged.

## Runtime and memory

| split/path | wall | RTF | peak allocated | peak reserved |
|---|---:|---:|---:|---:|
| clean A | 1003.72 s | 2.766 | 8,641,133,568 B | 13,985,906,688 B |
| clean B | 1016.36 s | 2.801 | 8,641,181,696 B | 13,985,906,688 B |
| clean C | 1011.80 s | 2.789 | 8,641,085,440 B | 13,985,906,688 B |
| other A | 859.93 s | 2.722 | 8,641,180,160 B | 13,985,906,688 B |
| other B | 890.77 s | 2.820 | 8,641,132,032 B | 13,985,906,688 B |
| other C | 869.69 s | 2.753 | 8,641,132,032 B | 13,985,906,688 B |

The earlier ~5× C slowdown did not reproduce; it was contention-related. No
speed/memory claim.

## Decision

- **B/C equivalence: NOT ESTABLISHED.**
- **B changes A: YES.**
- **C changes A: YES; mixed clean/other.**
- **100-utterance confirmation: NOT RUN.**
- **Promotion: NONE.**

## Next experiment

Add opt-in hooks through the **first decoder block**, comparing:
attention q/k/v projections, attention scores/probabilities, context,
output projection, residual/norm, MLP, and block output for B and C on the same
GPU. Continue to subsequent blocks/logits only if the first block is clean.
Do not run 100 utterances or promote before this divergence is localized and a
targeted fix is validated.

## Hook-localized first divergence (2026-10-30)

Opt-in first-generate hooks on one fixed clean utterance (`6930-75918-0004`)
localized the first B/C divergence to:

**`thinker.model.layers.2.self_attn.q_proj:output`**

- q_proj input: exact, max abs **0.0**.
- q_proj weights/scales/codes: exact; parameter parity already 0.0.
- q_proj output: max abs **0.007574**, max rel **0.012669**, mean abs
  **1.410e-6**, **18/38,912** elements differ.
- k_proj and v_proj outputs: exact.
- Layer-2 input: exact; layer-2 output: **6,144/38,912** differ, max
  **0.072136**; downstream layers amplify to final hidden/logits.
- First generate token IDs were identical; later streaming diverges.

This is consistent with ordinary GPU GEMM/kernel numerical variation in the
q_proj shape, not with packing, reconstruction, scales, aliases, inputs, or
state. It is not yet a proven code bug; no fix was applied. The artifact is
`artifacts/stage1/base3_bc_hooks_20261030/bc_hooks_clean_0_layer2b.json`
(39 MB `.pt` capture).

## Isolated projection result (2026-10-30)

With the exact captured layer-2 q_proj input and identical effective weights
(hashes equal), the isolated GPU projection was **bit-identical for B and C**
(0/38,912 differences), as were repeated calls, `F.linear` vs `torch.matmul`,
and separate allocations. Captured C matched the isolated result to 2.4e-7;
captured B retained 18 outlier elements. CPU B module vs direct `F.linear` was
also exact (0.0). This rules out packing, weight/code/scale, bias, input, and
stride differences; the remaining cause is the B model's GPU GEMM execution
context. See `docs/base3_qproj_isolation_report.md`.

## Exact cause

The first B/C difference is a single ternary code at layer-2 q_proj weight
**[656, 300]** (flat **1,343,788**): B `-0.0` (code 0), C `-gamma`
(code -1), gamma `0.02242281101644039`. CPU `W/gamma` is
`-0.5000000596046448` and rounds to `-1`; B's GPU materialization rounds it to
`0`. This one weight explains all 18 q_proj output differences. It is a
rounding-tie/quantization-path issue, not GEMM or packing reconstruction.

*Clarification (2026-11-01):* the `gamma` printed above is the GPU-evaluated
value. The CPU-evaluated gamma was `0.022422809153795242`, for which the FP64
ratio is `-0.5000000415`; the GPU gamma placed the ratio exactly at `-0.5`.
The canonical resolution below removes the device-dependent gamma evaluation.

## Canonical resolution (2026-11-01)

The remaining ambiguity is resolved: the stored state is `log_scale`, and the
old paths evaluated `gamma = exp(log_scale)` in FP32 on different devices. At
layer-2 `q_proj` `[656,300]` the GPU gamma was one ULP larger than the CPU
gamma, moving `W/gamma` from `-0.5000000415` to exactly `-0.5`; ties-to-even
then produced code `0` (`-0.0`) on GPU and code `-1` (`-gamma`) from the CPU
packer.

A canonical quantizer now computes gamma in FP64 on CPU, casts once to FP32,
divides in FP64, applies explicit ties-to-even, and clamps to `{-1,0,+1}`.
Materialization, packing, loading, and the parity checker consume the same
codes. Results: canonical vs new packed codes **0 differences**, B vs C
effective weights **0 differences (max 0.0)**, and all **196** CPU layer
outputs identical. The old artifact is preserved; the new canonical artifact
is `artifacts/stage1/base3_b12_step1600_canonical.a3p`. The 50-utterance B/C
confirmation is **GO** under the conditions in
[`base3_canonical_quantization_report.md`](base3_canonical_quantization_report.md).
