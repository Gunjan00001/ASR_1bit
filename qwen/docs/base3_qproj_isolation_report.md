# Base-3 B/C layer-2 q_proj isolation report

Date: 2026-10-30. Status: **COMPLETE; discrepancy operation localized; no code fix**.
No full WER benchmark was rerun.

## 1. Method

Reused the controlled same-GPU capture from job 13230 and the opt-in layer-2
hook capture in
`artifacts/stage1/base3_bc_hooks_20261030/bc_hooks_clean_0_layer2b.pt`.

The captured pre-q_proj input is shape `[1, 19, 2048]`, float32, contiguous
strides `[38912, 2048, 1]`. B and C inputs are bit-identical.

A new isolated GPU experiment (job **13470**, physical GPU 4, A100-SXM4-80GB)
loaded the checkpoint shadow weights and the packed codes, reconstructed the
same effective q_proj weight for B and C, and evaluated both with:

- the exact captured input, and its deterministic per-token INT8 activation
  quantization;
- `F.linear` and `torch.matmul`;
- repeated calls and separate weight/input allocations.

No model generation, WER evaluation, checkpoint write, or quantizer change was
made.

A CPU module check loaded the B model, materialized its effective weights, and
compared the live layer-2 q_proj module with a direct `F.linear` using the
module's own effective weight.

## 2. Confirmed equalities

| item | result |
|---|---|
| input B vs C | exact; SHA-256 `f9cb0eff...e22361` |
| effective q_proj weight B vs C | exact; SHA-256 `a4864c11...78dff7` |
| ternary codes B vs C | exact; SHA-256 `91f284fd...7b964b` |
| scales B vs C | exact; SHA-256 `baea249b...e04fea` |
| bias | **none** in both models |
| dtype | float32 both |
| input strides | `[38912, 2048, 1]` both |
| weight strides | `[2048, 1]` both |
| B model q_proj attrs | `alpha=1.0`, activation quantization `True`, stochastic `False`, no bias, `group_size=None` |
| CPU B module vs direct `F.linear` | max abs **0.0**, 0 differing |
| checkpoint hash | `0728fe2e...b1e345` unchanged |
| packed hash | `6e4e1c2f...f1d1ef5` unchanged |

## 3. First reproducible numerical divergence

The first B/C q_proj output discrepancy is **not reproduced by the isolated
projection**:

- Isolated B vs C: max abs **0.0**, **0/38,912** differing.
- Isolated repeated runs: **0** differences.
- `F.linear` vs `torch.matmul`: **0** differences.
- Separate allocations of the same weights: **0** differences.
- Captured C vs isolated C: max abs **2.384e-7**, mean **1.945e-8**,
  **31,591** elements differ only at fp32 rounding scale.
- Captured B vs isolated B: max abs **0.007574**, mean **1.430e-6**,
  **31,595** elements differ.
- Captured B vs C: max abs **0.007574**, mean **1.410e-6**, **18/38,912**
  elements differ.

So the isolated operation with identical inputs and effective weights is
bit-identical; the 18-element discrepancy is specific to the captured B model
execution context.

## 4. Candidate explanations

| candidate | verdict | evidence |
|---|---|---|
| Packing/reconstruction creates different q_proj weights | **rejected** | effective weight, codes, and scales exact; isolated B/C exact |
| Input differs | **rejected** | captured input exact |
| Shape/stride/layout differs | **rejected** | same shape, dtype, strides; isolated exact |
| Bias/order differs | **rejected** | no bias; CPU module vs direct exact |
| Quantization scheme/alpha differs | **rejected for captured state** | model attributes and materialized weight match; CPU module direct exact |
| GPU GEMM/kernel/address execution in the B model context | **supported, not fully kernel-attributed** | isolated B/C exact; captured B has 18 outliers while C matches isolated to 2.4e-7 |
| Activation quantization itself differs in B model | **unresolved** | pre-activation input exact and CPU module exact, but the model's post-quantization tensor was not separately captured in this run |

The isolated experiment used GPU 4; the controlled B/C capture used GPU 6.
The B/C representations are semantically identical at the projection, but the
B model's GPU execution produced 18 atypical output elements. The precise
kernel/address-selection mechanism is not proven.

## 5. Downstream impact

The 18 q_proj elements propagate to the layer-2 output (6,144 differing
elements, max 0.072136), then through later layers, final norm, and logits.
First-generate token IDs remained equal, but later streaming revisions and
transcripts diverged. This is consistent with an execution-level perturbation
amplified by the decoder, not a packing-specific semantic change.

## 6. Remaining uncertainties

- GPU UUID was not recorded for job 13230; only physical index 6.
- The isolated run used a different physical GPU (4) than the capture (6).
- The B model's post-activation-quantization q_proj input was not separately
  captured and hashed.
- No cuBLAS kernel name, workspace, or pointer-alignment trace was captured.
- The exact 18-element kernel mechanism remains unproven.

## 7. Recommendation

Do **not** change the packed format or add a numerical correction. The smallest
next diagnostic is one same-process run that:

1. builds B and C and selects their layer-2 q_proj;
2. feeds the same captured pre-activation input;
3. records the post-activation tensor, effective weight pointer/alignment, and
   module/direct `F.linear` outputs;
4. repeats with deterministic cuBLAS and with copied/contiguous weights.

Only a reproducible implementation defect should trigger a code change. Until
then:

- B/C exact end-to-end equivalence: **NOT ESTABLISHED**.
- Strategy C promotion: **NONE**.
- 100-utterance confirmation: **NOT RUN**.

## Final localization: one ternary weight code

Same-process B/C loading (job 13551, GPU 1) resolves the mechanism:

- q_proj weight **[656, 300]**, flat index **1,343,788**, is the only differing
  weight element among **4,194,304**.
- gamma is identical: **0.02242281101644039**.
- B stored weight: **-0.0** (ternary code **0**).
- C stored weight: **-0.02242281101644039** (ternary code **-1**).
- Shadow CPU ratio `W/gamma` = **-0.5000000596046448**; CPU `round` = **-1**.
- The packed C code is therefore the CPU-rounded code; the B materialization
  path produced code 0 on GPU.
- Activation-quantized input `xq` is bit-identical; gamma is bit-identical;
  B/C module outputs equal their own direct `F.linear` outputs exactly; repeated
  runs are deterministic.
- The single weight difference produces all **18/38,912** q_proj output
  differences (max **0.007574**), which then propagate to layer 2 and beyond.

This is a **CPU/GPU ternary quantization tie**, not a GEMM-kernel, input-layout,
precision, bias, or packed-decoder bug. The packed artifact and checkpoint were
not modified. Resolution requires choosing a canonical rounding path for both
A/B materialization and packing; until then B/C exact parity is not established.
