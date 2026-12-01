# Same-GPU A/B/C diagnostic report

**Experiment:** `base3_samegpu_20261029`  
**Job:** `13230.jiit-master` — **COMPLETE**  
**Host:** `jiit-gpu01`  
**Physical GPU index:** **6**  
**GPU UUID:** **NOT RECORDED** (the launcher logged index/name, not UUID)  
**GPU:** NVIDIA A100-SXM4-80GB  
**Python:** 3.13.12 · **PyTorch:** 2.11.0+cu126 · **CUDA build:** 12.6  
**TF32:** matmul `False`, cuDNN `True`; float32 matmul precision `highest`

A, B, and C ran sequentially in this one PBS allocation with
`CUDA_VISIBLE_DEVICES=6`. This removes the earlier GPU-ID confound.

## Command

```bash
qsub scripts/eval_base3_samegpu.pbs
# job 13230; A/B/C clean/other sequentially on one GPU
```

## Accuracy on the same GPU

| path | clean WER / CER | other WER / CER |
|---|---:|---:|
| A original shadow forward | **15.1483 / 6.6680** | **18.9773 / 7.6005** |
| B materialized Q | **14.8305 / 6.5893** | **23.7500 / 13.3893** |
| C packed Q | **13.6653 / 5.3698** | **19.4318 / 7.9540** |

B/C still differ end to end:

| pair | clean agreement | other agreement |
|---|---:|---:|
| A vs B | 33/50 (17 changed) | 26/50 (24 changed) |
| **B vs C** | **34/50 (16 changed)** | **32/50 (18 changed)** |
| A vs C | 29/50 (21 changed) | 32/50 (18 changed) |

IDs and references matched; protocol checks passed.

## First divergence

- A vs B at `layer.0.self_attn.q_proj`: max abs **5.364e-7**, max rel
  **7.609e-4**, **5,025/8,192** outputs differ.
- B vs C at that projection: **0.0**, **0/8,192**.
- A-vs-Q weights: **307,506/4,194,304** differ; max **9.31e-9**.
- Global shadow expression: **57,973,198/1,409,286,144 (4.11%)**, max **4.284e-8**.

B/C differ downstream despite exact first-projection agreement. The first later
B/C divergence is **not localized**; block/logit instrumentation was not added.
B/C model state, module attributes, tied aliases, buffers, configuration, inputs,
and IDs were compared and are identical on CPU. The remaining difference is in
the execution path or GPU-side code materialization, not established.

## Runtime and memory (same GPU)

| split/path | wall | RTF | peak allocated | peak reserved |
|---|---:|---:|---:|---:|
| clean A | 1003.72 s | 2.766 | 8,641,133,568 B | 13,985,906,688 B |
| clean B | 1016.36 s | 2.801 | 8,641,181,696 B | 13,985,906,688 B |
| clean C | 1011.80 s | 2.789 | 8,641,085,440 B | 13,985,906,688 B |
| other A | 859.93 s | 2.722 | 8,641,180,160 B | 13,985,906,688 B |
| other B | 890.77 s | 2.820 | 8,641,132,032 B | 13,985,906,688 B |
| other C | 869.69 s | 2.753 | 8,641,132,032 B | 13,985,906,688 B |

The earlier ~5× packed slowdown did not reproduce on the same-GPU control; C is
within ~1% of A/B here. The slowdown was therefore contention-related, not a
packed-format cost. No speedup or memory reduction is claimed; peak memory is
effectively identical.

## Artifacts

- `artifacts/stage1/base3_samegpu_20261029/A_{clean,other}.json`
- `.../B_{clean,other}.json`
- `.../C_{clean,other}.json`
- `.../A_vs_B_{clean,other}.json`
- `.../B_vs_C_{clean,other}.json`
- `.../A_vs_C_{clean,other}.json`
- `.../samegpu_metadata.json`
- `.../samegpu_results.json`
- `.../samegpu_run.log`

## Decision

- **Device confound:** eliminated.
- **B/C end-to-end equivalence:** **FAIL** on both splits.
- **B changes A:** yes, both accuracy and transcripts.
- **C changes A:** yes, mixed clean/other.
- **First B/C divergence:** not localized; first projection is exact.
- **100-utterance confirmation:** **NOT RUN**.
- **Promotion:** **NONE**.
- **Next experiment:** opt-in layer/logit instrumentation through the first
  downstream block on the same GPU, then compare the GPU-side code materialization
  path; do not run 100 or promote before that.

## Follow-up code audit

A targeted GPU audit (job 13462, GPU 4) compared CPU vs GPU ternary codes for all
196 projections: **0 / 1,409,286,144** codes differed; packed codes equaled both
CPU and GPU codes. This rejects code-generation as the B/C cause. Model state,
attributes, aliases, buffers, config, inputs, and IDs are also identical. The
first later B/C divergence remains unlocalized; the next diagnostic is opt-in
first-block/attention/MLP/logit instrumentation.

## Hook-localized first B/C divergence

Opt-in hooks on one fixed utterance localized the first B/C difference to
`thinker.model.layers.2.self_attn.q_proj:output`: input exact, k/v exact,
weights/codes/scales exact, q_proj output differs on **18/38,912** elements
(max **0.007574**, mean **1.410e-6**), then layer-2 output differs on 6,144
elements. This is consistent with ordinary GPU GEMM numerical variation; no
packing/loader bug is established and no fix was applied.

## Layer-2 q_proj isolation

The exact captured q_proj input and effective weights are identical. Isolated
B/C projections are bit-identical (0/38,912); captured C matches isolated to
2.4e-7, while captured B has 18 outliers. CPU module vs direct `F.linear` is
exact. The divergence is therefore execution-context-specific, not a packing
or reconstruction difference. See `docs/base3_qproj_isolation_report.md`.
