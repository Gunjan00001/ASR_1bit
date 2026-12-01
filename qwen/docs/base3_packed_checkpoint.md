# Base-3 packed checkpoint: implementation and parity

**Date:** 2026-10-26  
**Branch:** `quant-methods`  
**Status:** packed loader implemented; exact **parameter** parity passed; official 50-utterance streaming parity **FAILED** on both clean and other. The packed path changes predictions despite exact effective weights and non-ternary state. No promotion.

## Baseline

| field | value |
|---|---|
| checkpoint | `data/checkpoints/qat_stream_aligned17b12/step1600.pt` |
| SHA-256 | `0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345` |
| reference WER | 15.148 clean / 18.977 other, fixed 50-utterance diagnostic subset |
| source checkpoint bytes | 5,637,272,841 |
| quantized decoder projections | 196 |
| baseline packed weight field (2-bit slots) | 352,321,536 B |

The 50-utterance values are diagnostic, not full LibriSpeech.

## What was implemented

- Strict base-3 trit codec in `src/asr1bit/packed/base3.py`.
- Deterministic ZIP container and manifest validation in `src/asr1bit/packed/checkpoint.py`.
- One-tensor-at-a-time model loading in `src/asr1bit/packed/loader.py`.
- Real Qwen construction adapters in `src/asr1bit/packed/qwen_model.py`.
- Packer: `scripts/pack_base3_checkpoint.py`.
- CPU parameter-parity check: `scripts/check_packed_parity.py`.
- Actual storage report: `scripts/report_packed_storage.py`.
- Streaming path: `scripts/eval_streaming.py --packed-checkpoint`.
- Prediction comparator: `scripts/compare_streaming_parity.py`.

The loader uses each layer's **learned** `weight_scale`, not `mean|W|`. The old
mean-based helper is retained only for historical size measurement. This matters:
**6,986,350 / 1,409,286,144 codes (0.496%)** differ; the worst layer differs by
1.47%. The byte count is unchanged, but code values are not interchangeable.

## Format

Container: one deterministic, uncompressed ZIP.

Members:
- `manifest.json`
- `t/<nnnn>.bin`: one packed ternary-code member per BitLinear weight
- `n/<nnnn>.bin`: one raw tensor member per unique non-ternary tensor/alias group

Code mapping:

| ternary code | digit |
|---:|---:|
| -1 | 0 |
| 0 | 1 |
| +1 | 2 |

Five digits per byte; digit 0 is least significant:
`byte = d0 + 3*d1 + 9*d2 + 27*d3 + 81*d4`.
Legal bytes are `0..242`; 243–255 are rejected. Tensors are flattened
row-major. If `numel % 5 != 0`, trailing digit `0` is padding; the manifest
stores the real count and the loader verifies that all padding digits are zero.
There is no multi-byte endianness in the codec; each byte is a complete
five-trit tuple. Raw non-ternary storage is little-endian host bytes.

The manifest stores parameter names, shapes, raw log-scales (`weight_scale`,
float32, so reload is bit-exact), code byte counts, padding, SHA-256 per member,
model/policy metadata, and the source checkpoint hash.

The reader rejects missing/extra ZIP members, bad magic/version, duplicate or
unknown parameter names, wrong shapes/lengths, illegal bytes, non-zero padding,
non-finite scales, bad byte counts, hash mismatches, and manifest totals that do
not match the entries. It never substitutes zeros or defaults.

Non-ternary tensors are stored in **bfloat16 only when the cast is an exact
round-trip**; otherwise their original dtype is used. The real model's 512
non-ternary names are bf16-exact. The tied
`thinker.model.embed_tokens.weight` / `thinker.lm_head.weight` storage is stored
once with both aliases, and both names are restored.

## Commands used

```bash
PYTHONPATH=src python scripts/pack_base3_checkpoint.py \
  --checkpoint data/checkpoints/qat_stream_aligned17b12/step1600.pt \
  --out artifacts/stage1/base3_b12_step1600.a3p \
  --summary artifacts/stage1/base3_b12_step1600_summary.json \
  --verify --overwrite

PYTHONPATH=src python scripts/report_packed_storage.py \
  --packed artifacts/stage1/base3_b12_step1600.a3p \
  --out artifacts/stage1/base3_b12_step1600_storage.json
```

Parity commands (GPU, fixed 50 IDs):

```bash
# current-runtime baseline control (job 12922)
PYTHONPATH=src python scripts/eval_streaming.py \
  --model Qwen/Qwen3-ASR-1.7B \
  --checkpoint data/checkpoints/qat_stream_aligned17b12/step1600.pt \
  --policy decoder_attn_ffn --bit-width 1.58 --group-size 0 \
  --device cuda:0 --n 50 --config clean \
  --chunk-ms 320 --max-new-tokens 32 --unfixed-token-num 5 \
  --lsp-margin-words 3 --lsp-truncate-loops 1 \
  --conditions quantized --out artifacts/stage1/streaming_current_baseline_clean.json

# packed path (job 12911; same command with --config other for the other split)
PYTHONPATH=src python scripts/eval_streaming.py \
  --packed-checkpoint artifacts/stage1/base3_b12_step1600.a3p \
  --device cuda:0 --n 50 --config clean \
  --chunk-ms 320 --max-new-tokens 32 --unfixed-token-num 5 \
  --lsp-margin-words 3 --lsp-truncate-loops 1 \
  --conditions quantized --out artifacts/stage1/streaming_parity_packed_clean.json

PYTHONPATH=src python scripts/compare_streaming_parity.py \
  --baseline artifacts/stage1/streaming_current_baseline_clean.json \
  --packed artifacts/stage1/streaming_parity_packed_clean.json \
  --out artifacts/stage1/streaming_current_parity_clean.json
```

## Measured storage

| item | bytes |
|---|---:|
| actual base-3 packed file | **1,539,710,099** |
| ternary packed weights | **281,857,324** |
| 2-bit-slot reference weights | **352,321,536** |
| base-3 weight saving | **70,464,212 (20.00% of packed weights)** |
| non-ternary stored (unique) | 1,257,532,672 |
| raw log-scale metadata | 784 |
| manifest | 252,107 |
| ZIP/manifest/serialization overhead | 319,319 |
| padding trits | 476 |
| source QAT checkpoint | 5,637,272,841 |
| saving vs source QAT file | 4,097,562,742 (72.69%) |
| unique parameters represented | 2,038,052,480 |
| effective bits/parameter (unique) | 6.0438 |

The historical **2,232,271,152 B** estimate counts the tied embedding twice and
is not directly comparable. With the same one-alias layout, the 2-bit estimate
is **1,610,174,311 B**, versus the actual base-3 **1,539,710,099 B**: the
base-3 effect is **70,464,212 B (4.38%)**. The remaining 692,561,053 B difference
from the historical 2.232 GB is the tied-weight deduplication.

Effective bits are computed over **unique** parameters (2.038 B), whereas the
historical 7.36–7.60 figures used 2.349 B including the tied duplicate; they are
not directly comparable.

This is serialized storage, not runtime memory. No packed kernel or speedup is
claimed.

## Parity

Packer post-write reload check:

- quantized layers: **196/196**
- effective ternary weight parity: **exact**, max abs diff **0.0**
- non-ternary tensors: **512/512**, max abs diff **0.0**
- raw log-scales: exact
- aliases: 1 tied pair restored under both names
- parameter parity: **PASS**

The effective weight is `codes * gamma`; fp32 QAT shadow weights are not stored
and are not reconstructed. This is the correct deployed `alpha=1` representation.

Streaming parity: **FAIL**

The current-runtime baseline control reproduced the committed baseline exactly
on both splits (0/50 hypothesis differences), so the discrepancy is not a stale
baseline artifact:

| split | baseline WER | packed WER | baseline CER | packed CER | hypothesis mismatches |
|---|---:|---:|---:|---:|---:|
| clean (50) | **15.1483** | **13.6653** | 6.6680 | 5.3698 | **21/50** |
| other (50) | **18.9773** | **19.4318** | 7.6005 | 7.9540 | **18/50** |

IDs matched exactly for both splits (`utterance_ids_match=True`); references
matched; protocol settings matched (320 ms, 32 tokens, unfixed 5, LSP margin 3,
loop truncation, ternary/effective per-tensor).

The clean split improved WER by 1.483 absolute and the other split worsened by
0.455 absolute; this is **not** a parity result and not a consistent accuracy
improvement. The per-utterance differences are recorded in
`artifacts/stage1/streaming_current_parity_clean.json` and
`..._other.json`.

Measured runtime/memory (no speed claim; different GPU/contention):

| split/path | wall (s) | RTF | peak allocated | peak reserved |
|---|---:|---:|---:|---:|
| clean baseline | 1002.36 | 2.763 | 8,641,133,568 | 13,985,906,688 |
| clean packed | 5344.28 | 14.740 | 8,641,085,440 | 13,985,906,688 |
| other baseline | 859.08 | 2.719 | 8,641,180,160 | 13,985,906,688 |
| other packed | 4716.46 | 14.941 | 8,641,132,032 | 13,985,906,688 |

The packed path was slower in this run; peak GPU memory was effectively the
same. No speedup or runtime-memory reduction is claimed.

One-time packed-loader profile (CPU, separate from eval wall): manifest
validate **0.014 s**, ternary decode **4.165 s**, non-ternary decode **3.443 s**,
total **7.623 s**. The loader reads each member once; there is no per-forward
unpacking. The ~5.3x eval slowdown is not attributed to loader unpacking and was
not controlled for GPU contention.

No 100-utterance confirmation ran.

## Tests

- `tests/test_packed_base3.py`: codec mapping, odd lengths/padding, empty payloads,
  legal max byte 242, illegal bytes, nonzero padding, length/type validation.
- `tests/test_packed_checkpoint.py`: exact round-trip, learned-scale code choice,
  odd length, empty buffers, aliases, deterministic serialization, truncated ZIP,
  missing manifest/member, extra member, checksum corruption, wrong ternary and
  non-ternary shapes/names, extra model state, non-finite scale, and extra
  quantized entry.
- Existing `tests/test_quant_pack.py` still passes with the strict codec.

Final full-suite result: **470 passed, 1 skipped**; `ruff check .` clean;
`git diff --check` clean.  The packed file SHA-256 is
`6e4e1c2f0c4c4a023d688b59cf0e42e659e77e3aa4f92c1e7fca9da74f1d1ef5`; the
baseline checkpoint SHA-256 remains
`0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345`.

## Root cause of the streaming discrepancy

`BitLinear._quantized_weight` at `alpha=1` evaluates approximately

```text
W + (Q - W),  where Q = ternary_codes * gamma
```

The original model retains the fp32 shadow `W`; the packed model stores only
`Q` and therefore evaluates exactly `Q`. The two are mathematically equal but
not bit-identical in float32. The audit
`artifacts/stage1/base3_forward_parity.json` measured:

- **57,973,198 / 1,409,286,144 (4.11%)** elements differ in this forward
  expression;
- maximum absolute difference **4.284e-8**;
- 196 decoder projections checked.

This is the only state difference not captured by the exact parameter parity;
the non-ternary tensors and effective `codes * gamma` weights are bit-identical.
A small logit difference is sufficient to change greedy streaming tokens and
the LSP revision cascade.

### A/B/C layer check

Using the actual first quantized projection (`layer.0.self_attn.q_proj`) and a
fixed input:

| path | definition | A vs B | B vs C |
|---|---|---:|---:|
| A | original `BitLinear` shadow forward | max abs **5.36e-7**, 5,025/8,192 outputs differ | — |
| B | same model, `Q` materialized | — | **0.0**, 0/8,192 |
| C | base-3 packed loader | — | exact with B |

For this layer, `A` vs `Q` differed in **307,506/4,194,304** weight elements
(max 9.31e-9); scales and codes were exactly equal. The first divergence is
therefore the first quantized projection, before any block/logit comparison.
B completed as an opt-in `materialize_effective_weights` diagnostic on GPU 3
(job 13147): clean **14.8305**, other **23.75**. B does not reproduce C
end-to-end (16/50 and 18/50 hypotheses differ) and changes A (17/50 and 24/50).
The three paths ran on different A100 allocations, so full-model attribution
remains device-confounded. Full-model block/logit instrumentation was not added;
end-to-end transcripts provide the downstream evidence.

Streaming revisions also changed: clean LSP revisions 346 → 349, other 353 → 372;
loop truncations stayed 0 and 4 respectively. Transcripts differed on 21/50 and
18/50 utterances.

### Correction decision

No safe correction preserves all three constraints simultaneously:

- making packed `C` match original `A` requires retaining the fp32 shadow `W`
  (the storage optimization disappears);
- materializing `Q` for the original model changes the committed baseline WER
  and violates the requirement that the original runtime baseline reproduce
  `15.148/18.977` exactly;
- a compact residual/fixed-code workaround is a new inference semantic and was
  not implemented without evidence/validation.

The diagnosis is therefore recorded and the baseline is preserved; no packed
promotion.

## Remaining limitations

- Streaming parity fails; the base-3 packed checkpoint cannot reproduce the
  original fp32-shadow STE behavior.
- No packed inference kernel; serialized size is not runtime memory.
- The historical 2.232 GB figure included the tied embedding twice; the actual
  file is smaller for that separate reason.
- The loader requires the same HF model architecture/config/tokenizer; the packed
  file stores weights, not the tokenizer.
- The QAT fp32 shadows are intentionally discarded; exact behavior would require
  preserving them or changing inference semantics for both paths.
- No 100-utterance confirmation was run.

## Decision

**Storage bytes: smaller; parameter parity: exact.**  
**Streaming parity: FAIL** on both clean and other.  
**Storage optimization: NOT SUCCESSFUL** under the stated unchanged-behavior
criterion.  
**Promotion: NONE.** The baseline remains unchanged.

The next evidence-based action is **not** another packed evaluation. It is a
design decision:

1. preserve the fp32 shadow weights (or a lossless residual) so the original
   alpha=1 forward is bit-identical, accepting the storage cost; or
2. define a fixed-code `Q` inference path for **both** baseline and packed
   models, re-establish a new baseline, and preregister the changed inference
   semantics; or
3. stop this storage optimization.

No 100-utterance run is justified until one of these is chosen and the 50-utterance
parity is re-established.

## Canonical follow-up (2026-11-01)

The boundary cause was localized to the FP32 evaluation of
`gamma = exp(log_scale)` (one ULP difference between CPU and GPU), not to
packing, reconstruction, GEMM, or activation quantization. A canonical
deployment quantizer now evaluates gamma and the `W/gamma` ratio in FP64 on CPU,
with explicit ties-to-even rounding; materialization, packing, loading, and the
parity checker share it. The new artifact
`artifacts/stage1/base3_b12_step1600_canonical.a3p` has **0 code differences**
and **0 effective-weight differences** versus canonical materialization (max
error 0.0), and all 196 CPU layer outputs are identical. The old artifact is
preserved and is pre-canonical. See
[`base3_canonical_quantization_report.md`](base3_canonical_quantization_report.md)
for the design, verification, and the GO decision for the 50-utterance B/C
confirmation.
