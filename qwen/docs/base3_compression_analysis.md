# Base-3 compression analysis

**Date:** 2026-11-01  
**Artifact:** `artifacts/stage1/base3_b12_step1600_canonical.a3p`  
**SHA-256:** `f212ee4b3912397be310f21d68f4abc9b810cadd3027589a5ed39d7c85cce4bb`  
**Source checkpoint:** `data/checkpoints/qat_stream_aligned17b12/step1600.pt`  
**Source SHA-256:** `0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345`

All sizes below are measured serialized bytes. They are not runtime memory
measurements and imply no speedup.

## 1. Headline

The canonical Base-3 artifact is **1,539,710,262 bytes (1.540 GB)**. It is
**3.66× smaller than the 5.637 GB FP32 QAT checkpoint** (which contains fp32
shadow weights) and **3.05× smaller than a bf16 deployed model**. Against the
same-layout 2-bit representation it is only **4.38% smaller**. The large
apparent gain versus the historical 2.232 GB estimate comes mostly from
storing the tied embedding once, not from Base-3 packing.

| comparison | reference bytes | canonical bytes | ratio | saving |
|---|---:|---:|---:|---:|
| FP32 QAT checkpoint | 5,637,272,841 | 1,539,710,262 | **3.661×** | 4,097,562,579 B |
| bf16 deployed model (2.349B logical params) | 4,699,000,000 | 1,539,710,262 | **3.052×** | 3,159,289,738 B |
| historical 2-bit total (tied embedding counted twice) | 2,232,271,152 | 1,539,710,262 | **1.450×** | 692,560,890 B |
| **same-layout 2-bit total** | **1,610,174,474** | **1,539,710,262** | **1.0458×** | **70,464,212 B (4.376%)** |
| 2-bit weight slots vs Base-3 weight field | 352,321,536 | 281,857,324 | **1.250×** | **70,464,212 B (20.00%)** |

The **same-layout** row is the honest comparison: the historical 2.232 GB
figure counted the tied embedding twice, so it overstates the Base-3 gain.

## 2. Where the bytes go

| component | bytes | share of file |
|---|---:|---:|
| non-ternary bf16 state (embeddings, encoder, norms, etc.) | 1,257,532,672 | **81.67%** |
| ternary decoder codes (Base-3) | 281,857,324 | 18.31% |
| manifest JSON (+ rule metadata) | 252,270 | 0.016% |
| fp32 log-scales | 784 | <0.001% |
| ZIP framing + padding trits | 67,212 | 0.004% |
| **total** | **1,539,710,262** | **100%** |

The ternary decoder is only 18.3% of the artifact. Even reducing the ternary
field to zero would leave a 1.258 GB file. The dominant storage cost is the
40% of parameters that remain bf16.

## 3. Is Base-3 packing near its limit?

A ternary digit carries `log2(3) = 1.58496` bits. Five trits per byte carry
`1.6` bits/trit, so the byte-aligned codec is within **0.015 bits/trit
(about 0.95%)** of the information-theoretic limit for the ternary field.
A larger or arithmetic-coded block could recover at most roughly 2.7 MB of
the 282 MB ternary field. That is not a material compression lever.

Constraints that remain:

- The reader must be able to decode exactly; no lossy residual is used.
- The manifest stores raw fp32 log-scales so reload is bit-exact.
- Padding trits are verified to be zero.
- The canonical code rule is recorded in the manifest
  (`format.ternary_code_rule = canonical-v1`).

## 4. Comparison with the existing 2-bit implementation

The existing 2-bit representation stores four ternary codes per byte
(`4 × 2 = 8` bits/byte, 2 bits/trit). Base-3 stores five trits per byte
(1.6 bits/trit). For the same 1,409,286,144 ternary codes:

| representation | weight bytes | bits/trit |
|---|---:|---:|
| 2-bit slots | 352,321,536 | 2.000 |
| Base-3, 5 trits/byte | **281,857,324** | **1.600** |

This is a real **20.00% reduction of the ternary weight field** and a **4.376%
reduction of the complete same-layout artifact**. It is not a 3× or 2×
compression story; the non-ternary state dominates.

## 5. What could reduce storage further (not implemented)

1. **Quantize the non-ternary decoder/encoder state.** This is the only
   large lever: 81.7% of the file is bf16. It requires a separate accuracy
   experiment and is outside the Base-3 format change.
2. **Keep a 2.0-bit average mixed decoder plan.** A decoder-only mixed plan
   at 2.0 bits is approximately the same size as ternary; at 2.5 bits it is
   larger. No measured accuracy win exists for the mixed candidates.
3. **Entropy-code the ternary field.** At most ~1% of the field (~2.7 MB),
   far below the cost/complexity threshold.
4. **Quantize embeddings.** The tied embedding is the largest single
   non-ternary component; changing it changes model semantics and needs
   its own evaluation.

None of these is counted as achieved compression here.

## 6. Acceptance decision

- **Base-3 serialization: GO for storage.** It is exact for the canonical
  codes, 20.00% smaller than 2-bit slots for the ternary field, and 4.376%
  smaller for the complete same-layout artifact.
- **Base-3 as a major compression method: NO-GO.** The complete artifact is
  still 1.540 GB because 81.7% of it is bf16. The method is a modest,
  correct serialization improvement, not a step-change in model size.
- **Runtime memory/speed: no claim.** The packed file is decoded into a
  dense fp32 model at load time; serialized size is not runtime memory.

## 7. Reproduce

```bash
PYTHONPATH=src python scripts/report_packed_storage.py \
  --packed artifacts/stage1/base3_b12_step1600_canonical.a3p \
  --out artifacts/stage1/base3_b12_step1600_canonical_storage.json
```

The machine-readable table is
`artifacts/stage1/base3_compression_metrics.json`.
