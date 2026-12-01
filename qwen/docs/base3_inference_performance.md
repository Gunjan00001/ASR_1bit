# Base-3 inference performance

**Date:** 2026-11-01  
**Artifact:** `artifacts/stage1/base3_b12_step1600_canonical.a3p`  
**Protocol:** official Qwen3-ASR prefix algorithm, transformers/portable
ChunkedStreamer, 320 ms chunks, greedy, 32 tokens/chunk, LSP margin 3 + loop
truncation, fixed 50-utterance subset unless stated.

All runtime values are measured on the shared A100 cluster and are descriptive,
not a controlled benchmark against other systems. No speedup is claimed from
serialized size.

## 1. Controlled A/B/C runtime

A single GPU allocation, sequential paths, same IDs and decoding settings.

| split | path | wall (s) | RTF | peak allocated | peak reserved | loops |
|---|---|---:|---:|---:|---:|---:|
| clean | A | 995.9 | 2.745 | 8.641 GB | 13.986 GB | 0 |
| clean | B | 1004.9 | 2.770 | 8.641 GB | 13.986 GB | 0 |
| clean | C | 1004.9 | 2.771 | 8.641 GB | 13.986 GB | 0 |
| other | A | 856.9 | 2.713 | 8.641 GB | 13.986 GB | 4 |
| other | B | 867.1 | 2.746 | 8.641 GB | 13.986 GB | 4 |
| other | C | 864.2 | 2.736 | 8.641 GB | 13.986 GB | 4 |
| clean/250 | A | 5696.4 | 3.141 | 8.731 GB | 13.986 GB | 7 |
| clean/250 | B | 5273.3 | 2.908 | 8.768 GB | 13.986 GB | 12 |
| clean/250 | C | 5197.7 | 2.866 | 8.768 GB | 13.986 GB | 12 |
| clean/500 | A | 10784.0 | 3.035 | 8.731 GB | 13.986 GB | 2 |
| clean/500 | B | 10206.7 | 2.872 | 8.917 GB | 13.986 GB | 41 |
| clean/500 | C | 10164.6 | 2.861 | 8.917 GB | 13.986 GB | 41 |
| other/500 | A | 9291.9 | 2.736 | 8.723 GB | 13.986 GB | 14 |
| other/500 | B | 9674.3 | 2.849 | 9.088 GB | 13.986 GB | 74 |
| other/500 | C | 9671.3 | 2.848 | 9.088 GB | 13.986 GB | 74 |
| full clean | C | 55953.8 | 2.874 | 9.042 GB | 13.986 GB | 203 |
| full other | C | 54834.2 | 2.849 | 10.281 GB | 13.986 GB | 358 |

C is within ~1% of B at every completed scale (contention-dependent).
The only packing cost is the one-time loader (8.30 s), not per-token inference.
C and B have identical peak memory; A is marginally lower. Peak memory grows
with sequence length/KV state (full other uses 10.28 GB allocated), not with
packing. The packed model is materialized into dense fp32 weights, so packing
does not reduce runtime memory.

The A clean row reproduces the committed baseline (15.148 WER, CER 6.668, 346
LSP revisions, 0 loop truncations) and validates the environment.

## 2. One-time loader cost

The packed path decodes codes and non-ternary tensors once at load time. It does
not unpack per forward. The packed artifact is loaded through
`PackedCheckpoint` and `apply_packed_to_model`.

| loader component | before optimization | after table decoder |
|---|---:|---:|
| manifest open/validate | 0.014 s | 0.011 s |
| ternary decode (1.409B codes) | 17.76 s | **5.26 s** |
| non-ternary decode (1.257 GB) | 2.91 s | 3.03 s |
| **total read/decode** | **20.68 s** | **8.30 s** |

The table decoder is `src/asr1bit/packed/base3.py::_DIGIT_TABLE`: a 256×5
lookup from a legal base-3 byte to its five digits. It replaces five strided
div/mod passes, is byte-exact, and keeps all strict validation (illegal bytes,
length, padding, checksum). Benchmarked on a real 12.5M-code layer: 0.095 s →
0.030 s (3.15×), and across the full artifact: 17.76 s → 5.26 s (3.38×).

The loader is CPU-side and one-time. For a 50-utterance evaluation (~1000 s
generation), even the unoptimized 20.7 s was ~2% of the run; after optimization
it is ~0.8%. It is not the inference bottleneck.

## 3. Where the time goes

1. **Autoregressive generation.** The portable streamer re-feeds accumulated
   audio per chunk (O(n²)), so RTF is ~2.7 even on A100. This dominates wall
   time and masks loader or format effects.
2. **Non-ternary decode.** After the table optimization, it is the largest
   loader component (~3.0 s). It includes raw ZIP reads, SHA-256 verification,
   and tensor construction; removing integrity checks would be unsafe.
3. **Ternary decode.** 5.26 s one-time; only ~0.5% of a 50-utterance run.
4. **No per-forward decode.** `apply_packed_to_model` copies dequantized dense
   fp32 weights into the live model; forward passes use ordinary `F.linear`.
   There is no ternary kernel and no per-token unpacking in this prototype.

## 4. Memory

The evaluator records peak CUDA allocated/reserved bytes. Phase 1 results:

| path/split | peak allocated | peak reserved |
|---|---:|---:|
| A clean | 8.641 GB | 13.986 GB |
| B clean | 8.641 GB | 13.986 GB |
| C clean | 8.641 GB | 13.986 GB |
| A other | 8.641 GB | 13.986 GB |
| B other | 8.641 GB | 13.986 GB |
| C other | 8.641 GB | 13.986 GB |

The packed file is smaller on disk, but the runtime model is dense fp32 after
loading. Peak memory is the same for A/B/C, not smaller. Serialized size is not
runtime memory.

## 5. Streaming latency

`StreamTrace` now records per-chunk decode seconds; `eval_streaming.py` reports
first-chunk, mean, p50, p95, max, and total decode latency.

| split / n | path | chunk | chunks | first (s) | mean (s) | p95 (s) | max (s) | RTF | loops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean / 50 | C | 160 | 2291 | 0.775 | 0.884 | 1.372 | 3.472 | 5.588 | 0 |
| clean / 50 | C | 1000 | 387 | 1.288 | 1.369 | 2.166 | 4.809 | 1.461 | 0 |
| clean / 100 | A | 320 | 2159 | 0.877 | 1.519 | 2.465 | 5.715 | 4.857 | 0 |
| clean / 100 | B | 320 | 2159 | 0.841 | 1.560 | 2.529 | 7.378 | 4.989 | 6 |
| clean / 250 | A | 320 | 5788 | 0.873 | 0.983 | 1.535 | 4.703 | 3.141 | 7 |
| other / 50 | C | 160 | 1992 | 0.644 | 0.998 | 1.594 | 5.171 | 6.302 | **58** |

The Phase 1 50-utterance 320 ms JSONs predate the per-chunk instrumentation;
their wall/RTF and memory are still valid. The 320 ms rows above come from the
instrumented Phase 2 evaluator.

The 160 ms other split is the stability outlier: 58 loop truncations and
73.75 WER. This is a model/streaming robustness limit at the shorter chunk, not
a B/C parity issue.

## 6. Optimization decision

- **Implemented:** table-driven Base-3 decode (3.38× ternary decode, exact).
- **Not implemented:** quantized matmul / GPU ternary kernels. There is no
  per-forward packing cost to remove; the dense fp32 forward is the current
  semantics, and a kernel would be a separate deployment project with its own
  accuracy and hardware validation.
- **Not claimed:** speedup from the packed file, reduced runtime memory, or
  real-time performance on CPU/edge.

## 7. Reproduce

```bash
PYTHONPATH=src python scripts/profile_packed_loader.py \
  --packed artifacts/stage1/base3_b12_step1600_canonical.a3p \
  --out artifacts/stage1/base3_canonical_loader_profile.json --repeat 2
```

The controlled A/B/C runtime comes from
`artifacts/stage1/base3_samegpu_20261101/` and the matrix launcher's per-path
JSONs. All runtime values are from completed jobs only.
