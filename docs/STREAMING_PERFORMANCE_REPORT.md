# Streaming Performance Report

Milestone 4 performance audit of the corrected bounded-context stateful path.
All numbers are dev-clean and use the selected v2 packed artifacts. No training
was run and no checkpoint was changed.

## 1. Measurement protocol

| Item | Value |
|---|---|
| Hardware | NVIDIA A100-SXM4-80GB, CUDA 12.6 build, PyTorch 2.11 |
| Evaluation | 256 dev-clean utterances, seed 42, 320 ms chunks |
| Context | 1.0 s current, 0.8 s left, 0.32 s right |
| Model | packed v2 2-bit FFN and Strategy A |
| Warm-up | one model load; each session runs the full stream; GPU synchronized around each encoder call |
| Clock | CUDA synchronous wall time in the server process |
| Excluded | browser rendering and network transit are separate |

The corrected run is `results/stateful_gpu_256_fixed.json`. The pre-fix
`results/stateful_gpu_256.json` is retained as history; it was measured under
different shared-GPU load and with the feature-index defect.

## 2. End-to-end latency

| Metric | 2-bit FFN | Strategy A | Target |
|---|---:|---:|---:|
| First partial, batch processing only | 0.96 s | 1.16 s | < 1.0 s |
| First partial, audio-timeline estimate | ~1.96 s | ~2.16 s | < 1.0 s |
| Browser first partial (FFN, fake mic) | 2.51 s | not run | < 1.0 s |
| Average update interval | 0.96 s | 1.16 s | < 0.320 s |
| p95 update interval | 0.97 s | 1.17 s | < 0.320 s |
| Finalization | 1.08 s | 1.30 s | < 0.5 s |
| RTF | 1.02 | 1.23 | < 1.0 |
| Encoder recomputation ratio | 1.96× | 1.96× | minimize |
| Peak GPU allocation | 1.894 GB | 1.894 GB | — |
| Dropped chunks | 0 | 0 | 0 |
| Model load (cold) | 6.03 s | 10.07 s | — |
| Mean encoder calls per utterance | 7.65 | 7.65 | — |
| Mean processing per call | 0.963 s | 1.161 s | — |

Both models remain above real time. FFN is closest, but its RTF is still
**> 1.0**, and neither model meets the update/finalization latency targets.
The batch harness feeds chunks as fast as possible, so its 0.96 s/1.16 s
"first partial" is processing time after the first chunk, not audio-start
latency. Adding the 1.0 s current-segment delay gives an estimate of ~1.96 s
(FFN) / ~2.16 s (A); the browser measured 2.51 s for FFN. The <1 s target is not
met under any consistent accounting.

## 3. Cached-weight serving result

The opt-in expanded-weight cache removes the packed-runtime copies. The full
256-utterance CUDA run (`results/stateful_gpu_256_cached.json`) produced
**identical WER/CER** to the uncached run while changing performance and memory:

| Metric | FFN uncached | FFN cached | A uncached | A cached |
|---|---:|---:|---:|---:|
| Final WER | 6.17% | 6.17% | 4.36% | 4.36% |
| Partial WER | 12.78% | 12.78% | 11.07% | 11.07% |
| Stable WER | 14.40% | 14.40% | 12.65% | 12.65% |
| First-partial compute | 0.96 s | 0.019 s | 1.16 s | 0.017 s |
| First-partial audio-timeline estimate | ~1.96 s | ~1.018 s | ~2.16 s | ~1.017 s |
| Avg/p95 update processing | 0.96/0.97 s | 0.021/0.022 s | 1.16/1.17 s | 0.020/0.021 s |
| Finalization | 1.08 s | 0.022 s | 1.30 s | 0.019 s |
| RTF | 1.02 | **0.021** | 1.23 | **0.020** |
| Peak GPU | 1.89 GB | **3.22 GB** | 1.89 GB | **3.26 GB** |

The cached path clears the RTF < 1 target by a wide margin and its processing
latency is far below 320 ms. The audio-timeline first partial is still
**~1.02 s**, because the 1.0 s current segment must arrive before the first
result; it narrowly misses the <1 s target. The 1.0 s update cadence remains a
latency-floor choice even when compute is ~20 ms.

This is an **opt-in serving cache**, not a new artifact: the packed v2 files are
unchanged. It increases GPU memory by roughly 1.3–1.4 GB in the full process.
It must not be described as storage compression or as a default benchmark.

## 4. Where the time goes

The corrected diagnostic measured an **encoder recomputation ratio of 1.96×**
for both models: each 1.0 s current segment causes a full 1.32 s left/current/
right encoder window. The encoder is therefore called once per segment over
more audio than the segment itself, and there is a mandatory right-context
delay.

The architecture/state audit shows:

- feature extraction is exactly streamable and is not the accuracy bottleneck;
- the positional convolution and 24 Conformer layers are re-evaluated for each
  bounded window;
- the convolution modules have kernel 31 and cannot be reused exactly across a
  bidirectional attention layer without the attention output for the same
  window;
- attention is bidirectional, so an ordinary KV cache is not valid;
- the CTC projection and CPU incremental decoder are small relative to the
  encoder, but their per-call synchronization and transfer add fixed overhead;
- `ModelManager.logits_array` synchronizes before and after each call, which is
  necessary for clean timing but adds a host round trip per segment.

A component-level CUDA profile completed for one real 1.32 s window
(`results/streaming_profile_gpu.json`; job `14472`). Times are medians of 10
CUDA-event repetitions after warm-up:

| Stage | Median | Share of full forward |
|---|---:|---:|
| Full model forward | 0.985 s | 100% |
| Feature extractor | 0.00087 s | 0.09% |
| Feature projection | 0.000078 s | 0.01% |
| **Conformer encoder** | **0.974 s** | **98.8%** |
| CTC head | 0.000057 s | 0.006% |
| CPU waveform normalization | 0.00060 s | — |
| Host-to-device copy | 0.00017 s | — |
| CPU incremental decode | 0.00012 s | — |

The encoder is the bottleneck by a wide margin. Feature extraction, projection,
CTC projection, and decoding are negligible for this window. The top operator
table also exposes the packed-runtime cost: **79 host-to-device copies**
(81.7 ms) and **aten::copy_** (85.8 ms) per forward, corresponding to each
packed layer unpacking its codes on the CPU and copying FP weights back to the
GPU. An opt-in serving-only expanded-weight cache removed this hot-path cost;
see section 7 for the cached profile and full-set confirmation.

Peak GPU allocation in the profile was 1.184 GB; the 256-utterance process peak
was 1.894 GB (allocator retention). The profiler table initially failed because
the PyTorch version exposes a different `FunctionEventAvg` field; the corrected
operator table is `results/streaming_profile_gpu_v2.json`.

## 5. Cold versus warm

Cold model load was **6.03 s** (FFN) and **10.07 s** (A), from the packed v2
artifacts. Once loaded, the per-segment warm calls are ~0.96 s (FFN) and
~1.16 s (A). A browser session therefore has a separate startup penalty before
the first partial; the reported first-partial numbers begin after audio starts,
not after page load.

The CUDA WebSocket E2E recorded a model load of 8.35 s and first partial 1.76 s
on a single short utterance; the browser E2E recorded first partial 2.51 s.
Those are integration numbers, not accuracy or steady-state throughput. With
the cache, steady-state per-window processing is ~0.02 s, but the 1.0 s current
segment still sets the audio-timeline latency floor.

## 6. Context ablation tradeoff

The 64-utterance FFN ablation (`results/streaming_ablation_ffn_64_fixed.json`)
confirms that context is not optional:

| Config | Final WER | Partial WER | Stable WER | RTF | Recompute |
|---|---:|---:|---:|---:|---:|
| Baseline 1.0/0.8/0.32 | 5.76% | 12.35% | 14.32% | 1.03 | 1.96× |
| Current 0.5 s | 7.50% | 10.53% | 12.95% | 1.95 | 2.99× |
| Current 1.5 s | 4.85% | 14.70% | 16.36% | 0.72 | 1.60× |
| Left 0.0 s | 33.41% | 36.44% | 38.26% | 1.02 | 1.28× |
| Right 0.0 s | 17.88% | 19.70% | 22.35% | 1.04 | 1.69× |
| Right 0.64 s | 4.85% | 17.20% | 18.64% | 1.02 | 2.22× |

Paired bootstrap: right 0.64 improves final WER by **−1.05 pp**
(95% CI −1.95 to −0.15), but worsens partial/stable WER and raises recompute.
Current 1.5 is −1.00 pp with CI including zero and updates only every ~1.5 s.
Neither is promoted; left/right removal is catastrophic. No GPU timing in this
table should be compared without the same load/warm-up protocol.

## 7. Packed-runtime profile

Profiling found that every packed layer calls `effective_weight()` per forward:
packed bits are copied GPU→CPU, unpacked, then FP32 weights are copied CPU→GPU.
The profile shows 79 host-to-device copies (81.7 ms) and 85.8 ms of
`aten::copy_` for one forward.

An opt-in `materialize_weight()` cache was added. It expands each packed layer
once after loading, keeps the original packed artifact untouched, and uses the
cached FP weight for all subsequent forwards. A test proves cached and uncached
forwards are bit-identical, and the full cached 256-utterance run confirms
identical WER/CER.

The cached CUDA profile (`results/streaming_profile_gpu_cached.json`) measured:

| Stage | Uncached | Cached |
|---|---:|---:|
| Full model forward | 0.952 s | **0.01635 s** |
| Conformer encoder | 0.947 s | **0.01569 s** |
| Feature extractor | 0.00087 s | 0.00068 s |
| CTC head | 0.000059 s | 0.000041 s |
| Peak GPU allocation (profile) | 1.184 GB | 2.510 GB |
| Host-to-device copies | 79 | removed from the hot path |

The cache is **not enabled by default**. It trades GPU memory for the removal of
the per-forward unpack/copy cycle. A one-utterance CPU cache smoke test
(`results/stateful_cache_cpu_smoke.json`) also produced WER 0; its CPU RTF 0.967
is not a GPU comparison.

## 8. What is not yet justified

The following are candidates, not results:

- `torch.compile` / CUDA graphs for the fixed 1.32 s window shape;
- FP16/BF16 autocast or inference-mode casting;
- fusing/streaming the packed expansion;
- asynchronous preprocessing and decoding;
- reduced host synchronization;
- true context caching after an architecture change.

Each must be compared on the same GPU, audio, warm-up, and synchronization
protocol, with accuracy unchanged. Packed weights expand to FP32 before
`F.linear`; storage compression is not inference acceleration.

## 9. Reproduction

```bash
cd "/home/jiit_992401210050/Desktop/ASR WaveTransformer/ASR_1bit"
export ONEBIT_AUDIO_DECODER=soundfile

# Corrected end-to-end benchmark, default (both selected models)
qsub cluster/eval_stateful_fixed.pbs

# Corrected end-to-end benchmark, opt-in cached serving weights
qsub cluster/eval_stateful_cached.pbs

# Component profiles: uncached and cached
qsub cluster/profile_gpu_v2.pbs
qsub cluster/profile_gpu_cache.pbs

# Controlled context/chunk ablation
qsub cluster/ablation_gpu_fixed_short.pbs
```

The ablation script uses one variable at a time and paired utterance bootstrap
against the baseline. Results are in
`results/streaming_ablation_ffn_64_fixed.json`.

## 10. Conclusion

- Correctness: the feature-frame off-by-one is fixed and tested.
- Accuracy: the full-set gap is still 3.7 pp (FFN) / 1.6 pp (A) versus offline;
  bounded attention is the primary cause.
- Performance, default path: **not real-time**. FFN RTF 1.02, A 1.23.
- Performance, opt-in cache: **RTF 0.021/0.020** with identical WER/CER; first
  partial is still ~1.02 s audio-timeline, and peak GPU rises to 3.22/3.26 GB.
- The main measured bottleneck was packed-runtime host/device copying plus the
  encoder; caching removes the copies, leaving the 24-layer encoder and the
  1.0 s segment cadence. The cache is opt-in and not a storage-compression
  change.
