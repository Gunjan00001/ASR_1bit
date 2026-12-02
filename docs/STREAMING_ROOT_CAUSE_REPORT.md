# Streaming Root-Cause Report

Milestone 4 investigation of the 2-bit FFN and Strategy A Wav2Vec2-Conformer
streaming paths. Dev-clean only. No selected checkpoint was modified and no
training was launched.

## 1. Repository and baseline inventory

| Item | Verified state |
|---|---|
| Branch | `persistent-conformer` |
| HEAD | `03cfa17` (`docs: record stateful streaming measurements and limitations`) |
| Worktree | Milestone-4 changes are intentionally uncommitted |
| Selected FFN artifact | `checkpoints/qat_ffn_mixed_2bit_full_packed_v2/model_packed.safetensors`, SHA-256 `e8e138050f2252a3b9aa327aec87cbe3340f244509ab2b6953d491bd8881c856` |
| Selected Strategy A artifact | `checkpoints/attn_2bit_on_2bitffn_A_final1875_packed/model_packed.safetensors`, SHA-256 `4d529115e4a436cc8686aca4da246558a981bef167a2be709c9cd8297166d356` |
| Default path | `StatefulStreamingSession`, non-overlapping current segments |
| Legacy path | `StreamingSession` (`streaming_version=chunked`) |
| Frontend | AudioWorklet → WebSocket, stateful mode |
| Test suite | 183 tests before this milestone; **192 pass** after the new diagnostics |

The audit confirmed these ordering and state behaviors:

1. `ModelManager.logits_array` applies `Wav2Vec2Processor` normalization to each
   window independently.
2. Offline inference applies the same normalizer to the complete utterance.
3. `StatefulStreamingSession` uses 1.0 s current segments, 0.8 s left, 0.32 s
   right, and one encoder call per current segment.
4. `IncrementalCTCDecoder` carries the previous CTC token, blank/repeat state,
   current word, committed words, and final flush.
5. The Conformer is bidirectional; the encoder receives a finite left/current/
   right window, not the full history.

## 2. Deterministic diagnostic harness

`scripts/streaming_diagnostic.py` runs, on exactly the same audio and reference:

- offline full inference;
- actual `StatefulStreamingSession`;
- control A: globally normalized waveform, same bounded windows;
- control B: exact globally extracted feature frames, same bounded encoder;
- a persistent-feature session on globally normalized audio.

It stores per-utterance references, offline/streaming/partial/stable text,
chunk boundaries, feature and logit frame counts, all partial texts, update
timestamps, first-partial latency, finalization, RTF, encoder recomputation,
and per-stage tensor comparisons.

The model is instrumented with forward hooks on the feature extractor, feature
projection, rotary positions, positional convolution, all 24 Conformer layers,
their self-attention and convolution modules, the final encoder, and the CTC
head. Comparisons are made only over the common valid frame range.

## 3. Measured first divergence

Detailed run: `1988-24833-0026`, FFN, first bounded window, 320 ms chunks.

| Stage | Max abs diff | Mean abs diff | First differing frame |
|---|---:|---:|---:|
| Normalized waveform (`input_values`) | **2.3904** | **0.1209** | sample-level |
| Feature extractor | 0.5089 | 0.0158 | 0 |
| Feature projection | 6.4051 | 0.2904 | 0 |
| Rotary positions | 0.0000 | 0.0000 | — |
| Layer 0 output | 4.9790 | 0.1667 | 0 |
| Layer 0 attention | 5.9323 | 0.4794 | 0 |
| Layer 0 convolution | 12.9859 | 0.2510 | 0 |
| Layer 23 output | 1.4754 | 0.0778 | 0 |
| Final encoder | 1.4426 | 0.0555 | 0 |
| CTC logits | 9.8395 | 0.6786 | 0 |
| Greedy tokens | — | — | frame 28 |

**Earliest divergence: input normalization.** The browser window is normalized
with its own mean/std; offline inference uses the whole utterance. This changes
the waveform before feature extraction.

## 4. Controls isolate the cause

The controls are crucial because the earliest difference is not necessarily the
cause of the final WER gap.

| Path, 32 dev utterances | Final WER | Final CER | Partial WER | Stable WER | RTF |
|---|---:|---:|---:|---:|---:|
| Offline | 2.87% | 0.81% | — | — | — |
| Actual bounded streaming | 5.74% | 1.80% | 12.28% | 14.51% | 1.04 |
| Globally normalized windows | 5.58% | 1.83% | 12.12% | 14.35% | 1.02 |
| Globally extracted features + bounded encoder | 5.90% | 1.86% | 12.44% | 14.67% | 1.02 |
| Persistent features, globally normalized audio | 5.90% | 1.86% | 12.44% | 14.67% | 1.02 |

Corrected full 256-utterance run (`results/stateful_gpu_256_fixed.json`):

| Model | Final WER | Partial WER | Stable WER | Offline WER | First partial | Avg/p95 update | Finalization | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FFN | 6.17% | 12.78% | 14.40% | 2.46% | 0.96 s* | 0.96/0.97 s | 1.08 s | 1.02 |
| A | 4.36% | 11.07% | 12.65% | 2.73% | 1.16 s* | 1.16/1.17 s | 1.30 s | 1.23 |

*Batch compute time after chunks are available; audio-timeline estimates are ~1.96/2.16 s, browser 2.51 s. The full-set gap is 3.7 pp (FFN) and 1.6 pp (A). The pre-fix full run was
6.19% / 4.21%; those differences are small and do not establish that the
alignment fix improved WER. The fix is justified by the direct feature-index
test, not by a metric gain.

On the same window:

- globally normalized features match offline features to 0.0007 max (float
  boundary), and feature projection to 0.0088 max;
- even then, layer-0 attention differs by **4.84** max and convolution by
  **12.97** max;
- exact global features do not improve final WER (5.90% versus 5.74%).

Therefore window normalization is the **first numerical divergence** but is not
the main cause of the final WER gap. The dominant cause is the bounded
bidirectional attention/convolution context, which appears at layer 0 and
propagates through the encoder.

Paired bootstrap over the 32 utterances: actual minus offline mean WER
difference **+1.68 pp**, 95% CI **+0.49 to +3.17 pp**. Global normalization
versus actual: **−0.22 pp**, 95% CI **−0.67 to 0.00 pp**. Exact features versus
actual: **−0.03 pp**, 95% CI **−0.58 to +0.41 pp**; this control is not an
accuracy improvement.

## 5. Feature-frame off-by-one defect

The audit found a real alignment defect. `feat_frames(samples)` returns the
number of complete feature frames, not the frame index. For this frontend the
stride product is 320 samples, so the absolute index of a window start is
`samples // 320`, not `feat_frames(samples)`.

Direct check against the actual model:

- a window starting at sample 8000 matches full feature frame 25, while
  `feat_frames(8000)` reports 24;
- at 16000 it matches frame 50, while `feat_frames(16000)` reports 49;
- at 3200 it matches frame 10, while `feat_frames(3200)` reports 9.

This index was used for both rotary position offsets and current-logit slicing.
The fix is `ModelManager.feature_frame_index()` and its use in the stateful and
persistent paths. Regression tests are in
`tests/test_feature_frame_alignment.py`.

Effect of the fix:

- persistent-feature four-utterance final WER: **7.14% → 3.57%** (now matches
  the bounded default on that sample);
- exact-global-feature 32-utterance control: **6.54% → 5.90%**;
- actual bounded streaming on 32 utterances: 5.58% → **5.74%**; the fix does
  not close the main context gap, but it is a correctness fix;
- full 256: 6.19% → **6.17%** (FFN), 4.21% → **4.36%** (A). The changes are
  small and do not support a speed/accuracy improvement claim.

## 6. Partial and stable-prefix WER

The high partial/stable numbers are not solely encoder errors:

- on 32 utterances, last-partial WER is 12.28% and stable-prefix WER 14.51%,
  versus 5.74% final; on 256 it is 12.78%/14.40% versus 6.17% (FFN);
- the last partial equals the final text in only **28.1%** of utterances;
- stable-prefix output intentionally withholds the last uncommitted word and
  only commits at the tokenizer delimiter;
- finalization occurs after the stream stops and is a separate 1.07 s mean
  operation in the corrected 256 run.

The first partial is necessarily incomplete: on the detailed utterance the
1.0 s partial is `ive decid` (WER 85.7%), while the second update is the full
sentence (WER 0%). Reporting the **last partial** as "partial WER" mixes model
errors with reporting/finalization lag. The harness now stores every partial,
its metrics, the best partial, and whether the last partial equals final.

## 7. Persistent-feature degradation

The feature encoder is exactly streamable on identical normalized input
(129/129 frames, max 2.98e-6, logits 0.0). The earlier 7.14% persistent result
was not evidence that feature state is invalid; it was dominated by the
frame-index defect described above. After the fix, the persistent feature path
matches the bounded default on the four-utterance check and is 5.90% versus
5.74% on the 32-utterance control.

The remaining limitation is unchanged: feature state does not preserve
Conformer attention or convolution state. Exact persistent Conformer inference
is impossible with ordinary KV caching without changing the trained
bidirectional semantics.

## 8. Cached serving performance

The profile found per-forward packed expansion causing 79 host-to-device copies
and 85.8 ms of `aten::copy_`. The opt-in `materialize_weight()` cache is
bit-identical in tests and preserves full-set WER/CER:
`results/stateful_gpu_256_cached.json` measures RTF 0.021/0.020 and processing
latency ~16–22 ms. It is not enabled by default; it raises peak GPU to
3.22/3.26 GB. The audio-timeline first partial remains ~1.02 s.

## 9. Ranked root causes

1. **Bounded bidirectional attention context** — the first post-normalization
   divergence is layer-0 attention; bounded left/right context cannot reproduce
   the full bidirectional representation. This is the main WER gap.
2. **Frame-index off-by-one** — real bug in rotary positions and logit slicing;
   fixed. It explains the rejected persistent-feature degradation, not the
   whole streaming gap.
3. **Window-local normalization** — earliest numerical divergence, but a
   globally normalized control has essentially the same streaming WER. It is a
   reproducibility issue first and an accuracy issue second.
4. **Temporal convolution / propagation** — large differences after attention,
   but downstream; its input is already altered by bounded attention.
5. **Partial/stable reporting and finalization** — explains the large gap
   between partial/stable WER and final WER; not an encoder cause.
6. **Greedy CTC decoder** — not the origin. The same incremental decoder over
   offline logits reproduces the offline text; differences begin upstream.

## 10. Context ablation

`scripts/streaming_ablation.py` runs one-variable dev-only ablations on the
corrected code with paired utterance bootstrap against the baseline:

- current segment: 0.5, 1.0 (baseline), 1.5 s;
- left context: 0.0, 0.8 (baseline), 1.6 s;
- right context: 0.0, 0.32 (baseline), 0.64 s;
- chunk size: 160 versus 320 ms.

Completed 64-utterance FFN run (`results/streaming_ablation_ffn_64_fixed.json`;
paired bootstrap against baseline, 2,000 resamples):

| Config | Final WER | Partial WER | Stable WER | First-partial compute | Avg update | Finalization | RTF | Recompute |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1.0/0.8/0.32 | 5.76% | 12.35% | 14.32% | 0.96 s | 0.97 s | 1.06 s | 1.03 | 1.96× |
| Current 0.5 s | 7.50% | 10.53% | 12.95% | 1.31 s | 0.96 s | 1.16 s | 1.95 | 2.99× |
| Current 1.5 s | 4.85% | 14.70% | 16.36% | 0.96 s | 0.97 s | 0.98 s | 0.72 | 1.60× |
| Left 0.0 s | 33.41% | 36.44% | 38.26% | 0.96 s | 0.96 s | 1.06 s | 1.02 | 1.28× |
| Right 0.0 s | 17.88% | 19.70% | 22.35% | 0.96 s | 0.98 s | 0.82 s | 1.04 | 1.69× |
| Right 0.64 s | 4.85% | 17.20% | 18.64% | 0.96 s | 0.96 s | 1.42 s | 1.02 | 2.22× |

Paired bootstrap versus baseline (mean WER difference, 95% CI):

- current 0.5: **+1.61 pp** (+0.51 to +2.84) — worse;
- current 1.5: **−1.00 pp** (−2.10 to +0.11) — not conclusive;
- left 0.0: **+28.71 pp** (+25.39 to +32.32) — catastrophic;
- right 0.0: **+14.18 pp** (+11.13 to +17.91) — catastrophic;
- right 0.64: **−1.05 pp** (−1.95 to −0.15) — significant WER improvement,
  but partial/stable WER worsens and recompute rises from 1.96× to 2.22×.

Left and right context are both essential. `right_0.64` is an accuracy
tradeoff, not a selected serving configuration: it adds right-context delay,
worsens partial/stable metrics, and increases encoder work. `current_1.5` gives
RTF 0.72 on this run but updates only every ~1.5 s and its WER gain is not
conclusive; it is not promoted.

The first-partial column in the batch table is **compute time after chunks are
available**, not audio-start latency. With audio-timeline accounting the
estimate is `stream_end + processing`; for the baseline it is about 1.96 s
(1.0 s current + 0.96 s compute), and the browser measured 2.51 s. The <1 s
target is not met.

## 11. Training proposal (not launched)

The measured failure is bounded bidirectional context, first visible at layer-0
attention and propagated through the encoder. Inference-only changes cannot
recover future context: larger left context adds past information but does not
make the model causal; exact feature state removes front-end recomputation but
does not change attention.

A separate, approval-gated experiment is justified:

- **Direction A — context-matched fine-tuning:** fine-tune the existing model
  with a limited-lookahead/chunk mask matching the serving window, initialized
  from the selected checkpoint; preserve quantization-aware constraints.
  This directly addresses the measured layer-0 divergence.
- **Direction B — streaming-aware distillation:** use the full-context
  checkpoint as teacher and a causal/chunkwise student, with boundaries sampled
  from the same 0.32–1.0 s distribution used at serving time.
- **Data:** train-clean-100 for a pilot, then train-clean-100+other-500 only
  after a passing pilot; never validation/test.
- **Compute:** rough planning range only, not a measured commitment: 20–40
  A100-hours for 100 h/2 epochs, or 100–200 A100-hours for 960 h/1 epoch at
  batch 4 with gradient checkpointing. Profile one step before approval.
- **Risks:** forgetting, quantization interaction, boundary overfitting,
  evaluation leakage. Roll back to the frozen selected artifacts by SHA-256.
- **Evaluation:** fixed dev-256 with paired bootstrap, separate partial/stable
  metrics, test touched only once after dev selection, RTF on the same A100.
- **Approval:** explicit user approval required before any training.

Do not launch a full run from this milestone.

## 12. Reproduction

```bash
cd "/home/jiit_992401210050/Desktop/ASR WaveTransformer/ASR_1bit"
export ONEBIT_AUDIO_DECODER=soundfile

# Detailed CPU diagnostic (one utterance, all controls)
.venv/bin/python scripts/streaming_diagnostic.py \
  --model ffn2bit --n 1 --detail --device cpu \
  --output results/streaming_diagnostic_cpu_n1_fixed.json

# 32-utterance CUDA diagnostic
qsub cluster/diagnostic_gpu_fixed.pbs

# 256-utterance corrected streaming evaluation
qsub cluster/eval_stateful_fixed.pbs

# Context ablation
qsub cluster/ablation_gpu_fixed.pbs

# Component profile
qsub cluster/profile_gpu.pbs
```

## 13. Limitations

- The 32-utterance control comparison is not a full test-set claim.
- The browser fake microphone repeats a WAV and cannot establish independent
  recognition accuracy.
- GPU timing varies with shared-node contention; use the controlled profile
  numbers and document warm-up.
- The exact persistent Conformer state remains unsolved without architecture
  change or retraining.
