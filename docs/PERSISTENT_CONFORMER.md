# Persistent-State Conformer Investigation

This document reports what can and cannot be made incremental in the selected
`facebook/wav2vec2-conformer-rope-large-960h-ft` architecture (24 layers,
1024 hidden, 16 heads, rotary positions, depthwise kernel 31). It supplements
[STREAMING.md](STREAMING.md); it does not replace the measured default path.

## Result in one line

The convolutional front end can be streamed **exactly**; the encoder cannot be
made exactly equivalent to offline inference without changing or retraining the
bidirectional attention. A causal KV-cache prototype works mechanically, but it
is a different model. No training was launched; the measured CUDA streaming
result is reported below and does not remove the limitation.

## Stage 1: layer-by-layer audit

| Component | Temporal dependency | Exact reusable state? | Reason |
|---|---|---|---|
| Feature encoder, 7 `Conv1d` layers | kernels 10, 3×4, 2×2; strides 5, 2×6 | **Yes**, conditional on identical normalized input | Valid convolutions; `LayerNorm` is per frame. Per-layer input tails are sufficient. |
| Input normalization | whole-utterance mean/std in `Wav2Vec2Processor` | **No** for a live causal stream | Offline uses future samples; a live session needs running/fixed statistics. |
| Feature projection | none | **Yes** | Per-frame `LayerNorm` and linear projection. |
| Positional convolution (`kernel=128`, same padding) | 127 frames | **Yes if hidden frames are available** | A 127-frame buffer is sufficient; it is applied after feature projection. |
| FFN1 / FFN2 | none | **Yes** | Per-frame layer norm, linear, activation, residual. |
| Self-attention | full bidirectional sequence; rotary positions | **No** | Every output can depend on future frames. K/V caching is only valid with a causal or explicitly chunked mask. |
| Relative/rotary positions | absolute frame index | Partial | Absolute positions can be supplied to a window (implemented); they do not remove future dependence. |
| Conformer convolution module | depthwise kernel 31; per-frame BN/GLU | **Conditional** | Given its layer input, a 30-frame buffer is sufficient. Its input comes from bidirectional attention, so exact cross-chunk reuse does not follow. |
| BatchNorm in convolution module | eval running statistics | **Yes** | No batch statistic in eval; buffers are model weights, not stream state. |
| Final `LayerNorm` and CTC head | none | **Yes** | Per frame. |
| Incremental CTC | previous token, blank/repeat, current word | **Yes** | Implemented and tested in `IncrementalCTCDecoder`. |

Approximate state footprints for a causal design, FP32:

- feature-encoder tails: 9 raw samples plus 1–2 frames per later layer;
- positional-conv buffer: 127 × 1024 × 4 ≈ **0.52 MB**;
- depthwise conv-module buffers: 30 × 1024 × 4 ≈ **0.12 MB per layer**,
  about **2.95 MB** for 24 layers;
- K/V cache: 2 × 1024 × 4 ≈ **8 KB per frame per layer**, about
  **196 KB/frame** and **9.8 MB/s** at 50 frames/s (FP32; half in FP16);
- attention score matrix: still O(T²) per layer and by far the dominant
  memory if full attention is retained.

The measured current bounded-context session re-encodes a **1.96×** audio
window; it is not full-history recomputation.

## Stage 2: prototypes

### A. Exact persistent feature encoder + bounded encoder

Code:

- `src/onebit_asr/serving/incremental_features.py`: advances each feature
  convolution layer with only its unconsumed input tail.
- `src/onebit_asr/serving/persistent_features.py`: a streaming session that
  reuses those features and sends only current-window features through the
  encoder.
- `src/onebit_asr/serving/manager.py`: `logits_from_features()` skips the
  feature extractor; `_rotary_position_offset()` supplies absolute positions.

Validation on dev utterance `1988-24833-0026` with the FFN model and 320 ms
chunks (`results/persistent_feature_encoder.json`):

- feature frames: 129 offline / 129 streamed;
- feature max absolute difference: **2.98e-6**;
- feature mean absolute difference: **1.28e-7**;
- logits from the streamed features versus the offline path: **0.0** max
  difference, **100%** frame agreement, when the same globally normalized audio
  is supplied.

This proves the feature encoder state itself is exact. It does **not** prove a
live session is exact: the offline processor normalizes using the whole
utterance. The full persistent session uses online running normalization and
therefore sees a different input stream.

Full-session checks, four dev utterances, CPU, 320 ms chunks. The earlier
7.14% run predates the feature-frame index fix and is preserved as history:

| Revision | Final WER | Partial WER | Stable-prefix WER | Offline WER | RTF |
|---|---:|---:|---:|---:|---:|
| Pre-fix (`results/persistent_features_eval_cpu.json`) | 7.14% | 32.14% | 32.14% | 3.57% | 2.98 |
| Post-fix (`results/persistent_features_eval_cpu_fixed.json`) | **3.57%** | 25.00% | 32.14% | 3.57% | 2.58 |

The pre-fix extra error was a duplicated character (`seventeeen`). The root
cause was the use of `feat_frames(offset)` as a frame **index**; the correct
index is `offset // 320`. The corrected session matches the bounded default on
this sample. It is still not promoted: the 32-utterance control is 5.90% versus
5.74% for the default, and only the front end, not Conformer attention, is
persistent.

### B. Causal KV-cache attention prototype

Code: `src/onebit_asr/serving/causal_attention.py`.

The prototype applies rotary embeddings at absolute positions, caches previous
K/V tensors, and masks future keys within the current chunk. On a controlled
single-layer test it matches a causal reference across chunk splits
(`tests/test_causal_attention.py`).

This is **not** the trained model: the original attention has no causal mask and
uses both past and future frames. Converting the checkpoint to this prototype
changes attention semantics and therefore requires retraining or distillation.
No full-model WER is reported for it, and it is not connected to the browser
path.

## Stage 3: numerical comparison

| Path | Final WER | Partial WER | Stable WER | Offline WER | RTF | Frame agreement |
|---|---:|---:|---:|---:|---:|---:|
| Offline full encoder (4 utts) | 3.57% | — | — | 3.57% | — | 100% |
| Default bounded context (CPU, 4 utts) | 3.57% | 28.57% | 32.14% | 3.57% | 3.34–3.61 | 95.6/96.1% |
| Default bounded context (A100, 256 utts, corrected) | 6.17% | 12.78% | 14.40% | 2.46% | 1.02 | 90.9% |
| Persistent features + bounded attention (CPU, 4 utts, corrected) | 3.57% | 25.00% | 32.14% | 3.57% | 2.58 | — |
| Persistent features + bounded attention (A100, 32 utts, corrected) | 5.90% | 12.44% | 14.67% | 2.87% | 1.02 | — |
| Causal KV prototype | not measured | not measured | not measured | — | — | semantics changed |

Default CPU rows use `results/stateful_eval_cpu_absolute_positions.json`; the
A100 row uses `results/stateful_gpu_256_fixed.json`; persistent rows use
`results/persistent_features_eval_cpu_fixed.json` and
`results/streaming_diagnostic_gpu_fixed.json`. The default four-utterance final
transcript matched offline, but that did not generalize: on 256 utterances it
is 3.7/1.6 pp worse. Partial/stable WER is poor and the logit differences are
large (max 10.23/8.68 CPU, 19.03/17.82 GPU). This is not a statistical claim.

## Stage 4: training decision

No training was launched. A genuinely causal or chunkwise encoder is a new
attention model; the existing bidirectional checkpoint can act as a teacher,
but the student would need adaptation or distillation. Data size, GPU memory,
and duration cannot be estimated honestly from the current repository without a
training profile. The existing checkpoints can be teachers; approval is
required before any such run.

## Stage 5: GPU evaluation

The corrected GPU evaluation was scheduled and completed as job `14465` on an
A100-SXM4-80GB. It ran the corrected
[`cluster/eval_stateful_fixed.pbs`](../cluster/eval_stateful_fixed.pbs) command
over 256 dev-clean utterances with `device=cuda` and both selected models:

| Model | Final WER | Partial WER | Stable-prefix WER | Offline WER | First partial | Avg/p95 update | Finalization | RTF | Peak GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FFN | 6.17% | 12.78% | 14.40% | 2.46% | 0.96 s* | 0.96/0.97 s | 1.08 s | 1.02 | 1.89 GB |
| A | 4.36% | 11.07% | 12.65% | 2.73% | 1.16 s* | 1.16/1.17 s | 1.30 s | 1.23 | 1.89 GB |

*Batch compute-only; audio-timeline estimates are ~1.96/2.16 s, and the
browser measured 2.51 s for FFN. Maximum logit differences were 19.03/17.82; frame agreement 91.1%/92.9%; no
chunks were dropped. The GPU path is genuinely CUDA, but it is **not
real-time** and its final WER is well above offline on 256 utterances.

A real stateful WebSocket session over CUDA was also exercised in-process
(`results/stateful_websocket_gpu.json`): exact final text on one dev utterance,
2 partial updates, first partial 1.76 s, RTF 1.64, peak 1.21 GB. A separate real
browser AudioWorklet → WebSocket → CUDA run also finalized successfully
(`results/browser_gpu_e2e.json`, screenshot
[`frontend-streaming-gpu.png`](frontend-streaming-gpu.png)): first partial
2.51 s, average/p95 update 1.25/1.28 s, finalization 1.29 s, RTF 1.30. Chrome's
fake microphone loops the 2.6 s WAV, so its repeated transcript is not an
accuracy result. The UI now says "Finalizing streaming session…" for the
stateful mode instead of claiming a full-utterance refinement.

The reproduction command is still:

```bash
qsub cluster/eval_stateful_gpu.pbs
```

The CUDA WebSocket protocol check is:

```bash
qsub cluster/e2e_stateful_gpu.pbs
```

## Stage 6: decision

The default remains the bounded-context stateful session:

1. It is the only path with measured final WER on both selected models.
2. It persists CTC and audio/context state and avoids full-history encoder
   recomputation.
3. Its partial/stable WER is poor and its measured GPU RTF is 1.02/1.23, above
   real time.
4. Exact persistent attention is not available without a causal/chunkwise
   retraining run; the feature-only prototype is exact but does not close that
   gap.

Do not describe the default as exact stateful Conformer inference or as
real-time. Do not use the offline A100 RTF as a streaming result. The GPU
measurement now exists and confirms the limitation rather than removing it.

## Verification

```bash
pytest -q tests/test_incremental_features.py tests/test_causal_attention.py
python scripts/check_incremental_features.py --model ffn2bit
```

The exact feature test compares full offline and chunked outputs on identical
normalized audio. The causal test compares cached chunked attention with a
causal reference; it does not compare against the bidirectional checkpoint.
