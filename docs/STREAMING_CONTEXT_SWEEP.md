# Streaming context sweep — partial quality (P3)

**Date:** 2026-12-01 · **Status:** complete; `current_s=0.5` adopted as the
default streaming profile (256-utt confirmation, job 17393).

Two-pass finalize makes final WER equal offline in every arm, so this sweep
optimises the **streamed partial** WER (the text the user sees while speaking).
One variable per arm against the control (current 1.0 s / left 0.8 s / right
0.32 s), 320 ms chunks, seed 42, cached weights.

| arm | FFN partial | A partial | FFN final | A final |
|---|---:|---:|---:|---:|
| control | 12.35% | 11.59% | 2.58% | 3.03% |
| **current 0.5 s** | **10.53%** | **9.17%** | 2.58% | 3.03% |
| left 1.6 s | 11.97% | 11.06% | 2.58% | 3.03% |
| right 0.64 s | 17.20% | 17.05% | 2.58% | 3.03% |
| right 1.0 s | 21.14% | 21.82% | 2.58% | 3.03% |

- **Smaller current segments improve partials** (−1.8 pp FFN, −2.4 pp A) with no
  final-WER cost; they also shorten the audio-timeline first partial.
- **Larger right context is harmful** at this training recipe (the encoder was
  trained with the aligned-target chunking; more right context shifts the
  decode). Do not raise it.
- Left 1.6 s is neutral-to-slightly-better on partials.

Recommendation: adopt `current_s=0.5` for the streaming profile after the
256-utt confirmation; keep right context at 0.32 s; leave left context 0.8 s.
Final WER is unaffected by any of these settings because two-pass finalize
re-decodes the whole utterance.

Artifacts: `results/stateful_sweep_{control,current050,left160,right064,right100}.json`.

## 256-utterance confirmation (job 17393)

| model | partial WER @1.0 s | partial WER @0.5 s | final WER | RTF (cached) |
|---|---:|---:|---:|---:|
| 2-bit FFN | 12.78% | **10.94%** | 2.46% | 0.069 |
| Strategy A | 11.07% | **8.48%** | 2.73% | 0.068 |

The improvement replicates (−1.84 / −2.59 pp), finals are unchanged, and the
cached serving path stays far below real time. Adopted: default `current_s`
0.5 s in the session, the API, and the browser control; right context stays
0.32 s. Artifact: `results/stateful_gpu_256_current050.json`.

## 0.32 s check (job 20459, n=256, ffn2bit)

| current segment | final WER | partial WER | RTF (cached) |
|---|---:|---:|---:|
| 1.0 s | 2.46% | 12.78% | 0.038 |
| **0.5 s (adopted)** | 2.46% | **10.94%** | 0.069 |
| 0.32 s | 2.46% | 11.96% | 0.065 |

0.32 s is **worse than 0.5 s** on partials (11.96% vs 10.94%) — segments shorter
than ~0.5 s lose too much context. Keep `current_s=0.5`. Artifact:
`results/stateful_gpu_256_current032.json`.


## Accurate-partials mode (`partial_mode=full`, job 20469, n=256, ffn2bit)

The serving session now has an opt-in `partial_mode=full` (WebSocket query /
`ONEBIT_PARTIAL_MODE=full`, or the "Accurate partials" checkbox on `/app`).
Instead of re-encoding only the bounded left window (0.8 s), each partial
encodes the **whole audio prefix received so far** through the same
right-context boundary (0.32 s) and feeds the current segment's logits to the
same incremental CTC decoder. Only already-received audio is used; the final
transcript is still the unchanged two-pass offline refinement.

| 256 dev utts (ffn2bit) | final WER | partial WER | stable-prefix WER | partial CER | RTF (cached) | finalize | encoder recompute |
|---|---:|---:|---:|---:|---:|---:|---:|
| bounded `incremental` (default) | 2.46% | 10.94% | 13.30% | 4.63% | 0.069 | 0.14 s | 3.00x |
| **`full` prefix refresh** | **2.46%** | **7.80%** | **10.28%** | **3.46%** | 0.149 | 0.25 s | 8.61x |

- Final WER/CER are identical (same offline final pass).
- Partial WER drops **−3.14 pp** (relative −29%); substitutions fall from 447
  to 305 and deletions from 88 to 79. Remaining partial errors are still
  dominated by bidirectional future-context effects and the trailing audio
  not yet emitted at the last boundary.
- Cost: ~2.2x the encoder work (RTF 0.149 vs 0.069) because each update
  re-encodes the prefix; work grows with utterance length (quadratic over a
  whole stream), so it is opt-in and should be combined with `auto_segment=1`
  for long-form use. The default stays `incremental`.
- P3 status: no chunkwise-causal fine-tune was launched (research; ~6 h GPU
  and a new attention recipe). `partial_mode=full` is the measured serving-side
  alternative that improves live partial quality without changing the model or
  the final output. Artifact:
  `results/stateful_gpu_256_partial_full.json`.


## P3 chunkwise-causal fine-tune attempt (done; negative/neutral, not promoted)

`src/onebit_asr/models/chunkwise.py` implements block-causal Conformer
attention: query frames attend all past chunks and their own 16-frame / 0.32 s
chunk (matching the streaming `right_s=0.32`), never future chunks. A clean
FFN 2-bit checkpoint was fine-tuned for 2,000 steps (lr 1e-5 cosine, train.100)
with this mask (`configs/qat_ffn_2bit_causal.yaml`, job `20570`;
`results/qat_ffn_2bit_causal.json`).

Two variants of causal convolution were tested and rejected first: left-only
causal convolution introduces a 15-frame phase shift in every layer and drove a
clean dev transcript to gibberish; chunk-local same-padding convolution zeroes
the boundaries every 16 frames, but the pretrained Conformer kernel is 31
frames (0.62 s), so it also destroyed features. Block-causal attention with
the original convolution preserves the transcript exactly at equal weights and
was the variant trained.

| dev-256 (FFN, causal fine-tune) | canonical `ffn2bit` | causal fine-tune |
|---|---:|---:|
| offline / final WER under block-causal mask | — | 4.13% (from 2.46% at init) |
| same fine-tuned weights, bidirectional decode | 2.46% | 2.63% |
| streamed partial WER (`partial_mode=full`, right 0.32 s) | **7.80%** | 7.54% |
| streaming partial CER | 3.46% | 3.40% |

The fine-tune improves partial WER by only 0.26 pp while degrading offline
final WER to 4.13% (4.46% streaming incremental) and requiring a second model
if final quality is preserved with canonical `ffn2bit` (the `partial_model`
routing proxy is implemented and tested, but this checkpoint is not
promoted). The residual partial errors are dominated by the last-boundary
trailing audio and bidirectional future context, which a chunk attention mask
alone does not remove. Practical partial quality therefore remains
`partial_mode=full` (10.94% → 7.80%) on the canonical model. Artifacts:
`results/partial_qat_causal_full_dev256.json`,
`results/fast_causal_bidirectional_dev256.json`.
