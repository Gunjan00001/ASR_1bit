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
