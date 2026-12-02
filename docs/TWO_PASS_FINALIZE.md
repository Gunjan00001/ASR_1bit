# Two-pass finalize: offline-refined final transcripts

**Status:** implemented, unit-tested, pushed to `streaming-stateful` (`73240ad`);
the 256-utterance measurement is queued.

## Why

The stateful bounded-context session decodes non-overlapping current segments
with limited left/right context. The measured final WER is 6.17% (2-bit FFN) /
4.36% (Strategy A) versus 2.46% / 2.73% offline — the gap comes from bounded
bidirectional attention, not normalization or features
(`STREAMING_ROOT_CAUSE_REPORT.md`). The final transcript was previously the
incremental CTC decode, so the system paid the bounded-context cost even after
the whole utterance was available.

## What changed

- `StatefulStreamingSession` accumulates every PCM chunk (`full_audio_chunks`).
- `finalize()` keeps the incremental text as `streaming_text`, then runs **one
  offline full-utterance decode** with the same model and publishes it as
  `final_text` / `refined_text`; `metrics` score the refined text and
  `streaming_metrics` score the incremental text.
- `ModelManager` exposes `model` and `processor` for that pass.
- If no model is loaded or the offline pass fails, finalize degrades to the
  incremental text (`final_text_source: "incremental"`); it never raises.
- Streamed partials are unchanged; the extra cost is paid once at finalization
  (included in `finalization_latency_s` and `processing_s`).

## Measurement protocol

```bash
PYTHONPATH=src python scripts/eval_stateful.py \
  --models ffn2bit,strategy_a --n 256 --seed 42 --device cuda \
  --output results/stateful_gpu_256_twopass.json
```

Same 256 dev-clean utterances, seed 42, 320 ms chunks, 1.0 s current segment,
0.8 s left, 0.32 s right as `results/stateful_gpu_256_fixed.json`.

## Measured outcome (256 dev-clean, seed 42, job 17387)

| model | final WER before | final WER now | offline WER | finalization | RTF (cached) |
|---|---:|---:|---:|---:|---:|
| 2-bit FFN | 6.17% | **2.46%** | 2.46% | 0.119 s | 0.038 |
| Strategy A | 4.36% | **2.73%** | 2.73% | 0.076 s | 0.024 |

Final WER equals offline WER exactly on every utterance (`final_wer ==
offline_wer` in `results/stateful_gpu_256_twopass.json`): −3.71 pp (FFN) and
−1.63 pp (A) versus the previous incremental finals. Streamed partials are
unchanged (bounded-context). RTF is the cached serving path; the default
uncached path measures 1.02/1.23. First-partial compute latency is
0.036/0.020 s; audio-timeline latency still includes the 1.0 s current
segment.

## Limitations

- This is two-pass ASR: the final answer arrives after one offline pass at
  utterance end, not incrementally. Partials remain bounded-context.
- No exact KV-cache equivalence is claimed.

## Full test-clean verification (2,620 utts, job 17701)

| model | streaming final WER | offline WER | final CER | partial WER | RTF |
|---|---:|---:|---:|---:|---:|
| 2-bit FFN | **2.58%** | 2.58% | 0.73% | 13.15% | 0.069 |
| Strategy A | **2.74%** | 2.74% | 0.76% | 11.74% | 0.072 |

`final_wer == offline_wer` on the full clean test split, with mean
finalization 0.22 s. This run used the 1.0 s current segment for comparability
with the previous reference; the shipped 0.5 s profile was confirmed on 256
utterances (partial 12.78/11.07 -> 10.94/8.48, finals unchanged).
Artifact: `results/stateful_gpu_testclean_twopass.json`.
