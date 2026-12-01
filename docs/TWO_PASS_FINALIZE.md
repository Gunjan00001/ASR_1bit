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

## Expected outcome

Final WER should equal the offline column (2.46% FFN, 2.73% A) by construction;
the comparison to the previous 6.17/4.36 is the measured delta. Partial and
stable-prefix WER are unaffected. Promotion requires the run to reproduce and
the finalization latency to be reported honestly.

## Limitations

- This is two-pass ASR: the final answer arrives after one offline pass at
  utterance end, not incrementally. Partials remain bounded-context.
- No exact KV-cache equivalence is claimed.
