# Long-form streaming with EOU auto-segmentation (P5)

**Date:** 2026-12-17 · **Status:** measured on 16 concatenated dev utterances;
auto-segment path added to the WebSocket server.

## Why

A single `StatefulStreamingSession` keeps the whole utterance's audio for the
two-pass finalize, and the default protocol finalizes once at `stop`. For
long recordings (minutes to hours) that means unbounded buffering and one final
only at the very end. P5 adds an **auto-segment** mode and measures it.

## What was added

- WebSocket query `auto_segment=1` (stateful mode). When `append_pcm` emits the
  energy end-of-utterance hint (`eou`, after `eou_silence_s` of silence by
  default 0.8 s), the server:
  1. runs `session.finalize(reference)` (two-pass final for that segment),
  2. sends the `final` event with `auto_segment: true`,
  3. resets the session (audio buffer, CTC decoder, EOU state), and
  4. sends `{"type": "segment_reset"}` so the client knows a new segment began.
  Memory is therefore bounded by the largest segment, not the recording.
- `scripts/long_form_eval.py` reproduces the same logic offline and compares
  the concatenated segment transcripts with per-utterance two-pass results.

## Measured (job 20357, A100, `ffn2bit`, 16 dev-clean utts)

| metric | value |
|---|---:|
| utterances concatenated (1.0 s silent gap) | 16 (seed 42) |
| recording length | 131.31 s |
| segments produced by EOU auto-segmentation | 20 |
| long-form WER / CER | **3.51% / 0.76%** |
| per-utterance two-pass WER (same utterances) | 3.19% |
| WER delta vs per-utterance | **+0.32 pp** |
| max RSS before / after the stream | 3,225,640 KB / 3,225,640 KB (flat) |

Reading: the end-to-end segmentation pipeline works and the WER cost of
splitting a long recording is small (+0.32 pp, within the +0.5 pp gate).
More segments than utterances (20 vs 16) because the energy EOU also fires on
shorter pauses inside a few utterances; those boundaries are where the extra
errors come from. RSS does not grow across the 131 s stream because the session
is reset after every segment.

## Limits and next steps

- Energy-based EOU (`speech_rms=0.008`, `eou_silence_s=0.8`) is simple; a
  neural VAD (e.g. Silero) would be more robust in noise and could replace the
  cue without changing the protocol.
- The long-form numbers are clean speech only. In noise the segmenter will
  fire differently; run `scripts/long_form_eval.py` with noisy audio when the
  robustness fine-tune lands.
- Default remains one final at `stop` (`auto_segment=0`), which is what the
  browser demo uses.

Artifacts: `results/long_form_dev.json`, `scripts/long_form_eval.py`,
`cluster/long_form_dev.pbs`, `logs/long_form_dev.log`.
