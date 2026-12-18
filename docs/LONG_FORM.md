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

## Neural VAD (Silero) for EOU / auto-segmentation

`src/onebit_asr/serving/vad.py` adds a Silero VAD v6 backend (small neural JIT
model shipped in the `silero-vad` package; CPU/GPU, 32 ms frames) alongside the
original energy cue:

- `vad=auto` (server default, `ONEBIT_VAD`) uses Silero when installed (JIT
  model, falling back to the ONNX model + `onnxruntime` on newer torch
  releases where `torch.jit.load` is unavailable) and falls back to energy
  otherwise; `vad=silero` / `vad=energy` pin the backend.
- The `eou` event now carries `vad` and `vad_probability`; the protocol and the
  final transcript are unchanged. The `/app` Options panel exposes the choice.
- A 320 ms chunk is scored over its ten 512-sample frames; speech is flagged
  when the maximum frame probability reaches 0.5 (`ONEBIT_VAD_THRESHOLD`).

Noise check (`scripts/long_form_eval.py --noise-snr-db 10 --n 4 --device cpu`,
15.22 s recording: 4 dev utterances + 1 s gaps, white noise at 10 dB):

| VAD | EOU events | segments | long-form WER |
|---|---:|---:|---:|
| energy | 0 | 1 | 10.71% |
| **Silero** | 4 | **4** | 14.29% |

In noise the energy threshold (`speech_rms=0.008`) treats the noise floor as
speech, so it never fires and the whole recording becomes one segment (losing
the bounded-memory and per-segment benefits). Silero detects the 1 s gaps
through the noise and recovers all four segments. The 4-utterance WER
difference is noise on this tiny sample (per-utterance WER 3.57% for both);
the point is segmentation behaviour. On clean long-form the original energy
measurement above (20 segments, +0.32 pp) is unchanged.

On clean audio both backends agree on the 4-utterance control (4 utterances +
1 s gaps): energy 4 EOU / 4 segments / 3.57% WER; Silero 4 EOU / 4 segments /
3.57% WER (`results/long_form_clean4_{energy,silero}.json`).

Artifacts: `results/long_form_noise10_energy.json`,
`results/long_form_noise10_silero.json`,
`results/long_form_clean4_energy.json`, `results/long_form_clean4_silero.json`.

## Limits and next steps

- Default remains one final at `stop` (`auto_segment=0`) for the research demo;
  the end-user `/app` exposes auto-segmentation and the VAD choice.
- The robust profile's noise WER remains higher than clean; segmentation works
  in noise now, but recognition accuracy in noise is bounded by the model
  (see `ROBUSTNESS.md`).

Artifacts: `results/long_form_dev.json`, `scripts/long_form_eval.py`,
`cluster/long_form_dev.pbs`, `logs/long_form_dev.log`.
