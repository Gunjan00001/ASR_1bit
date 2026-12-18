"""Long-form streaming evaluation with EOU auto-segmentation (P5).

Concatenates ``--n`` dev-clean utterances with a silent gap. Streams the whole
recording through one StatefulStreamingSession, finalizing and resetting each
time the energy end-of-utterance hint fires (the same logic the WebSocket
server's ``auto_segment=1`` option uses). Reports:

- long-form WER/CER of the concatenated segment transcripts vs concatenated
  references, and the number of segments produced;
- per-utterance two-pass WER for the same utterances as the reference point;
- peak RSS growth of the Python process during the long stream.

This is evaluation-only; no weights or defaults are changed.
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import resource
from pathlib import Path

import jiwer
import numpy as np

from onebit_asr.data.augment import mix_at_snr
from onebit_asr.data.dataset import load_dev_subset, load_test_subset
from onebit_asr.data.text import normalize_text
from onebit_asr.serving.manager import ModelManager
from onebit_asr.serving.stateful_streaming import StatefulStreamingSession


def feed(session, audio: np.ndarray, chunk: int, sample_rate: int) -> list[dict]:
    events = []
    for start in range(0, len(audio), chunk):
        piece = audio[start:start + chunk].astype("<f4").tobytes()
        events.extend(session.append_pcm(piece))
    return events


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="ffn2bit")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gap-s", type=float, default=1.0)
    parser.add_argument("--chunk-ms", type=int, default=320)
    parser.add_argument("--current-s", type=float, default=0.5)
    parser.add_argument("--eou-silence-s", type=float, default=0.8)
    parser.add_argument("--vad", default="energy", choices=["energy", "silero", "auto"],
                        help="End-of-utterance VAD backend (default energy for parity).")
    parser.add_argument("--noise-snr-db", type=float, default=None,
                        help="Optional additive white noise at this SNR over the whole recording.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="results/long_form_dev.json")
    args = parser.parse_args()

    loader = load_test_subset if args.split == "test" else load_dev_subset
    samples = loader(subset_size=args.n, seed=args.seed)
    sample_rate = 16000
    chunk = int(sample_rate * args.chunk_ms / 1000)
    gap = np.zeros(int(sample_rate * args.gap_s), dtype=np.float32)

    manager = ModelManager(device=args.device)
    manager.load(args.model)
    tokenizer = manager.tokenizer()

    parts = []
    refs = []
    for sample in samples:
        audio = np.asarray(sample["audio"], dtype=np.float32)
        parts.append(audio)
        parts.append(gap)
        refs.append(normalize_text(sample["text"]))
    recording = np.concatenate(parts)
    if args.noise_snr_db is not None:
        rng = np.random.default_rng(args.seed)
        noise = rng.normal(0.0, 1.0, len(recording)).astype(np.float32)
        recording = mix_at_snr(recording, noise, float(args.noise_snr_db)).astype(np.float32)
    reference = " ".join(refs)

    session = StatefulStreamingSession(
        manager, args.model, tokenizer,
        current_s=args.current_s, left_s=0.8, right_s=0.32,
        eou_silence_s=args.eou_silence_s, vad=args.vad, expect_sequence=False,
    )
    segments: list[str] = []
    eou_events: list[dict] = []
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for start in range(0, len(recording), chunk):
        piece = recording[start:start + chunk].astype("<f4").tobytes()
        events = session.append_pcm(piece)
        for event in events:
            if event.get("type") == "eou":
                eou_events.append(event)
                final = session.finalize("")
                segments.append(normalize_text(final["text"]))
                session.reset()
    final = session.finalize("")
    tail = normalize_text(final["text"])
    if tail:
        segments.append(tail)
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    long_hyp = " ".join(s for s in segments if s)
    long_wer = float(jiwer.wer(reference, long_hyp)) if reference else 0.0
    long_cer = float(jiwer.cer(reference, long_hyp)) if reference else 0.0

    # Per-utterance two-pass baseline for the same utterances.
    per_utt = []
    for sample in samples:
        audio = np.asarray(sample["audio"], dtype=np.float32)
        single = StatefulStreamingSession(
            manager, args.model, tokenizer,
            current_s=args.current_s, left_s=0.8, right_s=0.32,
            eou_silence_s=args.eou_silence_s, vad=args.vad, expect_sequence=False,
        )
        for start in range(0, len(audio), chunk):
            single.append_pcm(audio[start:start + chunk].astype("<f4").tobytes())
        per_utt.append(normalize_text(single.finalize("")["text"]))
    per_utt_wer = float(jiwer.wer(" ".join(refs), " ".join(per_utt)))

    result = {
        "phase": "long-form streaming with EOU auto-segmentation (P5)",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "model": args.model,
        "split": args.split,
        "n_utterances": len(samples),
        "recording_s": round(len(recording) / sample_rate, 2),
        "config": {
            "gap_s": args.gap_s, "chunk_ms": args.chunk_ms,
            "current_s": args.current_s, "eou_silence_s": args.eou_silence_s,
            "vad_requested": args.vad, "vad": session.vad_name,
            "noise_snr_db": args.noise_snr_db, "seed": args.seed,
        },
        "eou_events": len(eou_events),
        "segments": len(segments),
        "long_form_wer": long_wer, "long_form_cer": long_cer,
        "per_utterance_wer": per_utt_wer,
        "wer_delta_vs_per_utt": long_wer - per_utt_wer,
        "hypothesis": long_hyp,
        "reference": reference,
        "rss_before_kb": rss_before,
        "rss_after_kb": rss_after,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in
                      ("n_utterances", "recording_s", "segments", "long_form_wer",
                       "long_form_cer", "per_utterance_wer", "wer_delta_vs_per_utt",
                       "rss_before_kb", "rss_after_kb")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
