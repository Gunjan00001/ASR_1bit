"""Controlled dev-only context/chunk ablations for bounded streaming."""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import statistics
from pathlib import Path

import jiwer
import numpy as np
import torch

from onebit_asr.data.dataset import load_dev_subset
from onebit_asr.data.text import normalize_text
from onebit_asr.serving.incremental_ctc import IncrementalCTCDecoder
from onebit_asr.serving.manager import ModelManager
from onebit_asr.serving.metrics import compute_reference_metrics
from onebit_asr.serving.stateful_streaming import StatefulStreamingSession

ROOT = Path(__file__).resolve().parent.parent

CONFIGS = {
    "baseline": dict(current_s=1.0, left_s=0.8, right_s=0.32, chunk_ms=320),
    "current_0.5": dict(current_s=0.5, left_s=0.8, right_s=0.32, chunk_ms=320),
    "current_1.5": dict(current_s=1.5, left_s=0.8, right_s=0.32, chunk_ms=320),
    "left_0.0": dict(current_s=1.0, left_s=0.0, right_s=0.32, chunk_ms=320),
    "left_1.6": dict(current_s=1.0, left_s=1.6, right_s=0.32, chunk_ms=320),
    "right_0.0": dict(current_s=1.0, left_s=0.8, right_s=0.0, chunk_ms=320),
    "right_0.64": dict(current_s=1.0, left_s=0.8, right_s=0.64, chunk_ms=320),
    "chunk_160": dict(current_s=1.0, left_s=0.8, right_s=0.32, chunk_ms=160),
}


def _offline(logits, tokenizer) -> str:
    decoder = IncrementalCTCDecoder(tokenizer)
    decoder.feed_logits(logits)
    return normalize_text(decoder.finalize()["text"])


def _run(session, audio, chunk_samples):
    events = []
    for seq, start in enumerate(range(0, len(audio), chunk_samples)):
        events.extend(session.append_pcm(
            np.asarray(audio[start:start + chunk_samples], dtype="<f4").tobytes(),
            sequence=seq,
        ))
    final = session.finalize("")
    partials = [event for event in events if event.get("type") == "partial"]
    last = partials[-1] if partials else {}
    intervals = [b - a for a, b in zip(session.update_times, session.update_times[1:])]
    return {
        "final": normalize_text(final["text"]),
        "partial": normalize_text(last.get("text", "")),
        "stable": normalize_text(last.get("final_text", "")),
        "events": events,
        "first_partial_latency_s": final.get("first_partial_latency_s"),
        "first_partial_audio_s": final.get("first_partial_audio_s"),
        "first_partial_processing_s": final.get("first_partial_processing_s"),
        "first_partial_end_to_end_estimate_s": final.get("first_partial_end_to_end_estimate_s"),
        "average_update_interval_s": final.get("average_update_interval_s"),
        "p95_update_interval_s": final.get("p95_update_interval_s"),
        "finalization_latency_s": final.get("finalization_latency_s"),
        "rtf": final.get("rtf"),
        "processing_s": final.get("processing_s"),
        "encoder_recompute_ratio": final.get("encoder_recompute_ratio"),
        "update_intervals_s": intervals,
        "chunks_received": final.get("chunks_received"),
        "dropped_chunks": final.get("dropped_chunks"),
        "sequence_errors": final.get("sequence_errors"),
    }


def _bootstrap_ci(values: np.ndarray, seed: int = 42, repeats: int = 2000) -> dict:
    rng = np.random.default_rng(seed)
    if len(values) == 0:
        return {"mean": None, "low": None, "high": None}
    draws = rng.choice(values, size=(repeats, len(values)), replace=True).mean(axis=1)
    return {
        "mean": float(values.mean()),
        "low": float(np.percentile(draws, 2.5)),
        "high": float(np.percentile(draws, 97.5)),
        "n": int(len(values)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ffn2bit")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="results/streaming_ablation_cpu.json")
    args = parser.parse_args()
    selected = [name.strip() for name in args.configs.split(",") if name.strip()]
    unknown = [name for name in selected if name not in CONFIGS]
    if unknown:
        raise SystemExit(f"unknown configs: {unknown}")

    manager = ModelManager(device=args.device)
    load = manager.load(args.model)
    samples = load_dev_subset(subset_size=args.n, seed=args.seed)
    refs = [normalize_text(sample["text"]) for sample in samples]
    offline_texts = []
    for sample in samples:
        logits = manager.logits_array(
            np.asarray(sample["audio"], dtype=np.float32), args.model
        )["logits"]
        offline_texts.append(_offline(logits, manager.tokenizer()))
    offline_wer = float(jiwer.wer(refs, offline_texts))
    offline_cer = float(jiwer.cer(refs, offline_texts))

    result = {
        "phase": "controlled context/chunk ablation (dev-clean)",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "device": str(manager.device),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "model": args.model,
        "load": load,
        "n": len(samples),
        "seed": args.seed,
        "test_used": False,
        "offline_wer": offline_wer,
        "offline_cer": offline_cer,
        "configs": {},
    }
    baseline_wer = None
    baseline_rows = None
    for name in selected:
        cfg = CONFIGS[name]
        rows = []
        for sample, reference, offline_text in zip(samples, refs, offline_texts):
            session = StatefulStreamingSession(
                manager, args.model, manager.tokenizer(),
                **cfg,
            )
            audio = np.asarray(sample["audio"], dtype=np.float32)
            chunk_samples = int(16000 * cfg["chunk_ms"] / 1000)
            run = _run(session, audio, chunk_samples)
            final_metrics = compute_reference_metrics(reference, run["final"])
            partial_metrics = compute_reference_metrics(reference, run["partial"])
            stable_metrics = compute_reference_metrics(reference, run["stable"])
            rows.append({
                "id": sample["id"],
                "reference": reference,
                "offline": offline_text,
                "final": run["final"],
                "partial": run["partial"],
                "stable": run["stable"],
                "final_metrics": final_metrics,
                "partial_metrics": partial_metrics,
                "stable_metrics": stable_metrics,
                "wer_delta_vs_offline": (
                    final_metrics["wer"] - compute_reference_metrics(
                        reference, offline_text
                    )["wer"]
                ),
                "first_partial_latency_s": run["first_partial_latency_s"],
                "average_update_interval_s": run["average_update_interval_s"],
                "p95_update_interval_s": run["p95_update_interval_s"],
                "finalization_latency_s": run["finalization_latency_s"],
                "rtf": run["rtf"],
                "processing_s": run["processing_s"],
                "encoder_recompute_ratio": run["encoder_recompute_ratio"],
                "chunks_received": run["chunks_received"],
                "dropped_chunks": run["dropped_chunks"],
                "sequence_errors": run["sequence_errors"],
                "update_intervals_s": run["update_intervals_s"],
            })
        final_wer = float(jiwer.wer(refs, [row["final"] for row in rows]))
        partial_wer = float(jiwer.wer(refs, [row["partial"] for row in rows]))
        stable_wer = float(jiwer.wer(refs, [row["stable"] for row in rows]))
        entry = {
            "config": cfg,
            "final_wer": final_wer,
            "final_cer": float(jiwer.cer(refs, [row["final"] for row in rows])),
            "partial_wer": partial_wer,
            "partial_cer": float(jiwer.cer(refs, [row["partial"] for row in rows])),
            "stable_prefix_wer": stable_wer,
            "stable_prefix_cer": float(jiwer.cer(
                refs, [row["stable"] for row in rows]
            )),
            "first_partial_latency_s": statistics.fmean(
                row["first_partial_latency_s"] for row in rows
                if row["first_partial_latency_s"] is not None
            ),
            "average_update_interval_s": statistics.fmean(
                row["average_update_interval_s"] for row in rows
                if row["average_update_interval_s"] is not None
            ),
            "p95_update_interval_s": statistics.fmean(
                row["p95_update_interval_s"] for row in rows
                if row["p95_update_interval_s"] is not None
            ),
            "finalization_latency_s": statistics.fmean(
                row["finalization_latency_s"] for row in rows
            ),
            "rtf": statistics.fmean(row["rtf"] for row in rows),
            "encoder_recompute_ratio": statistics.fmean(
                row["encoder_recompute_ratio"] for row in rows
            ),
            "dropped_chunks": sum(row["dropped_chunks"] for row in rows),
            "rows": rows,
        }
        if baseline_rows is None:
            baseline_wer = final_wer
            baseline_rows = rows
            entry["paired_bootstrap_vs_baseline"] = None
        else:
            diffs = np.asarray([
                row["wer_delta_vs_offline"] - base["wer_delta_vs_offline"]
                for row, base in zip(rows, baseline_rows)
            ])
            entry["paired_bootstrap_vs_baseline"] = _bootstrap_ci(diffs, seed=args.seed)
        result["configs"][name] = entry
        print(name, "final", final_wer, "partial", partial_wer,
              "stable", stable_wer, "rtf", entry["rtf"], flush=True)

    result["baseline_wer"] = baseline_wer
    if torch.cuda.is_available():
        result["peak_gpu_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({
        name: {key: value for key, value in config.items()
               if key in {"final_wer", "partial_wer", "stable_prefix_wer",
                          "rtf", "first_partial_latency_s",
                          "finalization_latency_s", "dropped_chunks"}}
        for name, config in result["configs"].items()
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
