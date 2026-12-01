"""CUDA component profile for one real streaming window."""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import resource
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from onebit_asr.data.dataset import load_dev_subset
from onebit_asr.serving.incremental_ctc import IncrementalCTCDecoder
from onebit_asr.serving.manager import ModelManager

ROOT = Path(__file__).resolve().parent.parent


def _stats(samples: list[float]) -> dict:
    return {
        "n": len(samples),
        "median_s": float(np.median(samples)) if samples else None,
        "mean_s": statistics.fmean(samples) if samples else None,
        "p95_s": float(np.percentile(samples, 95)) if samples else None,
        "min_s": min(samples) if samples else None,
        "max_s": max(samples) if samples else None,
    }


def _gpu_timed(fn, device):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    result = fn()
    end.record()
    torch.cuda.synchronize()
    return result, start.elapsed_time(end) / 1000.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ffn2bit")
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache-weights", action="store_true")
    parser.add_argument("--output", default="results/streaming_profile_gpu.json")
    args = parser.parse_args()
    manager = ModelManager(
        device=args.device,
        cache_packed_weights=args.cache_weights,
    )
    load = manager.load(args.model)
    samples = load_dev_subset(subset_size=max(1, args.n), seed=42)
    sample = samples[0]
    audio = np.asarray(sample["audio"], dtype=np.float32)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    inputs = manager._processor(audio, sampling_rate=16000, return_tensors="pt")
    preprocessing_s = time.perf_counter() - t0
    normalized = inputs.input_values[0].numpy()
    window_samples = int(1.32 * 16000)
    window = normalized[:window_samples]

    base = manager._model.wav2vec2_conformer
    device = manager.device
    torch.cuda.synchronize() if device.type == "cuda" else None
    h0 = time.perf_counter()
    tensor = torch.as_tensor(window, dtype=torch.float32, device=device).unsqueeze(0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    h2d_s = time.perf_counter() - h0

    def full():
        return manager._model(tensor).logits

    with torch.no_grad():
        features = base.feature_extractor(tensor)
        hidden, _ = base.feature_projection(features.transpose(1, 2))
        encoded = base.encoder(hidden)
        logits_tensor = manager._model.lm_head(
            manager._model.dropout(encoded.last_hidden_state)
        )

    def feature():
        return base.feature_extractor(tensor)

    def projection():
        return base.feature_projection(features.transpose(1, 2))

    def encode():
        return base.encoder(hidden)

    def head():
        return manager._model.lm_head(manager._model.dropout(encoded.last_hidden_state))

    timings = {"feature_extractor": [], "feature_projection": [],
               "encoder": [], "ctc_head": [], "full_model": []}
    with torch.no_grad():
        for _ in range(args.warmup):
            feature(); projection(); encode(); head(); full()
        if device.type == "cuda":
            torch.cuda.synchronize()
        for _ in range(args.iters):
            _, dt = _gpu_timed(feature, device)
            timings["feature_extractor"].append(dt)
            _, dt = _gpu_timed(projection, device)
            timings["feature_projection"].append(dt)
            _, dt = _gpu_timed(encode, device)
            timings["encoder"].append(dt)
            _, dt = _gpu_timed(head, device)
            timings["ctc_head"].append(dt)
            _, dt = _gpu_timed(full, device)
            timings["full_model"].append(dt)

    # Measure the CPU-side decoder separately.
    logits = logits_tensor[0].detach().float().cpu().numpy()
    decoder = IncrementalCTCDecoder(manager.tokenizer())
    d0 = time.perf_counter()
    decoder.feed_logits(logits)
    decoder.finalize()
    decode_s = time.perf_counter() - d0

    # Optional profiler table for one full forward.
    top_ops = []
    try:
        from torch.profiler import ProfilerActivity, profile
        with torch.no_grad(), profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof:
            full()
        if device.type == "cuda":
            torch.cuda.synchronize()
        for event in prof.key_averages():
            cuda_us = getattr(event, "self_device_time_total", None)
            if cuda_us is None:
                cuda_us = getattr(event, "device_time_total", 0.0)
            if cuda_us > 0:
                top_ops.append({
                    "op": event.key,
                    "calls": int(event.count),
                    "self_cuda_ms": float(cuda_us / 1000.0),
                    "self_cpu_ms": float(getattr(event, "self_cpu_time_total", 0.0) / 1000.0),
                })
        top_ops.sort(key=lambda item: item["self_cuda_ms"], reverse=True)
        top_ops = top_ops[:20]
    except Exception as exc:  # profiler is optional
        top_ops = [{"error": str(exc)}]

    result = {
        "phase": "CUDA component profile for one streaming window",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "model": args.model,
        "model_load": load,
        "utterance": sample["id"],
        "audio_seconds": len(audio) / 16000,
        "window_seconds": len(window) / 16000,
        "normalization_s": preprocessing_s,
        "h2d_s": h2d_s,
        "cpu_decode_s": decode_s,
        "components": {name: _stats(values) for name, values in timings.items()},
        "peak_gpu_allocated_bytes": (
            int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None
        ),
        "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
        "top_cuda_ops": top_ops,
        "notes": [
            "Component timings use CUDA events; the encoder includes positional convolution and all 24 layers.",
            "WebSocket serialization and browser rendering are outside this process measurement.",
        ],
    }
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
