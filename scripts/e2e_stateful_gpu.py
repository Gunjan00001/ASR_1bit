"""Run the real stateful WebSocket API on CUDA with a dev utterance."""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient

from onebit_asr.data.dataset import load_dev_subset
from onebit_asr.serving.api import create_app
from onebit_asr.serving.manager import ModelManager

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ffn2bit")
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--chunk-ms", type=int, default=320)
    parser.add_argument("--output", default="results/stateful_websocket_gpu.json")
    args = parser.parse_args()
    manager = ModelManager(device="cuda")
    app = create_app(manager)
    samples = load_dev_subset(subset_size=max(1, args.n), seed=42)
    rows = []
    with TestClient(app) as client:
        for sample in samples:
            audio = np.asarray(sample["audio"], dtype=np.float32)
            chunk = int(16000 * args.chunk_ms / 1000)
            with client.websocket_connect(
                f"/ws/stream?model_id={args.model}&device=cuda"
                f"&chunk_ms={args.chunk_ms}&current_s=1.0&left_s=0.8"
                "&right_s=0.32&streaming_version=stateful&seq_header=1"
            ) as ws:
                status = ws.receive_json()
                ready = ws.receive_json()
                for sequence, start in enumerate(range(0, len(audio), chunk)):
                    payload = audio[start:start + chunk].astype("<f4").tobytes()
                    ws.send_bytes(sequence.to_bytes(4, "little") + payload)
                ws.send_json({"type": "stop", "reference": sample["text"]})
                events = []
                for _ in range(4096):
                    event = ws.receive_json()
                    events.append(event)
                    if event.get("type") == "final":
                        break
                else:
                    raise RuntimeError("WebSocket stream did not finalize")
            partials = [event for event in events if event.get("type") == "partial"]
            final = events[-1]
            rows.append({
                "id": sample["id"],
                "reference": sample["text"],
                "final": final["text"],
                "metrics": final["metrics"],
                "partials": len(partials),
                "first_partial_latency_s": final.get("first_partial_latency_s"),
                "rtf": final.get("rtf"),
                "device": final.get("device"),
                "mode": final.get("mode"),
                "exact_offline_equivalence": final.get("exact_offline_equivalence"),
                "status": status,
                "load": ready.get("load"),
                "config": ready.get("config"),
            })
    result = {
        "phase": "stateful WebSocket API end-to-end on CUDA",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": args.model,
        "n": len(rows),
        "rows": rows,
        "device": str(manager.device),
        "cuda_available": torch.cuda.is_available(),
        "peak_gpu_allocated_bytes": (
            int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None
        ),
        "browser": False,
        "note": (
            "This exercises the real FastAPI WebSocket protocol, sequence headers, "
            "model load, and stateful session on CUDA. It is not an AudioWorklet "
            "browser run; the browser UI was tested separately on CPU with Chrome's "
            "fake microphone."
        ),
    }
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
