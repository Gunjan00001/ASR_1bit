"""Check exact incremental feature extraction on a dev-clean utterance."""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import torch

from onebit_asr.data.dataset import load_dev_subset
from onebit_asr.serving.incremental_features import IncrementalFeatureEncoder
from onebit_asr.serving.manager import ModelManager

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ffn2bit")
    parser.add_argument("--chunk-ms", type=int, default=320)
    parser.add_argument("--output", default="results/persistent_feature_encoder.json")
    args = parser.parse_args()
    manager = ModelManager(device="auto")
    manager.load(args.model)
    sample = load_dev_subset(subset_size=1, seed=42)[0]
    raw = np.asarray(sample["audio"], dtype=np.float32)
    normalized = manager._processor(
        raw, sampling_rate=16000, return_tensors="pt", padding=True
    ).input_values[0].cpu()
    feature_encoder = manager.feature_encoder().eval()
    with torch.no_grad():
        offline = feature_encoder(normalized.unsqueeze(0)).transpose(1, 2).squeeze(0)
    incremental = IncrementalFeatureEncoder(feature_encoder, "cpu")
    pieces = []
    chunk = int(16000 * args.chunk_ms / 1000)
    for start in range(0, len(normalized), chunk):
        with torch.no_grad():
            pieces.append(incremental.process(normalized[start:start + chunk]))
    streamed = torch.cat([piece for piece in pieces if piece.numel()], dim=0)
    with torch.no_grad():
        offline_logits = manager.logits_array(raw, args.model)["logits"]
        from_features = manager.logits_from_features(
            offline, args.model, position_offset=0
        )["logits"]
    n = min(len(offline_logits), len(from_features))
    result = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": args.model,
        "device": str(manager.device),
        "utterance": sample["id"],
        "chunk_ms": args.chunk_ms,
        "feature_frames": int(offline.shape[0]),
        "streamed_frames": int(streamed.shape[0]),
        "feature_max_abs_diff": float((offline - streamed).abs().max()),
        "feature_mean_abs_diff": float((offline - streamed).abs().mean()),
        "logits_max_abs_diff": float(np.max(np.abs(offline_logits[:n] - from_features[:n]))),
        "logit_frame_agreement": float(
            np.mean(offline_logits[:n].argmax(-1) == from_features[:n].argmax(-1))
        ),
        "note": (
            "The incremental feature encoder is exact for the same normalized "
            "input. Offline Wav2Vec2Processor normalizes over the whole utterance; "
            "a live session must approximate that normalization."
        ),
    }
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
