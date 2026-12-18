"""Evaluate streamed partial + final text for a QAT checkpoint directly.

Mirrors scripts/eval_stateful.py's streaming session on the pinned dev subset,
but loads a QAT checkpoint directory (no packing needed) and can enable the
chunkwise-causal patch from the config. Used for the P3 partial-quality model.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import time
from pathlib import Path

import jiwer
import numpy as np
import torch
from transformers import (
    Wav2Vec2ConformerForCTC,
    Wav2Vec2Processor,
)

from onebit_asr.config import load_config
from onebit_asr.data.dataset import load_dev_subset, load_test_subset
from onebit_asr.data.text import normalize_text
from onebit_asr.models.chunkwise import (
    chunkwise_causal,
    enable_chunkwise_causal,
)
from onebit_asr.serving.stateful_streaming import StatefulStreamingSession
from onebit_asr.training.qat import load_qat_checkpoint

ROOT = Path(__file__).resolve().parent.parent


@contextlib.contextmanager
def _rotary_offset(model, offset: int):
    if not offset:
        yield
        return
    encoder = getattr(getattr(model, "wav2vec2_conformer", None), "encoder", None)
    embed = getattr(encoder, "embed_positions", None) if encoder is not None else None
    if embed is None or not hasattr(embed, "inv_freq"):
        yield
        return
    original = embed.forward
    inv_freq = embed.inv_freq

    def shifted(hidden_states):
        seq = hidden_states.shape[1]
        stamps = torch.arange(
            int(offset), int(offset) + int(seq),
            dtype=inv_freq.dtype, device=hidden_states.device,
        )
        freqs = torch.einsum("i,j->ij", stamps, inv_freq.to(hidden_states.device))
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()[:, None, None, :]
        sin = emb.sin()[:, None, None, :]
        return torch.stack([cos, sin]).type_as(hidden_states)

    embed.forward = shifted
    try:
        yield
    finally:
        embed.forward = original


class QatManagerAdapter:
    """Minimal ModelManager surface used by StatefulStreamingSession."""

    def __init__(self, model, processor, device: torch.device) -> None:
        self._model = model
        self._processor = processor
        self.device = device

    @property
    def model(self):
        return self._model

    @property
    def processor(self):
        return self._processor

    def tokenizer(self):
        return self._processor.tokenizer

    def feature_frame_index(self, samples: int) -> int:
        product = 1
        for stride in self._model.config.conv_stride:
            product *= int(stride)
        return max(0, int(samples) // product)

    def feat_frames(self, samples: int) -> int:
        return max(0, int(
            self._model._get_feat_extract_output_lengths(
                torch.tensor([int(samples)])
            ).item()
        ))

    def logits_array(self, audio, model_id, sample_rate=16000, position_offset=0):
        audio = np.asarray(audio, dtype=np.float32)
        inputs = self._processor(
            audio, sampling_rate=sample_rate, return_tensors="pt", padding=True
        )
        t0 = time.perf_counter()
        with torch.no_grad(), _rotary_offset(self._model, int(position_offset)):
            logits = self._model(inputs.input_values.to(self.device)).logits
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return {
            "model_id": model_id,
            "logits": logits[0].detach().float().cpu().numpy(),
            "latency_s": time.perf_counter() - t0,
            "audio_duration_s": len(audio) / 16000.0,
            "device": str(self.device),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qat-checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--current-s", type=float, default=0.5)
    parser.add_argument("--left-s", type=float, default=0.8)
    parser.add_argument("--right-s", type=float, default=0.32)
    parser.add_argument("--chunk-ms", type=int, default=320)
    parser.add_argument("--partial-mode", choices=["incremental", "full"], default="full")
    parser.add_argument("--chunkwise", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="results/partial_qat_eval.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    quant = cfg.get("quantization", {})
    model, _ = load_qat_checkpoint(
        args.qat_checkpoint, Wav2Vec2ConformerForCTC, cfg["layers"],
        scale_mode=quant.get("scale", "per_tensor_mean_abs"),
        ste_clip=quant.get("ste_clip"),
        exclude_layers=quant.get("exclude_layers") or [],
        bits=int(quant.get("bits", 1)),
    )
    processor = Wav2Vec2Processor.from_pretrained(cfg["qat"]["init_from"])
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and device.type != "cuda":
        raise SystemExit("CUDA requested but unavailable")
    model = model.to(device).eval()
    cw_cfg = cfg["qat"].get("chunkwise")
    chunkwise_used = False
    if cw_cfg or args.chunkwise != "auto":
        frames = int((cw_cfg or {}).get("chunk_frames", 16))
        enable_chunkwise_causal(
            model, chunk_frames=frames,
            causal_conv=bool((cw_cfg or {}).get("causal_conv", False)),
            chunk_conv=bool((cw_cfg or {}).get("chunk_conv", False)),
        )
        chunkwise_used = args.chunkwise != "off"
    manager = QatManagerAdapter(model, processor, device)
    loader = load_test_subset if args.split == "test" else load_dev_subset
    samples = loader(subset_size=args.n, seed=args.seed)
    chunk = int(16000 * args.chunk_ms / 1000)
    started = time.perf_counter()
    rows = []
    context = chunkwise_causal(model, False) if cw_cfg and not chunkwise_used else contextlib.nullcontext()
    with context:
        for idx, sample in enumerate(samples):
            audio = np.asarray(sample["audio"], dtype=np.float32)
            session = StatefulStreamingSession(
                manager, "qat", manager.tokenizer(),
                chunk_ms=args.chunk_ms, current_s=args.current_s,
                left_s=args.left_s, right_s=args.right_s,
                expect_sequence=False, partial_mode=args.partial_mode,
            )
            events = []
            for start in range(0, len(audio), chunk):
                events.extend(session.append_pcm(
                    audio[start:start + chunk].astype("<f4").tobytes()
                ))
            final = session.finalize(sample["text"])
            partials = [e for e in events if e.get("type") == "partial"]
            last_partial = normalize_text(partials[-1]["text"]) if partials else ""
            ref = normalize_text(sample["text"])
            rows.append({
                "id": sample["id"], "reference": ref,
                "last_partial": last_partial,
                "final": normalize_text(final["final_text"]),
                "streaming_text": normalize_text(final["streaming_text"]),
                "partial_updates": len(partials),
                "rtf": final.get("rtf"),
                "finalization_latency_s": final.get("finalization_latency_s"),
            })
            if (idx + 1) % 32 == 0 or idx + 1 == len(samples):
                print(f"  {idx + 1}/{len(samples)} ({time.perf_counter() - started:.0f}s)",
                      flush=True)
    refs = [r["reference"] for r in rows]
    partial_wer = float(jiwer.wer(refs, [r["last_partial"] for r in rows]))
    partial_cer = float(jiwer.cer(refs, [r["last_partial"] for r in rows]))
    final_wer = float(jiwer.wer(refs, [r["final"] for r in rows]))
    final_cer = float(jiwer.cer(refs, [r["final"] for r in rows]))
    streaming_wer = float(jiwer.wer(refs, [r["streaming_text"] for r in rows]))
    rtfs = [r["rtf"] for r in rows if r["rtf"] is not None]
    result = {
        "phase": "P3 chunkwise-causal partial evaluation (QAT checkpoint direct)",
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "checkpoint": args.qat_checkpoint,
        "config": args.config,
        "split": args.split, "n": len(rows), "seed": args.seed,
        "partial_mode": args.partial_mode,
        "chunkwise_requested": args.chunkwise,
        "chunkwise_used": bool(chunkwise_used),
        "chunkwise_config": cw_cfg,
        "current_s": args.current_s, "left_s": args.left_s, "right_s": args.right_s,
        "partial_wer": partial_wer, "partial_cer": partial_cer,
        "final_wer": final_wer, "final_cer": final_cer,
        "streaming_wer": streaming_wer,
        "rtf_mean": float(np.mean(rtfs)) if rtfs else None,
        "elapsed_s": round(time.perf_counter() - started, 1),
        "rows": rows,
    }
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in
                      ("n", "chunkwise_used", "partial_wer", "partial_cer",
                       "final_wer", "final_cer", "streaming_wer", "rtf_mean")},
                     indent=2))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
