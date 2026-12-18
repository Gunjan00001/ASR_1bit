"""Fast robustness screening via offline batched greedy decoding.

The production streaming final transcript is one offline full-utterance decode
(two-pass finalize), and `results/robustness_dev*.json` plus the full test-clean
checks confirmed ``final == offline``. This script applies the exact same
deterministic conditions / babble bank as ``scripts/robustness_eval.py`` but
decodes utterances in length-sorted GPU batches with the offline model. It is
for rapid checkpoint screening; the streaming harness remains the authoritative
sign-off (compare rows before quoting a gate verdict).

Usage (GPU node):
    .venv/bin/python scripts/fast_robustness_eval.py --model ffn2bit_robust \
        --split dev --n 256 --seed 42 --device cuda --cache-weights \
        --conditions clean,white10,white5,babble10,babble5,babble0,reverb03,reverb06,telephone8k \
        --batch-size 8 --out results/fast_robustness_dev_robust.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import robustness_eval as reval

from onebit_asr.data.text import normalize_text
from onebit_asr.serving.manager import ModelManager

ROOT = SCRIPT_DIR.parent


@torch.no_grad()
def decode_batch(model, processor, audios: list[np.ndarray], device, batch_size: int) -> list[str]:
    """Greedy-decode audios in length-sorted batches; return in input order."""
    model.eval()
    order = sorted(range(len(audios)), key=lambda i: len(audios[i]))
    out: list[str] = [""] * len(audios)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        batch = [reval._as_float32(audios[i]) for i in idx]
        inputs = processor(
            batch, sampling_rate=reval.SAMPLE_RATE, return_tensors="pt", padding=True
        )
        values = inputs.input_values.to(device)
        mask = getattr(inputs, "attention_mask", None)
        if mask is not None:
            mask = mask.to(device)
            logits = model(values, attention_mask=mask).logits
        else:
            logits = model(values).logits
        # Masked encoder frames get zero logits -> argmax pad/blank; decoding
        # the full padded logits is therefore safe, but trim to valid frames.
        hyps = processor.batch_decode(torch.argmax(logits, dim=-1))
        for i, hyp in zip(idx, hyps):
            out[i] = normalize_text(hyp)
    return out


def evaluate_condition_fast(manager, model_id: str, samples: list[dict],
                            condition: str, *, seed: int, babble_bank,
                            batch_size: int, model=None, processor=None,
                            device=None) -> list[dict]:
    audios = []
    refs = []
    for index, sample in enumerate(samples):
        audio = reval._as_float32(sample["audio"])
        key = f"{index}:{sample['id']}"
        audios.append(reval.apply_condition(
            audio, condition, seed=seed, key=key, babble_bank=babble_bank
        ))
        refs.append(normalize_text(sample["text"]))
    if model is None:
        model = manager.model
        processor = manager.processor
        device = manager.device
    t0 = time.perf_counter()
    hyps = decode_batch(model, processor, audios, device, batch_size)
    dt = time.perf_counter() - t0
    print(f"[{model_id}/{condition}] decoded {len(samples)} utts in {dt:.1f}s",
          flush=True)
    return [
        {
            "id": str(sample["id"]),
            "reference": ref,
            "final_text": hyp,
            "last_partial_text": hyp,
            "final_text_source": "offline_batched",
        }
        for sample, ref, hyp in zip(samples, refs, hyps)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="ffn2bit",
                        help="Model id or comma-separated list.")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--cache-weights", action="store_true")
    parser.add_argument("--conditions", default=",".join(reval.DEFAULT_CONDITIONS))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--qat-checkpoint", default="",
                        help="Evaluate a QAT checkpoint directory directly (instead of a deploy model).")
    parser.add_argument("--config", default="",
                        help="Config used for --qat-checkpoint (layer selection + chunkwise).")
    parser.add_argument("--chunkwise", choices=["auto", "on", "off"], default="auto",
                        help="For chunkwise-trained checkpoints: use the mask as configured "
                             "(auto), force on, or force off (bidirectional inference).")
    parser.add_argument("--out", default="results/fast_robustness_dev.json")
    args = parser.parse_args()

    model_ids = [m.strip() for m in args.model.split(",") if m.strip()]
    if not model_ids:
        raise SystemExit("at least one model id is required")
    selected_conditions = reval.parse_conditions(args.conditions)
    manager = None
    direct_model = direct_processor = direct_device = None
    direct_chunkwise = False
    if args.qat_checkpoint:
        if not args.config:
            raise SystemExit("--qat-checkpoint requires --config")
        from transformers import Wav2Vec2ConformerForCTC, Wav2Vec2Processor

        from onebit_asr.config import load_config
        from onebit_asr.models.chunkwise import (
            chunkwise_causal,
            enable_chunkwise_causal,
        )
        from onebit_asr.training.qat import load_qat_checkpoint

        cfg = load_config(args.config)
        quant = cfg.get("quantization", {})
        direct_model, _ = load_qat_checkpoint(
            args.qat_checkpoint, Wav2Vec2ConformerForCTC, cfg["layers"],
            scale_mode=quant.get("scale", "per_tensor_mean_abs"),
            ste_clip=quant.get("ste_clip"),
            exclude_layers=quant.get("exclude_layers") or [],
            bits=int(quant.get("bits", 1)),
        )
        if torch.cuda.is_available() and args.device in ("auto", "cuda"):
            direct_device = torch.device("cuda")
        elif args.device == "cuda":
            raise SystemExit("CUDA requested but unavailable")
        else:
            direct_device = torch.device("cpu")
        direct_processor = Wav2Vec2Processor.from_pretrained(cfg["qat"]["init_from"])
        direct_model = direct_model.to(direct_device).eval()
        cw_cfg = cfg["qat"].get("chunkwise")
        if cw_cfg or args.chunkwise != "auto":
            frames = int((cw_cfg or {}).get("chunk_frames", 16))
            enable_chunkwise_causal(
                direct_model, chunk_frames=frames,
                causal_conv=bool((cw_cfg or {}).get("causal_conv", False)),
                chunk_conv=bool((cw_cfg or {}).get("chunk_conv", False)),
            )
            direct_chunkwise = True
    else:
        manager = ModelManager(
            device=args.device, cache_packed_weights=bool(args.cache_weights)
        )
    samples = reval.load_eval_samples(args.split, args.n, args.seed)
    eval_ids = [str(sample["id"]) for sample in samples]
    needs_babble = any(reval.CONDITIONS[c]["kind"] == "babble" for c in selected_conditions)
    babble_bank = reval.load_babble_bank(eval_ids, args.seed) if needs_babble else None

    t0 = time.perf_counter()
    result = {
        "schema_version": 1,
        "phase": "fast robustness screening (offline batched; final-equivalent)",
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "split": args.split,
        "n": len(samples),
        "seed": args.seed,
        "device": str(direct_device if direct_device is not None else manager.device),
        "model_ids": model_ids,
        "conditions": selected_conditions,
        "config": {
            "batch_size": args.batch_size,
            "cache_packed_weights": bool(args.cache_weights),
            "streaming_session": None,
            "two_pass_finalize": True,
            "decoder": "offline_batched_greedy",
            "babble": {
                "k": reval.BABBLE_K,
                "pool_size": reval.BABBLE_POOL,
                "source_split": "train.100",
                "excludes_eval_ids": True,
                "seed": args.seed,
            },
        },
        "models": {},
    }
    for model_id in model_ids:
        if manager is not None:
            manager.load(model_id)
        cond_results = {}
        clean_rows = None
        for condition in selected_conditions:
            if direct_chunkwise and args.chunkwise == "off":
                with chunkwise_causal(direct_model, False):
                    rows = evaluate_condition_fast(
                        manager, model_id, samples, condition, seed=args.seed,
                        babble_bank=babble_bank, batch_size=args.batch_size,
                        model=direct_model, processor=direct_processor,
                        device=direct_device,
                    )
            else:
                rows = evaluate_condition_fast(
                    manager, model_id, samples, condition, seed=args.seed,
                    babble_bank=babble_bank, batch_size=args.batch_size,
                    model=direct_model, processor=direct_processor,
                    device=direct_device,
                )
            if condition == "clean":
                clean_rows = rows
            summary = reval.summarize_condition(rows, clean_rows)
            # Drop per-utterance rows from the compact screening artifact
            # unless --rows is added later; keep aggregate metrics + specs.
            summary.pop("rows", None)
            summary.pop("bootstrap_vs_clean", None)
            cond_results[condition] = summary
            print(
                f"  {model_id}/{condition}: final WER {100 * summary['final_wer']:.2f}% "
                f"CER {100 * summary['final_cer']:.2f}%",
                flush=True,
            )
        result["models"][model_id] = {"conditions": cond_results}
    result["elapsed_s"] = round(time.perf_counter() - t0, 1)
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(f"wrote {out_path} in {result['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
