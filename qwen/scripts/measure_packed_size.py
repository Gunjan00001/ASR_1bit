"""Measure the serialized size of a QAT checkpoint's packed representation.

The deployed model is not the fp32 shadow checkpoint: the decoder projections
are ternary ``{-1,0,+1}`` (2-bit slots) with a small scale, and everything else
stays at the base model's bf16. This script reads the trained shadows and the
base model's measured safetensors byte count, actually packs the ternary codes,
and reports the resulting model bytes, compression ratio and effective
bits/parameter.

The historical size helper derives codes with ``mean|W|``; the production
base-3 loader uses each layer's learned scale (0.5% of codes differ, byte count
does not). Use the packed-checkpoint report for exact serialized bytes.

It measures a *representation*, not a runtime: no packed inference kernel
exists in this repository, so latency/throughput are not claimed here.

Usage::

    python scripts/measure_packed_size.py \
        --checkpoint data/checkpoints/qat_stream_aligned17b12/step1600.pt \
        --base-bytes 4698521512 \
        --out artifacts/stage1/packed_size_aligned17b12_step1600.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from asr1bit.quant_pack import pack_int4_4bit, pack_ternary_2bit, pack_ternary_base3_bytes

PROJ = re.compile(r"(?:^|\.)(self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)\.weight$")


def is_decoder_projection(key: str) -> bool:
    return "audio_tower" not in key and bool(PROJ.search(key))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base-bytes", type=int, required=True,
                        help="Measured byte size of the bf16 base model safetensors.")
    parser.add_argument(
        "--bit-width", type=float, default=1.58,
        help="1.58 = ternary; 4.0 = signed int4 nibbles (16 levels).",
    )
    parser.add_argument(
        "--packing", choices=("slot2", "base3"), default="slot2",
        help="Ternary packing only: slot2 = four 2-bit slots/byte; "
             "base3 = five trits/byte (1.6 bits/trit, same codes, same WER).",
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.bit_width not in (1.58, 4.0):
        raise SystemExit("--bit-width must be 1.58 (ternary) or 4.0 (int4)")
    if args.bit_width == 4.0 and args.packing != "slot2":
        raise SystemExit("base3 packing is only defined for ternary")

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    shadows = payload.get("shadows", {})
    if not shadows:
        raise SystemExit(f"no shadows in {args.checkpoint}")

    quantized_params = 0
    quantized_bf16_bytes = 0
    packed_bytes = 0
    scale_bytes = 0
    layers = 0
    unique_codes: list[int] = []
    for key, tensor in shadows.items():
        if not key.endswith(".weight") or tensor.ndim != 2 or not is_decoder_projection(key):
            continue
        layers += 1
        quantized_params += tensor.numel()
        quantized_bf16_bytes += tensor.numel() * 2
        if args.bit_width == 4.0:
            tensor_bytes, tensor_unique, _gamma = pack_int4_4bit(tensor)
            unique_codes.append(tensor_unique)
        elif args.packing == "base3":
            tensor_bytes = pack_ternary_base3_bytes(tensor)
        else:
            tensor_bytes = pack_ternary_2bit(tensor)
        packed_bytes += tensor_bytes
        scale_bytes += 2  # one fp16 scale per tensor

    compressed = args.base_bytes - quantized_bf16_bytes + packed_bytes + scale_bytes
    total_params = args.base_bytes // 2
    effective_bits = compressed * 8 / total_params
    if args.bit_width == 4.0:
        quantization = "signed int4 {-8..+7}, 4-bit nibbles, per-tensor fp16 scale"
    elif args.packing == "base3":
        quantization = (
            "ternary {-1,0,+1}, base-3 packing (five trits/byte), per-tensor fp16 scale; "
            "same codes and WER as the 2-bit-slot baseline"
        )
    else:
        quantization = "ternary {-1,0,+1}, 2-bit slots, per-tensor fp16 scale"
    result = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": payload.get("step"),
        "checkpoint_file_bytes": Path(args.checkpoint).stat().st_size,
        "base_bytes": args.base_bytes,
        "base_params_bf16_equivalent": total_params,
        "bit_width": args.bit_width,
        "quantized_layers": layers,
        "quantized_params": quantized_params,
        "quantized_fraction": quantized_params / total_params,
        "quantization": quantization,
        "code_levels": 16 if args.bit_width == 4.0 else 3,
        "unique_codes_min": min(unique_codes) if unique_codes else None,
        "unique_codes_mean": (sum(unique_codes) / len(unique_codes)) if unique_codes else None,
        "unique_codes_max": max(unique_codes) if unique_codes else None,
        "packed_weight_bytes": packed_bytes,
        "scale_bytes": scale_bytes,
        "compressed_bytes": compressed,
        "compressed_mib": compressed / 2**20,
        "compression_ratio_vs_bf16": args.base_bytes / compressed,
        "effective_bits_per_param": effective_bits,
        "non_quantized_bytes_bf16": args.base_bytes - quantized_bf16_bytes,
        "note": "Packed serialization only; the QAT checkpoint itself stores "
                "fp32 shadows and is larger. No packed runtime exists, so "
                "latency/throughput are NOT measured.",
    }
    print(json.dumps(result, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
