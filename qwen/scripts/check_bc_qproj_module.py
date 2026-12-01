"""Compare B/C layer-2 q_proj module forward with direct F.linear.

Loads each model once, feeds the exact captured pre-projection input, and records
the module's actual effective weight, scale, attributes, layouts, and outputs.
No streaming generation or WER is run.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from asr1bit.bitlinear import absmax_quantize_activations, materialize_effective_weights
from asr1bit.packed.qwen_model import load_packed_model, load_ternary_model

CAPTURE = Path("artifacts/stage1/base3_bc_hooks_20261030/bc_hooks_clean_0_layer2b.pt")
CHECKPOINT = "data/checkpoints/qat_stream_aligned17b12/step1600.pt"
PACKED = "artifacts/stage1/base3_b12_step1600_canonical.a3p"
NAME = "thinker.model.layers.2.self_attn.q_proj"
OUT = Path("artifacts/stage1/base3_qproj_module_canonical_20261101.json")


def h(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    d = (a.float() - b.float()).abs()
    rel = d / b.float().abs().clamp_min(1e-30)
    return {
        "max_abs": float(d.max()),
        "max_rel": float(rel.max()),
        "mean_abs": float(d.mean()),
        "differing": int((a != b).sum()),
        "elements": a.numel(),
    }


def run_one(tag: str, wrapper) -> dict:
    q = dict(wrapper.model.named_modules())[NAME]
    cap = torch.load(CAPTURE, map_location="cpu", weights_only=False)
    x = cap["B"][NAME]["input"].cuda()
    with torch.no_grad():
        eff = q._quantized_weight().detach()
        xq = absmax_quantize_activations(x)
        y_module = q(x)
        y_direct = F.linear(xq, eff, q.bias)
        y_isolated = F.linear(xq, eff)
        y_orig = cap["B" if tag == "B" else "C"][NAME]["output"].cuda()
    return {
        "tag": tag,
        "attrs": {
            "alpha": q.alpha,
            "quantize_activations": q.quantize_activations,
            "stochastic": q.stochastic,
            "learnable_scale": q.learnable_scale,
            "group_size": q.group_size,
            "bias_is_none": q.bias is None,
            "weight_shape": list(q.weight.shape),
            "weight_stride": list(q.weight.stride()),
            "weight_dtype": str(q.weight.dtype),
            "weight_device": str(q.weight.device),
            "weight_ptr": q.weight.data_ptr(),
            "scale_shape": list(q.weight_scale.shape) if q.weight_scale is not None else None,
            "scale_stride": list(q.weight_scale.stride()) if q.weight_scale is not None else None,
            "scale_ptr": q.weight_scale.data_ptr() if q.weight_scale is not None else None,
        },
        "input": {"shape": list(x.shape), "stride": list(x.stride()), "ptr": x.data_ptr()},
        "hashes": {
            "input": h(x),
            "effective_weight": h(eff),
            "module_output": h(y_module),
            "direct_output": h(y_direct),
            "captured_output": h(y_orig),
        },
        "equal": {
            "module_vs_direct": bool(torch.equal(y_module, y_direct)),
            "module_vs_captured": bool(torch.equal(y_module, y_orig)),
            "direct_vs_captured": bool(torch.equal(y_direct, y_orig)),
        },
        "diffs": {
            "module_vs_direct": stats(y_module, y_direct),
            "module_vs_captured": stats(y_module, y_orig),
            "direct_vs_captured": stats(y_direct, y_orig),
            "bias_none_isolated": stats(y_direct, y_isolated),
        },
    }


def main() -> int:
    b_wrapper, _ = load_ternary_model(
        CHECKPOINT,
        "Qwen/Qwen3-ASR-1.7B",
        policy="decoder_attn_ffn",
        bit_width=1.58,
        group_size=None,
        learnable_scale=True,
        quantize_activations=True,
        device="cuda:0",
    )
    materialize_effective_weights(b_wrapper.model)
    b = run_one("B", b_wrapper)
    del b_wrapper
    torch.cuda.empty_cache()
    c_wrapper, _report, _manifest = load_packed_model(PACKED, device="cuda:0")
    c = run_one("C", c_wrapper)
    result = {
        "experiment": "base3_qproj_module_20261030",
        "layer": NAME,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "settings": {
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
        },
        "B": b,
        "C": c,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
