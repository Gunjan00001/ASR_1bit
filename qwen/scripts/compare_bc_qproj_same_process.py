"""Same-process B/C layer-2 q_proj execution comparison.

Loads both models on one GPU, uses the exact captured pre-q_proj input, captures
the actual post-activation-quantization tensor, and compares module output with
direct F.linear. No generation or WER is run.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from asr1bit import bitlinear
from asr1bit.bitlinear import materialize_effective_weights
from asr1bit.packed.qwen_model import load_packed_model, load_ternary_model
from asr1bit.quant import (
    canonical_ternary_codes,
    canonical_ternary_scale,
    dequantize_weights,
)

CAPTURE = Path("artifacts/stage1/base3_bc_hooks_20261030/bc_hooks_clean_0_layer2b.pt")
CHECKPOINT = "data/checkpoints/qat_stream_aligned17b12/step1600.pt"
PACKED = "artifacts/stage1/base3_b12_step1600_canonical.a3p"
NAME = "thinker.model.layers.2.self_attn.q_proj"
OUT = Path("artifacts/stage1/base3_qproj_same_process_canonical_20261101.json")


def h(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def stats(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    if a.shape != b.shape:
        return {"shape_a": list(a.shape), "shape_b": list(b.shape), "shape_mismatch": True}
    d = (a.float() - b.float()).abs()
    rel = d / b.float().abs().clamp_min(1e-30)
    return {
        "max_abs": float(d.max()) if d.numel() else 0.0,
        "max_rel": float(rel.max()) if rel.numel() else 0.0,
        "mean_abs": float(d.mean()) if d.numel() else 0.0,
        "differing": int((a != b).sum()),
        "elements": a.numel(),
    }


def capture_forward(q, x: torch.Tensor) -> dict[str, Any]:
    seen: dict[str, torch.Tensor] = {}
    original = bitlinear.absmax_quantize_activations

    def wrapped(value):
        result = original(value)
        if "xq" not in seen:
            seen["xq"] = result.detach().cpu().clone()
        return result

    bitlinear.absmax_quantize_activations = wrapped
    try:
        with torch.no_grad():
            weight_before = q.weight.detach().cpu().clone()
            gamma_before = q.gamma().detach().cpu().clone()
            out = q(x)
            eff = q._quantized_weight().detach()
            direct = F.linear(seen["xq"].cuda(), eff, q.bias)
    finally:
        bitlinear.absmax_quantize_activations = original
    return {
        "module": out.detach().cpu(),
        "direct": direct.detach().cpu(),
        "xq": seen["xq"],
        "eff": eff.detach().cpu(),
        "weight_before": weight_before,
        "gamma_before": gamma_before,
        "weight_after": q.weight.detach().cpu().clone(),
        "gamma_after": q.gamma().detach().cpu().clone(),
        "module_ptr": out.data_ptr(),
        "xq_ptr": seen["xq"].data_ptr(),
        "weight_ptr": q.weight.data_ptr(),
        "weight_stride": list(q.weight.stride()),
        "weight_shape": list(q.weight.shape),
        "xq_stride": list(seen["xq"].stride()),
        "xq_shape": list(seen["xq"].shape),
        "attrs": {
            "alpha": q.alpha,
            "quantize_activations": q.quantize_activations,
            "stochastic": q.stochastic,
            "group_size": q.group_size,
            "bias_is_none": q.bias is None,
            "weight_dtype": str(q.weight.dtype),
            "weight_device": str(q.weight.device),
        },
    }


def summarize(tag: str, q, x, captured: torch.Tensor) -> dict[str, Any]:
    runs = [capture_forward(q, x) for _ in range(3)]
    base = runs[0]
    out = {
        "tag": tag,
        "attrs": base["attrs"],
        "weight_shape": base["weight_shape"],
        "weight_stride": base["weight_stride"],
        "weight_ptr": base["weight_ptr"],
        "xq_shape": base["xq_shape"],
        "xq_stride": base["xq_stride"],
        "xq_ptr": base["xq_ptr"],
        "module_ptr": base["module_ptr"],
        "hashes": {
            "input_xq": h(base["xq"]),
            "stored_weight_before": h(base["weight_before"]),
            "stored_weight_after": h(base["weight_after"]),
            "gamma_before": h(base["gamma_before"]),
            "gamma_after": h(base["gamma_after"]),
            "effective_weight": h(base["eff"]),
            "module_output": h(base["module"]),
            "direct_output": h(base["direct"]),
            "captured_output": h(captured),
        },
        "stored_weight_mutation": {
            "weight_before_after_equal": bool(torch.equal(base["weight_before"], base["weight_after"])),
            "gamma_before_after_equal": bool(torch.equal(base["gamma_before"], base["gamma_after"])),
        },
        "repeat": {
            "module_runs_equal": all(torch.equal(base["module"], r["module"]) for r in runs),
            "xq_runs_equal": all(torch.equal(base["xq"], r["xq"]) for r in runs),
            "direct_runs_equal": all(torch.equal(base["direct"], r["direct"]) for r in runs),
            "module_vs_direct": stats(base["module"], base["direct"]),
        },
        "against_captured": {
            "module": stats(base["module"], captured),
            "direct": stats(base["direct"], captured),
            "xq": stats(base["xq"], base["xq"]),
        },
    }
    return out, runs


def main() -> int:
    cap = torch.load(CAPTURE, map_location="cpu", weights_only=False)
    x = cap["B"][NAME]["input"].cuda()
    captured_b = cap["B"][NAME]["output"]
    captured_c = cap["C"][NAME]["output"]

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
    c_wrapper, _report, _manifest = load_packed_model(PACKED, device="cuda:0")
    bq = dict(b_wrapper.model.named_modules())[NAME]
    cq = dict(c_wrapper.model.named_modules())[NAME]

    b, bruns = summarize("B", bq, x, captured_b)
    c, cruns = summarize("C", cq, x, captured_c)
    wb = bruns[0]["weight_before"]
    wc = cruns[0]["weight_before"]
    diff = (wb != wc).nonzero()
    index = diff[0].tolist() if len(diff) else None
    point = None
    if index is not None:
        gamma = bruns[0]["gamma_before"].reshape(-1)[0]
        point = {
            "flat_index": int(index[0] * wb.shape[1] + index[1]),
            "row_col": index,
            "value_b": float(wb[tuple(index)]),
            "value_c": float(wc[tuple(index)]),
            "gamma": float(gamma),
            "b_over_gamma": float(wb[tuple(index)] / gamma),
            "c_over_gamma": float(wc[tuple(index)] / gamma),
            "b_ternary": float(wb[tuple(index)] / gamma),
            "c_ternary": float(wc[tuple(index)] / gamma),
        }
    shadows = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["shadows"]
    cpu_weight = shadows[NAME + ".weight"].float()
    cpu_scale = shadows[NAME + ".weight_scale"].float()
    cpu_gamma = canonical_ternary_scale(cpu_scale, dtype=torch.float32)
    cpu_q = canonical_ternary_codes(cpu_weight, cpu_scale)
    cpu_eff = dequantize_weights(cpu_q.float(), cpu_gamma)
    b_vs_cpu = (wb != cpu_eff).nonzero()
    c_vs_cpu = (wc != cpu_eff).nonzero()
    b_idx = b_vs_cpu[0].tolist() if len(b_vs_cpu) else None
    c_idx = c_vs_cpu[0].tolist() if len(c_vs_cpu) else None
    result = {
        "experiment": "base3_qproj_same_process_20261030",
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
        "equal": {
            "input": bool(torch.equal(cap["B"][NAME]["input"], cap["C"][NAME]["input"])),
            "effective_weights": b["hashes"]["effective_weight"] == c["hashes"]["effective_weight"],
        },
        "comparisons": {
            "B_module_vs_C_module": stats(bruns[0]["module"], cruns[0]["module"]),
            "B_xq_vs_C_xq": stats(bruns[0]["xq"], cruns[0]["xq"]),
            "B_weight_vs_C_weight": stats(wb, wc),
            "B_gamma_vs_C_gamma": stats(bruns[0]["gamma_before"], cruns[0]["gamma_before"]),
            "B_eff_vs_C_eff": stats(bruns[0]["eff"], cruns[0]["eff"]),
            "B_weight_vs_cpu_effective": stats(wb, cpu_eff),
            "C_weight_vs_cpu_effective": stats(wc, cpu_eff),
            "B_direct_vs_C_direct": stats(bruns[0]["direct"], cruns[0]["direct"]),
            "B_module_vs_B_direct": stats(bruns[0]["module"], bruns[0]["direct"]),
            "C_module_vs_C_direct": stats(cruns[0]["module"], cruns[0]["direct"]),
            "B_module_vs_captured_B": stats(bruns[0]["module"], captured_b),
            "C_module_vs_captured_C": stats(cruns[0]["module"], captured_c),
            "B_module_vs_captured_C": stats(bruns[0]["module"], captured_c),
            "C_module_vs_captured_B": stats(cruns[0]["module"], captured_b),
            "captured_B_vs_captured_C": stats(captured_b, captured_c),
        },
        "weight_difference": {
            "count": len(diff),
            "first_index": point,
            "B_vs_cpu_first_index": b_idx,
            "C_vs_cpu_first_index": c_idx,
            "B_differs_from_cpu": bool(len(b_vs_cpu)),
            "C_differs_from_cpu": bool(len(c_vs_cpu)),
        },
        "B": b,
        "C": c,
        "note": "Same-process projection diagnostic; no WER or generation.",
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("gpu", "equal", "comparisons")}, indent=2))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
