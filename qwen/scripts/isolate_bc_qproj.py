"""Isolated layer-2 q_proj execution comparison from captured hook tensors.

No full model is loaded. The captured B/C q_proj input and outputs are reused
with the checkpoint/packed effective weights. This isolates the projection from
the rest of the model and tests repeated/deterministic GEMM behavior.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from asr1bit.bitlinear import absmax_quantize_activations
from asr1bit.packed.checkpoint import PackedCheckpoint
from asr1bit.quant import (
    canonical_ternary_codes,
    canonical_ternary_scale,
    dequantize_weights,
)

CAPTURE = Path("artifacts/stage1/base3_bc_hooks_20261030/bc_hooks_clean_0_layer2b.pt")
CHECKPOINT = Path("data/checkpoints/qat_stream_aligned17b12/step1600.pt")
PACKED = Path("artifacts/stage1/base3_b12_step1600_canonical.a3p")
OUT = Path("artifacts/stage1/base3_isolated_qproj_canonical_20261101.json")
NAME = "thinker.model.layers.2.self_attn.q_proj"


def h(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    if a.shape != b.shape:
        return {"shape_a": list(a.shape), "shape_b": list(b.shape), "shape_mismatch": True}
    d = (a.float() - b.float()).abs()
    rel = d / b.float().abs().clamp_min(1e-30)
    return {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "strides": list(a.stride()),
        "max_abs": float(d.max()) if d.numel() else 0.0,
        "max_rel": float(rel.max()) if rel.numel() else 0.0,
        "mean_abs": float(d.mean()) if d.numel() else 0.0,
        "differing": int((a != b).sum()),
        "elements": a.numel(),
    }


def main() -> int:
    cap = torch.load(CAPTURE, map_location="cpu", weights_only=False)
    b_in = cap["B"][NAME]["input"]
    c_in = cap["C"][NAME]["input"]
    b_out = cap["B"][NAME]["output"]
    c_out = cap["C"][NAME]["output"]
    assert torch.equal(b_in, c_in), "captured inputs differ"
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["shadows"]
    b_weight = payload[NAME + ".weight"].float()
    b_scale = payload[NAME + ".weight_scale"].float()
    b_gamma = canonical_ternary_scale(b_scale, dtype=torch.float32)
    b_q = canonical_ternary_codes(b_weight, b_scale)
    b_eff = dequantize_weights(b_q.to(torch.float32), b_gamma)
    with PackedCheckpoint(PACKED) as packed:
        entry = next(e for e in packed.ternary if e.name == NAME)
        c_q, c_log = packed.read_ternary(entry)
        c_gamma = canonical_ternary_scale(c_log, dtype=torch.float32)
        c_eff = dequantize_weights(c_q.to(torch.float32), c_gamma)
    assert torch.equal(b_eff, c_eff), "effective q_proj weights differ"
    assert torch.equal(b_q, c_q), "codes differ"

    x = b_in.cuda()
    xq = absmax_quantize_activations(x)
    wb = b_eff.cuda()
    wc = c_eff.cuda()
    out_b = F.linear(xq, wb)
    out_c = F.linear(xq, wc)
    out_b2 = F.linear(xq, wb)
    out_c2 = F.linear(xq, wc)
    out_bt = torch.matmul(xq, wb.t())
    out_ct = torch.matmul(xq, wc.t())
    captured_b = b_out.cuda()
    captured_c = c_out.cuda()

    # A deliberately separate allocation of the same values.
    wb_copy = wb.clone()
    wc_copy = wc.clone()
    out_b_copy = F.linear(xq, wb_copy)
    out_c_copy = F.linear(xq, wc_copy)

    result = {
        "experiment": "base3_isolated_qproj_20261030",
        "layer": NAME,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "settings": {
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "shape": list(b_in.shape),
        "strides": {"input": list(b_in.stride()), "weight_b": list(b_eff.stride()), "weight_c": list(c_eff.stride())},
        "dtype": {"input": str(b_in.dtype), "weight": str(b_eff.dtype)},
        "hashes": {
            "input": h(b_in),
            "weight_b": h(b_eff),
            "weight_c": h(c_eff),
            "codes_b": h(b_q),
            "codes_c": h(c_q),
            "scale_b": h(b_gamma),
            "scale_c": h(c_gamma),
            "isolated_b": h(out_b),
            "isolated_c": h(out_c),
            "captured_b": h(b_out),
            "captured_c": h(c_out),
        },
        "equality": {
            "inputs_equal": bool(torch.equal(b_in, c_in)),
            "effective_weights_equal": bool(torch.equal(b_eff, c_eff)),
            "codes_equal": bool(torch.equal(b_q, c_q)),
            "scales_equal": bool(torch.equal(b_gamma, c_gamma)),
        },
        "comparisons": {
            "isolated_b_vs_c": stats(out_b, out_c),
            "isolated_b_repeat": stats(out_b, out_b2),
            "isolated_c_repeat": stats(out_c, out_c2),
            "matmul_b_vs_linear_b": stats(out_bt, out_b),
            "matmul_c_vs_linear_c": stats(out_ct, out_c),
            "separate_alloc_b_vs_linear": stats(out_b_copy, out_b),
            "separate_alloc_c_vs_linear": stats(out_c_copy, out_c),
            "captured_b_vs_isolated_b": stats(captured_b, out_b),
            "captured_c_vs_isolated_c": stats(captured_c, out_c),
            "captured_b_vs_c": stats(captured_b, captured_c),
        },
        "note": "Isolated projection diagnostic; no WER.",
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("gpu", "equality", "comparisons")}, indent=2))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
