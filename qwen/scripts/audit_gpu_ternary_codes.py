"""Audit CPU-vs-GPU ternary code generation from the baseline checkpoint.

B materializes Q on the GPU from raw shadows; C uses codes packed on CPU. This
script measures whether those code streams actually differ, without loading the
full ASR model.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from asr1bit.packed.checkpoint import PackedCheckpoint
from asr1bit.quant import canonical_ternary_codes

CHECKPOINT = Path("data/checkpoints/qat_stream_aligned17b12/step1600.pt")
PACKED = Path("artifacts/stage1/base3_b12_step1600_canonical.a3p")


def stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    d = (a - b).abs()
    denom = b.abs().clamp_min(1e-30)
    return {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "differing": int((a != b).sum()),
        "elements": a.numel(),
        "max_abs": float(d.max()) if d.numel() else 0.0,
        "max_rel": float((d / denom).max()) if d.numel() else 0.0,
        "mean_abs": float(d.mean()) if d.numel() else 0.0,
    }


def main() -> int:
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    shadows = payload["shadows"]
    rows = []
    code_diff_total = 0
    code_total = 0
    first = None
    with PackedCheckpoint(PACKED) as packed:
        entries = {entry.name: entry for entry in packed.ternary}
        for key, weight in shadows.items():
            if not key.endswith(".weight") or weight.ndim != 2:
                continue
            name = key[:-7]
            scale = shadows.get(name + ".weight_scale")
            if scale is None:
                continue
            q_cpu = canonical_ternary_codes(weight, scale).to(torch.int8)
            q_gpu = canonical_ternary_codes(weight.cuda(), scale.cuda()).to(torch.int8).cpu()
            diff = int((q_cpu != q_gpu).sum())
            code_diff_total += diff
            code_total += weight.numel()
            entry = entries.get(name)
            packed_q = None
            if entry is not None:
                codes, _log = packed.read_ternary(entry)
                packed_q = codes
            row = {
                "layer": name,
                "gpu_vs_cpu": stats(q_gpu.float(), q_cpu.float()),
                "codes_equal": diff == 0,
                "packed_codes_equal_cpu": bool(packed_q is not None and torch.equal(packed_q, q_cpu)),
                "packed_codes_equal_gpu": bool(packed_q is not None and torch.equal(packed_q, q_gpu)),
            }
            if diff and first is None:
                first = name
            rows.append(row)
            del q_gpu, q_cpu
    result = {
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": "0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345",
        "packed": str(PACKED),
        "packed_sha256": "6e4e1c2f0c4c4a023d688b59cf0e42e659e77e3aa4f92c1e7fca9da74f1d1ef5",
        "layers": len(rows),
        "code_elements": code_total,
        "gpu_vs_cpu_differing": code_diff_total,
        "first_differing_layer": first,
        "layers_differing": [r["layer"] for r in rows if not r["codes_equal"]],
        "all_packed_codes_equal_cpu": all(r["packed_codes_equal_cpu"] for r in rows),
        "all_packed_codes_equal_gpu": all(r["packed_codes_equal_gpu"] for r in rows),
        "layer_rows": rows,
        "wer": "NOT_RUN",
        "note": "Code-generation diagnostic only; no ASR evaluation.",
    }
    out = Path("artifacts/stage1/base3_gpu_code_audit_canonical.json")
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in (
        "layers", "code_elements", "gpu_vs_cpu_differing",
        "first_differing_layer", "all_packed_codes_equal_cpu",
        "all_packed_codes_equal_gpu"
    )}, indent=2))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
