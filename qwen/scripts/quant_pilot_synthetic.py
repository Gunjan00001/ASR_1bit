"""CPU-only numerical pilot for ternary vs int4 BitLinear QAT.

This is deliberately **not** an ASR result and **not** a substitute for the
1.7B pilot.  It checks that both quantizers can optimize a small synthetic
task with the same STE/optimizer path, and records actual code utilization.

Run::

    PYTHONPATH=src python scripts/quant_pilot_synthetic.py \
      --out artifacts/stage1/quant_pilot_synthetic.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from asr1bit.bitlinear import BitLinear
from asr1bit.train.qat import int4_code_stats


class TinyQAT(nn.Module):
    def __init__(self, bit_width: float):
        super().__init__()
        self.net = nn.Sequential(
            BitLinear(16, 32, bit_width=bit_width, learnable_scale=True, quantize_activations=False),
            nn.ReLU(),
            BitLinear(32, 8, bit_width=bit_width, learnable_scale=True, quantize_activations=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run(bit_width: float, seed: int = 0, steps: int = 150) -> dict:
    torch.manual_seed(seed)
    x = torch.randn(256, 16)
    teacher = torch.randn(16, 8)
    target = x @ teacher
    torch.manual_seed(seed)
    model = TinyQAT(bit_width)
    for module in model.modules():
        if isinstance(module, BitLinear):
            module.alpha = 1.0
            module._init_weight_scale()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss_fn = nn.MSELoss()
    started = time.perf_counter()
    initial = None
    for step in range(steps):
        optimizer.zero_grad()
        prediction = model(x)
        loss = loss_fn(prediction, target)
        if initial is None:
            initial = float(loss.detach())
        loss.backward()
        assert torch.isfinite(loss)
        for parameter in model.parameters():
            if parameter.grad is not None:
                assert torch.isfinite(parameter.grad).all()
        optimizer.step()
    elapsed = time.perf_counter() - started
    with torch.no_grad():
        final = float(loss_fn(model(x), target).detach())
    return {
        "bit_width": bit_width,
        "seed": seed,
        "steps": steps,
        "initial_mse": initial,
        "final_mse": final,
        "relative_loss_drop": (initial - final) / initial if initial else None,
        "seconds": elapsed,
        "int4_code_stats": int4_code_stats(model),
        "wer": "NOT_RUN",
        "note": "Synthetic CPU numerical pilot; not an ASR result.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="artifacts/stage1/quant_pilot_synthetic.json")
    args = parser.parse_args()
    runs = [run(1.58, seed=0), run(4.0, seed=0)]
    payload = {
        "runs": runs,
        "comparison": "same seed, data, optimizer and 150 full-batch steps",
        "wer": "NOT_RUN",
        "warning": "Synthetic loss is not WER and cannot promote a model.",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
