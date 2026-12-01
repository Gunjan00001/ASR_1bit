"""Opt-in first-forward B/C hook diagnostic.

Runs one fixed utterance through B (materialized Q) and C (packed Q) on the same
GPU, captures the first generate-call tensors at the first decoder block, and
writes a compact comparison. This is not an evaluation and does not alter the
default inference path.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from asr1bit.bitlinear import materialize_effective_weights
from asr1bit.data.load import iter_librispeech
from asr1bit.packed.qwen_model import load_packed_model, load_ternary_model
from asr1bit.qwen import backends
from asr1bit.qwen.stream import LSPState
from asr1bit.train.model_prep import patch_outer_forward

CHECKPOINT = "data/checkpoints/qat_stream_aligned17b12/step1600.pt"
PACKED = "artifacts/stage1/base3_b12_step1600.a3p"
OUTDIR = Path("artifacts/stage1/base3_bc_hooks_20261030")

MODULES = [
    "thinker.model.layers.0.self_attn.q_proj",
    "thinker.model.layers.0.self_attn.k_proj",
    "thinker.model.layers.0.self_attn.v_proj",
    "thinker.model.layers.0.self_attn.o_proj",
    "thinker.model.layers.0.self_attn",
    "thinker.model.layers.0.input_layernorm",
    "thinker.model.layers.0.post_attention_layernorm",
    "thinker.model.layers.0.mlp.gate_proj",
    "thinker.model.layers.0.mlp.up_proj",
    "thinker.model.layers.0.mlp.down_proj",
    "thinker.model.layers.2.self_attn.q_proj",
    "thinker.model.layers.2.self_attn.k_proj",
    "thinker.model.layers.2.self_attn.v_proj",
    "thinker.model.layers.2.self_attn.o_proj",
    "thinker.model.layers.2.self_attn",
    "thinker.model.layers.2.input_layernorm",
    "thinker.model.layers.2.post_attention_layernorm",
    "thinker.model.layers.2.mlp.gate_proj",
    "thinker.model.layers.2.mlp.up_proj",
    "thinker.model.layers.2.mlp.down_proj",
    "thinker.model.layers.2",
    "thinker.model.layers.3",
    "thinker.model.norm",
    "thinker.lm_head",
]


def _tensor_view(value: Any) -> torch.Tensor | None:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, (tuple, list)):
        for item in value:
            found = _tensor_view(item)
            if found is not None:
                return found
    if hasattr(value, "logits") and isinstance(value.logits, torch.Tensor):
        return value.logits.detach().cpu()
    if hasattr(value, "last_hidden_state") and isinstance(value.last_hidden_state, torch.Tensor):
        return value.last_hidden_state.detach().cpu()
    return None


def _stats(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    if a.shape != b.shape:
        return {"shape_a": list(a.shape), "shape_b": list(b.shape), "shape_mismatch": True}
    d = (a.float() - b.float()).abs()
    rel = d / b.float().abs().clamp_min(1e-30)
    return {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "max_abs": float(d.max()) if d.numel() else 0.0,
        "max_rel": float(rel.max()) if rel.numel() else 0.0,
        "mean_abs": float(d.mean()) if d.numel() else 0.0,
        "differing": int((a != b).sum()),
        "elements": a.numel(),
    }


def capture_run(
    build: Callable[[], Any], audio, tag: str
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, Any]]:
    wrapper = build()
    model = wrapper.model
    patch_outer_forward(model)
    captured: dict[str, dict[str, torch.Tensor]] = {}
    hooks = []
    modules = dict(model.named_modules())

    def pre(name: str):
        def hook(module, inputs):
            if name in captured:
                return
            value = _tensor_view(inputs[0]) if inputs else None
            if value is not None:
                captured.setdefault(name, {})["input"] = value
        return hook

    def post(name: str):
        def hook(module, inputs, output):
            if name in captured and "output" in captured[name]:
                return
            value = _tensor_view(output)
            if value is not None:
                captured.setdefault(name, {})["output"] = value
        return hook

    for name in MODULES:
        module = modules.get(name)
        if module is None:
            continue
        hooks.append(module.register_forward_pre_hook(pre(name)))
        hooks.append(module.register_forward_hook(post(name)))

    original_generate = model.generate
    first = {"done": False, "tokens": None, "return": None}

    def generate_wrapper(*args, **kwargs):
        if first["done"]:
            return original_generate(*args, **kwargs)
        first["done"] = True
        result = original_generate(*args, **kwargs)
        sequences = getattr(result, "sequences", None)
        if sequences is not None:
            first["tokens"] = sequences.detach().cpu()
        else:
            first["return"] = repr(result)
        return result

    model.generate = generate_wrapper
    try:
        trace = backends.stream_transcribe_portable(
            wrapper,
            audio,
            chunk_size_sec=0.32,
            step_sec=0.32,
            unfixed_token_num=5,
            lsp=LSPState(margin_words=3, truncate_loops=True),
        )
    finally:
        for handle in hooks:
            handle.remove()
        model.generate = original_generate
    return captured, {
        "tag": tag,
        "first_generate_done": first["done"],
        "first_generate_tokens": first["tokens"],
        "trace_text": trace.text,
        "trace_revisions": trace.revisions,
    }


def build_b():
    wrapper, _ = load_ternary_model(
        CHECKPOINT,
        "Qwen/Qwen3-ASR-1.7B",
        policy="decoder_attn_ffn",
        bit_width=1.58,
        group_size=None,
        learnable_scale=True,
        quantize_activations=True,
        device="cuda:0",
    )
    materialize_effective_weights(wrapper.model)
    return wrapper


def build_c():
    wrapper, _report, _manifest = load_packed_model(PACKED, device="cuda:0")
    return wrapper


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="clean", choices=("clean", "other"))
    parser.add_argument("--utterance-index", type=int, default=0)
    parser.add_argument("--tag", default="firstblock")
    args = parser.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    utterances = list(iter_librispeech(args.config, "test", sample_n=50, sample_seed=0))
    utt = utterances[args.utterance_index]
    print(f"utterance {utt.id} duration {utt.duration}s", flush=True)

    b_capture, b_meta = capture_run(build_b, utt.audio, "B")
    torch.cuda.empty_cache()
    c_capture, c_meta = capture_run(build_c, utt.audio, "C")

    comparison: dict[str, Any] = {}
    first_divergence = None
    for name in MODULES:
        for side in ("input", "output"):
            a = b_capture.get(name, {}).get(side)
            b = c_capture.get(name, {}).get(side)
            if a is None or b is None:
                comparison[f"{name}:{side}"] = {"missing": True}
                continue
            st = _stats(a, b)
            comparison[f"{name}:{side}"] = st
            if first_divergence is None and st.get("differing", 0):
                first_divergence = f"{name}:{side}"
    tokens_equal = None
    if b_meta.get("first_generate_tokens") is not None and c_meta.get("first_generate_tokens") is not None:
        tokens_equal = bool(torch.equal(b_meta["first_generate_tokens"], c_meta["first_generate_tokens"]))
    result = {
        "experiment": "base3_bc_hooks_20261030",
        "config": args.config,
        "utterance_id": utt.id,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "first_generate_tokens_equal": tokens_equal,
        "B": {k: v for k, v in b_meta.items() if k != "first_generate_tokens"},
        "C": {k: v for k, v in c_meta.items() if k != "first_generate_tokens"},
        "B_first_generate_tokens": (
            b_meta["first_generate_tokens"].tolist()
            if isinstance(b_meta["first_generate_tokens"], torch.Tensor)
            else None
        ),
        "C_first_generate_tokens": (
            c_meta["first_generate_tokens"].tolist()
            if isinstance(c_meta["first_generate_tokens"], torch.Tensor)
            else None
        ),
        "first_divergence": first_divergence,
        "comparison": comparison,
        "note": "Opt-in first-generate hook diagnostic; not a WER evaluation.",
    }
    stem = f"bc_hooks_{args.config}_{args.utterance_index}_{args.tag}"
    out = OUTDIR / f"{stem}.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    torch.save(
        {
            "B": b_capture,
            "C": c_capture,
            "B_tokens": b_meta["first_generate_tokens"],
            "C_tokens": c_meta["first_generate_tokens"],
        },
        OUTDIR / f"{stem}.pt",
    )
    print(json.dumps({k: result[k] for k in (
        "utterance_id", "gpu", "first_generate_tokens_equal", "first_divergence"
    )}, indent=2))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
