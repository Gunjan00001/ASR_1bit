"""Thin model-construction adapters for packing and loading parity checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from asr1bit.qwen import backends
from asr1bit.replace import apply_layer_policy
from asr1bit.train.checkpoints import load_checkpoint

from .checkpoint import PackedCheckpoint
from .loader import LoadReport, apply_packed_to_model


def load_ternary_model(
    checkpoint: str | Path,
    model_name: str,
    *,
    policy: str = "decoder_attn_ffn",
    bit_width: float = 1.58,
    group_size: int | None = None,
    learnable_scale: bool = True,
    quantize_activations: bool = True,
    device: str = "cpu",
    max_new_tokens: int = 32,
):
    """Build the QAT model and restore its 196 shadows/scales."""
    wrapper = backends.load_model(
        model_name,
        backend="transformers",
        dtype=torch.float32,
        device=device,
        max_new_tokens=max_new_tokens,
    )
    model = wrapper.model
    apply_layer_policy(
        model,
        policy,
        bit_width=bit_width,
        group_size=group_size,
        learnable_scale=learnable_scale,
        quantize_activations=quantize_activations,
    )
    step = load_checkpoint(checkpoint, model)
    model.eval()
    return wrapper, step


def load_packed_model(
    packed_path: str | Path,
    *,
    device: str = "cpu",
    model_name: str | None = None,
    max_new_tokens: int = 32,
):
    """Build the same architecture and load fixed base-3 codes/scales."""
    with PackedCheckpoint(packed_path) as packed:
        manifest: dict[str, Any] = packed.manifest
        model_meta = manifest["model"]
        name = model_name or model_meta["name"]
        group_size = model_meta.get("group_size")
        wrapper = backends.load_model(
            name,
            backend="transformers",
            dtype=torch.float32,
            device=device,
            max_new_tokens=max_new_tokens,
        )
        model = wrapper.model
        apply_layer_policy(
            model,
            model_meta.get("policy") or "decoder_attn_ffn",
            bit_width=float(model_meta["bit_width"]),
            group_size=group_size,
            learnable_scale=bool(model_meta["learnable_scale"]),
            quantize_activations=bool(model_meta.get("quantize_activations", True)),
        )
        report: LoadReport = apply_packed_to_model(packed, model)
        model.eval()
        return wrapper, report, manifest
