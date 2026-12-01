"""Progressive quantization-aware training loop (Stage 1, T1.4).

Alpha ramp 0 -> 1 blends full-precision weights toward fully quantized weights,
with fp32 shadow weights + STE (see :class:`~asr1bit.bitlinear.BitLinear`).

Heavy integrations (bitsandbytes 8-bit Adam, peft LoRA) are imported lazily so
the helper logic is unit-testable without them.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from asr1bit.bitlinear import BitLinear
from asr1bit.quant import quantize_int4


def reinitialize_int4_scales(model: nn.Module) -> int:
    """Recompute int4 step sizes from the loaded weights.

    ``load_checkpoint`` restores every trainable tensor, including the
    ternary-trained ``weight_scale``.  That scale is a mean-|W| step, not an
    int4 step.  For an int4 candidate we must reinitialize the step from the
    actual loaded weights (``max|W|/8`` per tensor/group) before training;
    otherwise the pilot silently tests the wrong codebook range.
    """
    count = 0
    for module in model.modules():
        if (
            isinstance(module, BitLinear)
            and module.bit_width in (4.0, "4bit", "int4")
            and module.learnable_scale
        ):
            module._init_weight_scale()
            count += 1
    return count


def int4_code_stats(model: nn.Module) -> dict[str, float | int]:
    """Count actual int4 code utilization for every int4 BitLinear.

    A 16-level codebook is necessary but not sufficient: a tensor may use only
    a subset.  This reports the observed range so the pilot cannot claim "16
    levels" from the format alone.
    """
    counts: list[int] = []
    for module in model.modules():
        if not isinstance(module, BitLinear) or module.bit_width not in (4.0, "4bit", "int4"):
            continue
        gamma = module.gamma().detach() if module.learnable_scale else None
        q, _scale = quantize_int4(module.weight, module.group_size, gamma=gamma)
        counts.append(int(torch.unique(q).numel()))
    if not counts:
        return {}
    return {
        "layers": len(counts),
        "levels": 16,
        "unique_min": min(counts),
        "unique_mean": sum(counts) / len(counts),
        "unique_max": max(counts),
    }


def progressive_alpha(
    step: int, total_steps: int, start: float = 0.0, end: float = 1.0
) -> float:
    """Linear alpha ramp from ``start`` to ``end`` over ``total_steps``."""
    if total_steps <= 0:
        return float(end)
    fraction = min(max(step, 0), total_steps) / total_steps
    return float(start + (end - start) * fraction)


def resolve_quantization_delay(
    steps: int, fraction: float, absolute_steps: int | None
) -> int:
    """Resolve the fp-only delay; an absolute value is exact by design.

    The baseline 2% recipe is 40 steps at 2 000 total steps.  A 100-step pilot
    using 2% would get only one fp step, which confounds stability with the
    delay.  Pass ``absolute_steps=40`` for the pilot.
    """
    if absolute_steps is not None:
        if absolute_steps < 0:
            raise ValueError("absolute quantization delay must be >= 0")
        return int(absolute_steps)
    return max(1, int(steps * fraction))


def validate_quant_scales(model: nn.Module) -> None:
    """Raise if any learnable quantization scale is non-finite or non-positive."""
    for module in model.modules():
        if isinstance(module, BitLinear) and module.learnable_scale:
            raw = module.weight_scale.detach()
            gamma = module.gamma().detach()
            if not torch.isfinite(raw).all():
                raise FloatingPointError("invalid quantization log-scale (non-finite parameter)")
            if not torch.isfinite(gamma).all() or not torch.all(gamma > 0):
                raise FloatingPointError("invalid effective quantization scale (non-finite or <= 0)")


def quantization_delay_alpha(step: int, delay_steps: int) -> float:
    """Quantization delay: pure fp (alpha=0) for ``delay_steps``, then alpha=1.

    Safer than the blended ramp: with an identity-STE, blending in the forward
    pass does not match the gradient and is a confirmed corruption trigger
    (see docs/LAB_NOTES.md). Delaying avoids any intermediate blend.
    """
    return 0.0 if step < delay_steps else 1.0


def set_qat_alpha(model: nn.Module, alpha: float) -> int:
    """Set the progressive alpha on every :class:`BitLinear`; returns the count."""
    count = 0
    for module in model.modules():
        if isinstance(module, BitLinear):
            module.alpha = float(alpha)
            count += 1
    return count


def set_activation_quant(model: nn.Module, enabled: bool) -> int:
    """Enable/disable INT8 activation quantization on all BitLinear layers."""
    count = 0
    for module in model.modules():
        if isinstance(module, BitLinear):
            module.quantize_activations = bool(enabled)
            count += 1
    return count


def scale_stats(model: nn.Module) -> dict[str, float]:
    """Min/mean/max of the effective learnable gamma (empty when disabled)."""
    gammas = [
        module.gamma().detach()
        for module in model.modules()
        if isinstance(module, BitLinear) and module.weight_scale is not None
    ]
    if not gammas:
        return {}
    flat = torch.cat([gamma.reshape(-1) for gamma in gammas])
    return {
        "gamma_min": float(flat.min()),
        "gamma_mean": float(flat.mean()),
        "gamma_max": float(flat.max()),
    }




def freeze_non_bitlinear(model: nn.Module) -> int:
    """Freeze every parameter except BitLinear shadow weights (QAT-only).

    Used when LoRA is unavailable so a QAT run updates only the quantized
    projections instead of the whole model (which diverges). Learnable scales
    (``weight_scale``) are kept trainable as well. Returns the number of
    trainable parameters remaining.
    """
    for param in model.parameters():
        param.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, BitLinear):
            for param in (module.weight, module.bias, module.weight_scale):
                if param is not None:
                    param.requires_grad_(True)
    return trainable_parameter_count(model)


def build_optimizer(
    model: nn.Module,
    lr: float = 1e-4,
    weight_decay: float = 0.0,
    use_8bit: bool = True,
) -> torch.optim.Optimizer:
    """Optimizer over trainable params (8-bit Adam when available)."""
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("model has no trainable parameters")
    if use_8bit:
        try:
            import bitsandbytes as bnb

            return bnb.optim.Adam8bit(params, lr=lr, weight_decay=weight_decay)
        except Exception as exc:  # noqa: BLE001 - fall back to AdamW
            warnings.warn(f"bitsandbytes unavailable ({exc}); using AdamW", stacklevel=2)
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def make_sft_labels(
    input_ids: torch.Tensor,
    prefix_lens: Sequence[int],
    pad_token_id: int | None = None,
) -> torch.Tensor:
    """Mask the prompt (audio + ``language ...<asr_text>`` prefix) out of labels.

    Labels are ``1`` (i.e. not ``-100``) only over the transcription tokens,
    matching Qwen's official ``finetuning/qwen3_asr_sft.py`` convention.
    """
    labels = input_ids.clone()
    for i, prefix_len in enumerate(prefix_lens):
        labels[i, : int(prefix_len)] = -100
    if pad_token_id is not None:
        labels[labels == pad_token_id] = -100
    return labels


def grad_norms(model: nn.Module) -> dict[str, float]:
    """Per-parameter gradient L2 norms (only params that have a gradient)."""
    norms: dict[str, float] = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            norms[name] = float(param.grad.detach().norm())
    return norms


def check_finite_grads(model: nn.Module) -> None:
    """Raise ``FloatingPointError`` if any gradient is non-finite."""
    for name, param in model.named_parameters():
        if param.grad is not None and not torch.isfinite(param.grad).all():
            raise FloatingPointError(f"non-finite gradient in parameter: {name}")


def train_step(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    max_grad_norm: float = 1.0,
) -> float:
    """One optimization step; returns the loss value."""
    optimizer.zero_grad()
    logits = model(inputs)
    loss = F.cross_entropy(logits, labels)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    return float(loss.detach())


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 2.0,
) -> torch.Tensor:
    """KL distillation over the label positions (shifted like causal LM loss).

    Both logits are ``(batch, seq, vocab)``. Only positions with a real label
    (``labels != -100``) contribute, so the loss focuses on the transcription
    rather than the prompt. Returns ``T^2 * KL(teacher || student)``.
    """
    student = student_logits[:, :-1]
    teacher = teacher_logits[:, :-1]
    target = labels[:, 1:]
    mask = target != -100
    if not mask.any():
        return student_logits.sum() * 0.0
    student_flat = student[mask]
    teacher_flat = teacher[mask]
    return (
        F.kl_div(
            F.log_softmax(student_flat / temperature, dim=-1),
            F.softmax(teacher_flat / temperature, dim=-1),
            reduction="batchmean",
        )
        * (temperature ** 2)
    )




def trainable_parameter_count(model: nn.Module) -> int:
    """Total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def state_dict_size_mb(state: dict[str, Any]) -> float:
    """Approximate size of a state dict in MB."""
    total = 0
    for value in state.values():
        if isinstance(value, torch.Tensor):
            total += value.numel() * value.element_size()
    return total / 1e6
