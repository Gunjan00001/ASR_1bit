"""Weight quantizers for 1-bit / ternary linear layers (Stage 1, T1.1).

Locked interfaces::

    quantize_binary(weight, group_size=None)            -> (qW, scale)
    quantize_ternary(weight, group_size=None, gamma=None) -> (qW, scale)
    dequantize_weights(qW, scale, group_size=None)      -> weight

Binary:  ``q = sign(W - mean(W))``, ``scale = mean|W|`` (sign(>=0) -> +1).
Ternary: ``q = RoundClip(W / gamma, -1, 1)``, ``gamma = mean|W|`` (or a
caller-supplied ``gamma`` so :class:`~asr1bit.bitlinear.BitLinear` can use a
learnable per-tensor/per-group scale).

Group-wise scaling (Bonsai-style) reduces along the last dimension in blocks of
``group_size``; ``scale`` then has shape ``(num_groups, 1)`` and broadcasts when
the weight is viewed as ``(-1, group_size)``. ``group_size=None`` is per-tensor.
"""

from __future__ import annotations

import torch

CANONICAL_SCALE_MIN = 1e-8
CANONICAL_SCALE_MAX = 1.0


def _group_view(weight: torch.Tensor, group_size: int | None) -> tuple[torch.Tensor, int]:
    if group_size is None:
        return weight.reshape(1, -1), weight.numel()
    if weight.shape[-1] % group_size != 0:
        raise ValueError(
            f"group_size {group_size} must divide last dim {weight.shape[-1]}"
        )
    return weight.reshape(-1, group_size), group_size


def quantize_binary(
    weight: torch.Tensor, group_size: int | None = None, stochastic: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``weight`` to ``{-1, +1}`` with a centered-sign rule.

    Args:
        weight: Weight matrix, any shape.
        group_size: Optional block size along the last dimension.
        stochastic: When true, round *unbiasedly* instead of by the sign: draw
            ``+1`` with probability ``clamp(0.5 + centered/(2*scale), 0, 1)``,
            so ``E[q] = centered/scale`` for ``|centered| <= scale``. Intended
            for QAT training only (see :class:`~asr1bit.bitlinear.BitLinear`).

    Returns the quantized weights (same shape as ``weight``) and the scale
    (scalar for per-tensor, ``(num_groups, 1)`` for group-wise).
    """
    original_shape = weight.shape
    grouped, _ = _group_view(weight, group_size)
    mean = grouped.mean(dim=1, keepdim=True)
    centered = grouped - mean
    scale = grouped.abs().mean(dim=1, keepdim=True).to(weight.dtype)
    if stochastic:
        probability = torch.where(
            scale > 0,
            0.5 + centered / (2 * scale.clamp(min=torch.finfo(weight.dtype).tiny)),
            torch.full_like(centered, 0.5),
        ).clamp(0.0, 1.0)
        q = torch.where(torch.rand_like(centered) < probability, 1.0, -1.0).to(weight.dtype)
    else:
        q = torch.where(centered >= 0, 1.0, -1.0).to(weight.dtype)
    if group_size is None:
        return q.reshape(original_shape), scale.reshape(())
    return q.reshape(original_shape), scale


def quantize_2bit(
    weight: torch.Tensor, group_size: int | None = None, gamma: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``weight`` to four levels ``{-3, -1, +1, +3}`` times a scale.

    The candidate rule, not a claim of optimality: threshold at 2x the mean
    magnitude in each group, so ``|W| < 2*scale -> +-1`` and above -> ``+-3``.
    Returns unit levels and the scale, matching the ternary contract so
    :func:`dequantize_weights` and :class:`~asr1bit.bitlinear.BitLinear` need no
    special case.
    """
    grouped, _ = _group_view(weight, group_size)
    if gamma is None:
        scale = grouped.abs().mean(dim=1, keepdim=True).to(weight.dtype)
    else:
        scale = gamma.to(weight.dtype)
        if scale.numel() not in (1, grouped.shape[0]):
            raise ValueError(
                f"gamma has {scale.numel()} scales but weight has {grouped.shape[0]} groups"
            )
        if scale.numel() == 1 and grouped.shape[0] > 1:
            scale = scale.reshape(1, 1)
    safe = scale.clamp(min=torch.finfo(weight.dtype).tiny)
    ratio = grouped.abs() / safe
    magnitude = torch.where(ratio >= 2.0, 3.0, 1.0)
    q = torch.sign(grouped) * magnitude
    q = torch.where(grouped == 0, torch.ones_like(q), q)
    if group_size is None:
        return q.reshape(weight.shape), scale.reshape(())
    return q.reshape(weight.shape), scale


INT4_QMIN = -8
INT4_QMAX = 7
INT4_LEVELS = INT4_QMAX - INT4_QMIN + 1  # 16 representable signed 4-bit values


def quantize_int4(
    weight: torch.Tensor,
    group_size: int | None = None,
    gamma: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``weight`` to a signed 4-bit grid ``{-8, ..., +7}``.

    This is a *uniform symmetric* int4 representation: the integer codes are
    ``-8..7`` (exactly 16 levels), and the dequantized value is ``q * gamma``.
    The step size ``gamma`` is either supplied by a learnable scale (the same
    contract as the ternary quantizer) or initialised LSQ-style to
    ``2*mean|W| / sqrt(7)`` per tensor/group.  The max-based alternative is
    outlier-dominated on the ternary-trained weights (see the scale audit); the
    candidate uses the LSQ initialization.  The codebook remains ``-8..+7``;
    values outside the range clip.  The scale is detached for the rounding grid
    in the learnable path; the caller keeps the gradient to its own scale
    parameter.

    Returns ``(q, scale)`` with ``q`` in ``{-8, ..., +7}`` and ``scale`` shaped
    like the ternary contract (scalar for per-tensor, ``(groups, 1)`` grouped).
    """
    original_shape = weight.shape
    grouped, _ = _group_view(weight, group_size)
    if gamma is None:
        # LSQ-style initialization for signed int4: 2*mean|W| / sqrt(Qp),
        # Qp=7.  The per-tensor max/8 alternative is outlier-dominated on
        # these ternary-trained weights (audit: 0.623 relative error versus
        # 0.173 for this init); it is not used for the candidate.
        gamma_eff = (
            2.0 * grouped.abs().mean(dim=1, keepdim=True) / (7.0 ** 0.5)
        ).to(weight.dtype)
    else:
        gamma_eff = gamma.to(device=grouped.device, dtype=weight.dtype).reshape(-1, 1)
        if gamma_eff.shape[0] != grouped.shape[0]:
            raise ValueError(
                f"gamma has {gamma_eff.shape[0]} scales but weight has {grouped.shape[0]} groups"
            )
    safe = gamma_eff.clamp(min=torch.finfo(weight.dtype).tiny)
    q = torch.clamp(torch.round(grouped / safe), INT4_QMIN, INT4_QMAX).to(weight.dtype)
    q = torch.where(gamma_eff == 0, torch.zeros_like(q), q)
    if group_size is None:
        return q.reshape(original_shape), gamma_eff.reshape(())
    return q.reshape(original_shape), gamma_eff


def quantize_4bit(
    weight: torch.Tensor,
    group_size: int | None = None,
    gamma: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Alias with the spelling used by the experiment configuration."""
    return quantize_int4(weight, group_size=group_size, gamma=gamma)


def quantize_ternary(
    weight: torch.Tensor,
    group_size: int | None = None,
    gamma: torch.Tensor | None = None,
    stochastic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``weight`` to ``{-1, 0, +1}`` via RoundClip.

    Args:
        weight: Weight matrix, any shape.
        group_size: Optional block size along the last dimension.
        gamma: Optional rounding scale (scalar or ``(num_groups, 1)``). When
            omitted the observed ``mean|W|`` per tensor/group is used. A
            learnable scale passes ``gamma.detach()`` here for the rounding
            grid while keeping the parameter as the dequantization gain.
        stochastic: When true, replace ``round`` with unbiased stochastic
            rounding (floor + Bernoulli on the fractional part, then clip), so
            ``E[q] = W/gamma`` for ``|W/gamma| <= 1``. Intended for QAT
            training only (see :class:`~asr1bit.bitlinear.BitLinear`).

    Returns:
        ``(q, scale)`` where ``q`` holds the ``{-1, 0, +1}`` values and
        ``scale`` is the gamma actually used.
    """
    original_shape = weight.shape
    grouped, _ = _group_view(weight, group_size)
    if gamma is None:
        gamma_eff = grouped.abs().mean(dim=1, keepdim=True).to(weight.dtype)
    else:
        gamma_eff = gamma.to(device=grouped.device, dtype=weight.dtype).reshape(-1, 1)
        if gamma_eff.shape[0] != grouped.shape[0]:
            raise ValueError(
                f"gamma has {gamma_eff.shape[0]} scales but weight has {grouped.shape[0]} groups"
            )
    scaled = grouped / gamma_eff.clamp(min=torch.finfo(weight.dtype).tiny)
    if stochastic:
        floor = torch.floor(scaled)
        fraction = scaled - floor
        q = floor + (torch.rand_like(scaled) < fraction).to(weight.dtype)
        q = torch.clamp(q, -1.0, 1.0)
    else:
        q = torch.clamp(torch.round(scaled), -1.0, 1.0)
    q = torch.where(gamma_eff == 0, torch.zeros_like(q), q).to(weight.dtype)
    if group_size is None:
        return q.reshape(original_shape), gamma_eff.reshape(())
    return q.reshape(original_shape), gamma_eff


def canonical_ternary_scale(
    log_scale: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Evaluate the stored log-scale deterministically as ``gamma``.

    The checkpoint stores ``weight_scale = log(gamma)`` in FP32, not ``gamma``
    itself.  Evaluating ``exp`` in FP32 on different devices can differ by one
    ULP, which moves a weight across the ``|W/gamma| = 0.5`` decision boundary.
    This helper evaluates ``exp`` in FP64 on the CPU, clamps to the same
    ``[1e-8, 1.0]`` range used by :meth:`BitLinear.gamma`, and rounds once to
    ``dtype`` (normally FP32).  The result is therefore identical on every
    device and every run.

    This is a deployment helper.  The training forward keeps the faster FP32
    ``BitLinear.gamma`` path and is not affected.
    """
    if not isinstance(log_scale, torch.Tensor):
        log_scale = torch.as_tensor(log_scale)
    if log_scale.numel() == 0:
        raise ValueError("log_scale must contain at least one value")
    values = log_scale.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(values).all():
        raise ValueError("log_scale must be finite")
    # The bounds are interpreted in the target dtype, matching
    # ``BitLinear.gamma()`` (whose FP32 ``1e-8`` literal is not the FP64
    # literal).  This keeps clamped scales bit-identical to the old path.
    lower = float(torch.tensor(CANONICAL_SCALE_MIN, dtype=dtype))
    upper = float(torch.tensor(CANONICAL_SCALE_MAX, dtype=dtype))
    gamma = torch.exp(values).clamp(min=lower, max=upper)
    gamma = gamma.to(dtype=dtype)
    if device is not None:
        gamma = gamma.to(device=device)
    return gamma


def round_half_to_even(values: torch.Tensor) -> torch.Tensor:
    """Round to the nearest integer with exact ties going to the even integer.

    This is the explicit definition of ``torch.round``'s semantics.  It is
    written out so the quantizer's boundary behavior does not depend on a
    backend's implementation of ``round``.  Exact ties occur at fractional
    parts of exactly ``0.5``; a tie increments the floor only when the floor is
    odd.
    """
    if not values.is_floating_point():
        raise TypeError("round_half_to_even expects a floating-point tensor")
    floor = torch.floor(values)
    fraction = values - floor
    increment = (fraction > 0.5) | (
        (fraction == 0.5) & (torch.remainder(floor, 2) != 0)
    )
    return floor + increment.to(values.dtype)


def canonical_ternary_codes(
    weight: torch.Tensor,
    log_scale: torch.Tensor,
    group_size: int | None = None,
) -> torch.Tensor:
    """Return the canonical deployed ternary codes ``{-1, 0, +1}``.

    Canonical evaluation, in order:

    1. ``gamma = clamp(exp_fp64(log_scale), 1e-8, 1.0)``, rounded once to FP32.
    2. ``ratio = fp64(weight) / fp64(gamma)``, with the same per-tensor or
       per-group broadcasting as :func:`quantize_ternary`.
    3. Nearest integer, exact ties to the even integer
       (:func:`round_half_to_even`).
    4. Clamp to ``[-1, 1]`` and return ``int8`` codes on ``weight.device``.

    The decisions are made on the CPU in FP64, so CPU materialization, GPU
    materialization, and Base-3 packing all produce the same code stream.  The
    mathematical definition ``RoundClip(W / gamma)`` is unchanged; only its
    floating-point evaluation is made deterministic.  This function is for
    deployment/materialization/packing, not for the stochastic training
    forward.
    """
    if not isinstance(weight, torch.Tensor):
        raise TypeError("weight must be a torch.Tensor")
    if not weight.is_floating_point():
        raise TypeError("weight must be a floating-point tensor")
    if not isinstance(log_scale, torch.Tensor):
        log_scale = torch.as_tensor(log_scale)

    weight64 = weight.detach().to(device="cpu", dtype=torch.float64)
    gamma = canonical_ternary_scale(log_scale, dtype=torch.float32, device="cpu")
    gamma64 = gamma.to(torch.float64).reshape(-1, 1)

    if group_size is None:
        grouped = weight64.reshape(1, -1)
    else:
        if weight.shape[-1] % group_size != 0:
            raise ValueError(
                f"group_size {group_size} must divide last dim {weight.shape[-1]}"
            )
        grouped = weight64.reshape(-1, group_size)

    if gamma64.shape[0] != grouped.shape[0]:
        raise ValueError(
            f"log_scale has {gamma64.shape[0]} scales but weight has "
            f"{grouped.shape[0]} groups"
        )

    ratio = grouped / gamma64
    codes = torch.clamp(round_half_to_even(ratio), -1.0, 1.0).to(torch.int8)
    return codes.reshape(weight.shape).to(device=weight.device)


def dequantize_weights(
    qw: torch.Tensor, scale: torch.Tensor, group_size: int | None = None
) -> torch.Tensor:
    """Reconstruct fp weights from quantized values and scale."""
    if group_size is None:
        return qw * scale
    return (qw.reshape(-1, group_size) * scale).reshape(qw.shape)
