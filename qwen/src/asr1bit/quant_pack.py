"""Bit-exact packing helpers for quantized decoder projections.

The checkpoint written by QAT stores fp32 shadow weights; the deployed
representation is a packed code stream plus one scale per tensor (or group).
These helpers are deliberately small and dependency-free so the reported
storage is measured from actual serialized bytes, not inferred from a nominal
bit width.

Ternary: codes ``{-1, 0, +1}`` -> ``{0,1,2}`` in 2-bit slots, four per byte.
Base-3: five trits per byte (1.6 bits/trit); the production checkpoint loader
uses learned scales, while the historical size helper here uses ``mean|W|``.
Int4:    codes ``{-8, ..., +7}`` -> ``{0, ..., 15}`` in two 4-bit nibbles per
         byte.  The codebook is exactly 16 levels; ``unique_codes`` reports how
         many levels the actual tensor uses.
"""

from __future__ import annotations

import math

import torch

from asr1bit.packed.base3 import (
    pack_ternary_codes as pack_ternary_codes_base3,
)
from asr1bit.packed.base3 import (
    unpack_ternary_codes as unpack_ternary_codes_base3,
)

INT4_LEVELS = 16
INT4_CODE_MIN = 0
INT4_CODE_MAX = 15


def pack_ternary_codes(weight: torch.Tensor) -> torch.Tensor:
    """Pack a ternary matrix into 2-bit slots and return the byte tensor.

    The scale is the per-tensor ``mean|W|`` used by the existing ternary
    measure.  Four ``q+1`` codes share one byte.
    """
    flat = weight.reshape(-1)
    scale = flat.abs().mean().clamp(min=1e-12)
    q = torch.clamp(torch.round(flat / scale), -1, 1).to(torch.int64) + 1
    if q.numel() % 4:
        q = torch.cat([q, torch.zeros(4 - q.numel() % 4, dtype=torch.int64)])
    return (
        q[0::4] | (q[1::4] << 2) | (q[2::4] << 4) | (q[3::4] << 6)
    ).to(torch.uint8)


def pack_ternary_2bit(weight: torch.Tensor) -> int:
    """Byte count of the ternary 2-bit serialization (materialised)."""
    return int(pack_ternary_codes(weight).numel())


def pack_ternary_base3(weight: torch.Tensor) -> torch.Tensor:
    """Pack mean-scaled ternary codes as five base-3 trits per byte.

    This is the **historical size-measurement helper**; it derives codes using
    ``mean|W|``.  The deployed loader must use the checkpoint's learned
    ``weight_scale`` instead (about 0.5% of codes differ).  The byte count is
    identical for both choices.
    """
    flat = weight.reshape(-1)
    scale = flat.abs().mean().clamp(min=1e-12)
    q = torch.clamp(torch.round(flat / scale), -1, 1).to(torch.int8)
    payload, _padding = pack_ternary_codes_base3(q)
    return torch.frombuffer(bytearray(payload), dtype=torch.uint8)


def unpack_ternary_base3(packed: torch.Tensor, count: int) -> torch.Tensor:
    """Strictly unpack ``count`` ternary digits (0/1/2) from base-3 bytes."""
    if not isinstance(packed, torch.Tensor) or packed.ndim != 1:
        raise ValueError("packed must be a one-dimensional torch.Tensor")
    payload = packed.detach().cpu().to(torch.uint8).numpy().tobytes()
    return (unpack_ternary_codes_base3(payload, count).to(torch.int16) + 1).to(torch.uint8)


def pack_ternary_base3_bytes(weight: torch.Tensor) -> int:
    return int(pack_ternary_base3(weight).numel())


def int4_codes(
    weight: torch.Tensor, gamma: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Quantize to signed int4 and return ``(codes+8, gamma, unique_count)``.

    By default ``gamma = 2*mean|W|/sqrt(7)``, the LSQ initialization chosen by
    the scale audit (max/8 was outlier-dominated).  A caller may pass an explicit
    step size.  The codebook is ``{-8..7}``; adding 8 yields the unsigned nibble
    ``0..15``.
    """
    flat = weight.reshape(-1)
    if gamma is None:
        gamma = (2.0 * flat.abs().mean() / (7.0 ** 0.5)).clamp(min=1e-12)
    else:
        gamma = gamma.detach().reshape(()).clamp(min=1e-12)
    q = torch.clamp(torch.round(flat / gamma), -8, 7).to(torch.int64)
    codes = (q + 8).to(torch.uint8)
    unique = int(torch.unique(codes).numel())
    return codes, gamma, unique


def pack_int4_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack unsigned 4-bit codes, two nibbles per byte (low nibble first)."""
    if codes.numel() % 2:
        codes = torch.cat([codes, torch.zeros(1, dtype=torch.uint8)])
    if int(codes.max()) > INT4_CODE_MAX or int(codes.min()) < INT4_CODE_MIN:
        raise ValueError("int4 codes must be in [0, 15]")
    return (codes[0::2] | (codes[1::2] << 4)).to(torch.uint8)


def unpack_int4_codes(packed: torch.Tensor, count: int) -> torch.Tensor:
    """Unpack ``packed`` bytes into the first ``count`` unsigned 4-bit codes."""
    bytes_ = packed.to(torch.int64)
    codes = torch.empty(bytes_.numel() * 2, dtype=torch.uint8)
    codes[0::2] = (bytes_ & 0x0F).to(torch.uint8)
    codes[1::2] = ((bytes_ >> 4) & 0x0F).to(torch.uint8)
    return codes[:count]


def pack_int4_4bit(
    weight: torch.Tensor, gamma: torch.Tensor | None = None
) -> tuple[int, int, float]:
    """Return ``(packed_bytes, unique_codes, gamma)`` for a real tensor."""
    codes, gamma, unique = int4_codes(weight, gamma=gamma)
    packed = pack_int4_codes(codes)
    expected = math.ceil(codes.numel() / 2)
    if int(packed.numel()) != expected:
        raise AssertionError("int4 packing byte count is not ceil(numel/2)")
    return int(packed.numel()), unique, float(gamma)


def packed_weight_bytes(weight: torch.Tensor, bit_width: float) -> int:
    """Actual packed weight bytes for the supported formats."""
    if bit_width == 4.0:
        return pack_int4_4bit(weight)[0]
    if bit_width == 1.58:
        return pack_ternary_2bit(weight)
    raise ValueError(f"unsupported packed bit width: {bit_width}")
