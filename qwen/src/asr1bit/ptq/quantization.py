"""Weight-only affine post-training quantization.

The prototype uses an **asymmetric affine** grid for each selected group:

    q = clamp(round(W / s) + z, 0, 2^b - 1)
    W_hat = (q - z) * s
    s = (max(W) - min(W)) / (2^b - 1)

This is intentionally different from the signed QAT int4 codebook (``-8..7``):
PTQ is free to use the full unsigned code range and a zero point, while the
QAT path stays compatible with the existing symmetric BitLinear scale.  The
distinction is recorded in the method review; it must not be hidden when the
two 4-bit results are compared.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch

Granularity = Literal["per_tensor", "per_channel", "per_group"]


def _grouped(weight: torch.Tensor, granularity: Granularity, group_size: int | None) -> torch.Tensor:
    if weight.ndim != 2:
        raise ValueError("PTQ prototype expects 2-D projection weights")
    if granularity == "per_tensor":
        return weight.reshape(1, -1)
    if granularity == "per_channel":
        return weight.reshape(weight.shape[0], -1)
    if granularity == "per_group":
        if not group_size or group_size <= 0:
            raise ValueError("per_group requires a positive group_size")
        if weight.numel() % group_size:
            raise ValueError("group_size must divide the weight numel")
        return weight.reshape(-1, group_size)
    raise ValueError(f"unknown granularity: {granularity}")


@dataclass(frozen=True)
class QuantizedWeight:
    codes: torch.Tensor
    scale: torch.Tensor
    zero_point: torch.Tensor
    bits: int
    granularity: Granularity
    group_size: int | None
    shape: tuple[int, ...]
    groups: int

    @property
    def dequantized(self) -> torch.Tensor:
        values = (self.codes.to(self.scale.dtype) - self.zero_point) * self.scale
        return values.reshape(self.shape)

    @property
    def levels(self) -> int:
        return 1 << self.bits

    @property
    def code_utilization(self) -> int:
        return int(torch.unique(self.codes).numel())

    @property
    def packed_weight_bytes(self) -> int:
        return math.ceil(self.codes.numel() * self.bits / 8)

    @property
    def metadata_bytes(self) -> int:
        # fp16 scale + fp16 zero point per group
        return 4 * self.groups

    @property
    def packed_bytes(self) -> int:
        return self.packed_weight_bytes + self.metadata_bytes

def quantize_weight(
    weight: torch.Tensor,
    bits: int,
    *,
    granularity: Granularity = "per_channel",
    group_size: int | None = None,
) -> tuple[QuantizedWeight, torch.Tensor]:
    """Quantize a 2-D weight and return ``(record, dequantized)``.

    The quantity of record contains the actual unsigned codes, scale and zero
    point.  The returned dequantized tensor is the weight that a PTQ inference
    path would use; this prototype never feeds it to the ASR model.
    """
    if bits not in (2, 3, 4, 8):
        raise ValueError("supported PTQ bit widths are 2, 3, 4, 8")
    grouped = _grouped(weight, granularity, group_size)
    qmax = (1 << bits) - 1
    minimum = grouped.amin(dim=1, keepdim=True)
    maximum = grouped.amax(dim=1, keepdim=True)
    span = maximum - minimum
    scale = torch.where(
        span > 0,
        span / float(qmax),
        (maximum.abs() / float(qmax)).clamp(min=1e-8),
    )
    safe = scale.clamp(min=1e-12)
    zero_point = torch.clamp(torch.round(-minimum / safe), 0, qmax)
    codes = torch.clamp(
        torch.round(grouped / safe) + zero_point,
        0,
        qmax,
    ).to(torch.uint8)
    dequantized = ((codes.to(weight.dtype) - zero_point) * scale).reshape(weight.shape)
    record = QuantizedWeight(
        codes=codes.reshape(weight.shape),
        scale=scale,
        zero_point=zero_point,
        bits=bits,
        granularity=granularity,
        group_size=group_size,
        shape=tuple(weight.shape),
        groups=int(grouped.shape[0]),
    )
    return record, dequantized


def pack_codes(codes: torch.Tensor, bits: int) -> bytes:
    """Materialise a little-endian bit-packed code stream.

    This is an actual serialization used for byte accounting and tests; it is
    not a GPU kernel.  Four-bit codes therefore occupy exactly two per byte,
    and three-bit codes cross byte boundaries as needed.
    """
    if bits <= 0 or bits > 8:
        raise ValueError("bits must be in 1..8")
    limit = (1 << bits) - 1
    flat = codes.reshape(-1).to(torch.int64).tolist()
    if any(code < 0 or code > limit for code in flat):
        raise ValueError("code outside the declared bit width")
    out = bytearray()
    accumulator = 0
    nbits = 0
    for code in flat:
        accumulator |= int(code) << nbits
        nbits += bits
        while nbits >= 8:
            out.append(accumulator & 0xFF)
            accumulator >>= 8
            nbits -= 8
    if nbits:
        out.append(accumulator & 0xFF)
    return bytes(out)


def unpack_codes(payload: bytes, bits: int, count: int) -> torch.Tensor:
    """Inverse of :func:`pack_codes` for tests and diagnostics."""
    limit = (1 << bits) - 1
    values: list[int] = []
    accumulator = 0
    nbits = 0
    for byte in payload:
        accumulator |= int(byte) << nbits
        nbits += 8
        while nbits >= bits and len(values) < count:
            values.append(accumulator & limit)
            accumulator >>= bits
            nbits -= bits
    if len(values) != count:
        raise ValueError(f"unpacked {len(values)} codes, expected {count}")
    return torch.tensor(values, dtype=torch.uint8)


def relative_error(original: torch.Tensor, dequantized: torch.Tensor) -> float:
    """Relative Frobenius error; a weight-space diagnostic only."""
    denominator = float(original.float().norm())
    if denominator == 0.0:
        return float((dequantized.float() - original.float()).norm())
    return float((dequantized.float() - original.float()).norm()) / denominator
