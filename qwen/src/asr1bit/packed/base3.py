"""Bit-exact base-3 trit codec.

Format (version 1)
------------------
* A ternary code is one of ``{-1, 0, +1}``.  It maps deterministically to a
  digit in ``{0, 1, 2}``: ``-1 -> 0``, ``0 -> 1``, ``+1 -> 2``.
* Five digits are stored in one byte.  The first digit is the least
  significant base-3 digit: ``byte = d0 + 3*d1 + 9*d2 + 27*d3 + 81*d4``.
  Consequently the largest legal byte is ``3**5 - 1 = 242``; 243..255 are
  malformed and are rejected (they cannot represent five trits).
* Tensors are flattened in row-major order.  If the element count is not a
  multiple of five, trailing digit ``0`` values are added to fill the last
  byte.  The manifest stores the real count, and the decoder verifies that all
  padding digits are zero.
* There is no multi-byte endianness: each byte is a complete five-trit tuple.
  The raw tensor bytes for non-ternary tensors are little-endian host bytes
  (this repository runs on little-endian x86); the packed codec itself is
  byte-order-free.

This module does not quantize.  The caller supplies the already-quantized
``{-1,0,+1}`` codes produced with the model's learned scale; this is deliberate
so the historical mean-scale packing cannot silently change the model.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch

PACKED_TRITS = 5
MAX_BYTE = 3**PACKED_TRITS - 1
TRIT_TO_DIGIT = {-1: 0, 0: 1, 1: 2}
DIGIT_TO_TRIT = {0: -1, 1: 0, 2: 1}
_FACTORS = (1, 3, 9, 27, 81)


def _build_digit_table() -> np.ndarray:
    """Byte -> five base-3 digits (least significant first).

    Rows 243..255 are unreachable legal encodings; they are filled with 255
    as a sentinel and rejected before lookup.
    """
    table = np.empty((256, PACKED_TRITS), dtype=np.uint8)
    for byte in range(MAX_BYTE + 1):
        value = byte
        for index in range(PACKED_TRITS):
            table[byte, index] = value % 3
            value //= 3
    table[MAX_BYTE + 1 :] = 255
    return table


_DIGIT_TABLE = _build_digit_table()


def _as_flat_codes(codes: torch.Tensor) -> torch.Tensor:
    if not isinstance(codes, torch.Tensor):
        raise TypeError("codes must be a torch.Tensor")
    if codes.numel() and not torch.all((codes == -1) | (codes == 0) | (codes == 1)):
        raise ValueError("ternary codes must be exactly -1, 0, or 1")
    return codes.detach().reshape(-1).to(torch.int64)


def pack_ternary_digits(digits: torch.Tensor) -> tuple[bytes, int]:
    """Pack digits ``0..2`` into bytes; return ``(payload, padding_trits)``.

    ``padding_trits`` is the number of zero digits appended to complete the
    final five-trit tuple (0..4).  Empty input produces ``b""``.
    """
    if not isinstance(digits, torch.Tensor):
        raise TypeError("digits must be a torch.Tensor")
    flat = digits.detach().reshape(-1).to(torch.int64)
    if flat.numel() and not torch.all((flat >= 0) & (flat <= 2)):
        raise ValueError("packed digits must be in [0, 2]")
    padding = (-flat.numel()) % PACKED_TRITS
    if padding:
        flat = torch.cat([flat, torch.zeros(padding, dtype=torch.int64)])
    if flat.numel() == 0:
        return b"", 0
    groups = flat.reshape(-1, PACKED_TRITS)
    factors = torch.tensor(_FACTORS, dtype=torch.int64)
    values = (groups * factors).sum(dim=1)
    if int(values.max()) > MAX_BYTE:
        raise AssertionError("base-3 tuple exceeded one byte")
    return values.to(torch.uint8).numpy().tobytes(), padding


def unpack_ternary_digits(
    payload: bytes | bytearray | memoryview,
    count: int,
    *,
    verify_padding: bool = True,
) -> torch.Tensor:
    """Decode exactly ``count`` digits from a complete base-3 byte stream.

    Rejects extra/short payloads, bytes above 242, negative counts, and
    (by default) non-zero padding digits.  No default or random values are
    substituted.
    """
    if not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    raw = bytes(payload)
    expected_bytes = math.ceil(count / PACKED_TRITS)
    if len(raw) != expected_bytes:
        raise ValueError(
            f"base-3 payload length {len(raw)} != ceil({count}/{PACKED_TRITS})={expected_bytes}"
        )
    if not raw:
        return torch.empty(0, dtype=torch.uint8)
    array = np.frombuffer(raw, dtype=np.uint8)
    if int(array.max()) > MAX_BYTE:
        bad = int(np.flatnonzero(array > MAX_BYTE)[0])
        raise ValueError(f"illegal base-3 byte {int(array[bad])} at offset {bad} (max {MAX_BYTE})")
    # Table lookup is ~3x faster than five strided div/mod passes on a real
    # 12.5M-code layer and remains byte-exact.
    digits = _DIGIT_TABLE[array].reshape(-1)
    padded = (count + PACKED_TRITS - 1) // PACKED_TRITS * PACKED_TRITS
    if verify_padding and padded > count and bool(digits[count:].any()):
        raise ValueError("non-zero base-3 padding digits")
    return torch.from_numpy(digits[:count].copy())


def pack_ternary_codes(codes: torch.Tensor) -> tuple[bytes, int]:
    """Pack signed ternary codes into ``(payload, padding_trits)``."""
    flat = _as_flat_codes(codes)
    digits = (flat + 1).to(torch.uint8)
    return pack_ternary_digits(digits)


def unpack_ternary_codes(
    payload: bytes | bytearray | memoryview,
    count: int,
    *,
    verify_padding: bool = True,
) -> torch.Tensor:
    """Decode bytes into signed ``int8`` ternary codes."""
    digits = unpack_ternary_digits(payload, count, verify_padding=verify_padding)
    return (digits.to(torch.int16) - 1).to(torch.int8)


def slot2_bytes(numel: int) -> int:
    """Reference 2-bit-slot byte count for the same number of ternary codes."""
    if numel < 0:
        raise ValueError("numel must be non-negative")
    return math.ceil(numel / 4)


def base3_bytes(numel: int) -> int:
    """Base-3 byte count for ``numel`` trits."""
    if numel < 0:
        raise ValueError("numel must be non-negative")
    return math.ceil(numel / PACKED_TRITS)


def padding_trits(numel: int) -> int:
    """Number of zero trits appended to complete the final byte."""
    if numel < 0:
        raise ValueError("numel must be non-negative")
    return (-numel) % PACKED_TRITS


def codes_from_sequence(values: Sequence[int]) -> torch.Tensor:
    """Small helper for tests/callers that have Python code values."""
    return torch.tensor(list(values), dtype=torch.int8)
