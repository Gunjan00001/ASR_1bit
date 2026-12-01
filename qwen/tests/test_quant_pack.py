"""Bit-exact packing tests for ternary and int4 representations."""

from __future__ import annotations

import math

import torch

from asr1bit.quant_pack import (
    INT4_LEVELS,
    int4_codes,
    pack_int4_4bit,
    pack_int4_codes,
    pack_ternary_2bit,
    pack_ternary_base3,
    pack_ternary_base3_bytes,
    packed_weight_bytes,
    unpack_int4_codes,
    unpack_ternary_base3,
)


def test_int4_codebook_has_sixteen_levels():
    weight = torch.arange(-8, 8, dtype=torch.float32)
    codes, gamma, unique = int4_codes(weight, gamma=torch.tensor(1.0))
    assert INT4_LEVELS == 16
    assert unique == 16
    assert int(codes.min()) == 0
    assert int(codes.max()) == 15
    assert torch.allclose(gamma, torch.tensor(1.0))


def test_int4_pack_unpack_roundtrip():
    codes = torch.arange(0, 16, dtype=torch.uint8)
    packed = pack_int4_codes(codes)
    assert int(packed.numel()) == 8
    restored = unpack_int4_codes(packed, 16)
    assert torch.equal(restored, codes)


def test_odd_length_padding_and_byte_count():
    weight = torch.randn(1, 17)
    nbytes, unique, _gamma = pack_int4_4bit(weight)
    assert nbytes == math.ceil(17 / 2)
    assert 1 <= unique <= 16
    assert pack_int4_codes(torch.tensor([1, 2, 3], dtype=torch.uint8)).numel() == 2


def test_ternary_packing_byte_count():
    assert pack_ternary_2bit(torch.randn(1, 16)) == 4
    assert pack_ternary_2bit(torch.randn(1, 17)) == 5


def test_ternary_base3_is_smaller_and_roundtrips():
    weight = torch.randn(4, 5) * 10.0
    packed = pack_ternary_base3(weight)
    assert int(packed.numel()) == 4  # ceil(20 / 5)
    # Same codes as the 2-bit-slot representation, but 5 trits/byte.
    flat = weight.reshape(-1)
    scale = flat.abs().mean().clamp(min=1e-12)
    expected = torch.clamp(torch.round(flat / scale), -1, 1).to(torch.int64) + 1
    restored = unpack_ternary_base3(packed, weight.numel())
    assert torch.equal(restored, expected.to(torch.uint8))
    assert pack_ternary_base3_bytes(weight) < pack_ternary_2bit(weight)


def test_packed_weight_bytes_dispatch():
    weight = torch.randn(4, 4)
    assert packed_weight_bytes(weight, 4.0) == 8
    assert packed_weight_bytes(weight, 1.58) == 4
