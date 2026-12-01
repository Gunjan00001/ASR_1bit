"""Strict tests for the base-3 trit codec."""

from __future__ import annotations

import pytest
import torch

from asr1bit.packed.base3 import (
    MAX_BYTE,
    PACKED_TRITS,
    base3_bytes,
    pack_ternary_codes,
    pack_ternary_digits,
    padding_trits,
    slot2_bytes,
    unpack_ternary_codes,
    unpack_ternary_digits,
)


def test_known_mapping_and_byte_layout():
    codes = torch.tensor([-1, 0, 1, -1, 1], dtype=torch.int8)
    payload, padding = pack_ternary_codes(codes)
    # digits -1,0,+1,-1,+1 -> 0,1,2,0,2 -> 0 + 3 + 18 + 0 + 162 = 183
    assert payload == bytes([183])
    assert padding == 0
    assert torch.equal(unpack_ternary_codes(payload, 5), codes)
    assert MAX_BYTE == 242
    assert PACKED_TRITS == 5


def test_odd_lengths_padding_and_empty_payloads():
    for count in range(22):
        codes = ((torch.arange(count) % 3) - 1).to(torch.int8)
        payload, padding = pack_ternary_codes(codes)
        assert len(payload) == base3_bytes(count)
        assert padding == padding_trits(count)
        restored = unpack_ternary_codes(payload, count)
        assert torch.equal(restored, codes)
    assert pack_ternary_codes(torch.empty(0, dtype=torch.int8)) == (b"", 0)
    assert unpack_ternary_codes(b"", 0).numel() == 0


def test_maximum_and_minimum_legal_values():
    payload, padding = pack_ternary_digits(torch.tensor([2, 2, 2, 2, 2], dtype=torch.uint8))
    assert payload == bytes([242])
    assert padding == 0
    assert torch.equal(
        unpack_ternary_digits(payload, 5), torch.tensor([2, 2, 2, 2, 2], dtype=torch.uint8)
    )
    minimum, _ = pack_ternary_digits(torch.zeros(5, dtype=torch.uint8))
    assert minimum == bytes([0])
    assert torch.equal(unpack_ternary_digits(minimum, 5), torch.zeros(5, dtype=torch.uint8))


@pytest.mark.parametrize("byte", [243, 244, 255])
def test_illegal_base3_byte_is_rejected(byte):
    with pytest.raises(ValueError, match="illegal base-3 byte"):
        unpack_ternary_digits(bytes([byte]), 5)


def test_nonzero_padding_is_rejected():
    # Four real digits and a non-zero fifth padding digit.
    payload, _ = pack_ternary_digits(torch.tensor([0, 1, 2, 0, 2], dtype=torch.uint8))
    with pytest.raises(ValueError, match="padding"):
        unpack_ternary_digits(payload, 4, verify_padding=True)
    assert unpack_ternary_digits(payload, 4, verify_padding=False).numel() == 4


def test_payload_length_and_code_validation():
    with pytest.raises(ValueError, match="payload length"):
        unpack_ternary_digits(b"\x00", 6)
    with pytest.raises(ValueError, match="non-negative"):
        unpack_ternary_digits(b"", -1)
    with pytest.raises(ValueError, match="ternary codes"):
        pack_ternary_codes(torch.tensor([2], dtype=torch.int8))
    with pytest.raises(ValueError, match="digits"):
        pack_ternary_digits(torch.tensor([3], dtype=torch.uint8))


def test_storage_counts_are_consistent():
    for numel in (0, 1, 4, 5, 6, 20, 196, 1000):
        assert slot2_bytes(numel) >= base3_bytes(numel)
        assert len(pack_ternary_codes(torch.zeros(numel, dtype=torch.int8))[0]) == base3_bytes(
            numel
        )
