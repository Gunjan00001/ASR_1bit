"""Round-trip, strictness, and corruption tests for base-3 packed checkpoints."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
import torch
from torch import nn

from asr1bit.bitlinear import BitLinear
from asr1bit.packed.checkpoint import (
    PackedCheckpoint,
    PackedFormatError,
    write_packed_checkpoint,
)
from asr1bit.packed.loader import apply_packed_to_model, assert_parameter_parity
from asr1bit.quant import (
    canonical_ternary_codes,
    canonical_ternary_scale,
    dequantize_weights,
    quantize_ternary,
)


class TinyPackedModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.quant = BitLinear(4, 3, bit_width=1.58, learnable_scale=True, quantize_activations=False)
        with torch.no_grad():
            self.quant.weight.copy_(torch.arange(12, dtype=torch.float32).reshape(3, 4) / 10.0 + 0.01)
            self.quant.weight_scale.fill_(torch.tensor(0.03).log())
        self.linear = nn.Linear(3, 2, bias=True)
        self.alias = self.linear.weight  # exact tied alias, like embed/lm_head
        self.register_buffer("buffer", torch.arange(5, dtype=torch.float32))
        self.register_buffer("empty", torch.empty(0))


def _write(model=None, path=None, *, created="2026-01-01T00:00:00+00:00"):
    model = model or TinyPackedModel()
    path = path or Path("/tmp") / "unused"
    summary = write_packed_checkpoint(
        model,
        path,
        model_name="tiny",
        policy="test",
        bit_width=1.58,
        group_size=None,
        learnable_scale=True,
        quantize_activations=False,
        source_checkpoint="synthetic",
        source_checkpoint_sha256="0" * 64,
        created_utc=created,
        overwrite=True,
    )
    return summary


def test_roundtrip_exact_effective_weights_and_nonternary(tmp_path):
    baseline = TinyPackedModel()
    path = tmp_path / "tiny.a3p"
    summary = _write(baseline, path)
    assert summary.ternary_count == 1
    assert summary.nonternary_count == 4  # linear weight/bias, buffer, empty; alias grouped
    assert summary.alias_count == 1
    assert summary.ternary_bytes == 3  # ceil(12/5)
    with PackedCheckpoint(path) as packed:
        fresh = TinyPackedModel()
        report = apply_packed_to_model(packed, fresh)
        assert report.quantized_layers == 1
        parity = assert_parameter_parity(baseline, fresh, packed)
        assert parity["pass"], parity
        assert parity["quantized_layers_checked"] == 1
        assert parity["nonternary_tensors_checked"] == 5
        module = fresh.quant
        gamma = canonical_ternary_scale(
            module.weight_scale, dtype=module.weight.dtype, device=module.weight.device
        )
        q = canonical_ternary_codes(
            module.weight, module.weight_scale, module.group_size
        )
        expected = dequantize_weights(
            q.to(dtype=module.weight.dtype), gamma, module.group_size
        )
        assert torch.equal(fresh.quant.weight, expected)


def test_codes_are_from_learned_scale_not_mean(tmp_path):
    model = TinyPackedModel()
    module = model.quant
    with torch.no_grad():
        module.weight_scale.fill_(torch.tensor(0.011).log())
    mean_q, _ = quantize_ternary(module.weight)
    learned_q = canonical_ternary_codes(
        module.weight, module.weight_scale, module.group_size
    )
    assert not torch.equal(mean_q, learned_q.to(mean_q.dtype))
    path = tmp_path / "codes.a3p"
    _write(model, path)
    with PackedCheckpoint(path) as packed:
        codes, scale_log = packed.read_ternary(packed.ternary[0])
    assert torch.equal(codes, learned_q)
    assert torch.equal(scale_log.reshape(-1), module.weight_scale.detach().reshape(-1))


def test_odd_lengths_padding_and_empty_tensor(tmp_path):
    class Odd(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.quant = BitLinear(2, 3, bit_width=1.58, learnable_scale=True, quantize_activations=False)
            with torch.no_grad():
                self.quant.weight_scale.fill_(torch.tensor(0.02).log())
            self.register_buffer("empty", torch.empty(0))
            self.register_buffer("odd", torch.arange(7, dtype=torch.float32))

    baseline = Odd()
    path = tmp_path / "odd.a3p"
    summary = _write(baseline, path)
    assert summary.padding_trits == 4  # 6 codes -> four padding trits
    with PackedCheckpoint(path) as packed:
        fresh = Odd()
        apply_packed_to_model(packed, fresh)
        assert packed.ternary[0].padding == 4
        assert assert_parameter_parity(baseline, fresh, packed)["pass"]


def test_deterministic_serialization(tmp_path):
    model = TinyPackedModel()
    first = tmp_path / "a.a3p"
    second = tmp_path / "b.a3p"
    _write(model, first)
    _write(model, second)
    assert first.read_bytes() == second.read_bytes()
    with PackedCheckpoint(first) as a, PackedCheckpoint(second) as b:
        assert a.manifest == b.manifest


def _rewrite_zip(source: Path, target: Path, *, edit_manifest=None, remove=(), add=None):
    with zipfile.ZipFile(source) as src:
        members = {name: src.read(name) for name in src.namelist()}
    if edit_manifest is not None:
        manifest = json.loads(members["manifest.json"].decode("utf-8"))
        edit_manifest(manifest)
        members["manifest.json"] = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    for name in remove:
        members.pop(name, None)
    if add:
        members.update(add)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED) as dst:
        for name, payload in members.items():
            dst.writestr(name, payload)


def test_truncated_file_is_rejected(tmp_path):
    path = tmp_path / "good.a3p"
    _write(path=path)
    bad = tmp_path / "bad.a3p"
    bad.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    with pytest.raises(PackedFormatError, match="valid packed ZIP"):
        PackedCheckpoint(bad)


def test_missing_manifest_and_extra_member_are_rejected(tmp_path):
    good = tmp_path / "good.a3p"
    _write(path=good)
    missing = tmp_path / "missing.a3p"
    _rewrite_zip(good, missing, remove=("manifest.json",))
    with pytest.raises(PackedFormatError, match="manifest"):
        PackedCheckpoint(missing)

    extra = tmp_path / "extra.a3p"
    _rewrite_zip(good, extra, add={"extra.bin": b"x"})
    with pytest.raises(PackedFormatError, match="unexpected members"):
        PackedCheckpoint(extra)


def test_missing_member_and_bad_hash_are_rejected(tmp_path):
    good = tmp_path / "good.a3p"
    _write(path=good)
    with PackedCheckpoint(good) as packed:
        member = packed.ternary[0].member
    missing = tmp_path / "missing-member.a3p"
    _rewrite_zip(good, missing, remove=(member,))
    with pytest.raises(PackedFormatError, match="missing members"):
        PackedCheckpoint(missing)

    corrupt = tmp_path / "corrupt.a3p"
    with zipfile.ZipFile(good) as src:
        members = {name: src.read(name) for name in src.namelist()}
    payload = bytearray(members[member])
    payload[0] ^= 0x01
    members[member] = bytes(payload)
    with zipfile.ZipFile(corrupt, "w", compression=zipfile.ZIP_STORED) as dst:
        for name, value in members.items():
            dst.writestr(name, value)
    with PackedCheckpoint(corrupt) as packed, pytest.raises(PackedFormatError, match="checksum"):
        packed.read_ternary(packed.ternary[0])


def test_manifest_shape_name_and_extra_quantized_are_rejected(tmp_path):
    good = tmp_path / "good.a3p"
    _write(path=good)

    bad_shape = tmp_path / "bad-shape.a3p"
    _rewrite_zip(
        good,
        bad_shape,
        edit_manifest=lambda m: m["ternary"][0].__setitem__("shape", [99, 99]),
    )
    with pytest.raises(PackedFormatError, match="code_bytes"):
        PackedCheckpoint(bad_shape)

    bad_name = tmp_path / "bad-name.a3p"
    _rewrite_zip(
        good,
        bad_name,
        edit_manifest=lambda m: m["ternary"][0].__setitem__("name", "not.the.model"),
    )
    with PackedCheckpoint(bad_name) as packed, pytest.raises(
        PackedFormatError, match="not a BitLinear"
    ):
        apply_packed_to_model(packed, TinyPackedModel())

    extra_quant = tmp_path / "extra-quant.a3p"
    _rewrite_zip(
        good,
        extra_quant,
        edit_manifest=lambda m: m["ternary"].append(dict(m["ternary"][0], name="extra")),
    )
    with pytest.raises(PackedFormatError, match="duplicate|code_bytes|member"):
        PackedCheckpoint(extra_quant)


def test_extra_model_state_is_rejected(tmp_path):
    path = tmp_path / "good.a3p"
    _write(path=path)
    class Extra(TinyPackedModel):
        def __init__(self):
            super().__init__()
            self.extra = nn.Parameter(torch.zeros(1))
    with PackedCheckpoint(path) as packed, pytest.raises(
        PackedFormatError, match="not present"
    ):
        apply_packed_to_model(packed, Extra())


def test_nonternary_shape_mismatch_is_rejected(tmp_path):
    good = tmp_path / "good.a3p"
    _write(path=good)
    bad = tmp_path / "bad-nonternary-shape.a3p"

    def edit(manifest):
        entry = next(item for item in manifest["nonternary"] if "buffer" in item["names"])
        entry["shape"] = [5, 1]

    _rewrite_zip(good, bad, edit_manifest=edit)
    with PackedCheckpoint(bad) as packed, pytest.raises(
        PackedFormatError, match="model shape"
    ):
        apply_packed_to_model(packed, TinyPackedModel())


def test_bad_scale_is_rejected(tmp_path):
    good = tmp_path / "good.a3p"
    _write(path=good)
    bad = tmp_path / "bad-scale.a3p"
    _rewrite_zip(
        good,
        bad,
        edit_manifest=lambda m: m["ternary"][0].__setitem__("weight_scale", [float("nan")]),
    )
    with pytest.raises(PackedFormatError, match="finite"):
        PackedCheckpoint(bad)


def test_alias_names_are_preserved_and_loaded(tmp_path):
    baseline = TinyPackedModel()
    path = tmp_path / "alias.a3p"
    _write(baseline, path)
    with PackedCheckpoint(path) as packed:
        aliases = [entry.names for entry in packed.nonternary if len(entry.names) > 1]
        assert aliases == [("alias", "linear.weight")]
        fresh = TinyPackedModel()
        apply_packed_to_model(packed, fresh)
        assert torch.equal(fresh.linear.weight, fresh.alias)
