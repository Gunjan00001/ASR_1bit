"""Base-3 packed checkpoint container and strict reader.

The container is a deterministic ZIP (no compression) with one binary member
per tensor plus a JSON manifest.  It stores the deployed ternary decoder
weights as canonical codes/log-scales and the remaining model state as raw
tensor bytes.  The format intentionally does not store fp32 QAT shadow weights:
the deployed forward uses the quantized effective weight ``codes * scale``.
Codes are produced by :func:`asr1bit.quant.canonical_ternary_codes` so packing
and GPU materialization share one code stream.
"""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Self

import torch
from torch import nn

from asr1bit.bitlinear import BitLinear
from asr1bit.quant import canonical_ternary_codes

from .base3 import (
    PACKED_TRITS,
    base3_bytes,
    pack_ternary_codes,
    padding_trits,
    slot2_bytes,
    unpack_ternary_codes,
)

MAGIC = "ASR1BIT-BASE3"
VERSION = 1
MANIFEST_MEMBER = "manifest.json"
_SUPPORTED_STORAGE_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}


class PackedFormatError(ValueError):
    """The packed file is missing, malformed, incompatible, or corrupted."""


def _dtype_name(dtype: torch.dtype) -> str:
    name = str(dtype).replace("torch.", "")
    if name not in _SUPPORTED_STORAGE_DTYPES:
        raise PackedFormatError(f"unsupported tensor dtype for packed storage: {dtype}")
    return name


def _dtype_from_name(name: str) -> torch.dtype:
    try:
        return _SUPPORTED_STORAGE_DTYPES[name]
    except KeyError as exc:
        raise PackedFormatError(f"unsupported packed dtype: {name!r}") from exc


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _tensor_bytes(tensor: torch.Tensor, storage_dtype: torch.dtype) -> bytes:
    value = tensor.detach().cpu().contiguous().to(storage_dtype)
    return value.view(torch.uint8).reshape(-1).numpy().tobytes()


def _tensor_from_bytes(payload: bytes, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
    expected = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    if len(payload) != expected:
        raise PackedFormatError(f"tensor payload has {len(payload)} bytes, expected {expected}")
    if expected == 0:
        return torch.empty(shape, dtype=dtype)
    raw = torch.frombuffer(bytearray(payload), dtype=torch.uint8).view(dtype)
    return raw.reshape(shape).clone()


def _choose_storage_dtype(tensor: torch.Tensor) -> torch.dtype:
    """Use bf16 only when it is a lossless round-trip for this tensor."""
    if (
        tensor.is_floating_point()
        and tensor.dtype == torch.float32
        and torch.equal(tensor.to(torch.bfloat16).to(torch.float32), tensor)
    ):
        return torch.bfloat16
    return tensor.dtype


def _zipinfo(name: str) -> zipfile.ZipInfo:
    # Fixed timestamp and permissions make repeated serialization byte-stable.
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_STORED
    info.external_attr = 0o644 << 16
    info.create_system = 3
    return info


@dataclass(frozen=True)
class TernaryEntry:
    name: str
    member: str
    shape: tuple[int, ...]
    scale_shape: tuple[int, ...]
    weight_scale: tuple[float, ...]  # raw log-scale, so reload is bit-exact
    code_bytes: int
    padding: int
    sha256: str

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def weight_name(self) -> str:
        return self.name + ".weight"

    @property
    def scale_name(self) -> str:
        return self.name + ".weight_scale"


@dataclass(frozen=True)
class NonTernaryEntry:
    names: tuple[str, ...]
    member: str
    shape: tuple[int, ...]
    source_dtype: str
    storage_dtype: str
    byte_count: int
    sha256: str

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


@dataclass(frozen=True)
class PackedSummary:
    path: str
    file_bytes: int
    ternary_bytes: int
    nonternary_bytes: int
    scale_bytes: int
    manifest_bytes: int
    slot2_bytes: int
    total_parameters: int
    ternary_count: int
    nonternary_count: int
    alias_count: int
    padding_trits: int
    effective_bits_per_param: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "file_bytes": self.file_bytes,
            "ternary_bytes": self.ternary_bytes,
            "nonternary_bytes": self.nonternary_bytes,
            "scale_bytes": self.scale_bytes,
            "manifest_bytes": self.manifest_bytes,
            "slot2_bytes": self.slot2_bytes,
            "total_parameters": self.total_parameters,
            "ternary_count": self.ternary_count,
            "nonternary_count": self.nonternary_count,
            "alias_count": self.alias_count,
            "padding_trits": self.padding_trits,
            "effective_bits_per_param": self.effective_bits_per_param,
            "packed_weight_saving_bytes": self.slot2_bytes - self.ternary_bytes,
            "packed_weight_saving_percent": (
                100.0 * (self.slot2_bytes - self.ternary_bytes) / self.slot2_bytes
                if self.slot2_bytes
                else 0.0
            ),
        }


def _manifest_entry(entry: TernaryEntry | NonTernaryEntry) -> dict[str, Any]:
    if isinstance(entry, TernaryEntry):
        return {
            "name": entry.name,
            "member": entry.member,
            "shape": list(entry.shape),
            "scale_shape": list(entry.scale_shape),
            "weight_scale": list(entry.weight_scale),
            "code_bytes": entry.code_bytes,
            "padding": entry.padding,
            "sha256": entry.sha256,
        }
    return {
        "names": list(entry.names),
        "member": entry.member,
        "shape": list(entry.shape),
        "source_dtype": entry.source_dtype,
        "storage_dtype": entry.storage_dtype,
        "byte_count": entry.byte_count,
        "sha256": entry.sha256,
    }


def _validate_scale(values: Any, shape: Any) -> tuple[tuple[float, ...], tuple[int, ...]]:
    if not isinstance(values, list) or not isinstance(shape, list):
        raise PackedFormatError("ternary weight_scale must be a list plus scale_shape")
    if not all(isinstance(v, (int, float)) for v in values):
        raise PackedFormatError("ternary weight_scale values must be numeric")
    try:
        scale_shape = tuple(int(v) for v in shape)
    except (TypeError, ValueError) as exc:
        raise PackedFormatError("invalid ternary scale_shape") from exc
    if any(v < 0 for v in scale_shape) or math.prod(scale_shape) != len(values):
        raise PackedFormatError("ternary scale_shape does not match scale count")
    scale = tuple(float(v) for v in values)
    if not all(math.isfinite(v) for v in scale):
        raise PackedFormatError("ternary weight_scale values must be finite")
    return scale, scale_shape


def _validate_shape(value: Any) -> tuple[int, ...]:
    if not isinstance(value, list) or any(not isinstance(v, int) or v < 0 for v in value):
        raise PackedFormatError("invalid tensor shape")
    return tuple(int(v) for v in value)


def write_packed_checkpoint(
    model: nn.Module,
    out: str | Path,
    *,
    model_name: str,
    policy: str | None = None,
    bit_width: float = 1.58,
    group_size: int | None = None,
    learnable_scale: bool = True,
    quantize_activations: bool = True,
    source_checkpoint: str | None = None,
    source_checkpoint_sha256: str | None = None,
    created_utc: str | None = None,
    overwrite: bool = False,
) -> PackedSummary:
    """Serialize a deployed ternary model into the base-3 container.

    The model must already contain :class:`BitLinear` modules.  Codes come from
    the canonical deployment quantizer using each module's stored ``log_scale``;
    the historical ``mean|W|`` helper would silently change the code stream.
    """
    target = Path(out)
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} exists; pass overwrite=True to replace it")
    target.parent.mkdir(parents=True, exist_ok=True)

    quantized_modules = sorted(
        ((name, module) for name, module in model.named_modules() if isinstance(module, BitLinear)),
        key=lambda item: item[0],
    )
    if not quantized_modules:
        raise PackedFormatError("model has no BitLinear modules")
    quantized_weight_names = {name + ".weight" for name, _ in quantized_modules}
    quantized_scale_names = {name + ".weight_scale" for name, _ in quantized_modules}
    state = model.state_dict()

    ternary_entries: list[TernaryEntry] = []
    nonternary_entries: list[NonTernaryEntry] = []
    scratch = target.with_name(target.name + ".partial")
    if scratch.exists():
        scratch.unlink()

    try:
        with zipfile.ZipFile(scratch, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for index, (name, module) in enumerate(quantized_modules):
                if abs(float(module.bit_width) - 1.58) > 1e-9:
                    raise PackedFormatError(
                        f"{name} has bit_width {module.bit_width}; this format stores ternary only"
                    )
                if module.weight_scale is None:
                    raise PackedFormatError(
                        f"{name} has no learnable weight_scale; the packed format "
                        "requires stored log-scales"
                    )
                weight = module.weight.detach().cpu()
                scale_log = module.weight_scale.detach().cpu().float()
                codes = canonical_ternary_codes(weight, scale_log, module.group_size)
                payload, padding = pack_ternary_codes(codes)
                expected_bytes = base3_bytes(weight.numel())
                if len(payload) != expected_bytes:
                    raise AssertionError("base-3 byte length mismatch")
                member = f"t/{index:04d}.bin"
                archive.writestr(_zipinfo(member), payload)
                ternary_entries.append(
                    TernaryEntry(
                        name=name,
                        member=member,
                        shape=tuple(weight.shape),
                        scale_shape=tuple(scale_log.shape),
                        weight_scale=tuple(float(v) for v in scale_log.reshape(-1).tolist()),
                        code_bytes=len(payload),
                        padding=padding,
                        sha256=_sha256_bytes(payload),
                    )
                )

            # Group exact aliases (notably tied embed_tokens/lm_head) once.
            grouped: dict[tuple[Any, ...], list[str]] = {}
            for key in sorted(state):
                if key in quantized_weight_names or key in quantized_scale_names:
                    continue
                value = state[key]
                signature = (
                    value.untyped_storage().data_ptr(),
                    value.storage_offset(),
                    tuple(value.shape),
                    tuple(value.stride()),
                    str(value.dtype),
                )
                grouped.setdefault(signature, []).append(key)

            for index, names in enumerate(sorted(grouped.values(), key=lambda group: tuple(group))):
                key = names[0]
                tensor = state[key]
                storage_dtype = _choose_storage_dtype(tensor)
                payload = _tensor_bytes(tensor, storage_dtype)
                member = f"n/{index:04d}.bin"
                archive.writestr(_zipinfo(member), payload)
                nonternary_entries.append(
                    NonTernaryEntry(
                        names=tuple(names),
                        member=member,
                        shape=tuple(tensor.shape),
                        source_dtype=_dtype_name(tensor.dtype),
                        storage_dtype=_dtype_name(storage_dtype),
                        byte_count=len(payload),
                        sha256=_sha256_bytes(payload),
                    )
                )

            ternary_bytes = sum(entry.code_bytes for entry in ternary_entries)
            nonternary_bytes = sum(entry.byte_count for entry in nonternary_entries)
            scale_bytes = sum(len(entry.weight_scale) * 4 for entry in ternary_entries)
            total_parameters = sum(entry.numel for entry in ternary_entries) + sum(
                entry.numel for entry in nonternary_entries
            )
            padding = sum(entry.padding for entry in ternary_entries)
            manifest = {
                "format": {
                    "magic": MAGIC,
                    "version": VERSION,
                    "created_utc": created_utc
                    or datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                    "byte_order": "little-endian",
                    "trits_per_byte": PACKED_TRITS,
                    "digit_order": "least-significant-first",
                    "trit_to_digit": {"-1": 0, "0": 1, "1": 2},
                    "ternary_code_rule": (
                        "canonical-v1: gamma=fp32(exp_fp64(log_scale)) clamped "
                        "to [1e-8,1]; ratio=fp64(weight)/fp64(gamma); "
                        "round-half-to-even; clamp to [-1,1]"
                    ),
                    "padding": "trailing digit 0; ignored by count, verified by reader",
                },
                "model": {
                    "name": model_name,
                    "policy": policy,
                    "bit_width": float(bit_width),
                    "group_size": group_size,
                    "learnable_scale": bool(learnable_scale),
                    "quantize_activations": bool(quantize_activations),
                },
                "source": {
                    "checkpoint": source_checkpoint,
                    "checkpoint_sha256": source_checkpoint_sha256,
                },
                "totals": {
                    "total_parameters": total_parameters,
                    "quantized_parameters": sum(entry.numel for entry in ternary_entries),
                    "nonternary_parameters": sum(entry.numel for entry in nonternary_entries),
                    "ternary_count": len(ternary_entries),
                    "nonternary_count": len(nonternary_entries),
                    "alias_count": sum(len(entry.names) - 1 for entry in nonternary_entries),
                    "ternary_bytes": ternary_bytes,
                    "nonternary_bytes": nonternary_bytes,
                    "scale_bytes": scale_bytes,
                    "scale_encoding": "raw log-scale, float32, identical to BitLinear.weight_scale",
                    "slot2_bytes": sum(slot2_bytes(entry.numel) for entry in ternary_entries),
                    "padding_trits": padding,
                },
                "ternary": [_manifest_entry(entry) for entry in ternary_entries],
                "nonternary": [_manifest_entry(entry) for entry in nonternary_entries],
            }
            manifest_payload = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
            archive.writestr(_zipinfo(MANIFEST_MEMBER), manifest_payload)
        scratch.replace(target)
    except Exception:
        if scratch.exists():
            scratch.unlink()
        raise

    file_bytes = target.stat().st_size
    total_parameters = sum(entry.numel for entry in ternary_entries) + sum(
        entry.numel for entry in nonternary_entries
    )
    return PackedSummary(
        path=str(target),
        file_bytes=file_bytes,
        ternary_bytes=sum(entry.code_bytes for entry in ternary_entries),
        nonternary_bytes=sum(entry.byte_count for entry in nonternary_entries),
        scale_bytes=sum(len(entry.weight_scale) * 4 for entry in ternary_entries),
        manifest_bytes=len(manifest_payload),
        slot2_bytes=sum(slot2_bytes(entry.numel) for entry in ternary_entries),
        total_parameters=total_parameters,
        ternary_count=len(ternary_entries),
        nonternary_count=len(nonternary_entries),
        alias_count=sum(len(entry.names) - 1 for entry in nonternary_entries),
        padding_trits=sum(entry.padding for entry in ternary_entries),
        effective_bits_per_param=(file_bytes * 8 / total_parameters) if total_parameters else 0.0,
    )


class PackedCheckpoint:
    """Strict, read-only view over a base-3 packed checkpoint."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise PackedFormatError(f"packed checkpoint does not exist: {self.path}")
        try:
            self._archive = zipfile.ZipFile(self.path, "r")
        except zipfile.BadZipFile as exc:
            raise PackedFormatError(f"not a valid packed ZIP: {self.path}") from exc
        try:
            names = self._archive.namelist()
            if MANIFEST_MEMBER not in names:
                raise PackedFormatError("packed checkpoint has no manifest.json")
            try:
                self.manifest = json.loads(self._archive.read(MANIFEST_MEMBER).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise PackedFormatError("manifest.json is not valid UTF-8 JSON") from exc
            self._validate(names)
        except Exception:
            self._archive.close()
            raise

    def close(self) -> None:
        self._archive.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _validate(self, member_names: list[str]) -> None:
        manifest = self.manifest
        if not isinstance(manifest, dict):
            raise PackedFormatError("manifest must be a JSON object")
        fmt = manifest.get("format")
        if not isinstance(fmt, dict) or fmt.get("magic") != MAGIC:
            raise PackedFormatError(f"bad packed magic; expected {MAGIC}")
        if fmt.get("version") != VERSION:
            raise PackedFormatError(f"unsupported packed version: {fmt.get('version')!r}")
        if fmt.get("trits_per_byte") != PACKED_TRITS:
            raise PackedFormatError("unsupported trits_per_byte")
        if fmt.get("trit_to_digit") != {"-1": 0, "0": 1, "1": 2}:
            raise PackedFormatError("unexpected ternary code mapping")
        model = manifest.get("model")
        if not isinstance(model, dict) or not model.get("name"):
            raise PackedFormatError("manifest has no model name")
        if abs(float(model.get("bit_width", -1)) - 1.58) > 1e-9:
            raise PackedFormatError("packed manifest is not ternary")

        ternary_raw = manifest.get("ternary")
        nonternary_raw = manifest.get("nonternary")
        if not isinstance(ternary_raw, list) or not isinstance(nonternary_raw, list):
            raise PackedFormatError("manifest ternary/nonternary entries must be lists")

        self.ternary: list[TernaryEntry] = []
        self.nonternary: list[NonTernaryEntry] = []
        used_names: set[str] = set()
        used_members = {MANIFEST_MEMBER}
        for raw in ternary_raw:
            if not isinstance(raw, dict):
                raise PackedFormatError("invalid ternary entry")
            name = raw.get("name")
            member = raw.get("member")
            if not isinstance(name, str) or not name or name in used_names:
                raise PackedFormatError("invalid or duplicate ternary module name")
            if not isinstance(member, str) or member in used_members:
                raise PackedFormatError("invalid or duplicate ternary member")
            shape = _validate_shape(raw.get("shape"))
            scale, scale_shape = _validate_scale(
                raw.get("weight_scale"), raw.get("scale_shape")
            )
            numel = math.prod(shape)
            code_bytes = raw.get("code_bytes")
            if code_bytes != base3_bytes(numel):
                raise PackedFormatError(
                    f"{name}: code_bytes {code_bytes!r} != ceil({numel}/5)={base3_bytes(numel)}"
                )
            if raw.get("padding") != padding_trits(numel):
                raise PackedFormatError(f"{name}: incorrect padding metadata")
            sha = raw.get("sha256")
            if not isinstance(sha, str) or len(sha) != 64:
                raise PackedFormatError(f"{name}: missing or invalid sha256")
            used_names.add(name)
            used_members.add(member)
            self.ternary.append(
                TernaryEntry(
                    name=name,
                    member=member,
                    shape=shape,
                    scale_shape=scale_shape,
                    weight_scale=scale,
                    code_bytes=code_bytes,
                    padding=raw["padding"],
                    sha256=sha,
                )
            )

        for raw in nonternary_raw:
            if not isinstance(raw, dict):
                raise PackedFormatError("invalid non-ternary entry")
            names = raw.get("names")
            member = raw.get("member")
            if not isinstance(names, list) or not names or any(
                not isinstance(name, str) or not name for name in names
            ):
                raise PackedFormatError("invalid non-ternary names")
            if len(set(names)) != len(names) or any(name in used_names for name in names):
                raise PackedFormatError("duplicate non-ternary name")
            if not isinstance(member, str) or member in used_members:
                raise PackedFormatError("invalid or duplicate non-ternary member")
            shape = _validate_shape(raw.get("shape"))
            source_dtype = raw.get("source_dtype")
            storage_dtype = raw.get("storage_dtype")
            if not isinstance(source_dtype, str) or not isinstance(storage_dtype, str):
                raise PackedFormatError("non-ternary dtype metadata missing")
            dtype = _dtype_from_name(storage_dtype)
            numel = math.prod(shape)
            expected_bytes = numel * torch.empty((), dtype=dtype).element_size()
            if raw.get("byte_count") != expected_bytes:
                raise PackedFormatError(
                    f"{names[0]}: byte_count {raw.get('byte_count')!r} != {expected_bytes}"
                )
            sha = raw.get("sha256")
            if not isinstance(sha, str) or len(sha) != 64:
                raise PackedFormatError(f"{names[0]}: missing or invalid sha256")
            used_names.update(names)
            used_members.add(member)
            self.nonternary.append(
                NonTernaryEntry(
                    names=tuple(names),
                    member=member,
                    shape=shape,
                    source_dtype=source_dtype,
                    storage_dtype=storage_dtype,
                    byte_count=expected_bytes,
                    sha256=sha,
                )
            )

        expected_members = used_members
        actual_members = set(member_names)
        missing = sorted(expected_members - actual_members)
        extra = sorted(actual_members - expected_members)
        if missing:
            raise PackedFormatError(f"packed checkpoint is missing members: {missing[:5]}")
        if extra:
            raise PackedFormatError(f"packed checkpoint has unexpected members: {extra[:5]}")
        if len(set(actual_members)) != len(actual_members):
            raise PackedFormatError("duplicate ZIP members")

        totals = manifest.get("totals")
        if not isinstance(totals, dict):
            raise PackedFormatError("manifest has no totals object")
        computed = {
            "total_parameters": sum(entry.numel for entry in self.ternary)
            + sum(entry.numel for entry in self.nonternary),
            "quantized_parameters": sum(entry.numel for entry in self.ternary),
            "nonternary_parameters": sum(entry.numel for entry in self.nonternary),
            "ternary_count": len(self.ternary),
            "nonternary_count": len(self.nonternary),
            "alias_count": sum(len(entry.names) - 1 for entry in self.nonternary),
            "ternary_bytes": sum(entry.code_bytes for entry in self.ternary),
            "nonternary_bytes": sum(entry.byte_count for entry in self.nonternary),
            "scale_bytes": sum(len(entry.weight_scale) * 4 for entry in self.ternary),
            "slot2_bytes": sum(slot2_bytes(entry.numel) for entry in self.ternary),
            "padding_trits": sum(entry.padding for entry in self.ternary),
        }
        for key, value in computed.items():
            if totals.get(key) != value:
                raise PackedFormatError(
                    f"manifest totals.{key}={totals.get(key)!r} != computed {value!r}"
                )

    @property
    def file_bytes(self) -> int:
        return self.path.stat().st_size

    def summary(self) -> PackedSummary:
        totals = self.manifest["totals"]
        ternary_bytes = sum(entry.code_bytes for entry in self.ternary)
        nonternary_bytes = sum(entry.byte_count for entry in self.nonternary)
        scale_bytes = sum(len(entry.weight_scale) * 4 for entry in self.ternary)
        slot2 = sum(slot2_bytes(entry.numel) for entry in self.ternary)
        total_parameters = int(totals["total_parameters"])
        return PackedSummary(
            path=str(self.path),
            file_bytes=self.file_bytes,
            ternary_bytes=ternary_bytes,
            nonternary_bytes=nonternary_bytes,
            scale_bytes=scale_bytes,
            manifest_bytes=len(self._archive.read(MANIFEST_MEMBER)),
            slot2_bytes=slot2,
            total_parameters=total_parameters,
            ternary_count=len(self.ternary),
            nonternary_count=len(self.nonternary),
            alias_count=sum(len(entry.names) - 1 for entry in self.nonternary),
            padding_trits=sum(entry.padding for entry in self.ternary),
            effective_bits_per_param=(self.file_bytes * 8 / total_parameters)
            if total_parameters
            else 0.0,
        )

    def _read_member(self, member: str, sha256: str) -> bytes:
        try:
            payload = self._archive.read(member)
        except KeyError as exc:
            raise PackedFormatError(f"missing ZIP member: {member}") from exc
        if _sha256_bytes(payload) != sha256:
            raise PackedFormatError(f"checksum mismatch for {member}")
        return payload

    def read_ternary(self, entry: TernaryEntry) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(codes, raw_weight_scale)``; the latter is log-space."""
        payload = self._read_member(entry.member, entry.sha256)
        codes = unpack_ternary_codes(payload, entry.numel)
        scale = torch.tensor(entry.weight_scale, dtype=torch.float32).reshape(entry.scale_shape)
        return codes.reshape(entry.shape), scale

    def read_nonternary(self, entry: NonTernaryEntry) -> torch.Tensor:
        payload = self._read_member(entry.member, entry.sha256)
        return _tensor_from_bytes(payload, _dtype_from_name(entry.storage_dtype), entry.shape)
