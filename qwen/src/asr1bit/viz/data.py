"""Load and validate the committed experiment records used by the figures.

The source of truth is:

* ``docs/experiment_results.csv`` for the current matrix (baseline, QEC,
  co-training 25 %, co-training 12.5 %, mixed k-fp16);
* ``docs/experiment_results_stage1.csv`` for the historical quantization arms;
* the artifact JSON named by every completed CSV row, cross-checked before it
  is allowed into a figure;
* ``artifacts/stage1/packed_size_*.json`` for serialized checkpoint size;
* the committed training result JSONs / run summaries for the stability plots;
* ``artifacts/stage0/gate_results.csv`` for the fp16 1.7B reference.

No figure code hardcodes a WER.  If a CSV row and its JSON disagree, or a
completed row has no artifact, loading raises :class:`DataIntegrityError`
instead of quietly plotting a stale number.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


class DataIntegrityError(RuntimeError):
    """Raised when a committed record is missing or contradicts its artifact."""


ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = ROOT / "artifacts" / "stage1"
STAGE0 = ROOT / "artifacts" / "stage0"
DOCS = ROOT / "docs"
FIGURES = DOCS / "figures"

CURRENT_CSV = DOCS / "experiment_results.csv"
STAGE1_CSV = DOCS / "experiment_results_stage1.csv"
GATE_CSV = STAGE0 / "gate_results.csv"
SENSITIVITY_JSON = ARTIFACTS / "layer_sensitivity.json"
QUANT_ERROR_JSON = ARTIFACTS / "diag_quant_error.json"

GATE_CLEAN = 3.74
GATE_OTHER = 6.11
FP16_X = 1.5
CURRENT_N = 50
BASELINE_100_N = 100

TOTAL_PARAMS = 2_349_260_756
ALL_QUANTIZED_PARAMS = 1_409_286_144
FFN_QUANTIZED_PARAMS = 704_643_072 + 352_321_536  # ffn_in + ffn_out from the sensitivity screen
MIXED_QUANTIZED_PARAMS = 1_350_565_888  # 168 ternary projections, measured
TERNARY_WEIGHT_BITS = 2.0  # 2-bit slots for {-1, 0, +1}, before scale overhead
FP16_WEIGHT_BITS = 16.0
# Measured bf16 safetensors size of the fp16 1.7B base (also recorded in every
# packed-size JSON as ``base_bytes``).
FP16_BASE_BYTES = 4_698_521_512
FP16_BASE_GB = FP16_BASE_BYTES / 1e9


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EvalResult:
    """One official streaming evaluation of one split."""

    split: str
    n: int
    wer: float
    cer: float
    loops: int | None
    rtf: float | None
    artifact: str
    checkpoint: str
    step: int
    chunk_ms: int
    status: str
    notes: str = ""

    @property
    def loops_label(self) -> str:
        return "n/a" if self.loops is None else str(self.loops)


@dataclass(frozen=True)
class Experiment:
    key: str
    label: str
    status: str
    clean: EvalResult | None
    other: EvalResult | None
    packed_bytes: int | None
    effective_bits: float | None
    quantized_layers: int
    weight_bits: float
    branch: str
    commit: str
    config: str
    status_note: str
    other_status: str = "COMPLETED"
    packed_source: str = ""

    @property
    def clean_wer(self) -> float | None:
        return self.clean.wer if self.clean else None

    @property
    def other_wer(self) -> float | None:
        return self.other.wer if self.other else None

    @property
    def packed_gb(self) -> float | None:
        return self.packed_bytes / 1e9 if self.packed_bytes is not None else None

    @property
    def has_both(self) -> bool:
        return self.clean is not None and self.other is not None

    @property
    def is_baseline(self) -> bool:
        return self.key == "baseline"


@dataclass(frozen=True)
class BaselineReference:
    clean: EvalResult
    other: EvalResult
    note: str


@dataclass(frozen=True)
class HistoricalArm:
    """A historical quantization arm used in the compression figure."""

    key: str
    label: str
    clean: EvalResult
    other: EvalResult
    weight_bits: float
    quantized_layers: int
    quantized_params: int
    effective_bits: float
    packed_gb: float | None
    packed_note: str
    status_note: str

    @property
    def quantized_fraction(self) -> float:
        return self.quantized_params / TOTAL_PARAMS


@dataclass(frozen=True)
class TrainingRun:
    key: str
    label: str
    color_key: str
    history: tuple[dict, ...]
    readouts: tuple[dict, ...]
    selected_step: int
    note: str = ""

    def series(self, field: str) -> tuple[list[int], list[float]]:
        steps: list[int] = []
        values: list[float] = []
        for record in self.history:
            value = record.get(field)
            if value is None:
                continue
            steps.append(int(record["step"]))
            values.append(float(value))
        return steps, values

    def readout_series(self, field: str = "fp16_wer") -> tuple[list[int], list[float]]:
        steps: list[int] = []
        values: list[float] = []
        for record in self.readouts:
            value = record.get(field)
            if value is None:
                continue
            steps.append(int(record["step"]))
            values.append(float(value))
        return steps, values


@dataclass(frozen=True)
class QuantizerError:
    name: str
    value: float
    family: str


@dataclass(frozen=True)
class SensitivityComponent:
    name: str
    layers: int
    params: int
    task_impact_share: float
    param_share: float
    local_relative_error: float

    @property
    def impact_per_param(self) -> float:
        return self.task_impact_share / self.param_share if self.param_share else math.inf


@dataclass(frozen=True)
class SensitivityLayer:
    name: str
    component: str
    params: int
    local_relative_error: float
    task_impact_share: float
    layer_index: int


@dataclass(frozen=True)
class StreamingPoint:
    stage: str
    label: str
    wer: float
    artifact: str
    model: str
    chunk_ms: int
    n: int
    kind: str  # "ternary", "binary", "current"
    split: str = "clean"


@dataclass(frozen=True)
class Fp16Reference:
    clean_wer: float
    other_wer: float
    n: int
    source: str
    note: str


@dataclass(frozen=True)
class Dataset:
    experiments: tuple[Experiment, ...]
    baseline_100: BaselineReference | None
    historical: tuple[HistoricalArm, ...]
    training: tuple[TrainingRun, ...]
    quantizer_errors: tuple[QuantizerError, ...]
    sensitivity_components: tuple[SensitivityComponent, ...]
    sensitivity_layers: tuple[SensitivityLayer, ...]
    sensitivity_meta: Mapping[str, object]
    streaming_history: tuple[StreamingPoint, ...]
    fp16_reference: Fp16Reference

    @property
    def baseline(self) -> Experiment:
        return next(e for e in self.experiments if e.key == "baseline")

    def by_key(self, key: str) -> Experiment:
        return next(e for e in self.experiments if e.key == key)


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise DataIntegrityError(f"missing CSV: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        # The historical CSV used ``were`` for several months.  Accept both
        # names without rewriting the committed file.
        if "wer" not in row and "were" in row:
            row["wer"] = row["were"]
        if "loops" not in row and "loop_truncations" in row:
            row["loops"] = row["loop_truncations"]
    return rows


def _load_json(path: Path) -> dict:
    if not path.exists():
        raise DataIntegrityError(f"missing JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def _float(value: str | float | None) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.upper() in {"NA", "N/A", "NONE", "NULL"}:
        return None
    return float(text)


def _int(value: str | int | None, default: int | None = None) -> int | None:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    return int(float(text))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DataIntegrityError(message)


def _assert_close(actual: float, expected: float, label: str, tolerance: float = 0.0051) -> None:
    _require(
        math.isclose(actual, expected, rel_tol=0.0, abs_tol=tolerance),
        f"{label}: CSV says {expected:.6f}, artifact says {actual:.6f}",
    )


def _parse_step(value: str | int | None, payload: dict) -> int:
    if value is None:
        return int(payload.get("step") or 0)
    text = str(value).strip().lower()
    text = text.removeprefix("step")
    if text in {"last", "final"}:
        return int(payload.get("step") or 0)
    return int(float(text))


def _quantized(payload: dict) -> dict:
    conditions = payload.get("conditions") or {}
    quant = conditions.get("quantized")
    _require(isinstance(quant, dict), f"no quantized condition in {payload.get('checkpoint', '?')}")
    return quant


def _load_eval_from_row(
    row: dict[str, str],
    *,
    expected_n: int | None = None,
    expected_split: str | None = None,
) -> EvalResult | None:
    """Cross-check a CSV evaluation row against the JSON it names."""
    status = (row.get("status") or "").strip().upper()
    artifact_text = (row.get("artifact") or "").strip()
    wer_text = (row.get("wer") or "").strip()

    if status == "NOT_RUN":
        # A not-run row must not carry a WER; a missing artifact is expected.
        _require(not wer_text, f"NOT_RUN row carries a WER: {row}")
        return None

    _require(bool(artifact_text), f"completed row has no artifact: {row}")
    _require(bool(wer_text), f"completed row has no WER: {row}")
    path = _resolve(artifact_text)
    _require(path.exists(), f"artifact missing for completed row: {path}")
    payload = _load_json(path)
    quant = _quantized(payload)

    artifact_wer = float(quant["wer"])
    csv_wer = float(wer_text)
    _assert_close(artifact_wer, csv_wer, f"{artifact_text} WER")

    split = (row.get("split") or payload.get("config") or "").strip()
    if expected_split:
        _require(split == expected_split, f"{artifact_text}: split {split!r} != {expected_split!r}")
    if payload.get("config") and split:
        _require(
            str(payload["config"]).strip() == split,
            f"{artifact_text}: config {payload['config']!r} != split {split!r}",
        )

    n = _int(payload.get("n"))
    if expected_n is not None:
        _require(n == expected_n, f"{artifact_text}: n={n}, expected {expected_n}")
    elif row.get("n"):
        _require(n == _int(row["n"]), f"{artifact_text}: n={n}, CSV says {row['n']}")

    chunk_ms = _int(payload.get("chunk_ms"), 0) or 0
    if row.get("chunk_ms"):
        _require(chunk_ms == _int(row["chunk_ms"]), f"{artifact_text}: chunk mismatch")

    loops = None
    lsp = quant.get("lsp") or {}
    if lsp.get("loop_truncations") is not None:
        loops = int(lsp["loop_truncations"])
        if row.get("loops"):
            _require(loops == _int(row["loops"]), f"{artifact_text}: loop count mismatch")

    rtf = _float(quant.get("rtf_decode"))
    if row.get("rtf") and rtf is not None:
        csv_rtf = float(row["rtf"])
        _require(
            math.isclose(rtf, csv_rtf, rel_tol=0.02, abs_tol=0.02),
            f"{artifact_text}: RTF {rtf} vs CSV {csv_rtf}",
        )

    return EvalResult(
        split=split,
        n=int(n or expected_n or 0),
        wer=artifact_wer,
        cer=float(quant.get("cer", float("nan"))),
        loops=loops,
        rtf=rtf,
        artifact=artifact_text,
        checkpoint=str(payload.get("checkpoint", row.get("checkpoint", ""))),
        step=_parse_step(row.get("step"), payload),
        chunk_ms=chunk_ms,
        status=status,
        notes=(row.get("notes") or "").strip(),
    )


# ---------------------------------------------------------------------------
# Current matrix
# ---------------------------------------------------------------------------
_CURRENT_META = {
    "baseline": (
        "Baseline (b12, step 1600)",
        "CONTROL",
        "control",
    ),
    "qec": (
        "QEC (λ = 0.5)",
        "REJECTED",
        "rejected — both splits worse",
    ),
    "ct25": (
        "Co-training 25%",
        "REJECTED",
        "rejected — clean/other trade-off",
    ),
    "ct125": (
        "Co-training 12.5%",
        "REJECTED",
        "rejected — clean regression",
    ),
    "mixed": (
        "Mixed k-fp16",
        "REJECTED",
        "rejected — clean collapse; other NOT RUN",
    ),
}

_PACKED_FILES = {
    "baseline": "packed_size_aligned17b12_step1600.json",
    "qec": "packed_size_qec_step1600.json",
    "ct25": "packed_size_cotrain_step1600.json",
    "ct125": "packed_size_cotrain12_step1600.json",
    "mixed": "packed_size_mixed_k_step1600.json",
}


def _current_key(row: dict[str, str]) -> str | None:
    experiment = (row.get("experiment") or "").strip()
    arm = (row.get("arm") or "").strip()
    if experiment == "baseline":
        return "baseline"
    if experiment == "QEC":
        return "qec"
    if experiment == "co-training" and arm == "ct25":
        return "ct25"
    if experiment == "co-training" and arm == "ct12.5":
        return "ct125"
    if experiment == "mixed-precision":
        return "mixed"
    return None


def _load_packed(key: str, row: dict[str, str]) -> tuple[int, float, int, float, str]:
    filename = _PACKED_FILES[key]
    payload = _load_json(ARTIFACTS / filename)
    packed = int(payload["compressed_bytes"])
    effective = float(payload["effective_bits_per_param"])
    quantized_layers = int(payload["quantized_layers"])
    _require(
        "2-bit slots" in str(payload.get("quantization", "")),
        f"{key}: unexpected quantization format",
    )
    csv_packed = _int(row.get("packed_bytes"))
    if csv_packed is not None:
        _require(
            packed == csv_packed,
            f"{key}: packed size {packed} != CSV {csv_packed}",
        )
    csv_effective = _float(row.get("effective_bits_per_param"))
    if csv_effective is not None:
        _assert_close(effective, csv_effective, f"{key} effective bits", tolerance=0.001)
    _require(
        "Serialized representation only" in str(payload.get("note", "")),
        f"{key}: packed-size artifact must state that it is serialization-only",
    )
    return packed, effective, quantized_layers, TERNARY_WEIGHT_BITS, f"artifacts/stage1/{filename}"


def load_current_experiments() -> tuple[Experiment, ...]:
    rows = _read_csv(CURRENT_CSV)
    grouped: dict[str, dict[str, dict[str, str]]] = {}
    for row in rows:
        if _int(row.get("n")) != CURRENT_N:
            continue
        key = _current_key(row)
        if key is None:
            continue
        split = (row.get("split") or "").strip()
        grouped.setdefault(key, {})[split] = row

    _require(set(grouped) == set(_CURRENT_META), f"current matrix keys: {sorted(grouped)}")
    experiments: list[Experiment] = []
    for key in ("baseline", "qec", "ct25", "ct125", "mixed"):
        split_rows = grouped[key]
        _require("clean" in split_rows, f"{key}: missing clean row")
        clean = _load_eval_from_row(split_rows["clean"], expected_n=CURRENT_N, expected_split="clean")
        other_row = split_rows.get("other")
        other = None
        other_status = "MISSING"
        if other_row is not None:
            other_status = (other_row.get("status") or "").strip().upper()
            other = _load_eval_from_row(other_row, expected_n=CURRENT_N, expected_split="other")
        label, status, status_note = _CURRENT_META[key]
        packed, effective, quantized_layers, weight_bits, packed_source = _load_packed(
            key, split_rows["clean"]
        )
        _require(clean is not None, f"{key}: clean evaluation missing")
        if key == "mixed":
            _require(other is None and other_status == "NOT_RUN", "mixed other must stay NOT RUN")
        else:
            # ``REJECTED`` is the scientific verdict on an evaluation that did
            # run; it is not a completion flag.  Only NOT_RUN means no number.
            _require(
                other is not None and other_status != "NOT_RUN",
                f"{key}: other split missing",
            )
        experiments.append(
            Experiment(
                key=key,
                label=label,
                status=status,
                clean=clean,
                other=other,
                packed_bytes=packed,
                effective_bits=effective,
                quantized_layers=quantized_layers,
                weight_bits=weight_bits,
                branch=split_rows["clean"].get("branch", ""),
                commit=split_rows["clean"].get("commit", ""),
                config=split_rows["clean"].get("config", ""),
                status_note=status_note,
                other_status=other_status,
                packed_source=packed_source,
            )
        )
    return tuple(experiments)


def load_baseline_100() -> BaselineReference | None:
    """Load the optional 100-utt baseline reference.

    Those two rows were produced on the ``state-distill`` branch.  Their
    artifacts are not present on every branch that carries the CSV, so the
    reference is loaded only when both JSONs are actually available.  No chart
    uses it in the 50-utt comparison; this avoids silently mixing subsets.
    """
    rows = _read_csv(CURRENT_CSV)
    selected: dict[str, dict[str, str]] = {}
    for row in rows:
        if _current_key(row) == "baseline" and _int(row.get("n")) == BASELINE_100_N:
            selected[(row.get("split") or "").strip()] = row
    if set(selected) != {"clean", "other"}:
        return None
    if not all(_resolve(row.get("artifact") or "").exists() for row in selected.values()):
        return None
    clean = _load_eval_from_row(selected["clean"], expected_n=BASELINE_100_N, expected_split="clean")
    other = _load_eval_from_row(selected["other"], expected_n=BASELINE_100_N, expected_split="other")
    _require(clean is not None and other is not None, "baseline 100-utt reference missing")
    return BaselineReference(
        clean=clean,
        other=other,
        note="100-utt reference only; it is a different subset from the 50-utt matrix and is not ranked.",
    )


# ---------------------------------------------------------------------------
# Historical quantization arms
# ---------------------------------------------------------------------------
_HISTORICAL_META = {
    "b21": {
        "label": "g64 ternary",
        "step": "step2000",
        "weight_bits": 2.25,
        "layers": 196,
        "params": ALL_QUANTIZED_PARAMS,
        "packed_note": "packed size not separately measured; 2.25 bpw includes group scales",
        "status_note": "rejected — other 21.48",
    },
    "b20": {
        "label": "2-bit (4 levels)",
        "step": "step2000",
        "weight_bits": 2.0,
        "layers": 196,
        "params": ALL_QUANTIZED_PARAMS,
        "packed_note": "not separately measured; same 2-bit slots as ternary",
        "status_note": "rejected — both splits worse",
    },
    "b17": {
        "label": "FFN-only ternary",
        "step": "step2000",
        "weight_bits": 2.0,
        "layers": 84,
        "params": FFN_QUANTIZED_PARAMS,
        "packed_note": "not separately measured; 84 of 196 projections quantized",
        "status_note": "rejected — catastrophic",
    },
}


def _effective_bits(quantized_params: int, weight_bits: float) -> float:
    total_bits = quantized_params * weight_bits + (TOTAL_PARAMS - quantized_params) * 16.0
    return total_bits / TOTAL_PARAMS


def load_historical_arms() -> tuple[HistoricalArm, ...]:
    rows = _read_csv(STAGE1_CSV)
    arms: list[HistoricalArm] = []
    for key, meta in _HISTORICAL_META.items():
        selected: dict[str, dict[str, str]] = {}
        for row in rows:
            if (row.get("arm") or "").strip() == key and (row.get("checkpoint_step") or "").strip() == meta["step"]:
                selected[(row.get("split") or "").strip()] = row
        _require(set(selected) == {"clean", "other"}, f"{key} {meta['step']}: missing split")
        clean = _load_eval_from_row(selected["clean"], expected_n=CURRENT_N, expected_split="clean")
        other = _load_eval_from_row(selected["other"], expected_n=CURRENT_N, expected_split="other")
        _require(clean is not None and other is not None, f"{key}: evaluation missing")
        arms.append(
            HistoricalArm(
                key=key,
                label=str(meta["label"]),
                clean=clean,
                other=other,
                weight_bits=float(meta["weight_bits"]),
                quantized_layers=int(meta["layers"]),
                quantized_params=int(meta["params"]),
                effective_bits=_effective_bits(int(meta["params"]), float(meta["weight_bits"])),
                packed_gb=None,
                packed_note=str(meta["packed_note"]),
                status_note=str(meta["status_note"]),
            )
        )
    return tuple(arms)


# ---------------------------------------------------------------------------
# Training histories
# ---------------------------------------------------------------------------
_TRAINING_RUNS = {
    "baseline": {
        "label": "Baseline (b12)",
        "file": "stage1_decoder_attn_ffn_bw1.58_gNone_lr2.5e-06_adamw_delay_ls1_n2400.json",
        "source": "json",
    },
    "qec": {
        "label": "QEC (λ=0.5)",
        "file": "stage1_decoder_attn_ffn_bw1.58_gNone_lr2.5e-06_adamw_delay_ls1_n2400_qec0.5_s1.json",
        "source": "json",
    },
    "ct25": {
        "label": "Co-training 25%",
        "file": "stage1_decoder_attn_ffn_bw1.58_gNone_lr2.5e-06_adamw_delay_ls1_n2400_ct4.json",
        "source": "json",
    },
    "ct125": {
        "label": "Co-training 12.5%",
        "file": "run_summary_cotrain12_step1600.json",
        "source": "summary",
    },
    "mixed": {
        "label": "Mixed k-fp16",
        "file": "run_summary_mixed_k_step1600.json",
        "source": "summary",
    },
}


def _parse_eval_log(path: Path) -> tuple[dict, ...]:
    if not path.exists():
        return ()
    records: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("EVAL "):
            continue
        try:
            record = json.loads(line[len("EVAL ") :])
        except json.JSONDecodeError:
            continue
        if record.get("step") is not None:
            records.append(record)
    return tuple(records)


def load_training_runs() -> tuple[TrainingRun, ...]:
    runs: list[TrainingRun] = []
    for key, meta in _TRAINING_RUNS.items():
        path = ARTIFACTS / str(meta["file"])
        payload = _load_json(path)
        history = payload.get("history") or []
        _require(bool(history), f"{meta['file']}: no history")
        training_records: list[dict] = []
        readouts: list[dict] = []
        for record in history:
            step = record.get("step")
            if step is None or int(step) > 2000:
                continue
            if record.get("ce") is not None and record.get("kl") is not None:
                training_records.append(record)
            if record.get("fp16_wer") is not None:
                readouts.append(record)
        if meta["source"] == "summary":
            # The reconstructed summaries kept the per-step training rows but
            # not the periodic EVAL rows; those are still in the committed log.
            log_text = payload.get("training_log") or ""
            log_path = _resolve(str(log_text)) if log_text else Path()
            readouts = list(_parse_eval_log(log_path))
            _require(bool(readouts), f"{meta['file']}: no EVAL lines in {log_path}")
        _require(bool(training_records), f"{meta['file']}: no training records")
        # The trainer logs every five steps (1, 6, …, 1596, 1601); the
        # step-1600 checkpoint lands between logged rows.  Accept the nearest
        # record rather than pretending 1600 itself was logged.
        _require(
            any(abs(int(record.get("step", -1)) - 1600) <= 5 for record in training_records),
            f"{meta['file']}: no record near step 1600",
        )
        _require(
            not any(
                record.get(field) is not None and not math.isfinite(float(record[field]))
                for record in training_records
                for field in ("ce", "kl", "loss", "max_grad_norm")
            ),
            f"{meta['file']}: non-finite training value",
        )
        runs.append(
            TrainingRun(
                key=key,
                label=str(meta["label"]),
                color_key=key,
                history=tuple(training_records),
                readouts=tuple(readouts),
                selected_step=1600,
                note="",
            )
        )
    return tuple(runs)


# ---------------------------------------------------------------------------
# Quantizer reconstruction and layer sensitivity
# ---------------------------------------------------------------------------
def load_quantizer_errors() -> tuple[QuantizerError, ...]:
    payload = _load_json(QUANT_ERROR_JSON)
    overall = payload.get("overall") or {}
    wanted = (
        ("ternary tensor", "ternary_tensor", "ternary"),
        ("ternary g64", "ternary_g64", "ternary"),
        ("ternary g128", "ternary_g128", "ternary"),
        ("binary tensor", "binary_tensor", "binary"),
        ("binary g64", "binary_g64", "binary"),
        ("binary g128", "binary_g128", "binary"),
    )
    errors = []
    for label, key, family in wanted:
        _require(key in overall, f"diag_quant_error.json missing {key}")
        errors.append(QuantizerError(label, float(overall[key]), family))
    _require(overall.get("bf16_roundtrip") == 0.0, "bf16 round-trip error should be zero")
    return tuple(errors)


def load_sensitivity() -> tuple[
    tuple[SensitivityComponent, ...], tuple[SensitivityLayer, ...], Mapping[str, object]
]:
    payload = _load_json(SENSITIVITY_JSON)
    components = payload.get("components") or {}
    layers = payload.get("layers") or []
    _require(bool(components), "layer_sensitivity.json has no components")
    _require(bool(layers), "layer_sensitivity.json has no layers")
    param_total = sum(int(component["params"]) for component in components.values())
    component_records = []
    for name, component in components.items():
        component_records.append(
            SensitivityComponent(
                name=name,
                layers=int(component["layers"]),
                params=int(component["params"]),
                task_impact_share=float(component["task_impact_share"]),
                param_share=int(component["params"]) / param_total,
                local_relative_error=float(component["local_relative_error"]),
            )
        )
    _assert_close(
        sum(component.task_impact_share for component in component_records),
        1.0,
        "sensitivity task-impact shares",
        tolerance=1e-6,
    )
    layer_records = []
    for layer in layers:
        name = str(layer["name"])
        layer_records.append(
            SensitivityLayer(
                name=name,
                component=str(layer["component"]),
                params=int(layer["params"]),
                local_relative_error=float(layer["local_relative_error"]),
                task_impact_share=float(layer["task_impact_share"]),
                layer_index=int(name.split(".layers.")[1].split(".")[0]) if ".layers." in name else -1,
            )
        )
    meta = {
        "method": payload.get("method"),
        "checkpoint": payload.get("checkpoint"),
        "checkpoint_step": payload.get("checkpoint_step"),
        "policy": payload.get("policy"),
        "bit_width": payload.get("bit_width"),
        "chunk_ms": payload.get("chunk_ms"),
        "calibration_utterances": payload.get("calibration_utterances"),
        "calibration_examples": payload.get("calibration_examples"),
        "mean_calibration_loss": payload.get("mean_calibration_loss"),
    }
    return tuple(component_records), tuple(layer_records), meta


# ---------------------------------------------------------------------------
# Streaming recipe history (0.6B) and fp16 reference
# ---------------------------------------------------------------------------
_STREAMING_STAGES = (
    ("Ternary prefix (first attempt)", "streaming_ternary_prefix_quantized.json", "ternary"),
    ("+ DAgger", "streaming_opd_quantized.json", "ternary"),
    ("+ distill v1", "streaming_opd_distill_quantized.json", "ternary"),
    ("+ distill v2", "streaming_opd_distill2_quantized.json", "ternary"),
    ("+ distill v3", "streaming_opd_distill3_quantized.json", "ternary"),
    ("+ LSP loop policy", "streaming_opd_lspdistill3_quantized.json", "ternary"),
    ("Aligned targets", "streaming_opd_aligned2_quantized.json", "ternary"),
    ("Aligned + binary readout", "streaming_opd_aligned2bin_quantized.json", "binary"),
    ("Aligned + longer cycle (AL5)", "streaming_al5_step1000.json", "ternary"),
    ("Aligned + longer cycle (AL8)", "streaming_opd_al8s1000_quantized.json", "ternary"),
)


def load_streaming_history() -> tuple[StreamingPoint, ...]:
    points: list[StreamingPoint] = []
    for stage, filename, kind in _STREAMING_STAGES:
        path = ARTIFACTS / filename
        payload = _load_json(path)
        quant = _quantized(payload)
        _require(int(payload.get("n", 0)) == CURRENT_N, f"{filename}: expected 50 utts")
        _require(int(payload.get("chunk_ms", 0)) == 320, f"{filename}: expected 320 ms")
        points.append(
            StreamingPoint(
                stage=stage,
                label=stage,
                wer=float(quant["wer"]),
                artifact=f"artifacts/stage1/{filename}",
                model="0.6B",
                chunk_ms=int(payload["chunk_ms"]),
                n=int(payload["n"]),
                kind=kind,
                split="clean",
            )
        )
    # The best 0.6B pair's other-split result; plotted only as an annotation so
    # the clean trajectory is not silently mixed with the other split.
    other_path = ARTIFACTS / "streaming_opd_al8s1000_other_quantized.json"
    other_payload = _load_json(other_path)
    other_quant = _quantized(other_payload)
    _require(int(other_payload.get("n", 0)) == CURRENT_N, "AL8 other: expected 50 utts")
    _require(int(other_payload.get("chunk_ms", 0)) == 320, "AL8 other: expected 320 ms")
    points.append(
        StreamingPoint(
            stage="Aligned + longer cycle (AL8) — other",
            label="AL8 other",
            wer=float(other_quant["wer"]),
            artifact="artifacts/stage1/streaming_opd_al8s1000_other_quantized.json",
            model="0.6B",
            chunk_ms=int(other_payload["chunk_ms"]),
            n=int(other_payload["n"]),
            kind="ternary",
            split="other",
        )
    )
    return tuple(points)


def load_fp16_reference() -> Fp16Reference:
    rows = _read_csv(GATE_CSV)
    selected: dict[str, dict[str, str]] = {}
    for row in rows:
        if (
            row.get("model", "").endswith("1.7B")
            and row.get("mode") == "streaming"
            and _int(row.get("chunk_ms")) == 320
            and _int(row.get("n")) == 500
        ):
            # The gate CSV uses ``config`` for clean/other and ``split`` for
            # the LibriSpeech test split.
            selected[(row.get("config") or "").strip()] = row
    _require(set(selected) == {"clean", "other"}, "Stage-0 gate CSV: missing fp16 streaming rows")
    clean = float(selected["clean"]["wer"])
    other = float(selected["other"]["wer"])
    _assert_close(clean, 2.2410, "stage0 fp16 clean WER", tolerance=0.0001)
    _assert_close(other, 4.6076, "stage0 fp16 other WER", tolerance=0.0001)
    return Fp16Reference(
        clean_wer=clean,
        other_wer=other,
        n=500,
        source="artifacts/stage0/gate_results.csv",
        note="fp16 1.7B, streaming 320 ms, 500-utt subsample; a different subset from the 50-utt matrix.",
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def load_dataset() -> Dataset:
    experiments = load_current_experiments()
    baseline_100 = load_baseline_100()
    historical = load_historical_arms()
    training = load_training_runs()
    quantizer_errors = load_quantizer_errors()
    components, layers, sensitivity_meta = load_sensitivity()
    streaming_history = load_streaming_history()
    fp16_reference = load_fp16_reference()
    return Dataset(
        experiments=experiments,
        baseline_100=baseline_100,
        historical=historical,
        training=training,
        quantizer_errors=quantizer_errors,
        sensitivity_components=components,
        sensitivity_layers=layers,
        sensitivity_meta=sensitivity_meta,
        streaming_history=streaming_history,
        fp16_reference=fp16_reference,
    )


def delta_vs_baseline(dataset: Dataset) -> dict[str, dict[str, float | None]]:
    """Signed ΔWER for every candidate, in WER points (negative is better)."""
    baseline = dataset.baseline
    _require(baseline.clean is not None and baseline.other is not None, "baseline missing")
    out: dict[str, dict[str, float | None]] = {}
    for experiment in dataset.experiments:
        if experiment.is_baseline:
            continue
        out[experiment.key] = {
            "clean": (
                experiment.clean.wer - baseline.clean.wer
                if experiment.clean is not None
                else None
            ),
            "other": (
                experiment.other.wer - baseline.other.wer
                if experiment.other is not None
                else None
            ),
        }
    return out


def best_candidates(dataset: Dataset) -> dict[str, Experiment | None]:
    """Best split records and joint record inside the current 50-utt matrix.

    A joint candidate must beat the baseline on *both* splits.  Nothing is
    inferred for a split that was not run.
    """
    candidates = [experiment for experiment in dataset.experiments if not experiment.is_baseline]
    baseline = dataset.baseline
    clean_pool = [experiment for experiment in dataset.experiments if experiment.clean is not None]
    other_pool = [experiment for experiment in dataset.experiments if experiment.other is not None]
    best_clean = min(clean_pool, key=lambda experiment: experiment.clean.wer)  # type: ignore[union-attr]
    best_other = min(other_pool, key=lambda experiment: experiment.other.wer)  # type: ignore[union-attr]
    joint = [
        experiment
        for experiment in candidates
        if experiment.has_both
        and experiment.clean.wer < baseline.clean.wer  # type: ignore[union-attr]
        and experiment.other.wer < baseline.other.wer  # type: ignore[union-attr]
    ]
    best_joint = min(joint, key=lambda experiment: experiment.clean.wer + experiment.other.wer) if joint else None
    return {"clean": best_clean, "other": best_other, "joint": best_joint}


def best_single_split_historical(dataset: Dataset) -> dict[str, HistoricalArm | None]:
    """The best historical clean/other arms, outside the current matrix."""
    clean = min(dataset.historical, key=lambda arm: arm.clean.wer, default=None)
    other = min(dataset.historical, key=lambda arm: arm.other.wer, default=None)
    return {"clean": clean, "other": other}


def summarize(dataset: Dataset) -> dict[str, object]:
    """Compact machine-readable summary used by the manifest and tests."""
    baseline = dataset.baseline
    best = best_candidates(dataset)
    return {
        "baseline": {
            "clean": baseline.clean.wer,  # type: ignore[union-attr]
            "other": baseline.other.wer,  # type: ignore[union-attr]
            "n": baseline.clean.n,  # type: ignore[union-attr]
        },
        "baseline_100": (
            {
                "clean": dataset.baseline_100.clean.wer,
                "other": dataset.baseline_100.other.wer,
                "n": dataset.baseline_100.clean.n,
            }
            if dataset.baseline_100 is not None
            else None
        ),
        "gate": {"clean": GATE_CLEAN, "other": GATE_OTHER},
        "best_clean": best["clean"].key if best["clean"] else None,
        "best_other": best["other"].key if best["other"] else None,
        "best_joint": best["joint"].key if best["joint"] else None,
        "promotion": "NONE",
        "experiments": {
            experiment.key: {
                "clean": experiment.clean_wer,
                "other": experiment.other_wer,
                "status": experiment.status,
                "other_status": experiment.other_status,
                "packed_bytes": experiment.packed_bytes,
                "effective_bits": experiment.effective_bits,
                "quantized_layers": experiment.quantized_layers,
                "weight_bits": experiment.weight_bits,
            }
            for experiment in dataset.experiments
        },
    }
