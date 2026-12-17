"""P2 robustness evaluation: streaming ASR under realistic degradations.

Runs the production streaming session (``StatefulStreamingSession``, 320 ms
chunks, 0.5 s current segment, 0.8 s left / 0.32 s right context, two-pass
finalize) on the pinned dev/test subsets after applying deterministic audio
conditions:

- ``clean``: unmodified audio (always evaluated as the paired baseline).
- ``white10`` / ``white5``: additive white Gaussian noise at 10 / 5 dB SNR.
- ``babble10`` / ``babble5`` / ``babble0``: mix of K=8 random *training*
  utterances at 10 / 5 / 0 dB SNR.  Eval utterance IDs are explicitly excluded
  from the babble bank and the selection is deterministic by seed.
- ``reverb03`` / ``reverb06``: synthetic exponentially decaying noise RIR with
  T60 = 0.3 / 0.6 s, energy-normalized, applied by FFT convolution (length
  preserving).
- ``telephone8k``: 16 kHz -> 8 kHz -> 16 kHz round trip (narrow-band).

All pure helpers are deterministic and numpy-only (except the telephone
round-trip, which reuses the serving audio resampler).  Paired bootstrap CIs
against ``clean`` resample utterances (10,000 draws, seed 0).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import jiwer
import numpy as np

from onebit_asr.data.text import normalize_text

ROOT = Path(__file__).resolve().parent.parent

SAMPLE_RATE = 16_000
CHUNK_MS = 320
CURRENT_S = 0.5
LEFT_S = 0.8
RIGHT_S = 0.32

BABBLE_K = 8
BABBLE_POOL = 32
BOOTSTRAP_REPEATS = 10_000
BOOTSTRAP_SEED = 0

DEFAULT_CONDITIONS = (
    "clean",
    "white10",
    "white5",
    "babble10",
    "babble5",
    "babble0",
    "reverb03",
    "reverb06",
    "telephone8k",
)

CONDITIONS: dict[str, dict] = {
    "clean": {"kind": "clean"},
    "white10": {"kind": "white", "snr_db": 10.0},
    "white5": {"kind": "white", "snr_db": 5.0},
    "babble10": {"kind": "babble", "snr_db": 10.0, "k": BABBLE_K},
    "babble5": {"kind": "babble", "snr_db": 5.0, "k": BABBLE_K},
    "babble0": {"kind": "babble", "snr_db": 0.0, "k": BABBLE_K},
    "reverb03": {"kind": "reverb", "t60_s": 0.3},
    "reverb06": {"kind": "reverb", "t60_s": 0.6},
    "telephone8k": {"kind": "telephone", "narrowband_rate": 8_000},
}


# ---------------------------------------------------------------------------
# Deterministic pure helpers
# ---------------------------------------------------------------------------


def stable_seed(base_seed: int, *parts: object) -> int:
    """Deterministic 64-bit seed derived from a base seed and string parts.

    Uses SHA-256 rather than Python's salted ``hash`` so results are identical
    across processes/machines.
    """
    payload = "|".join([str(int(base_seed)), *(str(p) for p in parts)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _as_float32(audio: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(audio, dtype=np.float32))


def _rms(audio: np.ndarray) -> float:
    audio = np.asarray(audio, dtype=np.float64)
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio))))


def _fit_length(audio: np.ndarray, length: int) -> np.ndarray:
    """Tile/crop ``audio`` to exactly ``length`` samples."""
    if length <= 0:
        return np.zeros(0, dtype=np.float32)
    audio = _as_float32(audio)
    if audio.size == 0:
        raise ValueError("cannot fit an empty signal to a positive length")
    if audio.size < length:
        audio = np.tile(audio, int(np.ceil(length / audio.size)))
    return _as_float32(audio[:length])


def mix_at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Return ``signal + scaled_noise`` with exact target SNR in dB.

    SNR is defined over the utterance: ``10 * log10(mean(signal^2) /
    mean(added_noise^2))``.  The noise is tiled/cropped to the signal length.
    """
    signal = _as_float32(signal)
    noise = np.asarray(noise, dtype=np.float32)
    if signal.size == 0 or noise.size == 0:
        raise ValueError("signal and noise must be non-empty")
    noise = _fit_length(noise, signal.size)
    signal_rms = _rms(signal)
    noise_rms = _rms(noise)
    if signal_rms == 0.0:
        raise ValueError("signal has zero energy; SNR is undefined")
    if noise_rms == 0.0:
        raise ValueError("noise has zero energy; SNR is undefined")
    target_noise_rms = signal_rms / (10.0 ** (float(snr_db) / 20.0))
    scaled = noise * np.float32(target_noise_rms / noise_rms)
    return _as_float32(signal + scaled)


def synthetic_rir(
    sample_rate: int, t60_s: float, seed: int
) -> np.ndarray:
    """Deterministic synthetic RIR (numpy only), unit energy.

    Exponentially decaying Gaussian noise over ``round(sample_rate * t60_s)``
    samples; amplitude decays by 60 dB at ``t60_s``.
    """
    if sample_rate <= 0 or t60_s <= 0:
        raise ValueError("sample_rate and t60_s must be positive")
    length = max(1, int(round(sample_rate * t60_s)))
    rng = np.random.default_rng(int(seed))
    noise = rng.standard_normal(length).astype(np.float64)
    t = np.arange(length, dtype=np.float64) / float(sample_rate)
    decay = 10.0 ** (-3.0 * t / float(t60_s))
    rir = noise * decay
    energy = float(np.sum(rir * rir))
    if energy <= 0.0:
        raise ValueError("synthetic RIR has zero energy")
    rir = rir / np.sqrt(energy)
    return _as_float32(rir)


def apply_reverb(audio: np.ndarray, rir: np.ndarray) -> np.ndarray:
    """Convolve ``audio`` with ``rir`` via FFT, preserving input length."""
    audio = _as_float32(audio)
    rir = _as_float32(rir)
    if rir.size == 0:
        raise ValueError("RIR must be non-empty")
    if audio.size == 0:
        return audio.copy()
    n_out = audio.size + rir.size - 1
    nfft = 1 << (n_out - 1).bit_length()
    spectrum = np.fft.rfft(audio, nfft) * np.fft.rfft(rir, nfft)
    wet = np.fft.irfft(spectrum, nfft)[: audio.size]
    return _as_float32(wet)


def telephone_roundtrip(
    audio: np.ndarray, sample_rate: int = SAMPLE_RATE,
    narrowband_rate: int = 8_000,
) -> np.ndarray:
    """Resample down to 8 kHz and back to 16 kHz, preserving sample count."""
    from onebit_asr.serving.audio import resample_mono

    audio = _as_float32(audio)
    if audio.size == 0:
        return audio.copy()
    if sample_rate == narrowband_rate:
        return audio.copy()
    low = resample_mono(audio, sample_rate, narrowband_rate)
    out = resample_mono(low, narrowband_rate, sample_rate)
    if out.size > audio.size:
        out = out[: audio.size]
    elif out.size < audio.size:
        out = np.pad(out, (0, audio.size - out.size))
    return _as_float32(out)


def build_babble_bank(
    train_samples: list[dict], eval_ids: tuple[str, ...] | list[str] | set[str] = (),
    *, k: int = BABBLE_K,
) -> list[dict]:
    """Filter training utterances for babble, strictly excluding eval IDs.

    Duplicate training IDs are dropped.  Raises if fewer than ``k`` utterances
    remain so babble can never silently fall back to eval data.
    """
    eval_set = {str(x) for x in eval_ids}
    bank: list[dict] = []
    seen: set[str] = set()
    for sample in train_samples:
        sid = str(sample.get("id", ""))
        if not sid or sid in eval_set or sid in seen:
            continue
        audio = np.asarray(sample.get("audio"), dtype=np.float32)
        if audio.size == 0:
            continue
        bank.append(sample)
        seen.add(sid)
    if len(bank) < int(k):
        raise ValueError(
            f"babble bank needs at least {int(k)} non-eval training utterances; "
            f"got {len(bank)}"
        )
    return bank


def select_babble_sources(
    bank: list[dict], seed: int, key: str = "", k: int = BABBLE_K
) -> list[dict]:
    """Deterministically choose ``k`` babble utterances from the train bank."""
    k = int(k)
    if k <= 0:
        raise ValueError("k must be positive")
    if len(bank) < k:
        raise ValueError(f"babble bank has {len(bank)} utterances, need {k}")
    rng = np.random.default_rng(stable_seed(seed, "babble-select", key))
    indices = rng.choice(len(bank), size=k, replace=False)
    return [bank[int(i)] for i in indices]


def synthesize_babble(
    length: int, bank: list[dict], *, seed: int, key: str = "",
    k: int = BABBLE_K,
) -> np.ndarray:
    """Mix K deterministic random training utterances into a length signal."""
    length = int(length)
    if length <= 0:
        return np.zeros(0, dtype=np.float32)
    selected = select_babble_sources(bank, seed, key, k=k)
    offset_rng = np.random.default_rng(stable_seed(seed, "babble-offset", key))
    mix = np.zeros(length, dtype=np.float64)
    for sample in selected:
        src = _as_float32(sample["audio"])
        if src.size == 0:
            raise ValueError("babble source utterance is empty")
        if src.size < length:
            src = np.tile(src, int(np.ceil(length / src.size)))
        max_start = src.size - length
        start = int(offset_rng.integers(0, max_start + 1)) if max_start > 0 else 0
        mix += src[start:start + length]
    return _as_float32(mix / float(k))


def apply_condition(
    audio: np.ndarray, condition: str, *, seed: int, key: str = "",
    babble_bank: list[dict] | None = None, k: int = BABBLE_K,
) -> np.ndarray:
    """Apply one named condition deterministically.

    White noise / babble realizations are keyed by utterance (not by SNR
    level), so the 10/5/0 dB ladder is paired on the same noise or babble.
    """
    audio = _as_float32(audio)
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    spec = CONDITIONS[condition]
    kind = spec["kind"]
    if kind == "clean":
        return audio.copy()
    if kind == "white":
        rng = np.random.default_rng(stable_seed(seed, "white", key))
        noise = rng.standard_normal(audio.size).astype(np.float32)
        return mix_at_snr(audio, noise, spec["snr_db"])
    if kind == "babble":
        if babble_bank is None:
            raise ValueError("babble condition requires babble_bank")
        babble = synthesize_babble(
            audio.size, babble_bank, seed=seed, key=key, k=int(spec.get("k", k))
        )
        return mix_at_snr(audio, babble, spec["snr_db"])
    if kind == "reverb":
        rir = synthetic_rir(
            SAMPLE_RATE, spec["t60_s"], stable_seed(seed, "reverb", key)
        )
        return apply_reverb(audio, rir)
    if kind == "telephone":
        return telephone_roundtrip(
            audio, SAMPLE_RATE, int(spec.get("narrowband_rate", 8_000))
        )
    raise ValueError(f"unsupported condition kind {kind!r}")


def utterance_error_counts(reference: str, hypothesis: str) -> dict:
    """Word/character error and reference-unit counts for one utterance."""
    ref = normalize_text(reference or "")
    hyp = normalize_text(hypothesis or "")
    words = jiwer.process_words([ref], [hyp])
    chars = jiwer.process_characters([ref], [hyp])
    return {
        "word_errors": int(words.substitutions + words.deletions + words.insertions),
        "word_ref": int(words.hits + words.substitutions + words.deletions),
        "char_errors": int(chars.substitutions + chars.deletions + chars.insertions),
        "char_ref": int(chars.hits + chars.substitutions + chars.deletions),
    }


def aggregate_corpus(refs: list[str], hypotheses: list[str]) -> dict:
    """Corpus WER/CER after normalizing both sides identically."""
    if len(refs) != len(hypotheses):
        raise ValueError("refs and hypotheses must have the same length")
    if not refs:
        return {"n": 0, "wer": None, "cer": None}
    norm_refs = [normalize_text(r or "") for r in refs]
    norm_hyps = [normalize_text(h or "") for h in hypotheses]
    return {
        "n": len(norm_refs),
        "wer": float(jiwer.wer(norm_refs, norm_hyps)),
        "cer": float(jiwer.cer(norm_refs, norm_hyps)),
    }


def count_changed(baseline: list[str], condition: list[str]) -> int:
    """Number of utterances whose normalized hypothesis changed vs baseline."""
    if len(baseline) != len(condition):
        raise ValueError("baseline and condition must have the same length")
    return int(sum(
        normalize_text(a or "") != normalize_text(b or "")
        for a, b in zip(baseline, condition)
    ))


def paired_bootstrap_delta(
    refs: list[str], baseline_hypotheses: list[str],
    condition_hypotheses: list[str], *, metric: str = "word",
    repeats: int = BOOTSTRAP_REPEATS, seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Paired utterance bootstrap CI for condition minus baseline WER/CER.

    Resamples utterances with replacement (same indices for both systems) and
    reports the corpus-level delta in percentage points (positive = condition
    is worse).  ``p_not_worse`` is the fraction of bootstrap deltas <= 0.
    """
    if not (len(refs) == len(baseline_hypotheses) == len(condition_hypotheses)):
        raise ValueError("refs, baseline and condition must have the same length")
    if metric not in {"word", "char"}:
        raise ValueError("metric must be 'word' or 'char'")
    n = len(refs)
    if n == 0:
        return {
            "n": 0, "repeats": int(repeats), "seed": int(seed),
            "delta_pp": None, "mean_pp": None, "ci95_pp": [None, None],
            "p_not_worse": None,
        }
    err_key = "word_errors" if metric == "word" else "char_errors"
    ref_key = "word_ref" if metric == "word" else "char_ref"
    base_err = np.zeros(n, dtype=np.int64)
    base_ref = np.zeros(n, dtype=np.int64)
    cond_err = np.zeros(n, dtype=np.int64)
    for i, (ref, base_hyp, cond_hyp) in enumerate(
        zip(refs, baseline_hypotheses, condition_hypotheses)
    ):
        base_counts = utterance_error_counts(ref, base_hyp)
        cond_counts = utterance_error_counts(ref, cond_hyp)
        base_err[i] = base_counts[err_key]
        base_ref[i] = base_counts[ref_key]
        cond_err[i] = cond_counts[err_key]

    def _ratio(err: np.ndarray, denom: np.ndarray) -> float:
        total = float(np.sum(denom))
        if total <= 0.0:
            return 0.0
        return float(np.sum(err)) / total

    point = (_ratio(cond_err, base_ref) - _ratio(base_err, base_ref)) * 100.0
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(repeats), n))
    denom = base_ref[idx].sum(axis=1).astype(np.float64)
    base_draw = np.divide(
        base_err[idx].sum(axis=1), denom,
        out=np.zeros_like(denom), where=denom > 0,
    )
    cond_draw = np.divide(
        cond_err[idx].sum(axis=1), denom,
        out=np.zeros_like(denom), where=denom > 0,
    )
    deltas = (cond_draw - base_draw) * 100.0
    return {
        "n": int(n),
        "repeats": int(repeats),
        "seed": int(seed),
        "delta_pp": float(point),
        "mean_pp": float(np.mean(deltas)),
        "ci95_pp": [
            float(np.percentile(deltas, 2.5)),
            float(np.percentile(deltas, 97.5)),
        ],
        "p_not_worse": float(np.mean(deltas <= 0.0)),
    }


def bootstrap_vs_clean(
    refs: list[str], clean_final: list[str], cond_final: list[str],
    clean_partial: list[str], cond_partial: list[str],
    *, repeats: int = BOOTSTRAP_REPEATS, seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Paired bootstrap summary for final/partial WER and CER vs clean."""
    return {
        "repeats": int(repeats),
        "seed": int(seed),
        "final_wer": paired_bootstrap_delta(
            refs, clean_final, cond_final, metric="word",
            repeats=repeats, seed=seed,
        ),
        "final_cer": paired_bootstrap_delta(
            refs, clean_final, cond_final, metric="char",
            repeats=repeats, seed=seed,
        ),
        "partial_wer": paired_bootstrap_delta(
            refs, clean_partial, cond_partial, metric="word",
            repeats=repeats, seed=seed,
        ),
        "partial_cer": paired_bootstrap_delta(
            refs, clean_partial, cond_partial, metric="char",
            repeats=repeats, seed=seed,
        ),
    }


# ---------------------------------------------------------------------------
# Streaming evaluation
# ---------------------------------------------------------------------------


def parse_conditions(text: str | None) -> list[str]:
    if text is None:
        names = list(DEFAULT_CONDITIONS)
    else:
        names = [part.strip() for part in str(text).split(",") if part.strip()]
    if not names:
        raise ValueError("no conditions selected")
    unknown = [name for name in names if name not in CONDITIONS]
    if unknown:
        raise ValueError(f"unknown conditions: {unknown}")
    # Always include clean first as the paired reference condition.
    ordered = ["clean"]
    for name in names:
        if name not in ordered:
            ordered.append(name)
    return ordered


def load_eval_samples(split: str, subset_size: int, seed: int) -> list[dict]:
    from onebit_asr.data.dataset import load_dev_subset, load_test_subset

    if split == "dev":
        return load_dev_subset(subset_size=subset_size, seed=seed)
    if split == "test":
        return load_test_subset(subset_size=subset_size, seed=seed)
    raise ValueError(f"unknown split {split!r}; use 'dev' or 'test'")


def load_babble_bank(
    eval_ids: list[str], seed: int, *, pool_size: int = BABBLE_POOL,
    k: int = BABBLE_K,
) -> list[dict]:
    """Load a deterministic train-only babble bank, excluding eval IDs."""
    from onebit_asr.data.dataset import load_train_subset

    samples = load_train_subset(
        subset_size=max(int(pool_size), int(k)), seed=int(seed)
    )
    return build_babble_bank(samples, eval_ids, k=k)


def run_streaming_utterance(
    manager, model_id: str, tokenizer, audio: np.ndarray, reference: str,
    *, chunk_ms: int = CHUNK_MS, current_s: float = CURRENT_S,
    left_s: float = LEFT_S, right_s: float = RIGHT_S,
) -> dict:
    """Run one utterance through the production stateful streaming session."""
    from onebit_asr.serving.stateful_streaming import StatefulStreamingSession

    session = StatefulStreamingSession(
        manager, model_id, tokenizer,
        chunk_ms=chunk_ms,
        current_s=current_s,
        left_s=left_s,
        right_s=right_s,
    )
    audio = _as_float32(audio)
    chunk_samples = max(1, int(round(SAMPLE_RATE * chunk_ms / 1000.0)))
    events: list[dict] = []
    for sequence, start in enumerate(range(0, audio.size, chunk_samples)):
        chunk = audio[start:start + chunk_samples]
        events.extend(session.append_pcm(
            chunk.astype("<f4", copy=False).tobytes(), sequence=sequence
        ))
    final = session.finalize(reference)
    partial_events = [e for e in events if e.get("type") == "partial"]
    last_partial = partial_events[-1] if partial_events else {}
    return {
        "final_text": normalize_text(final.get("final_text", "")),
        "last_partial_text": normalize_text(last_partial.get("text", "")),
        "final_text_source": final.get("final_text_source"),
        "rtf": final.get("rtf"),
        "processing_s": final.get("processing_s"),
        "finalization_latency_s": final.get("finalization_latency_s"),
    }


def _optional_float(value) -> float | None:
    return None if value is None else float(value)


def evaluate_condition(
    manager, model_id: str, tokenizer, samples: list[dict],
    condition: str, *, seed: int, babble_bank: list[dict] | None,
) -> list[dict]:
    rows = []
    for index, sample in enumerate(samples):
        audio = _as_float32(sample["audio"])
        reference = normalize_text(sample["text"])
        key = f"{index}:{sample['id']}"
        degraded = apply_condition(
            audio, condition, seed=seed, key=key, babble_bank=babble_bank
        )
        run = run_streaming_utterance(
            manager, model_id, tokenizer, degraded, sample["text"]
        )
        row = {
            "id": str(sample["id"]),
            "reference": reference,
            "final_text": run["final_text"],
            "last_partial_text": run["last_partial_text"],
            "final_text_source": run["final_text_source"],
            "rtf": _optional_float(run["rtf"]),
            "processing_s": _optional_float(run["processing_s"]),
            "finalization_latency_s": _optional_float(run["finalization_latency_s"]),
        }
        rows.append(row)
        print(
            f"[{model_id}/{condition}] {row['id']} "
            f"final={row['final_text']!r} rtf={row['rtf']}",
            flush=True,
        )
    return rows


def summarize_condition(
    rows: list[dict], clean_rows: list[dict],
) -> dict:
    refs = [row["reference"] for row in rows]
    final_hyps = [row["final_text"] for row in rows]
    partial_hyps = [row["last_partial_text"] for row in rows]
    clean_final = [row["final_text"] for row in clean_rows]
    clean_partial = [row["last_partial_text"] for row in clean_rows]
    final_agg = aggregate_corpus(refs, final_hyps)
    partial_agg = aggregate_corpus(refs, partial_hyps)
    return {
        "n": len(rows),
        "final_wer": final_agg["wer"],
        "final_cer": final_agg["cer"],
        "partial_wer": partial_agg["wer"],
        "partial_cer": partial_agg["cer"],
        "changed_final_vs_clean": count_changed(clean_final, final_hyps),
        "changed_partial_vs_clean": count_changed(clean_partial, partial_hyps),
        "bootstrap_vs_clean": bootstrap_vs_clean(
            refs, clean_final, final_hyps, clean_partial, partial_hyps
        ),
        "rows": rows,
    }


def format_summary_table(result: dict) -> str:
    lines = [
        f"Robustness eval: split={result['split']} n={result['n']} "
        f"seed={result['seed']} device={result['device']}",
        f"{'model':<10} {'condition':<12} {'n':>4} {'finalWER%':>10} "
        f"{'finalCER%':>10} {'partWER%':>9} {'partCER%':>9} "
        f"{'chgF':>5} {'chgP':>5} {'dWERpp':>8} {'95% CI':>19}",
        "-" * 107,
    ]
    for model_id, model_result in result["models"].items():
        for condition, entry in model_result["conditions"].items():
            boot = entry["bootstrap_vs_clean"]["final_wer"]
            ci = boot["ci95_pp"]
            lines.append(
                f"{model_id:<10} {condition:<12} {entry['n']:>4} "
                f"{100.0 * entry['final_wer']:>10.3f} "
                f"{100.0 * entry['final_cer']:>10.3f} "
                f"{100.0 * entry['partial_wer']:>9.3f} "
                f"{100.0 * entry['partial_cer']:>9.3f} "
                f"{entry['changed_final_vs_clean']:>5d} "
                f"{entry['changed_partial_vs_clean']:>5d} "
                f"{boot['delta_pp']:>8.3f} "
                f"[{ci[0]:>7.3f}, {ci[1]:>7.3f}]"
            )
    return "\n".join(lines)


def _git_head() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5.0, check=False,
        )
        if completed.returncode == 0:
            head = completed.stdout.strip()
            return head or None
    except Exception:  # noqa: BLE001 - provenance must never break eval
        pass
    return None


def _device_name(device: str) -> str:
    try:
        import torch

        if device.startswith("cuda") and torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
        return "cpu"
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="P2 streaming robustness evaluation under noisy audio."
    )
    parser.add_argument("--model", default="ffn2bit",
                        help="Model id or comma-separated list (e.g. ffn2bit,strategy_a).")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--cache-weights", action="store_true")
    parser.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS))
    parser.add_argument("--out", default="results/robustness_dev.json")
    args = parser.parse_args()

    model_ids = [m.strip() for m in args.model.split(",") if m.strip()]
    if not model_ids:
        raise SystemExit("at least one model id is required")
    try:
        selected_conditions = parse_conditions(args.conditions)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    from onebit_asr.serving.manager import ModelManager

    t0 = time.perf_counter()
    manager = ModelManager(
        device=args.device,
        cache_packed_weights=bool(args.cache_weights),
    )
    samples = load_eval_samples(args.split, args.n, args.seed)
    eval_ids = [str(sample["id"]) for sample in samples]
    needs_babble = any(CONDITIONS[c]["kind"] == "babble" for c in selected_conditions)
    babble_bank = (
        load_babble_bank(eval_ids, args.seed) if needs_babble else None
    )

    result = {
        "schema_version": 1,
        "phase": "P2 robustness evaluation (stateful streaming)",
        "timestamp_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "git_head": _git_head(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "device": str(manager.device),
        "device_name": _device_name(str(manager.device)),
        "split": args.split,
        "n": len(samples),
        "seed": args.seed,
        "test_used": args.split == "test",
        "model_ids": model_ids,
        "conditions": selected_conditions,
        "condition_specs": {
            name: CONDITIONS[name] for name in selected_conditions
        },
        "config": {
            "chunk_ms": CHUNK_MS,
            "current_s": CURRENT_S,
            "left_s": LEFT_S,
            "right_s": RIGHT_S,
            "sample_rate": SAMPLE_RATE,
            "streaming_session": "StatefulStreamingSession",
            "two_pass_finalize": True,
            "cache_packed_weights": bool(args.cache_weights),
            "babble": {
                "k": BABBLE_K,
                "pool_size": BABBLE_POOL,
                "source_split": "train.100",
                "excludes_eval_ids": True,
                "seed": args.seed,
            },
            "bootstrap": {
                "repeats": BOOTSTRAP_REPEATS,
                "seed": BOOTSTRAP_SEED,
            },
        },
        "models": {},
    }

    for model_id in model_ids:
        load_info = manager.load(model_id)
        tokenizer = manager.tokenizer()
        model_conditions: dict[str, dict] = {}
        clean_rows: list[dict] | None = None
        for condition in selected_conditions:
            rows = evaluate_condition(
                manager, model_id, tokenizer, samples, condition,
                seed=args.seed, babble_bank=babble_bank,
            )
            if condition == "clean":
                clean_rows = rows
            if clean_rows is None:
                raise RuntimeError("clean condition must be evaluated first")
            model_conditions[condition] = summarize_condition(rows, clean_rows)
        result["models"][model_id] = {
            "load": load_info,
            "conditions": model_conditions,
        }
        del clean_rows
        print(
            f"completed model {model_id} in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    result["elapsed_s"] = float(time.perf_counter() - t0)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(format_summary_table(result))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
