"""CPU-only unit tests for the P2 robustness evaluation helpers."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.robustness_eval import (
    CONDITIONS,
    aggregate_corpus,
    apply_condition,
    apply_reverb,
    bootstrap_vs_clean,
    build_babble_bank,
    count_changed,
    mix_at_snr,
    paired_bootstrap_delta,
    parse_conditions,
    select_babble_sources,
    synthetic_rir,
    synthesize_babble,
    telephone_roundtrip,
    utterance_error_counts,
)


def _tone(n: int = 16_000, freq: float = 220.0) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / 16_000.0
    return (0.2 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _train_samples(count: int = 12) -> list[dict]:
    return [
        {
            "id": f"train-{i:02d}",
            "audio": _tone(8_000 + 137 * i, 110.0 + 17 * i),
            "text": f"train text {i}",
        }
        for i in range(count)
    ]


def test_mix_at_snr_hits_target_snr():
    rng = np.random.default_rng(0)
    signal = rng.standard_normal(16_000).astype(np.float32)
    for snr_db in (0.0, 5.0, 10.0):
        noise = rng.standard_normal(16_000).astype(np.float32)
        mixed = mix_at_snr(signal, noise, snr_db)
        added = mixed.astype(np.float64) - signal.astype(np.float64)
        measured = 10.0 * np.log10(
            np.mean(signal.astype(np.float64) ** 2)
            / np.mean(added ** 2)
        )
        assert abs(measured - snr_db) < 1e-4
        assert mixed.dtype == np.float32
        assert mixed.shape == signal.shape


def test_mix_at_snr_tiles_short_noise_and_rejects_degenerate():
    signal = np.ones(1000, dtype=np.float32)
    noise = np.array([1.0, -1.0], dtype=np.float32)
    mixed = mix_at_snr(signal, noise, 10.0)
    added = mixed.astype(np.float64) - signal.astype(np.float64)
    noise_rms = float(np.sqrt(np.mean(added ** 2)))
    expected_rms = 1.0 / (10.0 ** (10.0 / 20.0))
    assert noise_rms == pytest.approx(expected_rms, rel=1e-5)
    with pytest.raises(ValueError, match="zero energy"):
        mix_at_snr(np.zeros(100, dtype=np.float32), signal[:100], 10.0)
    with pytest.raises(ValueError, match="zero energy"):
        mix_at_snr(signal, np.zeros_like(signal), 10.0)
    with pytest.raises(ValueError):
        mix_at_snr(np.zeros(0, dtype=np.float32), noise, 10.0)


def test_white_noise_conditions_are_deterministic_and_pair_safe():
    audio = _tone()
    a = apply_condition(audio, "white10", seed=42, key="utt-1")
    b = apply_condition(audio, "white10", seed=42, key="utt-1")
    c = apply_condition(audio, "white10", seed=42, key="utt-2")
    d = apply_condition(audio, "white10", seed=43, key="utt-1")
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert not np.array_equal(a, d)
    assert not np.array_equal(a, audio)
    added = a.astype(np.float64) - audio.astype(np.float64)
    measured = 10.0 * np.log10(
        np.mean(audio.astype(np.float64) ** 2) / np.mean(added ** 2)
    )
    assert measured == pytest.approx(10.0, abs=1e-4)
    # The 10/5 dB ladder reuses the same realization, only scaled.
    a5 = apply_condition(audio, "white5", seed=42, key="utt-1")
    added5 = a5.astype(np.float64) - audio.astype(np.float64)
    ratio = np.sqrt(np.mean(added ** 2) / np.mean(added5 ** 2))
    assert ratio == pytest.approx(10.0 ** (-5.0 / 20.0), rel=1e-4)
    clean = apply_condition(audio, "clean", seed=42, key="utt-1")
    assert np.array_equal(clean, audio)
    assert clean is not audio
    with pytest.raises(ValueError, match="unknown condition"):
        apply_condition(audio, "nope", seed=42)


def test_babble_bank_excludes_eval_ids_and_selection_is_deterministic():
    train = _train_samples(16)
    eval_ids = [train[0]["id"], train[3]["id"], train[7]["id"]]
    bank = build_babble_bank(train, eval_ids)
    bank_ids = {sample["id"] for sample in bank}
    assert bank_ids.isdisjoint(set(eval_ids))
    assert len(bank) == 13
    for _ in range(20):
        selected = select_babble_sources(bank, seed=42, key="utt-x")
        selected_ids = [sample["id"] for sample in selected]
        assert len(selected) == 8
        assert len(set(selected_ids)) == 8
        assert set(selected_ids).isdisjoint(set(eval_ids))
    first = [s["id"] for s in select_babble_sources(bank, 42, "utt-x")]
    second = [s["id"] for s in select_babble_sources(bank, 42, "utt-x")]
    other_key = [s["id"] for s in select_babble_sources(bank, 42, "utt-y")]
    other_seed = [s["id"] for s in select_babble_sources(bank, 43, "utt-x")]
    assert first == second
    assert first != other_key or first != other_seed
    assert set(first) <= bank_ids


def test_babble_bank_rejects_insufficient_non_eval_train_data():
    train = _train_samples(8)
    with pytest.raises(ValueError, match="at least 8"):
        build_babble_bank(train, [train[0]["id"]])
    with pytest.raises(ValueError, match="at least 8"):
        build_babble_bank(_train_samples(3))


def test_synthesize_babble_and_condition_are_deterministic():
    train = _train_samples(16)
    eval_ids = [train[0]["id"]]
    bank = build_babble_bank(train, eval_ids)
    mix_a = synthesize_babble(16_000, bank, seed=42, key="u-1")
    mix_b = synthesize_babble(16_000, bank, seed=42, key="u-1")
    mix_c = synthesize_babble(16_000, bank, seed=42, key="u-2")
    assert mix_a.shape == (16_000,)
    assert mix_a.dtype == np.float32
    assert np.array_equal(mix_a, mix_b)
    assert not np.array_equal(mix_a, mix_c)

    audio = _tone()
    cond_a = apply_condition(
        audio, "babble5", seed=42, key="u-1", babble_bank=bank
    )
    cond_b = apply_condition(
        audio, "babble5", seed=42, key="u-1", babble_bank=bank
    )
    assert np.array_equal(cond_a, cond_b)
    added = cond_a.astype(np.float64) - audio.astype(np.float64)
    measured = 10.0 * np.log10(
        np.mean(audio.astype(np.float64) ** 2) / np.mean(added ** 2)
    )
    assert measured == pytest.approx(5.0, abs=1e-4)
    with pytest.raises(ValueError, match="requires babble_bank"):
        apply_condition(audio, "babble5", seed=42, key="u-1")


def test_rir_length_energy_and_determinism():
    for t60, expected_len in ((0.3, 4800), (0.6, 9600)):
        rir_a = synthetic_rir(16_000, t60, seed=123)
        rir_b = synthetic_rir(16_000, t60, seed=123)
        rir_c = synthetic_rir(16_000, t60, seed=124)
        assert rir_a.shape == (expected_len,)
        assert rir_a.dtype == np.float32
        assert np.array_equal(rir_a, rir_b)
        assert not np.array_equal(rir_a, rir_c)
        energy = float(np.sum(rir_a.astype(np.float64) ** 2))
        assert energy == pytest.approx(1.0, rel=1e-5)
        # Decay: earlier half carries more energy than the later half.
        half = expected_len // 2
        assert np.sum(rir_a[:half] ** 2) > np.sum(rir_a[half:] ** 2)
    assert synthetic_rir(16_000, 0.3, 1).shape[0] == 4800
    assert synthetic_rir(16_000, 0.6, 1).shape[0] == 9600
    with pytest.raises(ValueError):
        synthetic_rir(16_000, 0.0, 1)


def test_apply_reverb_preserves_length_and_is_deterministic():
    audio = _tone(16_000)
    rir = synthetic_rir(16_000, 0.3, seed=7)
    wet_a = apply_reverb(audio, rir)
    wet_b = apply_reverb(audio, rir)
    assert wet_a.shape == audio.shape
    assert wet_a.dtype == np.float32
    assert np.array_equal(wet_a, wet_b)
    assert not np.array_equal(wet_a, audio)
    cond_a = apply_condition(audio, "reverb03", seed=42, key="u")
    cond_b = apply_condition(audio, "reverb03", seed=42, key="u")
    cond_c = apply_condition(audio, "reverb06", seed=42, key="u")
    assert np.array_equal(cond_a, cond_b)
    assert not np.array_equal(cond_a, cond_c)
    assert cond_a.shape == audio.shape
    assert not np.isnan(cond_a).any()


def test_telephone_roundtrip_preserves_length():
    rng = np.random.default_rng(0)
    for length in (16_000, 16_001, 12_345, 16_000 + 37):
        audio = rng.standard_normal(length).astype(np.float32)
        out_a = telephone_roundtrip(audio)
        out_b = telephone_roundtrip(audio)
        assert out_a.shape == (length,)
        assert out_a.dtype == np.float32
        assert np.array_equal(out_a, out_b)
        assert np.isfinite(out_a).all()
        assert not np.array_equal(out_a, audio)
    assert telephone_roundtrip(np.zeros(0, dtype=np.float32)).shape == (0,)


def test_aggregate_metrics_and_changed_count():
    refs = ["hello world", "foo bar baz"]
    hyps = ["hello word", "foo bar baz"]
    agg = aggregate_corpus(refs, hyps)
    assert agg["n"] == 2
    assert agg["wer"] == pytest.approx(1 / 5)
    assert agg["cer"] == pytest.approx(
        float(__import__("jiwer").cer(["hello world", "foo bar baz"], hyps))
    )
    counts = [utterance_error_counts(r, h) for r, h in zip(refs, hyps)]
    assert sum(c["word_errors"] for c in counts) == 1
    assert sum(c["word_ref"] for c in counts) == 5
    assert sum(c["char_errors"] for c in counts) == 1
    assert count_changed(hyps, hyps) == 0
    assert count_changed(hyps, ["HELLO WORLD", "foo bar baz"]) == 1
    assert aggregate_corpus([], []) == {"n": 0, "wer": None, "cer": None}
    with pytest.raises(ValueError):
        aggregate_corpus(refs, hyps[:1])


def test_paired_bootstrap_ci_is_deterministic_and_vs_clean():
    refs = ["a b c d", "e f g h", "i j k l", "m n o p"]
    clean = list(refs)
    worse = ["a b c x", "e f g x", "i j k x", "m n o x"]
    first = paired_bootstrap_delta(
        refs, clean, worse, metric="word", repeats=500, seed=0
    )
    second = paired_bootstrap_delta(
        refs, clean, worse, metric="word", repeats=500, seed=0
    )
    assert first == second
    assert first["delta_pp"] == pytest.approx(25.0)
    assert first["ci95_pp"][0] <= first["delta_pp"] <= first["ci95_pp"][1]
    assert first["p_not_worse"] == 0.0
    same = paired_bootstrap_delta(
        refs, clean, clean, metric="word", repeats=500, seed=0
    )
    assert same["delta_pp"] == 0.0
    assert same["ci95_pp"] == [0.0, 0.0]
    assert same["p_not_worse"] == 1.0
    with pytest.raises(ValueError):
        paired_bootstrap_delta(refs, clean, worse[:2])

    bundle = bootstrap_vs_clean(
        refs, clean, worse, clean, clean, repeats=200, seed=0
    )
    assert set(bundle) == {
        "repeats", "seed", "final_wer", "final_cer", "partial_wer", "partial_cer"
    }
    assert bundle["final_wer"]["delta_pp"] == pytest.approx(25.0)
    assert bundle["partial_wer"]["delta_pp"] == 0.0
    # CER: 4 substitutions across 4 utterances * 7 normalized chars = 4/28.
    assert bundle["final_cer"]["delta_pp"] == pytest.approx(100 * 4 / 28, rel=1e-4)


def test_parse_conditions_always_includes_clean_first():
    assert parse_conditions("white10,clean,telephone8k") == [
        "clean", "white10", "telephone8k"
    ]
    assert parse_conditions(None)[0] == "clean"
    assert set(parse_conditions("reverb03")) == {"clean", "reverb03"}
    with pytest.raises(ValueError, match="unknown conditions"):
        parse_conditions("clean,doesnotexist")
    assert "babble0" in CONDITIONS
