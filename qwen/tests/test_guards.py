"""Tests for the optional decode-chunk guards."""

from __future__ import annotations

from asr1bit.qwen.guards import (
    ChunkInfo,
    GuardState,
    apply_guard,
    guard_approx,
    guard_combined,
    guard_eos,
    guard_state,
    periodicity,
    token_loop,
)


class _FakeTokenizer:
    def __init__(self, mapping: dict[int, str]):
        self.mapping = mapping

    def decode(self, ids, **_kwargs):
        return " ".join(self.mapping.get(int(i), f"<{i}>") for i in ids)


def _info(tokens, *, ids=None, eos_probs=None, max_new_tokens=None, prompt_chars=100, eos_id=99):
    ids = list(ids) if ids is not None else list(range(1, len(tokens) + 1))
    return ChunkInfo(
        text=" ".join(tokens),
        token_ids=ids,
        token_texts=list(tokens),
        token_probs=[0.9] * len(tokens),
        eos_probs=eos_probs or [0.0] * len(tokens),
        eos_ranks=[1] * len(tokens),
        max_new_tokens=max_new_tokens or len(tokens),
        prompt_chars=prompt_chars,
        eos_id=eos_id,
    )


def test_token_loop_requires_minimum_run():
    assert token_loop([1, 2, 3, 4, 5, 5, 5]) is None  # only 3 repeats
    found = token_loop([1, 2, 3, 5, 5, 5, 5, 5, 5])
    assert found is not None
    assert found["onset_token"] == 3


def test_approx_guard_cuts_at_loop_onset():
    tokens = ["A", "B", "C", "D"] + ["ON"] * 8
    ids = [1, 2, 3, 4] + [5] * 8
    tokenizer = _FakeTokenizer({1: "A", 2: "B", 3: "C", 4: "D", 5: "ON"})
    info = _info(tokens, ids=ids)
    assert periodicity(info.text)["token_match"] >= 0.4
    cleaned, event = guard_approx(info, GuardState(), tokenizer)
    assert event is not None
    assert event["reason"] == "near_periodic_token_loop"
    assert event["cut_tokens"] == 4
    assert cleaned == "A B C D"


def test_eos_guard_cuts_at_first_strong_eos_candidate():
    tokens = ["A"] * 6
    eos_probs = [0.01, 0.01, 0.01, 0.01, 0.3, 0.01]
    tokenizer = _FakeTokenizer({i: token for i, token in enumerate(tokens, start=1)})
    info = _info(tokens, eos_probs=eos_probs, max_new_tokens=6)
    cleaned, event = guard_eos(info, GuardState(), tokenizer)
    assert event is not None
    assert event["cut_tokens"] == 4
    assert cleaned == "A A A A"


def test_state_guard_needs_prior_no_eos_or_rollback():
    tokens = ["A", "B", "C", "D"] + ["ON"] * 8
    ids = [1, 2, 3, 4] + [5] * 8
    tokenizer = _FakeTokenizer({1: "A", 2: "B", 3: "C", 4: "D", 5: "ON"})
    info = _info(tokens, ids=ids, prompt_chars=500)
    cleaned, event = guard_state(info, GuardState(no_eos_streak=0), tokenizer)
    assert (cleaned, event) == (info.text, None)
    cleaned, event = guard_state(info, GuardState(no_eos_streak=1), tokenizer)
    assert event is not None
    assert cleaned == "A B C D"


def test_combined_uses_eos_or_approximate_loop():
    tokens = ["A", "B", "C", "D"] + ["ON"] * 8
    ids = [1, 2, 3, 4] + [5] * 8
    tokenizer = _FakeTokenizer({1: "A", 2: "B", 3: "C", 4: "D", 5: "ON"})
    info = _info(tokens, ids=ids, max_new_tokens=len(tokens))
    cleaned, event = guard_combined(info, GuardState(), tokenizer)
    assert event is not None
    assert cleaned == "A B C D"


def test_short_legitimate_repeat_is_preserved():
    tokens = ["NO"] * 3
    tokenizer = _FakeTokenizer({i: token for i, token in enumerate(tokens, start=1)})
    info = _info(tokens, max_new_tokens=3)
    for guard in (guard_approx, guard_eos, guard_state, guard_combined):
        cleaned, event = guard(info, GuardState(no_eos_streak=1), tokenizer)
        assert event is None
        assert cleaned == info.text


def test_apply_guard_updates_state_and_records_event():
    tokens = ["A", "B", "C", "D"] + ["ON"] * 8
    ids = [1, 2, 3, 4] + [5] * 8
    tokenizer = _FakeTokenizer({1: "A", 2: "B", 3: "C", 4: "D", 5: "ON"})
    info = _info(tokens, ids=ids)
    state = GuardState()
    cleaned, event = apply_guard("approx", info, state, tokenizer)
    assert event is not None
    assert state.chunks == 1
    assert len(state.events) == 1
    assert cleaned == "A B C D"
    assert state.no_eos_streak == 1
