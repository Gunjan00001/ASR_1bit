"""Lightweight decode-chunk guards for near-periodic streaming loops.

The guards inspect the tokens/scores already produced by ``generate`` and may
truncate the *returned continuation* at a detected loop onset. They never modify
logits, model weights, or the canonical quantization semantics. A guard is a
diagnostic/emission policy, not a new decoder.

Candidate guards:

- ``approx``: token/character approximate periodicity + repeated token n-gram.
- ``eos``: a chunk that hit the token cap without EOS but had a strong EOS
  candidate; cut at the first strong EOS token.
- ``state``: requires a prior no-EOS/max-token chunk (or a short rolled-back
  prompt) plus a repeated token run.
- ``combined``: EOS guard OR (approximate periodicity with a max-token/no-EOS
  state). This is the candidate for online validation.

All guards require a repeated token run of at least 4 repeats covering at least
6 tokens, so short legitimate repeats ("NO NO NO", "HA HA HA") are preserved.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

__all__ = [
    "ChunkInfo",
    "GuardState",
    "apply_guard",
    "build_guarded_decode_fn",
    "periodicity",
    "token_loop",
]



@dataclass
class ChunkInfo:
    text: str
    token_ids: list[int]
    token_texts: list[str]
    token_probs: list[float]
    eos_probs: list[float]
    eos_ranks: list[int]
    max_new_tokens: int
    prompt_chars: int
    eos_id: int = 151645
    audio_sec: float = 0.0


@dataclass
class GuardState:
    events: list[dict[str, Any]] = field(default_factory=list)
    chunks: int = 0
    no_eos_streak: int = 0
    max_token_streak: int = 0
    last_prompt_chars: int = 0
    revisions_hint: int = 0


def periodicity(text: str) -> dict[str, float | int]:
    """Token/character autocorrelation over the tail."""
    words = text.split()[-80:]
    best_token = 0.0
    best_token_period = 0
    for period in range(1, 9):
        if len(words) <= period:
            continue
        matches = sum(
            words[index].lower() == words[index - period].lower()
            for index in range(period, len(words))
        )
        rate = matches / (len(words) - period)
        if rate > best_token:
            best_token = rate
            best_token_period = period
    tail = text[-240:]
    best_char = 0.0
    best_char_period = 0
    for period in range(2, 65):
        if len(tail) <= period:
            continue
        matches = sum(tail[index] == tail[index - period] for index in range(period, len(tail)))
        rate = matches / (len(tail) - period)
        if rate > best_char:
            best_char = rate
            best_char_period = period
    return {
        "token_match": best_token,
        "token_period": best_token_period,
        "char_match": best_char,
        "char_period": best_char_period,
    }


def token_loop(
    ids: list[int],
    *,
    max_width: int = 5,
    min_repeats: int = 4,
    min_coverage: int = 6,
) -> dict[str, Any] | None:
    """Find the earliest repeated token n-gram run meeting the guard floor."""
    best = None
    for width in range(1, max_width + 1):
        index = 0
        while index + width * min_repeats <= len(ids):
            unit = ids[index : index + width]
            repeats = 1
            cursor = index + width
            while ids[cursor : cursor + width] == unit:
                repeats += 1
                cursor += width
            if repeats >= min_repeats and width * repeats >= min_coverage:
                if best is None or index < best["onset_token"]:
                    best = {
                        "unit_ids": unit,
                        "width": width,
                        "repeats": repeats,
                        "onset_token": index,
                        "coverage": width * repeats,
                    }
                index = cursor
            else:
                index += 1
    return best


def _decode_ids(tokenizer: Any, ids: list[int]) -> str:
    if not ids:
        return ""
    return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def _event(
    name: str,
    reason: str,
    info: ChunkInfo,
    state: GuardState,
    *,
    cut: int,
    loop: dict[str, Any] | None = None,
    max_eos: float | None = None,
) -> dict[str, Any]:
    return {
        "guard": name,
        "reason": reason,
        "chunk": state.chunks,
        "prompt_chars": info.prompt_chars,
        "generated_tokens": len(info.token_ids),
        "cut_tokens": cut,
        "kept_tokens": cut,
        "max_eos_probability": max_eos,
        "loop": loop,
    }


def guard_approx(info: ChunkInfo, state: GuardState, tokenizer: Any) -> tuple[str, dict[str, Any] | None]:
    features = periodicity(info.text)
    loop = token_loop(info.token_ids)
    if (
        loop is not None
        and features["token_match"] >= 0.4
        and features["char_match"] >= 0.4
    ):
        cut = int(loop["onset_token"])
        event = _event("approx", "near_periodic_token_loop", info, state, cut=cut, loop=loop)
        return _decode_ids(tokenizer, info.token_ids[:cut]), event
    return info.text, None


def guard_eos(info: ChunkInfo, state: GuardState, tokenizer: Any) -> tuple[str, dict[str, Any] | None]:
    if not info.eos_probs or len(info.token_ids) < info.max_new_tokens:
        return info.text, None
    if info.eos_id in info.token_ids:
        # EOS was emitted; this is not a stuck chunk.
        return info.text, None
    max_eos = max(info.eos_probs)
    if max_eos < 0.2:
        return info.text, None
    cut = next(
        (index for index, probability in enumerate(info.eos_probs) if probability >= 0.2),
        None,
    )
    if cut is None or cut <= 0:
        return info.text, None
    event = _event(
        "eos",
        "max_tokens_without_eos_after_strong_eos_candidate",
        info,
        state,
        cut=cut,
        max_eos=max_eos,
    )
    return _decode_ids(tokenizer, info.token_ids[:cut]), event


def guard_state(info: ChunkInfo, state: GuardState, tokenizer: Any) -> tuple[str, dict[str, Any] | None]:
    loop = token_loop(info.token_ids)
    if loop is None:
        return info.text, None
    rolled_back = info.prompt_chars < 64
    stuck = int(loop["onset_token"]) > 0 and len(info.token_ids) >= info.max_new_tokens
    if not (stuck and (state.no_eos_streak >= 1 or rolled_back)):
        return info.text, None
    cut = int(loop["onset_token"])
    event = _event(
        "state",
        "repeated_token_after_no_eos_or_rollback",
        info,
        state,
        cut=cut,
        loop=loop,
    )
    return _decode_ids(tokenizer, info.token_ids[:cut]), event


def guard_combined(info: ChunkInfo, state: GuardState, tokenizer: Any) -> tuple[str, dict[str, Any] | None]:
    eos_text, eos_event = guard_eos(info, state, tokenizer)
    if eos_event is not None:
        return eos_text, eos_event
    loop = token_loop(info.token_ids)
    if loop is None:
        return info.text, None
    features = periodicity(info.text)
    if features["token_match"] < 0.4 or features["char_match"] < 0.4:
        return info.text, None
    stuck = len(info.token_ids) >= info.max_new_tokens or state.no_eos_streak >= 1
    if not stuck:
        return info.text, None
    cut = int(loop["onset_token"])
    event = _event(
        "combined",
        "near_periodic_token_loop_with_no_eos_state",
        info,
        state,
        cut=cut,
        loop=loop,
    )
    return _decode_ids(tokenizer, info.token_ids[:cut]), event


_GUARDS: dict[str, Callable[[ChunkInfo, GuardState, Any], tuple[str, dict[str, Any] | None]]] = {
    "approx": guard_approx,
    "eos": guard_eos,
    "state": guard_state,
    "combined": guard_combined,
}


def apply_guard(
    name: str,
    info: ChunkInfo,
    state: GuardState,
    tokenizer: Any,
) -> tuple[str, dict[str, Any] | None]:
    try:
        guard = _GUARDS[name]
    except KeyError as exc:
        raise ValueError(f"unknown guard {name!r}; choose from {sorted(_GUARDS)}") from exc
    text, event = guard(info, state, tokenizer)
    state.chunks += 1
    if event is not None:
        state.events.append(event)
    if info.token_ids and info.token_ids[-1] == info.eos_id:
        state.no_eos_streak = 0
        state.max_token_streak = 0
    elif len(info.token_ids) >= info.max_new_tokens:
        state.no_eos_streak += 1
        state.max_token_streak += 1
    else:
        state.no_eos_streak = 0
        state.max_token_streak = 0
    state.last_prompt_chars = info.prompt_chars
    return text, event


def build_guarded_decode_fn(
    model: Any,
    guard: str,
    *,
    max_new_tokens: int = 32,
    event_sink: list[dict[str, Any]] | None = None,
    **generate_kwargs: Any,
):
    """Build a ``decode_fn(prompt, audio)`` that applies a chunk guard.

    The returned continuation is the guard-cleaned prefix. The full unmodified
    text and token-level metadata are not retained beyond the event summary.
    """
    inner = model.model
    processor = model.processor
    tokenizer = processor.tokenizer
    eos_id = tokenizer.eos_token_id
    state = GuardState()

    def decode_fn(prompt: str, audio: np.ndarray) -> str:
        inputs = processor(
            text=[prompt],
            audio=[np.asarray(audio, dtype=np.float32)],
            return_tensors="pt",
            padding=True,
        )
        inputs = inputs.to(inner.device).to(inner.dtype)
        with torch.no_grad():
            generated = inner.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                output_scores=True,
                **generate_kwargs,
            )
        prompt_len = inputs["input_ids"].shape[1]
        ids = generated.sequences[0, prompt_len:].tolist()
        scores = generated.scores or ()
        token_texts = []
        token_probs = []
        eos_probs = []
        eos_ranks = []
        for token_id, score in zip(ids, scores):
            logits = score[0].float()
            probabilities = torch.softmax(logits, dim=-1)
            token_texts.append(tokenizer.decode([int(token_id)]))
            token_probs.append(float(probabilities[token_id]))
            eos_probs.append(float(probabilities[eos_id]))
            eos_ranks.append(int((logits > logits[eos_id]).sum()))
        text = processor.batch_decode(
            generated.sequences[:, prompt_len:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        info = ChunkInfo(
            text=text,
            token_ids=[int(token_id) for token_id in ids],
            token_texts=token_texts,
            token_probs=token_probs,
            eos_probs=eos_probs,
            eos_ranks=eos_ranks,
            max_new_tokens=max_new_tokens,
            prompt_chars=len(prompt),
            eos_id=int(eos_id),
            audio_sec=float(audio.shape[0]) / 16000.0,
        )
        cleaned, event = apply_guard(guard, info, state, tokenizer)
        if event is not None and event_sink is not None:
            event_sink.append({**event, "text_before": text[:300], "text_after": cleaned[:300]})
        return cleaned

    return decode_fn
