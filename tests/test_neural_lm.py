"""Unit tests for the small word-level LSTM LM used in CTC n-best rescoring."""

from __future__ import annotations

import torch

from onebit_asr.decoding.neural_lm import NeuralWordLM, WordLSTMLM


def _small_lm(vocab: dict[str, int]) -> NeuralWordLM:
    torch.manual_seed(0)
    model = WordLSTMLM(len(vocab) + 4, emb=8, hidden=16, layers=1, dropout=0.0)
    return NeuralWordLM(model, vocab, device="cpu")


def test_score_batch_empty_and_finite():
    lm = _small_lm({"hello": 4, "world": 5})
    scores = lm.score_batch([[], ["hello"], ["hello", "world"], ["unknown-word"]])
    assert scores[0] == 0.0
    assert all(s < 0.0 for s in scores[1:])
    assert abs(lm.logprob(["hello"]) - scores[1]) < 1e-5
    assert lm.score_batch([]) == []


def test_score_batch_padding_does_not_change_scores():
    lm = _small_lm({"a": 4, "b": 5, "c": 6})
    short = lm.logprob(["a"])
    together = lm.score_batch([["a"], ["a", "b", "c"]])
    assert abs(together[0] - short) < 1e-5
    alone = lm.score_batch([["a", "b", "c"]])
    assert abs(together[1] - alone[0]) < 1e-5


def test_checkpoint_roundtrip(tmp_path):
    vocab = {"hello": 4, "world": 5}
    lm = _small_lm(vocab)
    payload = {
        "config": {"emb": 8, "hidden": 16, "layers": 1, "dropout": 0.0},
        "vocab": vocab,
        "state_dict": lm.model.state_dict(),
        "steps": 1,
    }
    path = tmp_path / "lm.pt"
    torch.save(payload, path)
    loaded = NeuralWordLM.load(path, device="cpu")
    words = [["hello", "world"]]
    assert abs(loaded.logprob(words[0]) - lm.logprob(words[0])) < 1e-6
