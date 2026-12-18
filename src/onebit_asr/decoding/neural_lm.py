"""Small word-level LSTM language model for CTC n-best rescoring.

A compact, self-contained neural LM trained on LibriSpeech training transcripts
(``scripts/train_word_lm.py``). It scores word sequences (no BOS/EOS terms; the
rescoring word penalty handles length) and is used as a drop-in replacement for
the n-gram LM in ``scripts/lm_rescore.py --neural-lm``.

Checkpoint layout (``torch.save``): ``{"config": {...}, "vocab": {word: id},
"state_dict": ...}``. Special ids: 0 PAD, 1 BOS, 2 EOS, 3 UNK; words start at 4.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


class WordLSTMLM(nn.Module):
    def __init__(self, vocab_size: int, emb: int = 256, hidden: int = 512,
                 layers: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        emb = self.emb(ids)
        out, _ = self.lstm(emb)
        return self.head(out)


class NeuralWordLM:
    """Inference wrapper: ``logprob(words)`` / ``score_batch(seqs)``."""

    PAD, BOS, EOS, UNK = 0, 1, 2, 3

    def __init__(self, model: WordLSTMLM, vocab: dict[str, int], device: str = "cpu") -> None:
        self.model = model.to(device).eval()
        self.vocab = vocab
        self.device = torch.device(device)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> NeuralWordLM:
        payload = torch.load(Path(path), map_location=device, weights_only=False)
        cfg = payload["config"]
        model = WordLSTMLM(
            vocab_size=len(payload["vocab"]) + 4,
            emb=int(cfg.get("emb", 256)), hidden=int(cfg.get("hidden", 512)),
            layers=int(cfg.get("layers", 2)), dropout=float(cfg.get("dropout", 0.2)),
        )
        model.load_state_dict(payload["state_dict"])
        return cls(model, payload["vocab"], device=device)

    def _ids(self, words: list[str]) -> list[int]:
        return [self.vocab.get(w, self.UNK) for w in words]

    @torch.no_grad()
    def score_batch(self, sequences: list[list[str]]) -> list[float]:
        """Total log-probability of each word sequence (no BOS/EOS terms)."""
        if not sequences:
            return []
        ids_per_row = [self._ids(words) for words in sequences]
        max_len = max(1, max(len(ids) for ids in ids_per_row))
        batch = len(ids_per_row)
        inputs = torch.full((batch, max_len), self.PAD, dtype=torch.long)
        targets = torch.full((batch, max_len), self.PAD, dtype=torch.long)
        mask = torch.zeros((batch, max_len), dtype=torch.float32)
        for row, ids in enumerate(ids_per_row):
            if not ids:
                continue  # empty sequence -> 0.0 logprob
            inputs[row, 0] = self.BOS
            if len(ids) > 1:
                inputs[row, 1:len(ids)] = torch.tensor(ids[:-1], dtype=torch.long)
            targets[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            mask[row, :len(ids)] = 1.0
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)
        mask = mask.to(self.device)
        logits = self.model(inputs)
        logp = F.log_softmax(logits, dim=-1)
        picked = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        return (picked * mask).sum(dim=-1).cpu().tolist()

    def logprob(self, words: list[str]) -> float:
        return self.score_batch([words])[0]
