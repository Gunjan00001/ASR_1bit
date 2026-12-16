"""A small interpolated word-bigram language model for CTC n-best rescoring.

This is deliberately self-contained (no external LM toolchain): it is built
from LibriSpeech training transcripts and used only to rescore the CTC beam
n-best lists that :func:`onebit_asr.decoding.decode.prefix_beam_search`
already produces. No acoustic model weights are touched; decoding remains
deterministic and reproducible from the JSON model.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path


class WordBigramLM:
    """Interpolated bigram: ``P(w|prev) = (c(prev,w) + a*P_uni(w)) / (c(prev) + a)``."""

    BOS = "<s>"
    UNK = "<unk>"

    def __init__(
        self,
        unigram: dict[str, int],
        bigram: dict[str, dict[str, int]],
        prev_counts: dict[str, int],
        total: int,
        alpha: float = 10.0,
    ) -> None:
        self.unigram = unigram
        self.bigram = bigram
        self.prev_counts = prev_counts
        self.total = int(total)
        self.alpha = float(alpha)
        self.vocab_size = len(unigram) + 1  # + <unk>

    @classmethod
    def fit(cls, texts, *, min_bigram_count: int = 2, alpha: float = 10.0) -> "WordBigramLM":
        unigram: Counter[str] = Counter()
        bigram: dict[str, Counter[str]] = defaultdict(Counter)
        total = 0
        for text in texts:
            words = str(text).split()
            prev = cls.BOS
            for word in words:
                unigram[word] += 1
                bigram[prev][word] += 1
                prev = word
                total += 1
        pruned = {
            prev: {w: c for w, c in counts.items() if c >= min_bigram_count}
            for prev, counts in bigram.items()
        }
        pruned = {prev: counts for prev, counts in pruned.items() if counts}
        prev_counts = {prev: sum(counts.values()) for prev, counts in pruned.items()}
        return cls(dict(unigram), pruned, prev_counts, total, alpha=alpha)

    def _unigram_prob(self, word: str) -> float:
        return (self.unigram.get(word, 0) + 1.0) / (self.total + self.vocab_size)

    def logprob(self, words: list[str]) -> float:
        total = 0.0
        prev = self.BOS
        for word in words:
            p_uni = self._unigram_prob(word)
            counts = self.bigram.get(prev)
            if counts:
                c_w = counts.get(word, 0)
                c_prev = self.prev_counts[prev]
                prob = (c_w + self.alpha * p_uni) / (c_prev + self.alpha)
            else:
                prob = p_uni
            total += math.log(prob)
            prev = word
        return total

    def to_dict(self) -> dict:
        return {
            "type": "word_bigram_interpolated",
            "alpha": self.alpha,
            "total": self.total,
            "unigram": self.unigram,
            "prev_counts": self.prev_counts,
            "bigram": self.bigram,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "WordBigramLM":
        return cls(
            payload["unigram"], payload["bigram"], payload["prev_counts"],
            payload["total"], alpha=payload.get("alpha", 10.0),
        )

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "WordBigramLM":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
