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


class WordTrigramLM:
    """Interpolated trigram: P3 backed off to the interpolated bigram to unigram."""

    BOS = "<s>"
    UNK = "<unk>"

    def __init__(
        self,
        unigram: dict[str, int],
        bigram: dict[str, dict[str, int]],
        trigram: dict[str, dict[str, dict[str, int]]],
        context_counts: dict[str, int],
        total: int,
        alpha: float = 10.0,
        beta: float = 10.0,
    ) -> None:
        self.unigram = unigram
        self.bigram = bigram
        self.trigram = trigram
        self.context_counts = context_counts  # "w1 w2" -> count
        self.total = int(total)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.vocab_size = len(unigram) + 1

    @classmethod
    def fit(cls, texts, *, min_bigram_count: int = 2, min_trigram_count: int = 2,
            alpha: float = 10.0, beta: float = 10.0) -> "WordTrigramLM":
        unigram: Counter[str] = Counter()
        bigram: dict[str, Counter[str]] = defaultdict(Counter)
        trigram: dict[str, Counter[str]] = defaultdict(Counter)
        total = 0
        for text in texts:
            words = str(text).split()
            p2 = p1 = cls.BOS
            for word in words:
                unigram[word] += 1
                bigram[p1][word] += 1
                trigram[f"{p2} {p1}"][word] += 1
                p2, p1 = p1, word
                total += 1
        pruned_b = {
            prev: {w: c for w, c in counts.items() if c >= min_bigram_count}
            for prev, counts in bigram.items()
        }
        pruned_b = {prev: counts for prev, counts in pruned_b.items() if counts}
        pruned_t = {
            ctx: {w: c for w, c in counts.items() if c >= min_trigram_count}
            for ctx, counts in trigram.items()
        }
        pruned_t = {ctx: counts for ctx, counts in pruned_t.items() if counts}
        context_counts = {ctx: sum(counts.values()) for ctx, counts in pruned_t.items()}
        return cls(dict(unigram), pruned_b, pruned_t, context_counts, total,
                   alpha=alpha, beta=beta)

    def _p_uni(self, word: str) -> float:
        return (self.unigram.get(word, 0) + 1.0) / (self.total + self.vocab_size)

    def _p_bigram(self, prev: str, word: str) -> float:
        counts = self.bigram.get(prev)
        if not counts:
            return self._p_uni(word)
        c_prev = sum(counts.values())
        return (counts.get(word, 0) + self.alpha * self._p_uni(word)) / (c_prev + self.alpha)

    def _p_trigram(self, p2: str, p1: str, word: str) -> float:
        ctx = f"{p2} {p1}"
        counts = self.trigram.get(ctx)
        p2g = self._p_bigram(p1, word)
        if not counts:
            return p2g
        c_ctx = self.context_counts[ctx]
        return (counts.get(word, 0) + self.beta * p2g) / (c_ctx + self.beta)

    def logprob(self, words: list[str]) -> float:
        total = 0.0
        p2 = p1 = self.BOS
        for word in words:
            total += math.log(self._p_trigram(p2, p1, word))
            p2, p1 = p1, word
        return total

    def to_dict(self) -> dict:
        return {
            "type": "word_trigram_interpolated",
            "alpha": self.alpha, "beta": self.beta, "total": self.total,
            "unigram": self.unigram, "bigram": self.bigram, "trigram": self.trigram,
            "context_counts": self.context_counts,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "WordTrigramLM":
        return cls(payload["unigram"], payload["bigram"], payload["trigram"],
                   payload["context_counts"], payload["total"],
                   alpha=payload.get("alpha", 10.0), beta=payload.get("beta", 10.0))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "WordTrigramLM":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))




class WordFourgramLM:
    """Interpolated 4-gram, backed off 4-gram -> trigram -> bigram -> unigram."""

    BOS = "<s>"

    def __init__(self, unigram, bigram, trigram, fourgram, tri_contexts,
                 four_contexts, total, alpha=10.0, beta=10.0, gamma=10.0):
        self.unigram = unigram
        self.bigram = bigram
        self.trigram = trigram
        self.fourgram = fourgram
        self.tri_contexts = tri_contexts
        self.four_contexts = four_contexts
        self.total = int(total)
        self.alpha, self.beta, self.gamma = float(alpha), float(beta), float(gamma)
        self.vocab_size = len(unigram) + 1

    @classmethod
    def fit(cls, texts, *, min_bigram_count=2, min_trigram_count=2,
            min_fourgram_count=2, alpha=10.0, beta=10.0, gamma=10.0):
        uni = Counter()
        bi: dict[str, Counter[str]] = defaultdict(Counter)
        tri: dict[str, Counter[str]] = defaultdict(Counter)
        four: dict[str, Counter[str]] = defaultdict(Counter)
        total = 0
        for text in texts:
            words = str(text).split()
            p3 = p2 = p1 = cls.BOS
            for word in words:
                uni[word] += 1
                bi[p1][word] += 1
                tri[f"{p2} {p1}"][word] += 1
                four[f"{p3} {p2} {p1}"][word] += 1
                p3, p2, p1 = p2, p1, word
                total += 1

        def prune(table, minimum):
            out = {ctx: {w: c for w, c in counts.items() if c >= minimum}
                   for ctx, counts in table.items()}
            return {ctx: counts for ctx, counts in out.items() if counts}

        bi_p = prune(bi, min_bigram_count)
        tri_p = prune(tri, min_trigram_count)
        four_p = prune(four, min_fourgram_count)
        return cls(dict(uni), bi_p, tri_p, four_p,
                   {c: sum(v.values()) for c, v in tri_p.items()},
                   {c: sum(v.values()) for c, v in four_p.items()},
                   total, alpha=alpha, beta=beta, gamma=gamma)

    def _p_uni(self, w):
        return (self.unigram.get(w, 0) + 1.0) / (self.total + self.vocab_size)

    def _p_bi(self, p1, w):
        counts = self.bigram.get(p1)
        if not counts:
            return self._p_uni(w)
        return (counts.get(w, 0) + self.alpha * self._p_uni(w)) / (sum(counts.values()) + self.alpha)

    def _p_tri(self, p2, p1, w):
        ctx = f"{p2} {p1}"
        counts = self.trigram.get(ctx)
        p_b = self._p_bi(p1, w)
        if not counts:
            return p_b
        return (counts.get(w, 0) + self.beta * p_b) / (self.tri_contexts[ctx] + self.beta)

    def _p_four(self, p3, p2, p1, w):
        ctx = f"{p3} {p2} {p1}"
        counts = self.fourgram.get(ctx)
        p_t = self._p_tri(p2, p1, w)
        if not counts:
            return p_t
        return (counts.get(w, 0) + self.gamma * p_t) / (self.four_contexts[ctx] + self.gamma)

    def logprob(self, words: list[str]) -> float:
        total = 0.0
        p3 = p2 = p1 = self.BOS
        for w in words:
            total += math.log(self._p_four(p3, p2, p1, w))
            p3, p2, p1 = p2, p1, w
        return total

    def to_dict(self):
        return {
            "type": "word_fourgram_interpolated",
            "alpha": self.alpha, "beta": self.beta, "gamma": self.gamma,
            "total": self.total, "unigram": self.unigram, "bigram": self.bigram,
            "trigram": self.trigram, "fourgram": self.fourgram,
            "tri_contexts": self.tri_contexts, "four_contexts": self.four_contexts,
        }

    @classmethod
    def from_dict(cls, p):
        return cls(p["unigram"], p["bigram"], p["trigram"], p["fourgram"],
                   p["tri_contexts"], p["four_contexts"], p["total"],
                   alpha=p.get("alpha", 10.0), beta=p.get("beta", 10.0),
                   gamma=p.get("gamma", 10.0))

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def load_lm(path: str | Path):
    """Load a bigram, trigram or 4-gram LM from its JSON ``type``."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    kind = payload.get("type")
    if kind == "word_fourgram_interpolated":
        return WordFourgramLM.from_dict(payload)
    if kind == "word_trigram_interpolated":
        return WordTrigramLM.from_dict(payload)
    return WordBigramLM.from_dict(payload)
