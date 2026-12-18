"""Train the small word-level LSTM LM on LibriSpeech training transcripts.

Text only from the clean training splits (``train.100`` + ``train.360`` by
default; never validation/test). Output is a checkpoint consumed by
``NeuralWordLM.load`` and ``scripts/lm_rescore.py --neural-lm``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from onebit_asr.data.text import normalize_text
from onebit_asr.decoding.neural_lm import WordLSTMLM


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", default="clean:train.100,clean:train.360")
    parser.add_argument("--vocab-size", type=int, default=20000)
    parser.add_argument("--emb", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seq-len", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="artifacts/lm/word_lstm_lm.pt")
    args = parser.parse_args()

    from datasets import load_dataset

    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()

    words: list[list[str]] = []
    for spec in [s.strip() for s in args.splits.split(",") if s.strip()]:
        config, split = spec.split(":")
        ds = load_dataset("openslr/librispeech_asr", config, split=split)
        for row in ds.select_columns(["text"]):
            words.append(normalize_text(row["text"]).split())
    print(f"loaded {len(words)} utterances, {sum(len(w) for w in words)} words", flush=True)

    counts = Counter(w for seq in words for w in seq)
    vocab_words = [w for w, _ in counts.most_common(args.vocab_size)]
    vocab = {w: i + 4 for i, w in enumerate(vocab_words)}  # 0 PAD, 1 BOS, 2 EOS, 3 UNK
    for special in ("<pad>", "<s>", "</s>", "<unk>"):
        vocab.pop(special, None)

    # Continuous token stream with EOS separators for random-window training.
    stream: list[int] = []
    for seq in words:
        stream.append(1)  # BOS, matching NeuralWordLM.score_batch
        stream.extend(vocab.get(w, 3) for w in seq)
        stream.append(2)  # EOS
    data = torch.tensor(stream, dtype=torch.long)
    n = len(stream)
    print(f"vocab {len(vocab)} + 4 special, stream tokens {n}", flush=True)

    model = WordLSTMLM(len(vocab) + 4, args.emb, args.hidden, args.layers, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    gen = torch.Generator().manual_seed(args.seed)

    model.train()
    running = 0.0
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        starts = torch.randint(0, n - args.seq_len - 1, (args.batch_size,), generator=gen)
        idx = starts[:, None] + torch.arange(args.seq_len + 1)[None, :]
        batch = data[idx].to(device)
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running += float(loss.detach())
        if step % 500 == 0 or step == 1:
            lr = sched.get_last_lr()[0]
            print(f"step {step}/{args.steps} loss {running / 500 if step > 1 else running:.3f} "
                  f"ppl {math.exp(min(20.0, running / 500 if step > 1 else running)):.1f} "
                  f"lr {lr:.2e} elapsed {time.perf_counter() - t0:.0f}s", flush=True)
            running = 0.0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "config": {"emb": args.emb, "hidden": args.hidden, "layers": args.layers,
                   "dropout": args.dropout, "vocab_size": len(vocab)},
        "vocab": vocab, "state_dict": model.state_dict(), "steps": args.steps,
    }, out)
    print(json.dumps({"out": str(out), "bytes": out.stat().st_size,
                      "vocab": len(vocab), "tokens": n, "steps": args.steps,
                      "seconds": round(time.perf_counter() - started, 1)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
