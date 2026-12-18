# CTC n-best LM rescoring (N5)

**Date:** 2026-12-16 · **Status:** measured; modest consistent gain; opt-in.
**Artifacts:** `scripts/lm_rescore.py`, `src/onebit_asr/decoding/word_lm.py`,
`artifacts/lm/librispeech_train100_{bi,tri}gram.json`,
`results/lm_rescore_ffn2bit_*.json`.

## Method

- **Acoustic model:** the deployed 2-bit FFN (`ffn2bit`), unchanged.
- **LM:** interpolated word trigram built from LibriSpeech **train.100**
  transcripts only (28,539 utterances, 990,101 word tokens, 33,328 types;
  bigrams/trigrams with count ≥ 2; JSON model 3.5 MB). No external LM toolchain.
- **Decoding:** one logits pass per utterance; CTC prefix beam search
  (beam 50, 25-best); each candidate scored
  `acoustic_logprob + alpha * LM_logprob + beta * len(words)`.
- **Tuning:** α=0.15, β=0.5 selected on dev-256 only; frozen for test-256 and
  full test-clean. No test data used for tuning.

## Results (WER)

| split | n | greedy | beam top-1 | **LM rescored** | n-best oracle |
|---|---:|---:|---:|---:|---:|
| dev-256 | 256 | 2.461% | 2.422% | **2.288%** | 1.134% |
| test-256 (frozen α/β) | 256 | 2.451% | 2.451% | **2.395%** | 1.198% |
| **test-clean (full)** | 2,620 | 2.585% | 2.568% | **2.492%** | 1.310% |

Full-split CER: 0.730% greedy → **0.721%** rescored. Relative WER gain on the
full split: **−3.6%** (−0.093 pp). A wider beam (100, 50-best) on dev changed
the rescored WER by 0.000 pp (2.288% both), so the limit is the LM, not the
candidate list. The oracle shows the headroom: a stronger LM (4-gram or a
small neural LM) could capture more of the 1.31% gap.

## Integration

The streaming session exposes it as an **opt-in** finalization path:

```python
StatefulStreamingSession(..., rescore_lm_path="artifacts/lm/librispeech_train100_trigram.json",
                         rescore_alpha=0.15, rescore_beta=0.5,
                         rescore_beam_width=50, rescore_nbest=25)
```

When set, the offline final pass runs beam search + LM rescoring instead of
greedy decoding (falling back to greedy on any error). Measured cost is
**~1.87 s per utterance** (CPU beam search; full test-clean 4,901 s for 2,620
uttss). It is off by default — adopt it when the final transcript is allowed
to wait a couple of seconds for ~0.09 pp.

## Reproduce

```bash
PYTHONPATH=src python scripts/build_word_lm.py --order 3 \
  --out artifacts/lm/librispeech_train100_trigram.json
# dev tuning, then test with frozen alpha/beta
PYTHONPATH=src python scripts/lm_rescore.py --model ffn2bit --split dev --n 256 \
  --beam-width 50 --nbest 25 --lm artifacts/lm/librispeech_train100_trigram.json \
  --out results/lm_rescore_ffn2bit_dev256_trigram.json
```

## Follow-up: 460 h 4-gram (negative — kept the trigram)

A 4-gram over **train.100 + train.360** (4.59M words, 64k vocab, 21 MB JSON,
`artifacts/lm/librispeech_train460h_4gram.json`) beat the trigram on dev-256:

| dev-256 (FFN) | greedy | trigram (100h) | 4-gram (460h) |
|---|---:|---:|---:|
| WER | 2.461% | 2.288% | **2.192%** (α=0.5, β=1.5) |

But with those dev-selected weights frozen it did **not** transfer:

| frozen weights | greedy | 4-gram test-256 | 4-gram full test-clean |
|---|---:|---:|---:|
| α=0.5, β=1.5 | 2.451% / 2.585% | **2.543%** (worse) | **2.518%** |

The 4-gram full-split result is still slightly better than greedy (2.585% →
2.518%) but worse than the trigram's **2.492%**, and it is worse than greedy on
test-256. The dev-selected 4-gram weights overfit the 256-utterance dev set;
the trigram with α=0.15, β=0.5 remains the recommended rescoring config and is
what the opt-in session path documents. This is recorded as a negative result
for the larger-LM follow-up.

Artifacts: `results/lm_rescore_ffn2bit_dev256_4gram460h_ext.json`,
`results/lm_rescore_ffn2bit_test256_4gram460h.json`,
`results/lm_rescore_ffn2bit_testclean_4gram460h.json`.


## Neural LM follow-up: word-level LSTM (train.100+train.360)

The 1.13% n-best oracle is the headroom; to test a stronger LM than the
trigram, a small word-level LSTM was trained on the **text** of LibriSpeech
train.100 + train.360 (132,553 utterances, 4,585,595 words, 20,000-word vocab,
`<unk>` = 3, BOS/EOS). Architecture: 256-d embedding, 2-layer 512-d LSTM,
dropout 0.2; 12,000 steps, batch 128, window 48 tokens, AdamW + cosine, 442 s
on an A100 (`scripts/train_word_lm.py`).

- Checkpoint: `artifacts/lm/word_lstm_lm_460h.pt` (76.7 MB, release asset
  `word_lstm_lm_460h.pt` on `v2.0.0`, SHA-256
  `30056121067206bede62a1491c15720d47587320f01297ae245fe74331b50120`; not
  committed to git — download it or reproduce with `scripts/train_word_lm.py`
  in ~7 min):

  ```bash
  curl -L -o artifacts/lm/word_lstm_lm_460h.pt \
    https://github.com/Gunjan00001/ASR_1bit/releases/download/v2.0.0/word_lstm_lm_460h.pt
  sha256sum artifacts/lm/word_lstm_lm_460h.pt
  ```
- Scoring: `onebit_asr.decoding.neural_lm.NeuralWordLM.score_batch` returns
  the summed log-probability of each candidate word sequence (batched, no
  BOS/EOS terms). `scripts/lm_rescore.py --neural-lm PATH` and the streaming
  session (`rescore_neural_lm_path=` / `ONEBIT_RESCORE_NEURAL_LM`) use it in
  the same `acoustic + alpha * LM + beta * len(words)` formula.
- Dev-256 tuning (never uses test): best grid point **alpha=0.05, beta=0.0**,
  **2.307% WER / 0.659% CER** vs greedy 2.461% / 0.677%, beam top-1 2.422%,
  oracle 1.134%. The trigram's dev result was 2.288% (alpha=0.15, beta=0.5).
  So the single LSTM is essentially tied with, but does not beat, the trigram
  on dev, and it improves over greedy by −0.154 pp.
- The grid boundaries triggered: alpha=0.05 was the smallest grid value; the
  score degrades monotonically as alpha grows, so the LSTM is under-confident
  relative to the acoustic beam scores (word-level ppl ≈ 94).
- Artifact: `results/lm_rescore_ffn2bit_dev256_neural_lstm.json`.

### Full test-clean confirmation (job 20467, 2,620 utterances)

Frozen dev weights (alpha=0.05, beta=0.0), beam 50 / n-best 25:

| method | full test-clean WER | CER |
|---|---:|---:|
| greedy | 2.585% | 0.730% |
| beam top-1 | 2.568% | 0.727% |
| **word-LSTM (460 h, 20k vocab)** | **2.577%** | 0.731% |
| word trigram (100 h, alpha=0.15, beta=0.5) | **2.492%** | **0.721%** |
| n-best oracle | 1.310% | — |

The single word-level LSTM gives only a −0.008 pp improvement over greedy on
the full split (CER +0.001 pp) and does **not** beat the trigram (−0.093 pp).
It is kept as a working, reproducible option (`--neural-lm`, release asset
`word_lstm_lm_460h.pt`, serving env `ONEBIT_RESCORE_NEURAL_LM`), but the
**trigram remains the recommended opt-in rescoring configuration**; the LSTM
is an honest negative/neutral follow-up to the 4-gram experiment. The oracle
still shows headroom for a stronger LM or an n-gram/LSTM interpolation.
Artifact: `results/lm_rescore_ffn2bit_testclean_neural_lstm.json`.
