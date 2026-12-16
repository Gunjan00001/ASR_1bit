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
