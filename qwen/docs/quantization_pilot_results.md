# Quantization pilot results — INT4 and calibrated PTQ

**Date:** 2026-12-01  
**Branch:** `quant-methods` (off `next-experiments` @ `90979e9`)  
**Scope:** execute the two open cells in the pre-registered quantization pass —
the 100-step INT4 pilot pair, the full 2 000-step INT4 arm, and the official
calibrated-PTQ evaluation. No promotion is claimed from a pilot or a
reconstruction; every verdict below is an official 50-utt measurement.

**Frozen baseline (unchanged):**

| item | value |
|---|---|
| checkpoint | `data/checkpoints/qat_stream_aligned17b12/step1600.pt` |
| SHA-256 | `0728fe2e09f0679b3043bb7c301f4c8c7f6f86c08859c7b6cd7dc9fe78b1e345` |
| official WER (50 utt, 320 ms) | **15.1483 clean / 18.9773 other** |
| official CER | 6.668 clean / 7.601 other |
| gate | ≤ 3.74 clean / ≤ 6.11 other (unmet) |

Machine-readable records:
`artifacts/stage1/quantization_pilot_20261130.json` (pilot + PTQ) and
`artifacts/stage1/int4_full2000_summary.json` (full run + sweep).

## 1. INT4 100-step pilot (jobs 12894/12895)

The pair had already run on 2026-10-27; it was **not re-run** (the 2026-10-26
decision doc still says "pending"). Both arms used the b12 recipe, the 40-step
absolute fp-only delay, and identical data/teacher.

| metric | INT4 candidate | ternary control |
|---|---:|---:|
| steps | 100 | 100 |
| max grad norm | **711.6** (step 56) | 82.1 |
| 2nd spike | 579.1 (step 66) | 41.1 |
| last grad norm | 131.3 | 30.7 |
| loss first / min / last | 0.104 / 0.091 / **2.910** | 0.104 / 0.089 / 1.143 |
| peak GPU bytes | 47.54 GB | 47.53 GB |
| QAT seconds | 60.8 | 59.3 |
| code levels | **16/16 in all 196 layers** | — |

Steps 1–36 are bit-identical between the arms (the fp-only delay), so the
comparison isolates the quantizer.

**Formal abort criteria: PASS.** No non-finite loss/gradient, no two
consecutive records above max grad 1 000, no OOM, 16 representable levels, and
the saved checkpoint reloads.

**Checkpoint verification:** `data/checkpoints/qat_4bit_pilot100_lsq/last.pt`,
5,637,261,905 bytes, step 100, 392 tensors (196 shadows + 196 scales), zero
non-finite tensors.

**Interpretation.** The candidate is *formally safe but materially noisier*:
its worst gradient is 8.7× the control's, and its final batch loss is 2.5× the
control's (both arms are batch-1 and volatile, so loss alone is not decisive).
The pilot produced no official WER (`eval_n=2` is not a WER result).

**Storage.** INT4 is an accuracy experiment, not a compression win: 2.585 GB /
8.80 effective bits vs the ternary baseline's 2.232 GB / 7.60
(`docs/quantization_research_decision.md`).

## 2. Full INT4 2 000-step run and state sweep (jobs 17140/17141)

Exactly the pre-registered recipe, from `b12/step1600`, 40-step delay,
`lr 2.5e-6` cosine, frozen teacher KL 0.05, 2 000 steps, signed int4 `−8..+7`
with LSQ per-tensor scales.

**Training:** 2 000/2 000 steps, **no abort** (max grad 713.8, never above
1 000; zero offending steps), 16/16 levels in all 196 layers at every probe,
1 273.7 s QAT, 47.6 GB peak GPU. Checkpoints at 400/800/1200/1600/2000.

**Official 50-utt sweep (320 ms, LSP on):**

| step | clean WER | clean CER | other WER | other CER | loops (c/o) |
|---|---:|---:|---:|---:|---:|
| 1200 | 24.47 | 8.22 | 30.80 | 13.99 | 1 / 10 |
| 1600 | 21.50 | 5.27 | 27.39 | 7.71 | 0 / 0 |
| **2000** | **19.28** | **4.52** | **26.14** | **7.56** | **0 / 0** |
| baseline b12 | **15.15** | 6.67 | **18.98** | 7.60 | 0 / 4 |

Paired comparison at the best state (step 2000):

| split | Δ WER | 95% CI | worse | better | ties |
|---|---:|---:|---:|---:|---:|
| clean | **+4.13** | [0.00, 8.90] | 22 | 14 | 14 |
| other | **+7.16** | [2.95, 11.69] | 32 | 5 | 13 |

**The segmentation finding.** INT4 improves clean CER (4.52 vs 6.67) while
worsening clean WER. Inspection of the paired hypotheses shows why: the model
loses word-boundary spaces and merges words — `NOTHINGMORE`,
`THEWHOLEPERCEATING`, `DONALASTAFANI`, `BLOODAND`. Character accuracy is
preserved (or better), but the word-level metric inflates. This is a real
boundary-token regression of the quantized model, not a tokenizer or
normalizer artefact: the spaces are absent in the raw hypotheses of both
systems' shared post-processing.

**Decision: REJECT.** The pre-registered rule is explicit: *reject if either
split is worse*. Both splits are worse at every measured state, the best state
is still +4.13 clean / +7.16 other, and the artifact is **larger** than the
ternary baseline (2.585 GB vs 2.232 GB). There is no accuracy and no storage
argument. The int4 arm is measured, reported, and closed.

## 3. Calibrated 2.5-bit PTQ official evaluation (job 17137)

Fixed-code `PTQLinear` inference, no training. Plan: per-channel affine,
target 2.5 average bits — **119/196 layers at 2 bits**, 16 at 3, 34 at 4, 27
at 8. Activation-weighted reconstruction error 0.734.

| split | n | baseline WER | PTQ WER | Δ | 95% CI (paired bootstrap) |
|---|---:|---:|---:|---:|---:|
| clean | 50 | 15.1483 | **625.8475** | +610.70 | [572.15, 649.05] |
| other | 50 | 18.9773 | **557.0455** | +538.07 | [501.84, 577.11] |

CER: 770.59 clean / 797.13 other. Loop truncations: 6 clean / 3 other. All
50 utterances per split are worse. Hypotheses are degenerate character noise,
not recognisable speech.

**Decision: REJECT.** Both splits are catastrophically worse than the
baseline; the pre-registered acceptance condition fails by two orders of
magnitude. The size is also larger (2.323 GB vs 2.232 GB).

## 4. Path validation: 4-bit and 8-bit controls

The collapse is large enough that the inference path must be exonerated before
the result is accepted. Two controls were run on the official 320 ms streaming
path:

| control | n | split | WER | CER | loop truncations | RTF |
|---|---:|---|---:|---:|---:|---:|
| PTQ 4.0-bit (job 17138) | 10 | clean | 211.79 | 116.23 | 139 | 19.5 |
| **PTQ 8.0-bit (job 17139)** | 5 | clean | **5.10** | **1.41** | **0** | 4.84 |

The 8-bit path produces clean, recognisable transcripts (e.g.
`I have great things to tell you, Signor," said Donna Estefania…`). The
`PTQLinear` module is also numerically correct against `nn.Linear` on real
dimensions: 8-bit output relative error 0.4%, 4-bit 6.6%, 2-bit 33.2%; the
196/196 replacement is logged.

**Conclusion:** the path is valid. The 4-bit and 2.5-bit collapses are genuine
quantization sensitivity of the fp16 base without QAT — consistent with the
project's earlier finding that PTQ on this family collapses while QAT
recovers.

## 5. Decisions

1. **Calibrated PTQ: NO-GO, branch closed.** Both splits worse by >500 WER;
   larger artifact; acceptance fails.
2. **INT4: NO-GO, branch closed.** Formally stable full run, 16/16 levels, but
   both splits worse at every state and a larger artifact. The ternary
   `b12/step1600` remains the best measured accuracy/size pair.
3. **Quantization lever status.** Native int4, 2-bit, group-64, co-training,
   mixed k-fp16, QEC, Hadamard, stochastic rounding, and calibrated PTQ are now
   all measured and rejected. The remaining gap to the gate is quantization
   damage; the next honest lever is training-side state/boundary supervision or
   a different precision recipe, not another PTQ allocation.
4. **Tooling caveat (found during this pass):** `scripts/compare_wer.py`
   computes `deltas = candidate − control` but labels negative deltas
   "candidate better", so the `candidate_better_utterances` /
   `candidate_worse_utterances` fields are **inverted** in every comparison it
   has produced. WER, Δ WER, and the bootstrap CI are correct. The tables above
   already report the corrected counts. The script was not modified, to avoid
   rewriting prior artifacts.

## 6. Job ledger

| job | what | status |
|---|---|---|
| 12894 | INT4 100-step pilot (LSQ + 40-step delay) | complete (2026-10-27) |
| 12895 | ternary 100-step control | complete (2026-10-27) |
| 17137 | 2.5-bit calibrated PTQ, 50-utt clean + other | complete |
| 17138 | 4.0-bit PTQ diagnostic, 10-utt clean | complete |
| 17139 | 8.0-bit PTQ path control, 5-utt clean | complete |
| 17140 | INT4 full 2 000-step QAT | complete |
| 17141 | INT4 state sweep, 3 steps × 2 splits, 50 utt | complete |

## 7. Artifacts

- `artifacts/stage1/quantization_pilot_20261130.json` — pilot + PTQ results.
- `artifacts/stage1/int4_full2000_summary.json` — full run + sweep + decision.
- `artifacts/stage1/stage1_decoder_attn_ffn_bw4.0_…_4bit_pilot100_lsq.json`
  and `…_ternary_pilot100.json` — raw pilot JSONs.
- `artifacts/stage1/stage1_decoder_attn_ffn_bw4.0_…_4bit_full2000_lsq.json` —
  full-run history.
- `data/checkpoints/qat_4bit_full2000_lsq/step{400,800,1200,1600,2000}.pt` —
  selectable states.
- `artifacts/stage1/streaming_qat_4bit_step{1200,1600,2000}_{clean,other}.json`
  — official sweep.
- `artifacts/stage1/compare_4bit_step2000_vs_b12_{clean,other}.json` — paired.
- `artifacts/stage1/streaming_ptq25_{clean,other}.json` — PTQ official eval.
- `artifacts/stage1/compare_ptq25_vs_b12_{clean,other}.json` — paired.
- `artifacts/stage1/diag_ptq40_clean_n10.json`, `diag_ptq8_clean_n5.json` —
  path controls.
- `artifacts/stage1/ptq_diag8_plan.json` — all-196-layers 8-bit diagnostic plan.
