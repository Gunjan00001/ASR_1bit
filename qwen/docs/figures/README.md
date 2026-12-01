# Figure index and visual design system

All current figures live in this directory. They are generated from the
committed experiment records by:

```bash
PYTHONPATH=src python scripts/make_plots.py
```

The build validates every completed CSV row against the evaluation JSON it
names before writing a figure. The machine-readable index, including every
data source and caveat, is [`manifest.json`](manifest.json).

## Protocol and scope

- Official Qwen3-ASR prefix algorithm, 320 ms chunks, greedy decoding,
  32 tokens/chunk, LSP margin 3 with loop truncation.
- The **50-utt fixed diagnostic subset (seed 0)** is used for every current
  comparison. It is a diagnostic, **not full LibriSpeech**.
- Baseline: `qat_stream_aligned17b12/step1600.pt` — clean **15.15**, other
  **18.98** WER.
- Acceptance gate: **≤3.74 clean / ≤6.11 other** (fp16 1.7B Stage-0 anchors
  2.24 / 4.61 plus X = 1.5). The gate is unmet.
- Promotion status: **NONE**. No candidate improves both splits.

## Design rules

- White ground, one sans-serif family (DejaVu Sans), consistent type scale,
  220 dpi PNG, comfortable margins.
- Clean = blue; other = orange; baseline = dark neutral; regression/rejection
  = vermillion; green only for a verified improvement; light gray = not run.
- Every value is labeled or tabulated; axes state units and direction.
- A missing measurement is shown as a gray **NOT RUN** band or text, never as
  a zero bar or zero-delta point.
- Packed checkpoint size is serialization, not runtime memory. No speedup is
  claimed from size.

## Current figures

| file | question | what it answers |
|---|---|---|
| `01_experiment_comparison.png` | A | Baseline versus every candidate, clean and other separately, with status. |
| `02_accuracy_vs_size.png` | B | Measured packed size versus WER; fp16 is a different-subset reference. |
| `03_split_tradeoff.png` | C | Clean/other arrows, numbered points and a candidate ledger; no averaging. |
| `04_delta_vs_baseline.png` | D | Signed ΔWER from the baseline; the mixed outlier is a separate panel. |
| `05_quantization_compression.png` | E | Weight bits, computed effective bits, measured packed size, and a reconstruction-error diagnostic. |
| `06_training_stability.png` | F | CE/KL/grad/readout/QEC panels; step 1600 selected, step 2000 unstable. |
| `07_streaming_runtime.png` | G | Loop counts (comparable) and decode RTF (contention-dependent, descriptive only). |
| `08_research_decision.png` | H | Baseline versus gate, best clean, best other, best joint, promotion and remaining gap. |
| `09_layer_sensitivity.png` | — | Task-aware component/layer sensitivity; reconstruction error would have ranked the wrong layers. |
| `10_streaming_recipe_history.png` | — | The 0.6B streaming recipe history and the separate current 1.7B baseline. |

### 01 — Experiment comparison

Baseline and all four evaluated candidates. The baseline row is shaded; its
points are larger with a dark edge. Candidate row labels are vermillion and
the mixed row carries an explicit gray **other split: NOT RUN** band. The
clean/other dots are labeled with the exact WER. The 100-utt reference is not
plotted because it is a different subset and its artifacts are not present on
this branch.

### 02 — Accuracy versus packed checkpoint size

X is measured packed serialization in decimal GB; Y is WER. The four ternary
candidates share 2.232 GB, so their labels use leader lines instead of
horizontal jitter. Mixed k-fp16 is 2.335 GB and 37.71 clean. The hollow fp16
marker is 4.699 GB and its WER is the 500-utt Stage-0 reference, shown for
scale only. No runtime memory or latency is measured.

### 03 — Clean versus other trade-off

Arrows start at the baseline. Numbered points map to the ledger, which shows
clean, other, and signed deltas separately. CT25 and CT12.5 improve other but
regress clean; QEC regresses both; the mixed other split is NOT RUN. The gate
box and remaining gaps are drawn, not argued. There is no averaged score.

### 04 — ΔWER relative to baseline

Δ = candidate − baseline. Negative is better. The left panel contains QEC,
CT25 and CT12.5 within ±3 WER; the right panel isolates the mixed clean
`+22.56` outlier. Green is used only for the verified single-split
improvements and is hatched; the mixed other cell is gray **NOT RUN**, not a
zero change.

### 05 — Quantization and compression

The left panel separates quantized-weight bpw, **computed** effective bpw over
the whole model, and measured packed GB where available. The right panel is a
weight-space reconstruction diagnostic; it is explicitly **not** a WER proxy.
The 1.7B binary arm was never trained; the 0.6B binary readout is a different
model and is only in figure 10.

### 06 — Training stability

Cross-entropy, KL, gradient norm, offline fp16 shadow readout and the QEC
auxiliary term. The rolling median (window 21) is a display aid; raw per-step
spikes remain in the committed logs. Step 1600 is the selected checkpoint;
step 2000 rises/collapses and is not a promotion candidate. The readout is
offline n=50, not the official streaming subset. The flat QEC term is shown
and labeled as **not** evidence of successful learning.

### 07 — Runtime and streaming behavior

Loop truncations are directly comparable. RTF is decode seconds per audio
second from the same records, but it was collected under shared-cluster
contention; it is hatched and descriptive only. No memory or latency
distribution was measured. The mixed other cell is NOT RUN.

### 08 — Research decision

Promotion is **NONE**. Best clean in the current matrix is the baseline
(15.15); best other is CT25 (17.39) but its clean is 16.31, so it is a
single-split record, not an overall winner. No jointly acceptable candidate
exists. The original target and remaining gaps are shown. The mixed other
split is NOT RUN. Historical single-split records outside this matrix were not
promoted; state-distill F (14.62/18.18 at 50 utt) failed the 100-utt other
confirmation (20.05 vs 19.99) and is documented in the audit.

### 09 — Layer sensitivity

First-order task-impact share versus parameter share. `k_proj` carries
**27.95%** of task impact from **4.17%** of parameters (6.7×); local
reconstruction error ranks `o`/`q` above `k`, which is why a reconstruction-
only screen would have selected the wrong layers. This is a screening
measurement, not a WER.

### 10 — Streaming recipe history

The 0.6B official-algorithm history (951.8 → 9.96 clean) is a sequential path;
the binary readout at 18.43 is a side readout, not part of that path. The
current 1.7B b12 baseline (15.15 clean / 18.98 other) is a different model and
is deliberately not connected. The best 0.6B pair is annotated with its
committed other result (20.11). Chunk-size ablations at 160/1000 ms are omitted
as different protocols.

## Retired figures

The previous eight PNGs were removed. Their content is either superseded by
the current figures or was not reproducible from committed artifacts.

| retired file | replacement / reason |
|---|---|
| `wer_trajectories.png` | Per-step data came from untracked logs; current committed stability is 06. |
| `final_wer.png` | Most values were hardcoded; current matrix/historical arms are 01 and 05. |
| `quantizer_error.png` | Merged into the right panel of 05. |
| `fp16_drift.png` | Merged into panel D of 06; old per-step logs were untracked. |
| `roadmap.png` | Hardcoded status percentages replaced by the evidence-based 08. |
| `streaming_results.png` | Split across 01/03/07/10. |
| `stage3_offline.png` | Per-step recovery curves used untracked logs; final states remain in committed JSONs/docs. |
| `stage3_streaming.png` | Merged into 03/08; historical single-split records are documented, not promoted. |

Historical references to these filenames in `docs/ACTIVITY_LOG.md` are kept as
history; a banner at the top of that log points here.

## Missing / not plotted

- 100-utt baseline reference: artifacts live on `state-distill`, not this
  branch; it is a different subset and is not ranked.
- Per-step stage-3 offline recovery trajectories: the logs are untracked.
- g64 / 2-bit / FFN-only packed sizes: not separately measured; WER and
  computed effective bits are shown.
- 1.7B binary arm: never trained (**NOT RUN**).
- Runtime memory, latency distributions, deployment throughput: not measured.
