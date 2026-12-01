# Visualization audit and redesign

_2026-10-26, branch `next-experiments`. No model weights, training
configurations, checkpoints, or scientific verdicts were changed. The work is
uncommitted by request._

## 1. What existed

The repository had **one plotting script** and **eight PNGs**:

| item | location | what it did |
|---|---|---|
| `scripts/make_plots.py` | repository | 592-line monolith; read stage-1/2 logs plus JSONs; wrote eight figures and `artifacts/stage1/wer_summary.json` |
| `wer_trajectories.png` | `docs/figures/` | offline WER vs step for historical 0.6B runs |
| `final_wer.png` | `docs/figures/` | final offline WER per configuration |
| `quantizer_error.png` | `docs/figures/` | weight-space reconstruction error by quantizer |
| `fp16_drift.png` | `docs/figures/` | fp16 shadow readout drift during QAT |
| `roadmap.png` | `docs/figures/` | hardcoded stage-completion bars |
| `streaming_results.png` | `docs/figures/` | 0.6B streaming collapse/fix history and matrix |
| `stage3_offline.png` | `docs/figures/` | 1.7B offline recovery trajectories |
| `stage3_streaming.png` | `docs/figures/` | 1.7B clean-vs-other states and gate |

No notebooks or other plotting code exist. Markdown image embeds were in
`README.md` and `docs/PROJECT_STATUS.md`; `DEEPDIVE.md` referenced two filenames
in prose.

The authoritative records are `docs/experiment_results.csv` (current matrix),
`docs/experiment_results_stage1.csv` (historical arms), the evaluation JSONs in
`artifacts/stage1/`, the packed-size JSONs, the committed training result
JSONs/run summaries, `artifacts/stage0/gate_results.csv`, and
`artifacts/stage1/layer_sensitivity.json`.

## 2. Problems found

1. **Hardcoded finals.** `final_wer.png` contained ten hand-entered WERs; the
   recovery-era rows were later read from JSON, but the rest were not.
2. **Untracked-log dependence.** `wer_trajectories`, `fp16_drift` and
   `stage3_offline` read logs that are not committed; they could not be
   reproduced from a clean checkout.
3. **No consistent visual language.** A dozen colors, multiple figure sizes,
   dense legends, and different grid treatments across the eight figures.
4. **Crowded and mislabeled panels.** The old streaming matrix was hard to
   read; labels overlapped; mixed-precision and current-matrix evidence was not
   represented at all.
5. **Missing status semantics.** Rejections, the unrun mixed-other split, and
   the no-promotion verdict were not encoded visually.
6. **Scale honesty.** The 37.71 mixed clean result had no dedicated scale
   treatment; a 0–40 axis would crush the 15–19 cluster.
7. **Duplication.** Several figures repeated the same WER or reconstruction
   information.
8. **No scientific tests.** Nothing checked that a plotted number matched the
   CSV/JSON or that a `NOT_RUN` row was not drawn at zero.

## 3. What was redesigned, replaced, or removed

| new figure | research question | replaces |
|---|---|---|
| `01_experiment_comparison.png` | A: baseline vs every candidate | parts of `final_wer` / `streaming_results` |
| `02_accuracy_vs_size.png` | B: measured packed size vs WER | new; replaces size claims spread across prose |
| `03_split_tradeoff.png` | C: clean vs other, numbered ledger | `stage3_streaming` |
| `04_delta_vs_baseline.png` | D: signed ΔWER | new |
| `05_quantization_compression.png` | E: bits, size, reconstruction | `quantizer_error` + parts of `final_wer` |
| `06_training_stability.png` | F: CE/KL/grad/readout/QEC | `wer_trajectories` + `fp16_drift` (current committed data only) |
| `07_streaming_runtime.png` | G: loops and RTF | runtime content from `streaming_results` |
| `08_research_decision.png` | H: promotion and gate gap | `roadmap` |
| `09_layer_sensitivity.png` | task-aware sensitivity | new |
| `10_streaming_recipe_history.png` | 0.6B history + 1.7B baseline | `streaming_results` history |

All eight legacy PNGs were removed. The reasons are also recorded in
[`figures/manifest.json`](figures/manifest.json) and
[`figures/README.md`](figures/README.md). The historical text in
`docs/ACTIVITY_LOG.md` is preserved; a banner points to the new index.

## 4. Scientific verification

Every plotted current value is read from the committed CSV and cross-checked
against the evaluation JSON named by that row. The loader raises
`DataIntegrityError` on a missing artifact or a mismatch.

| record | clean WER | other WER | status |
|---|---:|---:|---|
| Baseline b12 / step 1600 | 15.1483 | 18.9773 | control |
| QEC λ=0.5 | 15.4661 | 19.0909 | rejected: both worse |
| Co-training 25% | 16.3136 | 17.3864 | rejected: clean/other trade-off |
| Co-training 12.5% | 16.5254 | 18.2955 | rejected: clean regression |
| Mixed k-fp16 | 37.7119 | **NOT RUN** | rejected on clean; other not informative |

- Gate: **≤3.74 clean / ≤6.11 other**; unmet. Baseline gap: **11.41 / 12.87**
  WER points.
- Best clean in the current matrix: baseline 15.15. Best other: CT25 17.39,
  but clean 16.31, so it is a single-split record, not a joint winner. Best
  jointly acceptable: **none**. Promotion: **NONE**.
- Packed sizes: baseline/QEC/CT25/CT12.5 **2.232 GB**, mixed **2.335 GB**,
  fp16 **4.699 GB**. The baseline and CT12.5 measurements were re-run
  read-only because their JSONs were missing; both match the CSV.
- Effective bits: 7.60 (baseline/QEC/CT25/CT12.5), 7.95 (mixed), 7.75 (g64,
  computed), 9.70 (FFN-only, computed), 16.0 (fp16). These are computed from
  parameter coverage, not runtime memory.
- Historical arms: g64 15.68/21.48, 2-bit 28.18/34.77, FFN-only 69.28/107.27
  (all 50-utt, 320 ms, step 2000). The 1.7B binary arm was never trained.
- Historical records outside this matrix: b16 is 14.94 clean / 21.59 other;
  b13 is 21.72 clean / 17.95 other (single-split records); state-distill F is
  14.62 clean / 18.18 other at 50 utt, but its 100-utt other confirmation tied
  (20.05 vs 19.99), so it was **not promoted**. None is part of the current
  controlled matrix or the promotion decision.
- Training: step 1600 is the selected state; step 2000 shows the loss/gradient
  rise and is not a promotion candidate. The CT12.5 fp16 shadow readout rises
  to 82.9 at step 1000; the QEC auxiliary term is flat at ≈0.293.
- Sensitivity: `k_proj` has 27.95% of task impact from 4.17% of parameters
  (6.7×); local reconstruction error ranks `o`/`q` above `k`.
- Streaming history: 0.6B path 951.8 → 9.96 clean; best 0.6B pair 9.96/20.11;
  binary readout 18.43; current 1.7B baseline 15.15/18.98.

**Framing:** all current comparisons are the fixed 50-utt diagnostic subset,
not full LibriSpeech. The fp16 marker is the 500-utt Stage-0 reference and is a
different subset. A `NOT RUN` row is never a zero. Packed size is serialized
bytes, not inference memory; no deployment speedup is claimed.

## 5. Before and after

| issue | before | after |
|---|---|---|
| Visual language | many palettes, sizes, grids | one theme, one type scale, fixed semantic colors |
| Data provenance | some figures read untracked logs | every plotted number loaded and validated from committed CSV/JSON |
| Rejected status | implicit in prose | vermillion labels, explicit status, no green for rejected arms |
| Unrun split | absent or easy to read as zero | gray **NOT RUN** bands/text in 01/03/04/07 |
| Outliers | 37.71 crushed the 15–19 cluster | separate off-scale panel/annotation with the full value |
| Size vs accuracy | prose claims | measured-size scatter with fp16 subset caveat |
| Trade-offs | overlapping labels | numbered points + ledger with separate clean/other/delta columns |
| Training noise | 5 overplotted raw traces | rolling median with the raw note; step 1600/2000 marked |
| Runtime | implied speed claims | loops comparable; RTF hatched and explicitly contention-dependent |
| Decision | hardcoded roadmap | evidence-based decision card, gate gap, no promotion |
| Tests | none | 14 new visualization tests; full suite 410 passed, 1 skipped |

## 6. New code structure

```
src/asr1bit/viz/
  theme.py                 palette, typography, layout, save helpers
  data.py                  CSV/JSON loading, cross-checks, Dataset records
  build.py                 deterministic figure registry + manifest
  plots/
    comparison.py          A, C, D
    size.py                B
    compression.py         E
    training.py            F
    runtime.py             G
    decision.py            H
    sensitivity.py         layer sensitivity
    history.py             0.6B recipe history
scripts/make_plots.py      thin CLI (replaces the monolith)
tests/test_viz_data.py     14 data/validation tests
tests/test_viz_figures.py  render/manifest smoke tests
```

Every figure can be rendered alone with `--only`, and into a scratch directory
with `--out-dir`, so tests never touch `docs/figures`.

## 7. Tests, lint and render checks

- `pytest -q`: **410 passed, 1 skipped**.
- `ruff check .`: **All checks passed**.
- `PYTHONPATH=src python scripts/make_plots.py --out-dir docs/figures --dpi 220`:
  wrote all ten PNGs and `manifest.json`.
- Every PNG was opened at normal viewing size and inspected for label
  collisions, clipping, color meaning and empty canvases. The render smoke test
  also checks dimensions, non-blank pixels and manifest contents.
- Markdown embeds were checked against the generated filenames.

## 8. Data that could not be plotted

- The 100-utt baseline reference: artifacts are on `state-distill`, not this
  branch; different subset; not ranked.
- Per-step stage-3 offline recovery: source logs are untracked.
- g64 / 2-bit / FFN-only packed sizes: not separately measured; only WER and
  computed effective bits are shown.
- 1.7B binary: never trained.
- Runtime memory, latency distributions, deployment throughput: not measured.

The retired `stage3_offline` and `wer_trajectories` figures therefore have no
one-to-one replacement; their final metrics remain in committed records and
`docs/figures/README.md` documents the mapping.

## 9. Files changed

The working tree intentionally remains uncommitted. The changed set is:

- Added: `src/asr1bit/viz/` (theme, data, build, ten plot modules),
  `tests/test_viz_data.py`, `tests/test_viz_figures.py`,
  `docs/figures/README.md`, this audit, `docs/figures/manifest.json`, ten PNGs.
- Replaced: `scripts/make_plots.py` (592-line monolith → thin CLI).
- Added read-only measurements: `artifacts/stage1/packed_size_aligned17b12_step1600.json`,
  `artifacts/stage1/packed_size_cotrain12_step1600.json`.
- Removed: the eight legacy PNGs listed in section 1.
- Updated Markdown references: `README.md`, `docs/PROJECT_STATUS.md`,
  `docs/DEEPDIVE.md`, `docs/stage1_results.md`, `docs/ACTIVITY_LOG.md`,
  `docs/EXPERIMENT_MANIFEST.md`, `docs/HANDOFF.md`,
  `docs/next_experiment_results.md`, `docs/layer_sensitivity_report.md`,
  `docs/final_research_report.md`, `docs/research_decision.md`.

The final `git status --short` / `git diff --stat` is reported in the task
summary rather than embedded here, so the document does not go stale when the
working tree is reviewed.

## 10. Final assessment

The figures now give a researcher the same answer the artifacts give: the
baseline remains the control, every candidate is rejected, the best-other CT25
is a single-split trade-off, the mixed other split was not run, and the
original gate remains far away. The redesign did not change any experiment
result; it removed hardcoded/untracked inputs, made provenance explicit and
made the negative and unrun evidence visible.
