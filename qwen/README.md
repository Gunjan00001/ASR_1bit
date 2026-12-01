# ASR-1-bit-Qwen

English streaming ASR with near-binary weight quantization (`{-1,+1}` target,
ternary fallback), built **only** from Qwen models and targeting R2T2-class
published streaming quality on CPU/edge.

- **Plan of record:** [`docs/PLANNING.md`](docs/PLANNING.md)
- **Base models (Apache-2.0):**
  - `Qwen/Qwen3-ASR-0.6B`
  - `Qwen/Qwen3-ASR-1.7B`
  - `Qwen/Qwen3-ForcedAligner-0.6B`
- **Scope:** English only, research use, no distribution.
- **No R2T2 weights/code are used** — R2T2 is a benchmark target only.

> **Status 2026-12-01 — research line closed.** The retained model is ternary
> `aligned17b12/step1600`: **15.15 clean / 18.98 other** at 320 ms (50 utt;
> 17.02 / 22.88 on the full clean/other splits). Int4, calibrated PTQ, 2-bit,
> g64, co-training, mixed k-fp16, QEC, text/EOS guards and state distillation
> were all measured and rejected. Consolidated report:
> [`docs/research_consolidation_2026-12.md`](docs/research_consolidation_2026-12.md).

---

## At a glance (for a first-time reader)

**The problem.** Take Qwen3-ASR — a state-of-the-art English speech recogniser —
and force its weights to be *ternary* `{−1, 0, +1}` (with a binary `{−1, +1}`
target). Few-bit weights replace multiplications with additions and
comparisons, which is what makes real-time, low-power, on-device speech
recognition possible. The catch: quantization destroys accuracy, and for
*streaming* recognition it destroyed the model completely.

**The headline.** The official Qwen streaming algorithm used to **collapse** for
quantized weights — WER **203.5 %** with endless repetition loops. It now
streams at **11.55 % clean / 18.98 % other** (320 ms chunks, 50-utt test sets)
with **zero loops**, on ternary weights, while the best offline quantized model
reaches **7.52 %** (ternary) / **10.70 %** (binary) on the full 28,539-utterance
training cache.

**The fix, in one line.** A forced-aligner supplies word-level time-stamps, from
which we build per-chunk training targets ("say exactly the words that end in
this 320 ms window, or say nothing") plus an append-only loop-suppressing
emission policy — so the model is *taught* the streaming question instead of
having to infer it.

**The honest status.** The project's fixed bar is "within `+1.5` WER of the fp16
1.7B model" (≤ 3.74 / 6.11). It is **not met yet**; the measured bottleneck is
*quantization damage*, not capacity or the recipe, and the next two levers are
identified (a complete offline recovery for the 1.7B, and unbiased stochastic
rounding). Everything is reproducible from committed launchers, tags and
per-evaluation JSONs.

**Start here:** [`docs/DEEPDIVE.md`](docs/DEEPDIVE.md) — the whole project
explained from the ground up, including every failed attempt with its number
(also written as viva/interview preparation). Current state:
[`docs/HANDOFF.md`](docs/HANDOFF.md). The plan of record:
[`docs/PLANNING.md`](docs/PLANNING.md).

---

## Where the project stands (2026-10-15)

All numbers are WER % at **320 ms chunks** unless stated; every row is backed by
a JSON under `artifacts/stage1/` (regenerate the summary with
`PYTHONPATH=src python scripts/make_plots.py`).

| What | test-clean | test-other | Source |
|---|---:|---:|---|
| fp16 Qwen3-ASR-**1.7B** streaming (Stage-0 gate anchor) | **2.24** | **4.61** | `docs/stage0_results.md` |
| fp16 Qwen3-ASR-**0.6B** streaming (our portable path) | 2.33–2.54 | 6.27 | Stage 0 / `streaming_pretrained*` |
| **Ternary, all 196 decoder projections — offline** (28 539-utt cache) | **7.52** | — | `qat_ternary_full` (the run's best in-loop reading; its final checkpoint evaluates 7.63) |
| Binary, all 196 decoder projections — offline | 10.70 | — | `qat_binary_full` |
| Streaming, *naive chunked re-feed* variant (not the official algorithm) | 9.43 | — | `streaming_ternary_noprefix128` |
| **STREAMING, official prefix algorithm — aligned targets + LSP** | **9.96** | 20.11 | `streaming_opd_al8s1000` — **best clean** (6 000-aligned recipe, selected step-1 000 state, zero loops; `other` regressed +1.13) |
| ↳ best `other` so far (same recipe family, smaller aligned set) | 11.55 | **18.98** | `streaming_al5_step1000` |
| ↳ its 160 ms / 1000 ms sweep | 13.77 / 10.70 | — | `streaming_opd_al5best_*` |
| ↳ the `aligned2` state (history) | 12.92 | 20.00 | `streaming_opd_aligned2` |
| ↳ that state at 160 ms / 1000 ms | 13.24 / 10.59 | 20.80 / 16.59 | `*_c160`, `*_c1000` |
| Streaming, binary arm, same recipe (best measured) | 18.43 | 25.45 | step-1 250 state (weights lost to a resume ✗; final weights give 27.54 / 26.93) |
| Naive QAT, before the recovery recipe (history) | ≈100 | — | `docs/stage1_results.md` |

**The Stage-4 gate** is *within `+1.5` absolute of the fp16 1.7B baseline at
320 ms*, i.e. **clean ≤ 3.74 / other ≤ 6.11**. It is **not met yet**. The
honest attribution of the remaining gap is **quantization damage, not streaming
capacity and not the recipe**: the fp16 *0.6B* streams at 2.54 / 6.27 — close
to the 1.7B's 2.24 / 4.61, so model size is not what limits the fp16 side —
while quantization alone costs **+5.4** on the offline path (2.11 → 7.52),
above the entire +1.5 budget. Whether that damage shrinks with scale is the
1.7B question — and it now has a *working pipeline* with a measured answer: a
multi-cycle offline recovery (20.55 → 16.53 → 11.76), then a **deep 9.85 base
re-aligned at lr 2.5e-6 with a 6 000-utterance aligned set** → **15.15 clean /
18.98 other, zero loops on clean** (step 1 600 of `aligned17b12`). Three
measured facts sit under it: halving the LR rescues the deep base (18.43 →
16.53), a warmup alone is neutral, and the scaled aligned set adds ~1.4 clean.
State selection is load-bearing — that same run's step 1 200 reads 131.57 with
121 loop truncations. Full record: [`docs/stage3_results.md`](docs/stage3_results.md).

**Is progress being made? Yes, and it is measurable:**

1. **The quantization machinery is proven** — BitLinear QAT is implemented,
   audited and unit-tested (337 tests, ruff clean); loss controllability is
   demonstrated (ternary QAT memorizes a batch exactly); the quantizer's error
   on the real decoder weights matches the closed-form expectation.
2. **The offline recovery recipe scales** — from total collapse (WER ≈ 100 for
   naive ternary QAT) to **7.52 ternary / 10.70 binary** on the full
   28 539-utterance cache.
3. **The official streaming algorithm is fixed at the recipe level** — it used
   to collapse outright for quantized models (**203.5 WER, repetition loops**);
   with **forced-aligner chunk targets + the LSP loop-emission policy** it now
   streams at **11.55 clean / 18.98 other** (the longer 5 000-step cycle's
   step-1 000 state; the earlier promoted state was 12.92 / 20.00), zero
   repetition loops, and the binary arm follows (best measured 18.43 / 25.45).

**What is open:** the `+1.5` gate (quantization damage), the 1.7B scale test
(paused on cluster capacity), edge deployment (Stage 5) and the final write-up
(Stage 6).

---

## The story so far — six stages

| Stage | State | What it means |
|---|---|---|
| **0. Baselines & harness** | ✅ gate passed (`0.2.0`) | fp16 baselines reproduced; anchors locked (1.7B streaming 2.24 / 4.61, `X = +1.5`) |
| **1. BitLinear + QAT** | ✅ machinery done | quantized layers, QAT loop, caches, launchers; naive ternary QAT collapses (≈100 WER) |
| **2. Accuracy recovery** | ✅ recipe found & scaled | FFN warm start → attention rollout + frozen anchor → anneals; ternary **7.52** / binary **10.70** offline on the full cache |
| **3. Scale to 1.7B** | ⏸ paused (cluster) | FFN warm start **22.03** → attention rollout **20.55**; the aligned recipe needs ~45 GB *stable* GPU memory |
| **4. Streaming parity (LSP)** | 🟡 recipe delivered, gate open | official algorithm **203.5 → 12.92 / 20.00**, zero loops; append-only LSP policy implemented + tested |
| **5. Edge deployment** | ⬜ not started | CPU/RTF work (RTF < 1 target) |
| **6. Evaluation & write-up** | 🟡 begun | `docs/stage4_results.md`, `docs/PROJECT_STATUS.md`, HANDOFF, this README, figures regenerated from artifacts |

The recipe (all committed and reproduced by launchers in `scripts/`):

```
best offline checkpoint (ternary or binary, full cache)
  → aligned-targets streaming SFT:  Qwen3-ForcedAligner-0.6B word timestamps
      → per-chunk targets ("emit the words whose end time falls in this chunk,
        then stop"; empty chunks are stop samples)
      → 50/50 mix with standard samples, 2 400 aligned utts pooled
  → evaluate with the OFFICIAL prefix algorithm + LSP loop policy
      (margin 3 words, truncate loops keeping one occurrence, append-only)
```

**Promotion rule (learned the hard way):** only *full-sample* evaluations
(50 utts, both splits) decide. The fixed 20-utt in-training guardrail neither
level- nor trend-transfers (aligned3's guardrail looked best at 8.7–9.2, its
full-sample clean was worst at 14.41). Every failed recipe is kept with its
numbers in [`docs/LAB_NOTES.md`](docs/LAB_NOTES.md).

---

## Figures — the current visual system

All figures are generated from committed experiment records by
`PYTHONPATH=src python scripts/make_plots.py`. The build validates every
completed CSV row against the evaluation JSON it names, then writes the PNGs
and [`docs/figures/manifest.json`](docs/figures/manifest.json). The index and
full captions are in [`docs/figures/README.md`](docs/figures/README.md).

The comparison protocol is the official Qwen3-ASR prefix algorithm at **320 ms**
with greedy decoding and the LSP loop policy, on the fixed **50-utt diagnostic
subset (seed 0)**. This is **not full LibriSpeech**. The baseline is
`qat_stream_aligned17b12/step1600.pt` at **15.15 clean / 18.98 other**; the
acceptance gate is **≤3.74 / ≤6.11** and it remains unmet. No candidate has
been promoted.

The design is deliberately uniform: white ground, one sans-serif family, blue
for clean, orange for other, dark neutral for the baseline, vermillion for
regressions/rejections, green only for a verified improvement, and light gray
for a measurement that does not exist. A `NOT RUN` cell is never drawn at zero.
Packed size is serialized checkpoint size, not runtime memory, and no speedup is
claimed.

| figure | research question | one-line reading |
|---|---|---|
| [`01_experiment_comparison.png`](docs/figures/01_experiment_comparison.png) | A | Baseline versus every evaluated candidate; every candidate loses on at least one split. |
| [`02_accuracy_vs_size.png`](docs/figures/02_accuracy_vs_size.png) | B | Measured packed size versus WER; the fp16 marker is a different-subset reference. |
| [`03_split_tradeoff.png`](docs/figures/03_split_tradeoff.png) | C | Clean/other arrows plus a numbered candidate ledger; no split is averaged. |
| [`04_delta_vs_baseline.png`](docs/figures/04_delta_vs_baseline.png) | D | Signed ΔWER; the mixed clean outlier is isolated, its other split is NOT RUN. |
| [`05_quantization_compression.png`](docs/figures/05_quantization_compression.png) | E | Weight bpw, computed effective bpw, measured packed size, and a non-WER reconstruction diagnostic. |
| [`06_training_stability.png`](docs/figures/06_training_stability.png) | F | CE/KL/grad/readout/QEC panels; step 1600 selected, step 2000 unstable. |
| [`07_streaming_runtime.png`](docs/figures/07_streaming_runtime.png) | G | Loop counts are comparable; RTF is contention-dependent and descriptive only. |
| [`08_research_decision.png`](docs/figures/08_research_decision.png) | H | Promotion NONE; best clean, best other, best joint, gate and remaining gap. |
| [`09_layer_sensitivity.png`](docs/figures/09_layer_sensitivity.png) | — | Task-aware sensitivity: `k_proj` is 6.7× over-represented in task impact. |
| [`10_streaming_recipe_history.png`](docs/figures/10_streaming_recipe_history.png) | — | The 0.6B recipe history, with the separate current 1.7B baseline. |

### Key figures

![Baseline versus every candidate](docs/figures/01_experiment_comparison.png)

![Clean versus other trade-off](docs/figures/03_split_tradeoff.png)

![Research decision](docs/figures/08_research_decision.png)

### 01 — Baseline versus every candidate

The baseline row is shaded and its points are larger. Candidate row labels are
vermillion and the mixed row has an explicit gray **other split: NOT RUN**
band. Every point is labeled with its exact WER. The 100-utt baseline reference
is not plotted: it is a different subset and its artifacts are not present on
this branch.

### 02 — Accuracy versus packed size

The four ternary candidates all measure **2.232 GB**, so their labels use
leader lines rather than horizontal jitter. Mixed k-fp16 is **2.335 GB** at
37.71 clean; the hollow fp16 marker is **4.699 GB** and its evaluation is a
500-utt Stage-0 reference, shown for scale only. X is decimal GB of packed
serialization; Y is WER. There is no runtime-memory measurement.

### 03 — Clean versus other

Arrows start at the baseline. Numbered points map to the ledger, which shows
clean, other, and signed deltas separately. CT25 and CT12.5 improve other but
regress clean; QEC regresses both; mixed other is NOT RUN. The gate box and the
remaining gaps are drawn. No averaged score is defined or used.

### 04 — Change relative to baseline

Δ = candidate − baseline. Negative is better. QEC is +0.32 clean / +0.11
other; CT25 is +1.17 / −1.59; CT12.5 is +1.38 / −0.68. Mixed clean is +22.56
and is isolated in a second panel. Green is reserved for the verified
single-split improvements and is hatched; the unrun mixed other is gray
**NOT RUN**, not zero.

### 05 — Quantization and compression

The left panel distinguishes quantized-weight bpw, computed effective bpw
(including unquantized bf16 parameters), and measured packed size. The right
panel is measured weight reconstruction error; it is **not** a WER proxy.
Ternary, g64, 2-bit, mixed, FFN-only, fp16 and the unrun 1.7B binary arm are
kept distinct. Effective bpw is computed from parameter coverage, not measured
runtime memory.

### 06 — Training stability

Cross-entropy, KL, gradient norm, the offline fp16 shadow readout and the QEC
auxiliary term. The rolling median (window 21) is a display aid; raw per-step
records remain in the committed logs. Step 1600 is the selected state; step
2000 rises/collapses and is never a promotion candidate. The readout is offline
n=50, not the official streaming subset. The QEC term is flat at ≈0.293 and is
labeled as **not** evidence of learning.

### 07 — Runtime and streaming behavior

Loop truncations are directly comparable: baseline 0/4, QEC 0/0, CT25 0/0,
CT12.5 0/0, mixed 5/NOT RUN. RTF is measured but was collected under
shared-cluster contention; it is hatched and explicitly descriptive, not a
speed benchmark. Memory and latency distributions were not measured.

### 08 — Research decision

**Promotion status: NONE.** Best clean in the current matrix is the baseline
15.15. Best other is CT25 17.39, but its clean is 16.31, so it is a single-split
record, not an overall winner. Best jointly acceptable: **none**. Mixed other:
**NOT RUN**. The original target is ≤3.74/≤6.11; the baseline gap is
**11.41 / 12.87** WER points.

### 09 — Layer sensitivity

The component panel shows that `k_proj` carries **27.95%** of first-order task
impact from **4.17%** of parameters (6.7×). Local reconstruction error ranks
`o`/`q` above `k`, which is exactly why a reconstruction-only screen would have
selected the wrong layers. The screen is not a WER measurement.

### 10 — Streaming recipe history

The 0.6B official-algorithm path runs 951.8 → 920.6 → 448.3 → 349.9 → 278.2 →
144.6 → 12.92 → 11.55 → 9.96 clean. The binary readout at 18.43 is a side
readout, not part of the ternary path. The best 0.6B pair is 9.96 clean / 20.11
other. The current 1.7B baseline is a different model and is not connected.
Chunk-size ablations at 160/1000 ms are omitted as different protocols.

### Retired figures

The eight previous PNGs (`wer_trajectories`, `final_wer`, `quantizer_error`,
`fp16_drift`, `roadmap`, `streaming_results`, `stage3_offline`,
`stage3_streaming`) were removed. Their reasons and replacements are in
[`docs/figures/README.md`](docs/figures/README.md) and
[`docs/visualization_audit.md`](docs/visualization_audit.md). Historical
filenames in `docs/ACTIVITY_LOG.md` are retained as history; the log has a
banner pointing to the current index.

---

## Plan — what happens next

1. **In flight (0.6B, cluster permitting).**
   - `qat_stream_aligned5b.pbs` — the resume of the longer cycle (to step 5 000,
     ending ~21:15); its step-2000/2500/3000 states are being scored on full
     samples (`eval_aligned5b.pbs`) because the 20-utt guardrail *improved*
     (8.94 @2 000, 9.18 @2 750) while the same schedule's early full samples
     fell (11.55 → 12.82 → 14.30) — the fourth guardrail-vs-metric divergence in
     this project, so only full samples decide.
   - `qat_stream_bin_long.pbs` — a **3 000-step** binary run starting from the
     new best ternary state (the 1 500-step budget was too short; the binary
     transition spread 18.4/27.5/36.4 across nominally identical runs), with six
     selectable checkpoints.
   - Cluster rules that gate all of this: submit only when a GPU genuinely has
     ≥20 GB free, ≥35 GB for training runs (`scripts/pick_gpu_wait.sh` waits
     inside the job); co-tenants grow mid-run and OOM'd four attempts on
     2026-10-15.
2. **Quantizer-side levers** for the quantization-damage gap — stochastic
   rounding and co-training (precision schedules / mixed ternary-binary) are the
   untried options, alongside scale.
3. **Stage 3 — the 1.7B.** The anchored fp32-AdamW retry ran clean (1 200 steps,
   **no permanent dip**) and gave the first streaming number: **29.24 clean**
   from an offline **24.05**. That is the finding: the streaming recipe
   transfers (gap +5.2 vs the 0.6B's +4.0), but the 1.7B's quantization damage
   is **+22.4** against its fp16 offline (1.63) versus the 0.6B's **+5.4** —
   because it never received the *complete* offline recovery recipe. **Next:**
   full-cache QAT + anneal cycles on the 1.7B (offline target sub-10) *before*
   repeating the aligned streaming SFT. 1.7B jobs need `mem=64gb` (host-RAM
   SIGKILL otherwise, as its own final eval showed).
4. **Stage 5 (edge)** — CPU/RTF work once the accuracy gates are judged.
5. **Stage 6 (write-up)** — keep the docs and figures regenerated from
   artifacts; `docs/stage4_results.md` holds the full streaming record.

Full report and history: [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md).
**Next agent: start with [`docs/HANDOFF.md`](docs/HANDOFF.md)** (state, recipe,
what's left, pitfalls) and [`docs/GPU_ACCESS.md`](docs/GPU_ACCESS.md) (cluster
access). Operating rules: [`rules.md`](rules.md); step-by-step work log:
[`docs/ACTIVITY_LOG.md`](docs/ACTIVITY_LOG.md).

---

## Development

Local dev/unit-test environment is Python **3.12** (pinned in `.python-version`),
created with [`uv`](https://docs.astral.sh/uv/):

```bash
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"   # Windows
# uv pip install --python .venv/bin/python -e ".[dev]"          # Linux/macOS
```

Run the suite and linter:

```bash
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m ruff check .
```

The Kaggle/Colab runtime (Linux + CUDA, includes `qwen-asr[vllm]`) is described
in `requirements-stage0.txt`. Qwen3-ASR streaming is **vLLM-only**, so streaming
baselines run on GPU hosts, not on the local dev machine.

## Layout

Contributing or extending the code? Start with
[`docs/CODE_GUIDE.md`](docs/CODE_GUIDE.md) (file-per-concern rules, commenting
style, the safe way to split a large file, and the telemetry/docs every run
must emit).

```
src/asr1bit/   # package (quant, bitlinear, replace, data, qwen, train, eval, deploy)
tests/         # unit tests
configs/       # run configurations
docs/          # planning, design, status reports, figures
scripts/       # run/launch/plot tooling (incl. PBS launchers)
rules.md       # operating rules for agents/developers
```

## Versioning

Tags use `MAJOR.MINOR.BUGS`: **MAJOR** = end-to-end milestone, **MINOR** = a
completed stage (gate passed), **BUGS** = fixes and non-stage checkpoints.
Stage work lands on the **current working branch** — `stage-1` today — and `main`
advances only when a stage gate passes (it still sits at the `stage-0` merge,
`0.2.0`). Branch names track *gates*, not the plan's stage numbers: the work of
plan-Stages 1–4 all lands on `stage-1` until the next gate passes. Checkpoints
are documented in [`CHANGELOG.md`](CHANGELOG.md).
