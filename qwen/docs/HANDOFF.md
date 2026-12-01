# Handoff — ASR-1-bit-Qwen (for the next agent/developer)

**Date:** 2026-10-11 · **Branch:** `stage-1` · **Owner:** Gunjan00001
**Stage-3 results file:** [`docs/stage3_results.md`](stage3_results.md).
**Read this first**, then `docs/PROJECT_STATUS.md` (status + graphs),
`docs/ACTIVITY_LOG.md` (every step, failure, fix), `rules.md` (operating rules),
`docs/GPU_ACCESS.md` (cluster access), `docs/CODE_GUIDE.md`
(code layout + commenting rules).
**Want the whole story from zero — or preparing a viva/interview?**
[`docs/DEEPDIVE.md`](DEEPDIVE.md) explains the project from the ground up and
indexes every failed/successful attempt with its number.

---

## 0. Latest session (2026-10-12 → 10-13) — WP1 streaming SOLVED at the recipe level: 12.92 clean / 20.00 other, zero loops

- **The deliverable recipe (aligned targets, T4.1–T4.3):**
  `scripts/qat_stream_aligned2.pbs` — forced-aligner chunk targets
  (`--aligned-targets 1`, Qwen3-ForcedAligner-0.6B, targets = the words whose
  end time falls in each 320 ms chunk, `--aligned-stop-stride 2`) mixed 50/50
  with standard samples, from the best offline checkpoint
  (`qat_ternary_full`, 7.52 → `qat_stream_aligned2`). Evaluate with
  `scripts/eval_streaming_opd.pbs` (`TRUNC=1`, `CHUNK=160|320|1000`,
  `CFG=clean|other`; the LSP loop policy `--lsp-truncate-loops 1` is on).
- **Final 0.6B matrix (official prefix algorithm, 50 utts, loop policy on):**

  | checkpoint | 160 ms | 320 ms | 1 000 ms |
  |---|---:|---:|---:|
  | **ternary aligned5 — clean (NEW BEST)** | (running) | **11.55** | (running) |
  | **ternary aligned5 — other (NEW BEST)** | — | **18.98** | — |
  | ternary aligned (prev) — clean | 13.24 | 12.92 | **10.59** |
  | ternary aligned (prev) — other | 20.80 | 20.00 | **16.59** |
  | binary aligned — clean | — | **18.43** (step-1 250 state) / 27.54 (final) | — |
  | binary aligned — other | — | **25.45** / 26.93 (final) | — |
  | fp16 pretrained (same portable path) | — | 2.33 | — |

  History: collapse 203.5 (10-11) → DAgger 920 → distillation 448/350/278 →
  LSP loop policy 144.6 → **aligned 12.92** (zero loops). The `+1.5` gate
  (~3.7/6.1, against the **fp16 1.7B** anchors) is **not** met. The gap is
  **quantization damage, not streaming capacity or the recipe**: the fp16 *0.6B*
  streams at 2.54/6.27 (near the 1.7B's 2.24/4.61 — size is not what limits the
  fp16 side), while quantization alone costs +5.4 offline (2.11 → 7.5), above
  the whole +1.5 budget. Whether the damage shrinks with scale is the open 1.7B
  question. The binary path is only +5.5 behind ternary in *streaming* (vs +32
  offline) — the aligned targets are the binding supervision, not the precision.
- **Stage 3 (1.7B): first streaming measurement done — the bottleneck is the
  offline base, not the streaming recipe.** FFN warm start 22.03 → anchor-free
  attention rollout 20.55 → the **anchored fp32-AdamW aligned retry ran clean**
  (1 200 steps, zero OOMs, no permanent dip; offline recovering 27.97 → 24.05)
  → **streams at 29.24 clean / 33.75 other** (official algorithm, 320 ms,
  50 utts; CER 16.99/19.93; 5/6 loop truncations). The streaming recipe transfers — its
  streaming-vs-offline gap is +5.2 versus the 0.6B's +4.0 — but the 1.7B's
  quantization damage is **+22.4** against its fp16 offline (1.63), versus the
  0.6B's **+5.4** (2.11 → 7.52), because it never received the 0.6B's *complete*
  offline recovery recipe before the streaming SFT. **In flight:** `qat_17b_recover1` (offline
  recovery cycle: anchored, lr 1.5e-6, 2 500 steps, `--quant-stochastic 1`).
  **Next:** add anneal cycles until the offline target (~sub-10) is reached,
  *then* repeat the streaming SFT — and note 1.7B jobs need
  `mem=64gb` or they die in their own final eval (host-RAM SIGKILL).
- **Binding cluster lessons:** never set `PYTORCH_CUDA_ALLOC_CONF` (driver 525);
  `gradient_checkpointing_enable()` breaks the frozen-only setup; `adam8bit`
  needs `~/miniconda3` (bitsandbytes 0.50.2) — verify it engaged; GPU pickers
  race with co-tenants that grow, so pin or expect OOMs.
- **Running (2026-10-15):** `11369` `qat_stream_aligned5.pbs` — one *longer*
  aligned cycle (5 000 steps at lr 5e-6 from the 7.5 base; the 2 500-step
  aligned2 was still descending when it ended); `11371` `qat_stream_bin_es.pbs` —
  the binary early-stopping re-run (from the ternary aligned2, bit_width 1.0,
  `--keep-step-checkpoints 500`) to recover a binary streaming state better than
  the 27.54/26.93 of the resumed weights (the 18.43/25.45 step-1 250 state was
  lost to that resume).
- **Next:** (1) **the depth-fix pair in flight** (`aligned17b10` =
  `--warmup-steps 500`, `aligned17b11` = `--lr 2.5e-6`, both on the same 9.85
  base as `aligned17b8`, which regressed to 18.43 vs the shallower base's
  16.63): if either restores ≥16.63 the deep-base ceiling is a *recipe*
  problem; if neither does, **10.81 is the pipeline's operating point** and
  Stage-B's next lever is elsewhere. Decide on full-sample evals only.
  (2) **The 1.7B operating point is fixed and measured:** recover to the deep
  **9.85** base (recover7 lineage), then re-align with the **6 000-utterance**
  aligned set at **lr 2.5e-6** (`aligned17b12`), selecting the **step-1600**
  state → **15.15 clean / 18.98 other** (0 / 4 loops at 320 ms) — the line's
  best pair on both splits. Three measured facts sit under it: halving the LR
  rescues the deep base (18.43/25.34 → 16.53/22.05 for the 1 200-aligned arm),
  a 500-step warmup alone is neutral (19.17/22.39), and the scaled aligned set
  is worth a further ~1.4 clean. **State selection is load-bearing**: step 1 200
  of that same run reads 131.57 (121 loop truncations) while step 1 600 reads
  15.15. Every arm gets a state sweep; aligned words are cached
  (`data/aligned_cache/`, keys for 1 200/2 400/6 000/8 000), so re-runs skip
  the aligner pass.

  **(2b) All four recipe axes are now measured and settled at their optima:**
  lr **2.5e-6** (warmup neutral, halving from 5e-6 is the rescuer), aligned set
  **6 000** (`other` improves monotonically with size — 8 000 gives the best
  `other` 17.95 — but `clean` peaks at 6 000), mix **0.5** (0.4 is worse on
  both splits and loops rose), and **2 000 steps** (6 000 steps tie clean at
  best and degrade afterwards). The remaining gap to the gate is
  **quantizer-side, not recipe-side**; the untested lever there is co-training
  (mixed ternary/binary), and the Stage-5 edge-deployment track is unstarted. (3) **The 0.6B line** is saturated by
  measurement: best clean **9.96** (`aligned8/step1000`, tag 0.2.48) and best
  other **18.98** (`aligned5/step1000`) — two different holders, both recorded;
  the scaled aligned set (6 000) reached 11.55, the mix-ratio arm 13.67, the
  binary arm 26.80. More 0.6B recipe search is *not* where value lies.
  (4) **The quantizer-side levers** remain the untried half for the gate:
  stochastic rounding was measured *harmful* (24.15 vs 20.76, tag-adjacent
  experiment 2026-10-16); co-training (precision schedules / mixed
  ternary-binary) is still untested. (5) The write-up is current:
  `docs/stage3_results.md` (1.7B, incl. the dose-response), `stage4_results.md`
  (0.6B streaming), this file and the live status.

---

## 1. Where the project stands (30-second version)

| Layer | Result | Reference |
|---|---|---|
| **Offline WER**, ternary, all 196 decoder projections | **9.2** (best 9.1) | fp16 pretrained 2.44; naive QAT ≈ 100 |
| **Offline WER**, binary, all 196 decoder projections | **10.7** | same |
| **Streaming 320 ms** (valid chunked re-feed variant) | ternary **9.43**, binary **10.28** | same-variant pretrained 2.54 |
| Streaming 320 ms, official prefix algorithm | **12.92 clean / 20.00 other** (aligned recipe, zero loops; was 203.5 collapse) | see §0 |
| LSP emission (append-only) | policy implemented + tested | Stage 4 / T4.4; WER-neutral, reports commit latency |

- Stage 0 gate passed (`0.2.0`); Stage 1/2 machinery is implemented, tested
  (337 tests, ruff clean), documented, and pushed.
- The quantization pipeline works: ternary/binary weights across the whole
  decoder recover to single-digit/low-teens WER via the recipe in §2.
- **The open problem is streaming robustness of the official algorithm** — a
  training-side (Stage 4) issue, addressed by WP1 on-policy streaming SFT +
  LSP emission (see §3, §0).

## 2. The recipe that works (copy-paste ready)

Training stages (all `qsub`-able from `scripts/`; the full provenance is in
`docs/ACTIVITY_LOG.md`):

1. **FFN warm start** — quantize `gate/up/down` only, train from pretrained:
   `scripts/qat_ternary_ffn.pbs` (3 000 steps, lr 2e-4, 4k cache) → ~25.7 WER.
2. **Attention rollout + frozen-teacher anchor** — quantize attention too
   (196 layers), `L = 0.9·CE + 0.1·KL(student ‖ frozen pretrained teacher)`,
   lr 5e-5: `scripts/qat_attn_rollout.pbs` → 22.6; warm restart
   (`scripts/qat_attn_rollout_ext*.pbs`) → 14.4.
3. **Long runs on 8k data** (fresh cosine cycles, anchor 0.05):
   `scripts/qat_ternary_long.pbs` (lr 2.5e-5, 8 000 steps) → **11.4**;
   `scripts/qat_ternary_long2.pbs` (lr 1e-5, 4 000 steps) → **9.2**.
   Binary: `qat_binary_long.pbs` (lr 2e-5, 6 000) → 12.9 →
   `qat_binary_long2.pbs` (lr 1e-5) → 11.1 → `qat_binary_long3.pbs`
   (lr 5e-6) → **10.7**.
4. **Progressive precision for binary** — switch `bit_width=1.0` starting from
   the ternary checkpoint (never train binary from fp; it stalls at ~98).

Key flags: `--policy decoder_attn_ffn --bit-width 1.58|1.0 --learnable-scale 1
--frozen-teacher 1 --distill-weight 0.05..0.1 --distill-temp 2.0
--lr-schedule cosine --alpha-mode delay --alpha-warmup-frac 0.02..0.05
--lazy-collate 1 --train-cache <cache> --train-n <n>`.
`--resume` continues a run (advances LR + step); `--init-from` starts a new
phase from a checkpoint (step resets to 0). **Never `--resume` without the LR
advance — the bug is fixed but the distinction matters.**

Streaming evaluation (valid variant): `scripts/eval_streaming.py` with
`--unfixed-token-num 9999 --max-new-tokens 128` (chunked re-feed; every chunk
regenerates the full transcript; RTF ~10). The official prefix algorithm
(`--unfixed-token-num 5`) is broken for QAT models.

## 3. What's left (prioritized work packages)

**WP1 — Streaming robustness (critical path; Stage 4). — IMPLEMENTED, RESULT PENDING**
The official prefix algorithm collapsed because the model (a) runaway-generated
on near-empty warm-up chunks and (b) fell into repetition loops when continuing
its own rolled-back text. Scaled streaming SFT (5 000 steps, static gold prefixes
+ silence samples) improved 1296 → 203.5 but did not fix it; inference controls
fail (rep-penalty 438, ngram=4 264).
- **On-policy streaming SFT: done** — `--op-rollout` replays the official
  algorithm with the current model (batched), training on the reference
  remainder of its own prefixes; warm-up chunks train EOS; mixed ≥50 % standard
  samples (`docs/LAB_NOTES.md` 2026-10-11 has the full design argument).
  Launchers: `scripts/qat_stream_opd.pbs` (phase 1, running as `11020`),
  `scripts/qat_stream_opd2.pbs` (phase 2, fresh rollout).
- **LSP emission policy (Stage 4/T4.4): done** — `LSPState`, `update_lsp`,
  `emit_stable`, `flush_lsp` in `src/asr1bit/qwen/stream.py`; append-only by
  construction with a word-level margin; reported via
  `scripts/eval_streaming.py --lsp-margin-words N` (revision count + committed
  fraction at 50 %/80 % of the audio).
- **Pending:** the decisive official-algorithm eval (`scripts/eval_streaming_opd.pbs`,
  target single-digit WER); if phase 1 still loops, raise `--op-mix-frac` or run
  in-job refreshes (`--op-refresh-every`) before touching the offline recipe.

**WP2 — Offline scale-up.**
The 8k-data recipe plateaued at 9.2 / 10.7. The full **28 539-utterance**
`train-clean-100` cache is built (`data/qat_clean_train.100_full.pt`, 100.6 h,
23 GB). Continuations with fresh cosine cycles are the cheapest test:
`scripts/qat_ternary_full.pbs` (running as `11022`, 10 000 steps, lr 1e-5) and
`scripts/qat_binary_full.pbs` (held: no GPU ≥35 GB free) — re-run stages 1–3 on
the full cache only if these win.

**WP3 — `test-other`.**
All numbers are `test-clean` (50-utt fixed subsample, seed 0). Run the recipe's
evaluation on `test-other` for the clean/other pair the plan requires.

**WP4 — fp16 shadow-drift fix.**
The fp16 readout drifts (31–50 WER) during QAT; lower lr + anchor tamed it but
did not eliminate it. A trust-region/anchor formulation is the plan's
"co-train" story.

**WP5 — Stage 3: scale to 1.7B.**
Memory stack (LoRA/partial QAT), checkpoint/resume (ready), run + eval.

**WP6 — Full evaluation matrix + writeup** (160/320/1000 ms, clean/other,
packed size, CPU RTF).

## 4. Assets map

| Asset | Location |
|---|---|
| Best ternary checkpoint (9.2) | `data/checkpoints/qat_ternary_long2/last.pt` |
| Best binary checkpoint (10.7) | `data/checkpoints/qat_binary_long3/last.pt` |
| Streaming-SFT checkpoint | `data/checkpoints/qat_stream_sft/last.pt` |
| 22 QAT checkpoints (full history) | `data/checkpoints/` |
| Caches (4k / 8k / 28.5k utts) | `data/qat_clean_train.100_{n4000,n8000,full}.pt` |
| Run logs (one per job) | `artifacts/stage1/qat_*.log`, `eval_*.log` |
| Result JSONs (ablations, streaming) | `artifacts/stage1/*.json` |
| Figures (regenerate: `scripts/make_plots.py`) | `docs/figures/` — index in `docs/figures/README.md`, manifest in `docs/figures/manifest.json` |
| Launchers (all stages) | `scripts/*.pbs` |
| Diagnostics | `scripts/diag_*.py`, `scripts/eval_streaming.py`, `scripts/inspect_checkpoint.py` |

**Node-local staging** (`/tmp/asr1bit` on `jiit-gpu01`): conda copy, model
copy, 4k/8k caches. It can disappear on node reboot — launchers fall back to
shared paths automatically.

## 5. GPU access (quick reference)

Full guide: **`docs/GPU_ACCESS.md`**. The short version:
- **Batch jobs are the reliable path**: `qsub scripts/*.pbs` from the login
  node. Per-user quota: 16 ncpus, 5 jobs. Long runs ≤ 24 h.
- The **persistent `gpu-send` session is currently dead** (its job is no longer
  in the queue). Restart with `gpu-session reset && gpu-session start &&
  gpu-session wait` if you want interactive `gpu-send`; otherwise ignore it.
- Every launcher **picks the least-utilized GPU itself** (3-sample average) and
  supports `QAT_GPU=<i>` / `EVAL_GPU=<i>` overrides via `qsub -v`. Never wait
  for a busy GPU — switch (`rules.md` R1).
- PBS sets `CUDA_VISIBLE_DEVICES=""` — every script does
  `unset CUDA_VISIBLE_DEVICES`; keep that.

## 6. Pitfalls learned (read before running)

1. **Interactive-session cgroup is 32 GB including page cache** — loading a
   model + checkpoint in it gets OOM-killed silently (log just stops). Use
   batch jobs for anything heavier than a small probe.
2. **Qwen3-ASR ships no `tokenizer.json`** — without
   `scripts/install_fast_tokenizer.py` every process pays a multi-minute slow
   tokenizer rebuild that looks like a hang.
3. **GPU picker noise**: a single `nvidia-smi` utilization sample can pick a
   99 %-busy GPU. The launchers average 3 samples; if a job still lands badly,
   `qdel` and resubmit (or pin with `-v QAT_GPU=`).
4. **`--resume` must advance the LR schedule** (fixed in `run_stage1_qat.py`);
   use `--init-from` for new phases. A resumed run that gets a fresh high LR
   will regress (25.7 → 42.8 was observed).
5. **Fresh cosine cycles perturb first, then win**: judge a continuation at the
   LR tail, not the first 2 000 steps (16.2 → 24.5 → 10.6 was one cycle).
6. **Transient infra failures**: DNS/certifi errors on the login node
   (retry), and `gpu-send` may hang after environment restarts — use logs and
   batch jobs as the interface.
7. **The fp16 readout of a QAT model is not a valid streaming baseline** — its
   drift causes runaway generation; evaluate at the trained precision.

## 7. Reproduce the headline numbers

```bash
# offline 9.2 (ternary) — inspect_checkpoint.py on the best checkpoint
qsub scripts/inspect_checkpoint.pbs     # or:
python scripts/inspect_checkpoint.py --checkpoint data/checkpoints/qat_ternary_long2/last.pt \
  --policy decoder_attn_ffn --bit-width 1.58 --n 50

# streaming 9.43 (ternary, chunked re-feed, 128-token budget)
python scripts/eval_streaming.py --model /tmp/asr1bit/models/Qwen3-ASR-0.6B \
  --checkpoint data/checkpoints/qat_ternary_long2/last.pt \
  --policy decoder_attn_ffn --bit-width 1.58 --chunk-ms 320 --n 50 \
  --max-new-tokens 128 --unfixed-token-num 9999 --conditions quantized

# figures
PYTHONPATH=src python scripts/make_plots.py
```

## 8. Session history (where to read more)

- `docs/PROJECT_STATUS.md` — consolidated status + all graphs + future plan.
- `docs/ACTIVITY_LOG.md` — chronological: every launch, failure, cause, fix.
- `docs/LAB_NOTES.md` — research notes (append-only, five fields).
- `docs/stage1_results.md` (and `docs/stage4_results.md` for the streaming detail) — detailed Stage 1 tables.
- `rules.md` — binding operating rules (GPU switching, ETAs, logging, git).
- Git: `stage-1` branch, tags `0.2.19`–`0.2.39+`, remote
  `git@github.com:Gunjan00001/ASR-1-bit-qwen-R2T2-approach.git` (SSH works).
