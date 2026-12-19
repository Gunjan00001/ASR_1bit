# One-Bit Wav2Vec2-Conformer ASR

## Quick start (one command)

Requires Python ≥3.11 and [Git LFS](https://git-lfs.com/) if you want the weights
delivered by Git. All six deployable weight packs (~6.5 GB) and the optional
word-LSTM rescoring checkpoint (~76 MB) are stored in Git LFS under
`deploy/models/*/model_packed.safetensors` and `artifacts/lm/*.pt`; the same
files are also mirrored as GitHub release `v2.1.0` assets, so either path works.

```bash
git lfs install
git clone https://github.com/Gunjan00001/ASR_1bit.git
cd ASR_1bit
./start.sh                 # macOS/Linux: creates .venv, fetches missing weights, starts server
# Windows PowerShell:  .\start.ps1      (or: python start.py)
```

Then open **http://127.0.0.1:7860/app** for the simple transcription page
(record / upload / live partials / final transcript / copy / download) or
`http://127.0.0.1:7860/` for the research demo. Stop with Ctrl-C.

Useful variants:

```bash
./start.sh --port 8080 --device cpu        # CPU or custom port (Windows: python start.py --port 8080 --device cpu)
git clone --depth 1 https://github.com/Gunjan00001/ASR_1bit.git
cd ASR_1bit && scripts/install_local.sh    # default: all profiles via release assets
scripts/install_local.sh --minimal         # only ffn2bit, strategy_a, ffn2bit_robust_v3
scripts/install_local.sh --no-models       # skip fetching weights
.venv/bin/python scripts/fetch_models.py --all   # verify/fetch all weights + word LM
```

Model IDs on `/ws/stream` and `/api/transcribe`:

| model_id | use |
|---|---|
| `ffn2bit` | clean-speech canonical profile (full test-clean 2.58%) |
| `ffn2bit_robust_v3` | **default for `/app`, `/` and the live API when installed** — recommended noise/reverb profile (dev clean 2.345%; 2.423% full test-clean streaming == offline) |
| `ffn2bit_robust_v2` | previous large-data robust profile (2.43% full test-clean) |
| `ffn2bit_robust` | original 1.5k-step robust fine-tune (v1) |
| `strategy_a` | sub-1 GB canonical compression profile (2.74%) |
| `strategy_a_robust` | sub-1 GB noise-robust profile (2.80% full test-clean fast) |
| `fp32` | optional external FP32 reference (2.37 GB, Hugging Face download) |

The `/app` page picks up every profile automatically and defaults to
`ffn2bit_robust_v3`. Live capture is shared by `/app` and the `/` research
demo: raw microphone audio (browser AEC/NS/AGC disabled), all input channels
downmixed, a persisted microphone chooser, and CPU-friendly live defaults
(`current_s=1.0`, `left_s=0.4`, `right_s=0.16`). All weights are verified
by SHA-256 against each package's `SHA256SUMS`; clone with Git LFS gets them
via `git-lfs`, or `scripts/fetch_models.py` downloads missing files from the
`v2.1.0` release. See `docs/ROBUSTNESS.md` for the full robustness matrix and
known gate failures (strict 5 dB/10 dB noise gates are **not** all met).

## Final research status (2026-11-01)

The project is frozen at three selected points:

| Role | Model | Full test-clean WER | Historical artifact | Standalone v2 artifact |
|---|---|---:|---:|---:|
| Reference | FP32 | 1.93% | 2,373,507,712 B | 2,373,507,712 B |
| Accuracy winner | 2-bit FFN | **2.58%** | 1,131,062,436 B | 1,131,269,460 B |
| Compression winner | Strategy A | **2.74%** | 989,509,572 B | 989,716,588 B |

Strategy A is below 1 GB. The v2 artifacts include the BatchNorm/positional
buffers missing from the historical packed files; historical artifacts are
preserved and match their recorded sizes. Packed runtime expands codes to FP32
before `F.linear`; **no inference acceleration is claimed** (measured ~20× slower
than FP32). Short-utterance oversampling, Strategy C, per-channel scaling, and
beam-search decoding were rejected. See
[`RESEARCH_REPORT.md`](RESEARCH_REPORT.md) and
[`FINAL_MODEL_CARD.md`](FINAL_MODEL_CARD.md).


## Live streaming demo

![Streaming ASR frontend](docs/frontend-streaming.png)

The research project now includes a browser-based live demo:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e .
pip install -r requirements-demo.txt
python scripts/run_streaming_app.py --host 127.0.0.1 --port 7860 --device auto
```

Open `http://127.0.0.1:7860` for the research demo, or **`http://127.0.0.1:7860/app`** for the
minimal end-user page (audio profile picker, record/upload, live partials, final
transcript, copy/download, optional API key, pause auto-segmentation, VAD
choice and an "Accurate partials" toggle). Behind HTTP-only tunnels/proxies
that cannot upgrade WebSockets, open **`/app?transport=http`** to use the
equivalent HTTP streaming fallback (`/api/stream/start|chunk|stop`).

Serving additions (all opt-in except the neural VAD default and batching):

- **Neural VAD** (`vad=auto`, `ONEBIT_VAD`): Silero VAD v6 when `silero-vad`
  is installed (JIT model, ONNX fallback on newer torch), energy fallback
  otherwise. In 10 dB white noise the energy cue
  never fires (1 segment for a 4-utterance recording); Silero recovers all 4
  segments. Clean control identical.
- **Accurate partials** (`partial_mode=full`, `/app` checkbox): re-encodes the
  received prefix at each update. On 256 dev utterances partial WER drops
  10.94% → **7.80%** (final unchanged 2.46%) at RTF 0.149 vs 0.069; opt-in
  because work grows with utterance length. A P3 block-causal fine-tune attempt
  (2000 steps) gave only 7.54% partial / 4.13% causal offline (2.63%
  bidirectional) and is not promoted; an auxiliary `partial_model` routing
  proxy is implemented for future partial-quality models.
- **Request micro-batching** (`ONEBIT_MAX_BATCH_SIZE`, default 8): concurrent
  sessions with the same model and input length share one encoder forward;
  per-item rotary offsets are preserved. See [`docs/LOAD_TEST.md`](docs/LOAD_TEST.md).
- **Neural LM rescoring** (opt-in): a word-level LSTM trained on train.100 +
  train.360 (release asset `word_lstm_lm_460h.pt`) is available via
  `scripts/lm_rescore.py --neural-lm` / `ONEBIT_RESCORE_NEURAL_LM`; full
  test-clean 2.577% vs greedy 2.585% — behind the trigram's 2.492%, so the
  trigram remains the recommended rescoring config; see
  [`docs/LM_RESCORING.md`](docs/LM_RESCORING.md).
- **Noise-robust profiles**: `ffn2bit_robust` (v1), `ffn2bit_robust_v2` (20k
  train.360), and the 40k continuation **`ffn2bit_robust_v3`** (recommended for
  noise): streaming dev clean **2.345%** / full test-clean streaming **2.423%** /
  0.670% CER (final==offline), white10 5.402%, white5 9.919%, babble10 7.920%,
  babble5 21.223%, babble0 65.53%, reverb03 4.133%, reverb06 9.516%, telephone
  2.441% (+0.10 pp). It roughly halves white/reverb error vs v1 and beats
  canonical clean accuracy, but strict noise gates still fail (white10 2.30x,
  babble10 3.38x, white5 4.23x, babble5 9.05x, reverb03 1.76x clean).
  `strategy_a_robust` (sub-1 GB) adds a robust A profile (full test-clean fast
  2.80%, telephone 3.31%, telephone gate passes). See
  [`docs/ROBUSTNESS.md`](docs/ROBUSTNESS.md).

In the research demo, select a selected model, click **Start recording**,
allow microphone access, and speak. Finalized words are dark; provisional words
are amber. The app streams microphone PCM through an AudioWorklet and WebSocket
to the actual packed model, using a persistent incremental CTC decoder and a
bounded-context stateful session.

**Important:** Wav2Vec2-Conformer uses bidirectional attention, so this is a
**bounded-context stateful approximation**, not exact KV-cache streaming. Each
non-overlapping current segment is encoded once with left/right context; the
incremental CTC decoder persists across chunks. The encoder recomputation ratio
is ~1.96×, not full-history recomputation. Streamed partials come from the
incremental decoder; the final transcript is refined by one offline
full-utterance pass at finalize (two-pass finalize), so its WER matches the
offline model. On the 256-utterance control this moves final WER
from 6.17%/4.36% to **2.46%/2.73%** (FFN/A), equal to offline — and **2.58%/2.74%**
on the full 2,620-utterance test-clean split. A 0.5 s current
segment lowers streamed partial WER to 10.94%/8.48% (from 12.78%/11.07%) with
no final-WER change. An opt-in finalization path adds CTC beam + train.100 word-trigram
LM rescoring: full test-clean **2.58% → 2.49%** at ~1.9 s/utterance, off by
default (see [`docs/LM_RESCORING.md`](docs/LM_RESCORING.md)). Packed weights still
expand to FP32; no inference acceleration is claimed. The serving cache is now **on by default**
(`ONEBIT_CACHE_PACKED_WEIGHTS=0` disables it): each packed layer is expanded
once instead of on every forward, at ~1.3 GB extra device memory. Measured
cached RTF is 0.021/0.020 (and 0.069/0.068 with the 0.5 s current segment) with
identical WER; the uncached path remains RTF 1.02–1.23. The audio-timeline
first partial is still bounded by the current segment (0.5 s) plus compute.

The layer-by-layer audit is in
[`docs/PERSISTENT_CONFORMER.md`](docs/PERSISTENT_CONFORMER.md). The feature
encoder is exactly streamable. The earlier persistent-feature 7.14% result was
caused by a feature-frame off-by-one; after the fix it matches the default on
four utterances (3.57%) and is 5.90% vs 5.74% on the 32-utterance control, so
it is still not the default. Causal KV-cache attention is a separate retraining-dependent design,
not an equivalent checkpoint. The 256-utterance CUDA streaming run measured
6.17% final WER (FFN) / 4.36% (A), versus 2.46% / 2.73% offline, with RTF
1.02 / 1.23. It is still not real-time on the default path. The batch
first-partial **compute** values are 0.96/1.16 s; including the 1.0 s current
segment gives ~1.96/2.16 s, and the browser measured 2.51 s for FFN. With the
opt-in `ONEBIT_CACHE_PACKED_WEIGHTS=1` serving cache, the same 256-utterance run
keeps identical WER/CER and measures RTF **0.021/0.020**, first-partial compute
**0.019/0.017 s**, and peak GPU **3.22/3.26 GB**; audio-timeline first partial
is still ~1.02 s. The cache is not enabled by default.
A real Chrome AudioWorklet → WebSocket → CUDA run also finalized successfully
(`docs/frontend-streaming-gpu.png`); the fake microphone repeats the 2.6 s WAV,
so its transcript is not an accuracy result.

See [`docs/STREAMING.md`](docs/STREAMING.md) for architecture, API, privacy,
model resolution, and limitations.

### Model downloads and LFS

The deployable packages are in `deploy/models/` (metadata, config, tokenizer,
processor, manifest, checksums). The large weights are intended for Git LFS;
this repository's account currently has no confirmed LFS data pack for the
~2.12 GB pair. Do not use a partial upload. Local development falls back to the
verified v2 artifacts under `checkpoints/`. See
[`deploy/models/README.md`](deploy/models/README.md) for the exact policy.


Research project: progressively replace FP linear layers of a pretrained
**Wav2Vec2-Conformer CTC** model with custom 1-bit **BitLinear** layers, then
measure — honestly — what that costs in accuracy, size, and speed.

**Current accuracy winner:** 2-bit FFN full — **2.58% full test-clean**, **1,131,062,436 B**. **Smallest valid point:** Strategy A full (36 attention 2-bit + 79 FFN 2-bit) — **2.74%**, **989,509,572 B**, a 12.52% size reduction for +0.16 pp. The `v1.6.0` tag still marks the historical mixed-FFN release. On
**full LibriSpeech test-clean (2620 utterances)**: FP32 **0.0193** at 2.374 GB;
attention-only 1-bit QAT **0.0449** at 1.983 GB; **mixed-precision FFN
(79 one-bit + 17 fixed FP32 layers) 0.0546 at 1.090 GB**; full FFN-only control
**0.1132 at 0.813 GB**; attention+FFN QAT **0.2050 at 0.423 GB**; and
attention+FFN + distillation λ_kd=0.1 **0.1998 at 0.423 GB**. The mixed arm is a
**new Pareto point**: 2.18× smaller than FP32 at 5.46% WER, versus the FFN-only
control's 11.32% at 2.92×. All numbers are measured; the historical/pilot
results remain below and in [`RESULTS.md`](RESULTS.md).

> **v1.6 mixed-precision experiment (full run complete).** The controlled full
> run used 10,000 `train.100` utterances, 1,875 steps, seed 42, and the full
> 256-utterance dev set for checkpoint selection. The fixed 17-layer FP32
> exclusion list was not tuned. Dev-256: control **0.1163** vs mixed **0.0527**.
> Test-256: **0.1124 vs 0.0516**. Full test-clean: **0.1132 vs 0.0546** at
> **0.813 GB vs 1.090 GB**. The mixed arm is 2.18× smaller than FP32; the control
> is 2.92× smaller but much less accurate. No further test tuning was performed.
> The full-run job, resume/preflight, and test evaluation are in
> `EXPERIMENT_LOG.md` E28–E29 and `RESULTS.md` §4b.

> This README is written for an engineer joining at this checkpoint. It states
> what exists, what was measured, and — just as importantly — what has **not**
> been done yet.

---

## Documentation map

| Document | Purpose | Start here if… |
|---|---|---|
| **README.md** (this file) | status, results, design, limitations, reproduction | you want the engineer's reference |
| [`RESEARCH_REPORT.md`](RESEARCH_REPORT.md) | final 12-section research report with selected models, benchmark, rejected experiments, and limitations | you want the publication-style account |
| [`FINAL_MODEL_CARD.md`](FINAL_MODEL_CARD.md) | frozen selected models, hashes, policies, artifacts, and benchmark | you need the model/artifact handoff |
| [`docs/STREAMING.md`](docs/STREAMING.md) | live streaming architecture, browser test flow, API, privacy, and limitations | you want to run or modify the live demo |
| [`docs/PERSISTENT_CONFORMER.md`](docs/PERSISTENT_CONFORMER.md) | layer-by-layer state-reuse audit, persistent feature encoder, causal KV prototype, and status | you want to know what internal Conformer state can be reused |
| [`docs/STREAMING_ROOT_CAUSE_REPORT.md`](docs/STREAMING_ROOT_CAUSE_REPORT.md) | measured offline/streaming divergence, controls, feature-index defect, partial metrics | you need the root-cause evidence |
| [`docs/STREAMING_PERFORMANCE_REPORT.md`](docs/STREAMING_PERFORMANCE_REPORT.md) | CUDA/CPU latency, component-profile status, bottlenecks, reproduction | you need performance evidence |
| [`deepdive.md`](deepdive.md) | a from-scratch, easy teaching guide to ASR, CTC, 1-bit math, QAT, KD, packing, benchmarks, streaming, and debugging | you are new to the project or to low-bit ML |
| [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) | what we did, why, did it work, why not, what we changed, and what worked | you want the reasoning behind every number |
| [`RESULTS.md`](RESULTS.md) | generated measured tables (no hand-entered numbers) | you want the final numbers and artifact sizes |
| [`planning.md`](planning.md) | chronological research history, failures, and next steps | you want the full narrative |
| [`CHANGELOG.md`](CHANGELOG.md) | versioned checkpoints of the repository | you want to know what changed when |
| [`cluster/README.md`](cluster/README.md) | PBS/A100 execution layer, GPU selection, job scripts | you want to rerun the training |
| [`kaggle/README.md`](kaggle/README.md) | Kaggle T4 execution layer | you want the first cloud-GPU path |
| [`one_bit_asr_implementation_plan.md`](one_bit_asr_implementation_plan.md) | the original specification (unchanged) | you want the project's requirements |
| [`graphify-out/GRAPH_REPORT.md`](graphify-out/GRAPH_REPORT.md) | generated architecture knowledge graph (code-only AST refresh 2026-12-19, built from `d2ea9706`): 2,875 nodes, 5,970 edges, 164 communities (136 shown), god nodes, and cross-file connections | you want a codebase map or a fast orientation |

**Reading order for a newcomer:** this file's “Results at a glance” → `deepdive.md`
§1–§4 → `deepdive.md` §6–§9 → `EXPERIMENT_LOG.md` E8–E17 → `RESULTS.md`.

**Architecture graph:** open [`graphify-out/graph.html`](graphify-out/graph.html)
for the interactive view. Regenerate after code changes with
`graphify . --code-only && graphify cluster-only .` (local AST graph, no LLM
key required; outputs `graphify-out/graph.json`, `GRAPH_REPORT.md`,
`manifest.json`, and `graph.html`). With an LLM backend configured, plain
`graphify .` additionally extracts semantic doc/paper/image nodes.

---

## Results at a glance

All headline numbers are greedy CTC on fixed LibriSpeech subsets. The final table
is the full 2620-utterance test-clean; dev is the pinned 256-utterance subset.
“Deploy size” is the measured packed safetensors artifact, not a theoretical
1-bit payload.

### The accuracy/storage trade-off

![Accuracy vs storage](docs/figures/wer_vs_size_full_test.png)

*Figure 1 — Each point is a measured model. The dashed line connects the measured
frontier (FP32 → attention-only → mixed FFN → full FFN control → best 0.423 GB
arm). PTQ attention+FFN is at 100% WER and is off-scale. The mixed FFN arm is the
new 2.2× point at 5.46%.*

The core trade-off:

| What you get | WER (full test) | Packed size | Compression |
|---|---:|---:|---:|
| FP32 reference | 0.0193 | 2.374 GB | 1.0× |
| 1-bit attention-only QAT | 0.0449 | 1.983 GB | 1.2× |
| **Mixed FFN (79 1-bit + 17 FP32)** | **0.0546** | **1.090 GB** | **2.2×** |
| FFN-only QAT (full control) | 0.1132 | 0.813 GB | 2.9× |
| 1-bit attention+FFN QAT | 0.2050 | 0.423 GB | 5.6× |
| + distillation λ_kd=0.1 | **0.1998** | 0.423 GB | 5.6× |

### WER by arm

![WER by arm](docs/figures/wer_by_arm_full_test.png)

*Figure 2 — Full test-clean WER. Attention-only remains the accuracy leader
(4.49%); the mixed FFN arm is the new 2.2× point at 5.46%; the full FFN control
is 11.32%.*

### Why QAT is necessary

![PTQ vs QAT](docs/figures/ptq_vs_qat_dev.png)

*Figure 3 — PTQ (red) has no chance to adapt; QAT (blue) trains the FP32 masters
through the quantized forward pass. Attention-only recovers from 44.5% to 4.2%,
FFN-only from 100% to 11.9%, and the combined arm from 100% to 20.8%.
The PTQ collapse is a real result, not a bug — the control experiment reproduces
FP32 exactly.*

### Training curves

![Training loss curves](docs/figures/training_loss_curves.png)

*Figure 4 — Left: QAT CTC loss for the three layer selections. Right: the
distillation total loss (CTC + KD). The distillation loss is not comparable to
the CTC-only panels; it is shown to explain why λ_kd matters. Lower training loss
does not guarantee lower WER: the combined arm has a lower loss than the
attention-only arm but a much worse WER, which is the interaction this project
did not fully explain.*

### What is actually inside the artifact

![Deploy size composition](docs/figures/size_breakdown.png)

*Figure 5 — Packed 1-bit weights are tiny (41–63 MB); the non-quantized FP
parameters dominate. The mixed FFN arm's 17 FP32 layers push its artifact to
1.090 GB, still 2.18× smaller than FP32. The FP32 master weights are training
state and are excluded.*

### Does 1-bit make inference faster?

![A100 benchmark](docs/figures/benchmark_rtf_latency.png)

*Figure 6 — No speedup from compression. The mixed FFN test-256 arm has RTF
0.0102 vs the control 0.0097 (about 5% slower), while being much more accurate
and 2.18× smaller than FP32. The runtime expands `alpha·sign(W)` to FP before
`F.linear`; binarization buys disk size, not wall-clock speed.*

### Streaming is a prototype, not a streaming encoder

![Chunked streaming](docs/figures/streaming_demo.png)

*Figure 7 — Chunked 2 s windows with 0.5 s overlap vs a full-utterance decode on
a 4.45 s sample. Chunked WER is 69.2% vs 15.4%; the merge can duplicate words.
A true streaming encoder would need cached convolution/attention state.*

### What worked, what didn't

| WORKED | PARTIAL | DID NOT WORK |
|---|---|---|
| Drop-in `BitLinear` (FP masters, same state_dict) | Attention+FFN QAT: 20.50%, 5.6× — real but ~10× FP32 WER | 1-bit PTQ attention+FFN: 100% WER (expected) |
| QAT attention-only: 4.49% full test | Distillation λ_kd=0.1: 19.98% — ~0.5 pp gain | Distillation λ_kd=0.5: 22.18% (worse than QAT) |
| QAT FFN-only: 11.34% at 2.9× | Packed inference: storage win, 1.10× slower | Any inference speedup from binarization |
| Bit packing + honest size accounting | Chunked streaming: partial transcripts, poor WER | 5.6× compression at near-FP32 accuracy on this recipe |
| FFN layer-sensitivity screen: specific layers, `ffn_in` 1.9× `ffn_out` | Full mixed FFN: 5.46% full test at 1.090 GB vs control 11.32% at 0.813 GB; a new Pareto point | Per-output-channel scaling: 2.3–2.4% reconstruction gain (gate 10%) |

**The central scientific finding:** QAT recovers every *isolated* binarization,
but the *combined* attention+FFN arm is worse than either isolated arm. The two
quantizations interact; the interaction is the main open question.

---

## 1. Project objective

Build and benchmark a 1-bit ASR system by starting from a pretrained
Wav2Vec2-Conformer CTC model and progressively replacing suitable
floating-point linear layers with custom BitLinear layers.

Core question:

> Can a Wav2Vec2-Conformer ASR model be made substantially smaller using 1-bit
> weights while retaining competitive ASR accuracy?

The project reuses standard ASR infrastructure (HF Transformers, LibriSpeech
tooling, CTC, tokenizer) and implements only the low-bit-specific parts.
See `one_bit_asr_implementation_plan.md` for the full plan.

## 2. Current project status

| Phase | Description | Status |
|---|---|---|
| 0 | Environment | ✅ done |
| 1 | Model inspection | ✅ done |
| 2 | Baseline inference | ✅ done |
| 3 | FP32 baseline evaluation | ✅ done |
| 4 | Toy BitLinear | ✅ done |
| 5 | Binary quantization + scaling | ✅ done |
| 6 | Straight-Through Estimator | ✅ done |
| 7 | Test gate (146 tests) | ✅ green |
| 8 | Configurable layer replacement | ✅ done |
| 9 | First 1-bit experiment (PTQ) | ✅ done |
| 10 | 1-bit PTQ evaluation + size accounting | ✅ done |
| 11 | QAT (infrastructure + tests + CPU smoke) | ✅ done (local) |
| 11 | **QAT (real cloud-GPU training run, attention-only)** | ✅ **measured — WER 3.92%** |
| 11 | QAT clean reproduction / Kaggle packing | ✅ superseded by the A100 re-run + packing (Kaggle CLI/quota unavailable; historical 3.92% preserved) |
| 11 | **attention+FFN QAT (A100 cluster)** | ✅ **measured — WER 0.2080 dev / 0.2050 full test** |
| 12 | QAT evaluation (full comparison) | ✅ measured (dev/test 256 + full test-clean 2620) |
| 13 | Knowledge distillation | ✅ measured (λ_kd=0.5: 0.2232; λ_kd=0.1: 0.2022 dev / 0.1998 full test) |
| 14 | Controlled experiments (A–D) | ✅ measured (FP32 / PTQ / QAT / QAT+KD) |
| 15 | Layer-sensitivity sweep | ✅ measured (PTQ + QAT variants, dev/test) |
| 16 | Binary storage / packing | ✅ measured (artifacts: 1.983 / 0.813 / 0.423 GB) |
| 17 | Inference benchmarking | ✅ measured (A100 RTF, latency, VRAM) |
| 18 | Binary compute | ✅ investigated (packed storage; XNOR boundary measured) |
| 19 | Streaming ASR | ✅ prototype measured (chunked WER/RTF) |
| R1 | Research: per-output-channel scaling | ⛔ screened out: 2.3–2.4% reconstruction gain vs 10% gate |
| R2 | Research: FFN per-layer sensitivity | ✅ measured: 96 layers, 32 dev; `ffn_in` 1.9× `ffn_out` |
| R3 | Research: mixed-precision FFN | ✅ **full measured**: mixed 0.0527 dev / 0.0546 full test at 1.090 GB; control 0.1163 / 0.1132 at 0.813 GB |
| R4 | Research: attention mixed precision | ✅ both pilots measured: A 10.79% / 0.992 GB, B 17.92% / 0.797 GB; neither promoted over mixed FFN 9.00% / 1.090 GB |
| R5 | Research: genuine 2-bit FFN | ✅ **promoted**: 2.45% test-256, 2.58% full test-clean, 1.131 GB; 2.0000 effective bits/quantized weight |
| R6 | Research: 2-bit attention on 2-bit FFN | ✅ A full: 2.69% test-256 / 2.74% full test-clean, **989,509,572 B**; 2-bit FFN remains the accuracy winner at 2.58% |

> **v1.5.0 work ran on the local 8×A100 PBS cluster** (see
> [`cluster/README.md`](cluster/README.md)). The status column distinguishes
> *implemented* from *measured*; the full measured tables are in
> [`RESULTS.md`](RESULTS.md). The cluster stack is torch 2.11.0+cu126 /
> transformers 4.57.6, which differs from the pinned Kaggle stack; every result
> records its actual versions and no number is extrapolated across profiles.

## 3. Base model

`facebook/wav2vec2-conformer-rope-large-960h-ft` (`Wav2Vec2ConformerForCTC`),
fine-tuned on 960 h of LibriSpeech. Model-card reference (greedy CTC):
**WER 1.96 (test-clean) / 3.98 (test-other)**.

## 4. Model architecture summary (measured in Phase 1)

- Class: `Wav2Vec2ConformerForCTC`
- Total parameters: **593,376,928**; FP32 in-memory size ≈ **2,373.5 MB**
- Encoder: **24 × `Wav2Vec2ConformerEncoderLayer`**
- Linear layers: **194** `nn.Linear`, totaling **504,218,656 params (84.97%)**
- Convolutional feature extractor: 7 × `Wav2Vec2ConformerLayerNormConvLayer`
  (kept FP)
- Full map: `results/model_inspection.json`

### Linear census by category (measured)

| Category | Layers | Params | % of model | Shape |
|---|---:|---:|---:|---|
| `ffn_in` (`ffn{1,2}.intermediate_dense`) | 48 | 201,523,200 | 33.96% | 1024 → 4096 |
| `ffn_out` (`ffn{1,2}.output_dense`) | 48 | 201,375,744 | 33.94% | 4096 → 1024 |
| `attention_q` (`self_attn.linear_q`) | 24 | 25,190,400 | 4.25% | 1024 → 1024 |
| `attention_k` (`self_attn.linear_k`) | 24 | 25,190,400 | 4.25% | 1024 → 1024 |
| `attention_v` (`self_attn.linear_v`) | 24 | 25,190,400 | 4.25% | 1024 → 1024 |
| `attention_output` (`self_attn.linear_out`) | 24 | 25,190,400 | 4.25% | 1024 → 1024 |
| `feature_projection` (`feature_projection.projection`) | 1 | 525,312 | 0.09% | 512 → 1024 |
| `ctc_head` (`lm_head`) | 1 | 32,800 | 0.01% | 1024 → 32 |

![Parameter map](docs/figures/param_map.png)

*Figure 8 — FFN in/out together are ~68% of the 593.4M parameters; attention is
17%. This is why an attention-only 1-bit model is still ~1.98 GB: the FP32 FFN
dominates the artifact.*

## 5. Environment / compute profile

- **Profile:** `local` (CPU only). No CUDA GPU is available.
- Machine: AMD Ryzen AI 7 350 (8 cores), ~24 GB RAM, Radeon 860M iGPU
  (no usable PyTorch CUDA path).
- OS: Windows 11 (`Windows-11-10.0.26200-SP0`), Python **3.14.3**
- `torch.cuda.is_available() == False`; torch CPU build; 8 torch threads.
- Report: `results/env.json` (`python scripts/check_env.py` → PASS).

> Training-scale phases (QAT, distillation) are scoped to a future `cloud-gpu`
> profile. Nothing GPU-dependent has been run.

## 6. Exact dependency versions

Pinned in `requirements.txt` (verified installable on Python 3.14 / Windows):

```
torch==2.14.0            (CPU build: 2.14.0+cpu)
torchaudio==2.11.0
transformers==5.17.0
datasets==5.0.1
evaluate==0.4.6
jiwer==4.0.0
accelerate==1.15.0
numpy==2.5.3
soundfile==0.14.0
pyyaml==6.0.3
pytest==9.1.1
psutil==7.2.2
torchcodec==0.16.0
```

`torchcodec` is required for `datasets` audio decoding and needs FFmpeg
**shared** libraries on Windows — run `scripts/setup_windows_ffmpeg.ps1` once
after creating `.venv` (see §28). File uploads do **not** need torchcodec or
system FFmpeg: the `serve` extra installs PyAV (`av`, bundled FFmpeg) which
decodes M4A/AAC/MP4/3GP/WebM/WMA automatically after the `soundfile` fast path.

## 7. Phases 0–3 accomplishments

- **Phase 0** — venv, pinned deps, `scripts/check_env.py` (PASS), seed
  discipline, environment report `results/env.json`.
- **Phase 1** — read-only architectural map: `scripts/inspect_model.py` →
  `results/model_inspection.json` (194 Linears, categorized; model untouched).
- **Phase 2** — inference pipeline: `scripts/infer.py` (audio → processor →
  conformer → logits → greedy decode → text). Smoke test transcribed a real
  LibriSpeech sample exactly (reference match).
- **Phase 3** — reproducible FP32 baseline on a fixed 256-utterance dev-clean
  subset (seed 42), greedy CTC, normalized text.

## 8. FP32 baseline result (immutable reference)

`results/baseline.json` — **never edited or regenerated** after this checkpoint.

| Metric | Value |
|---|---|
| WER | **0.0202** (2.02%) |
| CER | **0.0049** (0.49%) |
| RTF | 0.284 |
| Latency mean / p50 / p95 / max | 2.09 s / 1.60 s / 5.02 s / 9.75 s |
| Throughput | 0.479 utt/s (1.76 audio-s/s) |
| Peak RSS | 3,509.7 MB |
| Params | 593,376,928 |
| Checkpoint (as recorded then) | 4,747,815,835 B over `model.safetensors` + `pytorch_model.bin` |

The 2.02% WER matches the model-card 1.96% reference, confirming a sane
baseline. *(Historical note: `baseline.json` predates the dual-size schema and
records the full-download figure — 4.75 GB, which double-counts the duplicate
`.bin`. It is left byte-for-byte unchanged; newer runs record both figures. See
§24 and `CHANGELOG.md`.)*

## 8b. v1.5.0 measured results — accuracy/size trade-off

All numbers below are from the pinned greedy-CTC protocol on fixed
256-utterance subsets (seed 42), measured on an A100-SXM4-80GB. The full
per-arm tables, sizes, and benchmark details are in [`RESULTS.md`](RESULTS.md);
raw data is in `results/final_comparison_{dev,test}_n256.json`.

### Dev-clean (256 utterances)

| Arm | WER | CER | Packed deploy size | vs FP32 size |
|---|---:|---:|---:|---:|
| FP32 baseline | **0.0202** | **0.0049** | 2.374 GB | 1.0× |
| 1-bit PTQ attention-only | 0.4454 | 0.2180 | 1.983 GB | 1.2× |
| 1-bit PTQ FFN-only | 1.0000 | 1.0000 | 0.813 GB | 2.9× |
| 1-bit PTQ attention+FFN | 1.0000 | 1.0000 | 0.423 GB | 5.6× |
| **QAT attention-only (A100)** | **0.0421** | **0.0128** | 1.983 GB | 1.2× |
| **QAT FFN-only (A100)** | **0.1190** | **0.0338** | 0.813 GB | 2.9× |
| QAT attention+FFN (A100) | **0.2080** | **0.0640** | **0.423 GB** | **5.6×** |
| QAT + distillation (λ_kd=0.5) | 0.2232 | 0.0712 | 0.423 GB | 5.6× |
| QAT + distillation (λ_kd=0.1) | **0.2022** | **0.0641** | 0.423 GB | 5.6× |

### Test-clean (256 utterances, same seed)

| Arm | WER | CER | Packed deploy size |
|---|---:|---:|---:|
| FP32 baseline | **0.0162** | **0.0044** | 2.374 GB |
| 1-bit PTQ attention+FFN | 1.0000 | 1.0000 | 0.423 GB |
| QAT attention-only (A100) | 0.0439 | 0.0131 | 1.983 GB |
| QAT FFN-only (A100) | 0.1095 | 0.0318 | 0.813 GB |
| QAT attention+FFN (A100) | 0.2029 | 0.0648 | 0.423 GB |
| QAT + distillation (λ_kd=0.5) | 0.2167 | 0.0706 | 0.423 GB |
| QAT + distillation (λ_kd=0.1) | **0.1986** | **0.0647** | 0.423 GB |

### Full test-clean (2620 utterances)

| Arm | WER | CER | Packed deploy size |
|---|---:|---:|---:|
| FP32 baseline | **0.0193** | **0.0050** | 2.374 GB |
| QAT attention-only (A100) | 0.0449 | 0.0137 | 1.983 GB |
| **Mixed FFN full (79 1-bit + 17 FP32)** | **0.0546** | **0.0163** | **1.090 GB** |
| Full FFN-only control (A100, 1875 steps) | 0.1132 | 0.0326 | 0.813 GB |
| Historical FFN-only QAT (A100, final-only) | 0.1134 | 0.0325 | 0.813 GB |
| QAT attention+FFN (A100) | 0.2050 | 0.0639 | 0.423 GB |
| QAT + distillation (λ_kd=0.5) | 0.2218 | 0.0709 | 0.423 GB |
| QAT + distillation (λ_kd=0.1) | **0.1998** | **0.0636** | 0.423 GB |

**Reading the result.** QAT recovers binarization in every isolated case:
attention-only from 44.54% (PTQ) to 4.49% (full test), FFN-only from 100% to
11.34%, and attention+FFN from 100% to 20.50%. The **mixed FFN full arm** then
shows that keeping the 17 measured-sensitive FFN layers FP32 fixes most of the
FFN damage: **5.46% at 1.090 GB**, versus the full per-tensor FFN control's
**11.32% at 0.813 GB**. Attention-only remains the absolute accuracy leader
(4.49% at 1.983 GB); the mixed arm is the best **2.18×-smaller-than-FP32**
trade-off. The combined attention+FFN arm is still worse than either isolated
arm, so attention/FFN binarization still interacts; that remains the main open
question. Distillation at λ_kd=0.1 remains a marginal tuning knob.

**Not a speed result.** All arms run at essentially the same warmed-up A100
latency/RTF (≈0.006–0.007 end-to-end; difference <10%). The 1-bit runtime
expands `alpha·sign(W)` to FP before `F.linear`, so binarization buys **disk
size**, not wall-clock speed. See §25 and `RESULTS.md` §5.

### v1.6 controlled pilot (dev-128, 2,000 utterances, 500 steps)

| Arm | WER | CER | Best step | Artifact |
|---|---:|---:|---:|---:|
| FFN-only per-tensor control (96 BitLinear) | **0.2303** | 0.0684 | 500 | **0.8133 GB** |
| Mixed FFN (79 BitLinear + 17 FP32) | **0.0900** | 0.0284 | 500 | **1.0896 GB** |

Mixed minus control: **−14.04 pp** at the same 2,000 training IDs, 128 eval IDs,
seed, batch, and LR. Both artifacts reload with max |Δ logit| 0. This is a
**pilot**, not the 256-dev/full-test protocol; the full 10k/1,875-step run is
complete — dev **0.0527 vs 0.1163**, full test **0.0546 vs 0.1132**. See §32.

## 9. Phase 4 — BitLinear design

`src/onebit_asr/quantization/bitlinear.py` — `BitLinear(nn.Linear)`:

- **Subclasses `nn.Linear`** → identical `state_dict` keys, drop-in swap, no
  HF `Trainer` changes required.
- **Retains FP master weights.** `self.weight` is always full precision.
- **Quantizes inside `forward()`**, producing a *derived* tensor each call.
- **Bias stays FP** (or `None`, if there is no bias).
- `BitLinear.from_linear(nn.Linear, scale_mode, ste_clip)` — numerically copies
  existing FP weights/bias into master weights (pre-quantization values
  preserved).
- `extra_repr()` reports `in_features/out_features/bias/scale_mode/ste_clip`.

Forward:

```
W_master (FP, never mutated)
      -> sign(W)             [STE backward]
      -> alpha * sign(W)     [alpha = mean(|W|), recomputed per forward]
      -> F.linear(input, Wq, bias)
```

## 10. Binary quantization equation

```
Wb = sign(W)
Wq = alpha * Wb        (alpha = mean(|W|))
```

Implemented in `binarization.py`; `sign` is routed through the STE so gradients
reach the master weights. `sign(0) = 0` (documented; measure-zero in trained
weights, covered by tests).

## 11. Scaling strategy

`scaling.py`: **per-tensor** `alpha = mean(|W|)` (XNOR-Net-style L1 scaling).

- Default is a per-layer scalar; `per_output_channel_mean_abs` is an opt-in per-row mode (implemented but screened out for FFN by the 10% gate).
- **Recomputed on every forward** from the current master weights.
- **Not a learned parameter.** Gradients still flow into the master weights,
  because `alpha` is a differentiable function of `W`.
- Configurable (`quantization.scale`); only `per_tensor_mean_abs` is
  implemented. An unknown mode raises.

## 12. STE behavior

`ste.py` — `BinaryQuantize(torch.autograd.Function)`:

- **Forward:** `sign(x)`
- **Backward:** straight-through — the upstream gradient passes unchanged to
  the FP master weight.
- **Optional clipped variant** (`ste_clip=<float>`): zeroes gradients where
  `|x| > clip_value`. This is opt-in and explicit — the active mode is always
  visible in `BitLinear.extra_repr()` ("no silent behavior change").
- Default is pure pass-through (`ste_clip: null` in `configs/binary.yaml`).

## 13. Why FP master weights are retained

- Binary weights cannot be updated directly by SGD (the sign function is
  non-informative outside the STE), so learning must happen in a full-precision
  shadow copy.
- Keeping `self.weight` FP means the checkpoint loads losslessly, `state_dict`
  keys are unchanged, and the same module supports QAT (Phase 11) without
  modification.
- The master weight is **never** overwritten by binary values — verified by
  `tests/test_bitlinear.py`.

## 14. Layer-replacement architecture

Two modules, one shared taxonomy:

- `models/conformer_utils.py` — `categorize`, `iter_linears`,
  `select_by_category`, `selected_categories`, `get_parent_module`.
  Unknown selection keys raise `ValueError` (prevents a typo silently
  exempting every intended layer).
- `models/replace_layers.py` — `replace_linears` (parent-module `setattr`,
  weight-preserving swap) and `report_replacement`.

Replacements are selected by **category**, never by hard-coded architecture
assumptions.

## 15. Exact Linear naming discovered in this HF checkpoint

Hugging Face naming differs from fairseq. For
`facebook/wav2vec2-conformer-rope-large-960h-ft`:

```
wav2vec2_conformer.feature_projection.projection          -> feature_projection
wav2vec2_conformer.encoder.layers.{i}.self_attn.linear_q  -> attention_q
wav2vec2_conformer.encoder.layers.{i}.self_attn.linear_k  -> attention_k
wav2vec2_conformer.encoder.layers.{i}.self_attn.linear_v  -> attention_v
wav2vec2_conformer.encoder.layers.{i}.self_attn.linear_out-> attention_output
wav2vec2_conformer.encoder.layers.{i}.ffn1.intermediate_dense -> ffn_in
wav2vec2_conformer.encoder.layers.{i}.ffn1.output_dense        -> ffn_out
wav2vec2_conformer.encoder.layers.{i}.ffn2.intermediate_dense -> ffn_in
wav2vec2_conformer.encoder.layers.{i}.ffn2.output_dense        -> ffn_out
lm_head                                                   -> ctc_head
```

Note: the taxonomy emits `ffn_in` / `ffn_out` (not a single `ffn` key).
`configs/binary.yaml` uses these exact keys.

## 16. Layers that are quantization candidates

Attention projections + FFN projections = **192 Linear layers, 503,316,480
params (~84.8% of the model)**. This is the Phase 9/10 configuration:

```yaml
attention_q/k/v/output: true
ffn_in: true
ffn_out: true
```

This is an experimental choice, not a permanent rule.

## 17. Layers that remain FP

- `feature_projection.projection` (`false`)
- `ctc_head` / `lm_head` (`false`)
- All convolutions, LayerNorm/GroupNorm, the convolutional feature extractor,
  positional-convolution modules, and all biases

## 18. Phase 7 test coverage

`pytest tests/ -q` → **146 passed** (tiny synthetic tensors/models only; the
593M checkpoint is never loaded for unit tests).

- `test_ste.py` — forward = sign; pure pass-through backward; upstream value
  preservation; clipped STE zeroing; invalid clip rejection.
- `test_binarization.py` — binary values are ±1; `alpha = mean(|W|)`;
  `Wq = alpha·sign(W)`; per-tensor scalar; unknown-mode rejection;
  `sign(0)=0`; differentiability.
- `test_bitlinear.py` — shape parity with `nn.Linear`; binary weights ±1 before
  scaling; scaling correctness; gradient reaches master weight; optimizer
  updates master weight; **master weight not overwritten**; bias FP; no-bias
  case; dtype/device preserved; `state_dict` key parity; save/load round-trip;
  `extra_repr` config; no-grad/eval forward; **tiny toy task reduces loss**;
  deterministic repeated forwards.
- `test_layer_replacement.py` — taxonomy matches HF naming; unknown key raises;
  category selection counts; only selected categories swapped; weights
  preserved numerically; forward still runs; attention-only / FFN-only
  selections; idempotent replacement; report rendering; parent lookup.
- `test_qat.py` (22) — freezing, BitLinear grads, optimizer updates, FP-ness of
  masters, finite/decreasing loss, save/load, collator, leakage guard,
  gradient-checkpointing flag, gradient probe, master delta, stock Trainer,
  save-step configuration, and checkpoint-selection metadata.
- `test_distillation.py` (9) — KL/CTC loss math, temperature/λ weights, frame
  masking, collator padding, dataset alignment, cache key determinism.
- `test_packed.py` (5) — pack/unpack round-trip, XNOR-popcount vs float dot,
  packed-vs-BitLinear output equivalence, module replacement, size accounting.
- `test_streaming.py` (8) — chunk coverage/overlap, short audio, invalid
  settings, word-overlap merge semantics.
- `test_latency.py` (3) — warmed-up benchmark wrapper, comparison-table
  rendering, and accuracy-only (`--no-benchmark`) table rows.
- `test_callbacks.py` (6) — best-dev selection/restore, final-step evaluation,
  persisted selection state across resume, cadence, and duplicate-step guard.
- `test_resume.py` (3) — latest-checkpoint discovery (numeric steps, incomplete
  directories skipped) and a tiny HF Trainer interrupt/restart.
- `test_cluster_resources.py` (5) — PBS size/node/qstat/nvidia-smi parsing and
  ready/duplicate decisions for the full-run preflight.
- `test_cluster_job_scripts.py` (3) — static full-PBS CUDA preflight API and
  full-protocol/output checks.
- `test_sensitivity.py` (4) — per-tensor/per-channel weight reconstruction
  error, zero weights, binary exactness, and finite/bounded random weights.
- `test_attention_policy.py` (3) — category/sensitive policy generation, 17-FFN
  preservation, size arithmetic, and generated-config loading.
- `test_two_bit.py` (11), `test_2bit_config.py` (1) — 2-bit codebook, boundaries,
  reconstruction, zero-scale safety, packing, serialization, packed reload,
  checkpoint reload, and exact config isolation.
- Mixed-precision additions in `test_binarization.py`, `test_bitlinear.py`,
  `test_packed.py`, `test_layer_replacement.py`, and `test_qat.py`: per-channel
  scales/broadcasting/zero rows/gradients, exact-layer exclusion, manifest
  verification, and artifact cases.

## 19. Phase 8 replacement behavior (measured on the real model)

Applying `configs/binary.yaml` to the checkpoint produced:

```
replaced: 192 layers, 503,316,480 params
retained:   2 layers,     558,112 params   (feature_projection + ctc_head)
```

Category breakdown of the swap is recorded in `results/ptq_binary.json`
(`replacement` section).

## 20. Phases 9/10 — PTQ methodology

`scripts/quantize.py`:

1. Load the original FP32 checkpoint unchanged.
2. Load `configs/binary.yaml`.
3. Replace configured attention + FFN `nn.Linear` layers with `BitLinear`
   (weights copied into FP master weights; `alpha` computed in forward).
4. **Do not retrain.**
5. **Do not modify the FP32 baseline checkpoint.**
6. Evaluate with the exact Phase 3 protocol.
7. Record WER/CER, delta vs FP32, replacement counts, size accounting,
   provenance, and the selected config.

## 21. Exact evaluation protocol (pinned)

Identical for the FP32 baseline and the 1-bit PTQ model:

- Dataset: `openslr/librispeech_asr`, config `clean`, split `validation`
- Subset: **256 utterances**, fixed seed **42** (sample IDs recorded in JSON)
- Decoding: **greedy CTC** (argmax), batch size 1, **no language model**
- Text normalization: **lowercase + strip punctuation** (unconditional)
- Metrics: WER/CER (jiwer), RTF = processing time / audio duration
- Per-utterance latency (mean/p50/p95/max) and peak RSS recorded
- Compute profile: `local`, CPU
- Evaluation order: as selected by the fixed seed

Equivalence check: `scripts/verify_eval_equivalence.py` confirms the refactored
evaluator reproduces `results/baseline.json` hypotheses exactly (0 mismatches)
— i.e. the protocol did not drift between Phase 3 and Phase 9.

## 22. Exact local CPU limitations

- No CUDA GPU: training-scale phases (QAT/distillation) are not runnable here
  at meaningful scale; they are deferred to a `cloud-gpu` profile.
- Evaluation is CPU-bound: ~0.28 RTF FP32 and ~0.40 RTF binarized; a full
  256-utterance pass takes ~11–13 minutes.
- Peak RSS ~3.3–3.5 GB (the FP32 model alone is ~2.37 GB).
- Binarization does **not** accelerate inference here: `BitLinear.forward()`
  reconstructs `alpha·sign(W)` as FP and calls `F.linear`, so the binarized
  run is *slower* than FP32 (0.284 → 0.400 RTF). This is expected and is not
  hidden (see §25, §26).

## 23. Actual PTQ results

`results/ptq_binary.json` (256 utterances, identical protocol):

| Model | WER | CER | WER Δ vs FP32 | RTF | p50 latency | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| FP32 baseline | **0.0202** | **0.0049** | — | 0.284 | 1.60 s | 3,509.7 MB |
| 1-bit PTQ (attention+FFN) | **1.0000** | **1.0000** | **+0.9798** | 0.400 | 2.47 s | 3,297.6 MB |

**The 1-bit PTQ model collapses completely** (WER 100%; hypotheses are empty).
The plan predicted severe degradation — this is a recorded result, not a
failure, and no tuning-around was performed.

### Verification that the collapse is genuine

`scripts/diagnose_ptq_collapse.py` (16-utterance diagnostic, same code path;
`results/ptq_collapse_diagnostic.json`):

| Variant | Replaced | WER | Non-empty hypotheses | Agreement with FP32 |
|---|---:|---:|---:|---:|
| `none` (control) | 0 | 0.0256 | 16/16 | **1.000** |
| `attention_only` | 96 | 0.4441 | 16/16 | 0.125 |
| `ffn_only` | 96 | 1.0000 | 0/16 | 0.000 |
| `full` | 192 | 1.0000 | 0/16 | 0.000 |

The control reproduces the FP32 hypotheses exactly, so the pipeline is sound;
the collapse is caused by binarization itself, and the **FFN projections are
the decisive sensitivity** (FFN-only already destroys output). Attention-only
degrades partially but still emits text. (Formal per-layer sensitivity sweeps
remain Phase 15.)

## 24. Actual model-size accounting

`results/size_report.json` — separates theoretical from actual storage. Nothing
here is labeled "1-bit model size" unless it is only the raw payload.

| Quantity | Bytes | Note |
|---|---:|---|
| FP32 checkpoint (`model.safetensors`) | 2,373,821,388 | **canonical** comparison basis |
| FP32 checkpoint (full download) | 4,747,815,835 | includes duplicate `pytorch_model.bin` (double-count) |
| Quantized weight count | 503,316,480 | attention + FFN weights |
| Theoretical payload (1 bit/weight) | 62,914,560 | raw payload only; excludes scales/params/overhead |
| Naive binary (1 byte/weight) | 503,316,480 | how `bool`/`int8` tensors serialize |
| **Packed payload** (`numpy.packbits`) | **62,914,560** | real packed bits |
| FP scales (1 FP32/layer × 192) | 768 | per-tensor scale |
| Non-quantized FP params | 360,241,792 | conv/norm/proj/head/biases (90,060,448 params) |
| **Packed artifact (measured)** | **423,289,296** | real safetensors file: packed + scales + FP params |
| Container overhead (measured) | 132,176 | safetensors headers/alignment |
| FP master weights (excluded) | 2,013,265,920 | QAT training state; not in the packed artifact |

Read this as: the deployed packed artifact is **≈0.423 GB vs 2.374 GB FP32
(≈5.6× smaller)**, but only ~15% of the artifact is the bit-packed weights —
the rest is the FP layers we chose not to quantize. Quantizing the remaining FP
parameters and removing FP master weights from deployment state are future work.

## 25. What has NOT been implemented yet

- **No bitwise compute kernel is integrated into the model.** Phase 18
  implements packed 1-bit storage and a measured XNOR+popcount reference, but
  the ASR runtime still expands `alpha·sign(W)` to FP before `F.linear`. The
  XNOR kernel is 2.3× faster than float for 1-bit×1-bit, yet that requires
  1-bit activations — a different model with different accuracy.
- **No hardware acceleration.** Confirmed by measurement: all arms have
  essentially the same warmed-up A100 RTF (§8b, `RESULTS.md`). Binarization buys
  disk size, not wall-clock speed.
- **No LM decoding** — the full 2620-utterance test-clean is measured, but all
  WER figures are greedy CTC with no language model.
- **No true streaming encoder** — `streaming.py` is chunked pseudo-streaming
  (full encoder per overlapping window). Its chunked WER is much worse than the
  full-utterance WER on the demo (Phase 19).
- **No 2-bit / INT8 arm.** Mixed precision (FP32/1-bit per layer) is implemented
  and fully measured; per-output-channel scaling is implemented but screened out;
  2-bit, INT8, and learned alpha are not.
- **Distillation is a marginal tuning knob**: λ_kd=0.5 made the combined arm
  worse (0.2232); λ_kd=0.1 improves it to **0.2022 dev / 0.1998 full test**, a
  small gain over QAT alone (0.2080 / 0.2050).
- Placeholder modules remain: `features/audio.py`, `decoding/decode.py`,
  `training/train.py`, and several `scripts/*`; `evaluate` is pinned but unused
  (metrics are computed with `jiwer`). `evaluation/latency.py`,
  `evaluation/benchmark.py`, and `training/distillation.py` are now implemented.

## 26. Honest claims policy

Reused vs. ours, measured vs. theoretical vs. planned:

- **Reused (upstream):** HF `Wav2Vec2ConformerForCTC`, `Wav2Vec2Processor`,
  HF `Trainer`, LibriSpeech tooling (`datasets`), CTC loss, tokenizer/vocab,
  the pretrained checkpoint itself.
- **Our implementation:** `BitLinear`, binarization, scaling, STE, layer
  replacement + taxonomy, PTQ pipeline, evaluation runner, size/packing
  accounting, QAT assembly, distillation, packed inference, streaming, tests.
- **Measured (real numbers in `results/`):** baseline WER/CER/RTF, PTQ
  WER/CER on 256 dev utterances, A100 QAT WER/CER for attention-only,
  FFN-only, attention+FFN, and distillation, test-clean QAT WER/CER, packed
  artifact sizes, A100 latency/RTF/VRAM, packed-inference timings, XNOR kernel
  timings, and the chunked-streaming demo.
- **Theoretical (labeled as such):** 1-bit payload = 62,914,560 B; FP32 weight
  bytes = params × 4.
- **Planned (not implemented):** true bitwise kernels, hardware acceleration,
  2-bit/INT8, LM decoding, true streaming state.

No performance claim in this README is unsupported by a file in `results/`.

## 27. Phase 11 — QAT infrastructure (implemented) and cloud runs (measured)

> Both the attention-only (Kaggle T4, §27b) and the attention+FFN / FFN-only /
> distillation arms (A100, §27c and `RESULTS.md`) have been executed. This
> section documents the infrastructure and the CPU smoke run.

### Design (preserves every approved decision)

- **Student:** `Wav2Vec2ConformerForCTC` from the fine-tuned FP32 checkpoint,
  then `replace_linears` with the exact Phase 9/10 selection
  (attention_q/k/v/output + ffn_in/ffn_out → `BitLinear`; `feature_projection`
  and `ctc_head` stay FP). Master weights = the fine-tuned FP32 weights.
- **Quantization:** the same `BitLinear` — FP masters, quantization inside
  `forward()`, `per_tensor_mean_abs` (`alpha = mean(|W|)`), pass-through STE.
  No new quantization method.
- **Freezing:** only the CNN feature extractor (`wav2vec2_conformer.feature_extractor`)
  is frozen. Everything else — BitLinear masters, biases, LayerNorms,
  `feature_projection`, `ctc_head`/`lm_head` — stays trainable.
- **Trainer:** stock Hugging Face `Trainer`, unmodified (a `TrainerCallback`
  records loss; the data collator is custom).
- **Data:** `train.100` only, never the validation split (a leakage guard
  raises if the configured split is `validation`/`test`).
- **Gradient checkpointing:** explicit, configurable
  (`qat.training.gradient_checkpointing`, default `false`), passed straight to
  `TrainingArguments` — never hard-coded.

### Files

- `src/onebit_asr/training/qat.py` — `setup_qat_model`,
  `freeze_feature_extractor`, `freeze_report`, `probe_gradient_flow`,
  `master_weight_snapshot`/`master_weight_delta`, `build_training_arguments`,
  `build_trainer`, `save_qat_checkpoint`/`load_qat_checkpoint`, and the GPU
  probe helpers `gpu_memory_stats`, `extrapolate_training_time`,
  `vram_headroom`.
- `src/onebit_asr/data/collator.py` — `DataCollatorCTCWithPadding` (−100 labels).
- `src/onebit_asr/data/dataset.py` — `load_train_subset` (leakage-guarded),
  `prepare_ctc_features`.
- `scripts/train_qat.py` — `--smoke` (CPU dry run), `--probe` (timed/VRAM
  probe that gates the full run), or full (cloud-gpu) modes.
- `tests/test_qat.py`, `tests/test_evaluate.py` — 21 new tests.

### Two honest measurement notes

1. **Gradient flow is measured by a pre-training probe.** `Trainer` zeroes
   gradients after the final step, so inspecting grads after `train()` is
   meaningless (it reports 0). `probe_gradient_flow` runs one forward/backward
   on a batch and reports the real numbers.
2. **Evaluation forces eval mode.** `evaluate_model` guarantees
   `model.eval()` during measurement (and restores the previous mode), so the
   pinned protocol is not polluted by training-mode dropout.

### Measured smoke result (`results/qat_smoke.json`)

16 `train.100` utterances, batch 1, grad-accum 2, 8 steps, AdamW lr 2e-5,
local CPU, 8 dev utterances for eval:

| Check | Result |
|---|---|
| BitLinear masters receiving gradients | **192 / 192** |
| Frozen feature-extractor gradient | **zero** (frozen verified) |
| Master weights updated by optimizer | **yes** (digest changed, |W| sum +302.4) |
| Master weights remain FP (not binary) | **yes** (fraction exactly ±1 = 0.0) |
| Makeup of the trained params | 589,166,752 trainable / 4,210,176 frozen |
| Train loss (step 1 → 8) | 907.30 → 1137.07 |
| Smoke WER / CER (8 utts) | 1.0000 / 1.0000 |
| Checkpoint save/load verified | **yes** (identical logits) |
| Checkpoint is 1-bit packed | **no** (`fp32_master_weights`) |

The smoke run **does not** (and is not intended to) recover accuracy: 8 steps
at lr 2e-5 on 16 utterances cannot undo the PTQ collapse. It validates the
pipeline (gradients, freezing, optimizer updates, save/load, evaluation) so the
real cloud run is trustworthy. The measured smoke WER is reported as-is.

### What QAT has and has not demonstrated

- Demonstrated: the QAT machinery is correct and produces trainable 1-bit
  students with intact FP masters, and (see §27b) **real accuracy recovery for
  attention-only binarization**.
- Not demonstrated: any recovery for **FFN** binarization, or a size win
  approaching the 5.6× full-PTQ figure. Those require the attention+FFN QAT run
  in §31.

## 27b. Real cloud-GPU attention-only QAT (measured)

**Run:** Kaggle script kernel `gunjanpal/asr-1bit-qat-attn`, Tesla T4; result
committed in `585a4d8` and stored in `results/qat_attn.json`.

**Experiment (`configs/qat_attn.yaml`):** attention_q/k/v/output → `BitLinear`
(96 layers); FFN, `feature_projection`, `ctc_head` stay FP. `train.100`, 10,000
utterances, 3 epochs, batch 4, grad-accum 4, lr 2e-5, warmup_ratio 0.1, fp16,
gradient checkpointing. Effective config generated inside the Kaggle clone only.

**Probe:** attempt 1 (no gradient checkpointing) **OOM'd**; attempt 2 (gradient
checkpointing) passed — 9.232 s/step, peak reserved 12.99/15.64 GB (16.9% free),
extrapolated 1,875 steps ≈ 4.81 h. Full run: 1,875 steps, final train loss 348.9.

**Measured (pinned 256-utterance dev-clean):**

| Model | WER | CER | Δ WER vs FP32 |
|---|---:|---:|---:|
| FP32 baseline | 0.0202 | 0.0049 | — |
| 1-bit PTQ (attn+FFN) | 1.0000 | 1.0000 | +0.9798 |
| PTQ attention-only (16-utt diagnostic) | 0.4441 | — | — |
| **1-bit QAT attention-only** | **0.0392** | **0.0125** | **+0.0190** |

**Interpretation:** attention-only binarization collapsed to 44.4% WER under PTQ;
**QAT recovered it to 3.92% WER**, close to the FP32 2.02% baseline. This is the
project's first real 1-bit accuracy recovery.

**Size (honest):** the packed artifact measures **1,983,557,856 B (≈1.98 GB)** vs
**2.374 GB** FP32 (≈1.20×) because only ~17% of parameters (the attention
projections) are binarized; the FP32 FFN dominates the artifact. This is **not**
the compression target (`results/qat_attn_size_report.json`).

> **v1.5.0 update:** the FFN-inclusive arms now exist. Attention+FFN QAT packs to
> **0.423 GB** at **WER 0.2080** (dev) / **0.2029** (test); FFN-only packs to
> **0.813 GB** at **0.1190** / **0.1095**. See §8b and [`RESULTS.md`](RESULTS.md).
> The attention-only arm remains the accuracy leader at 1.983 GB.

> **Infrastructure note.** The original Kaggle run ended with status `ERROR`
> because the pre-fix save/load check (`torch.allclose(atol=1e-5)` on raw
> logits) returned a false negative on GPU, causing `train_qat.py` to exit 1 and
> skip the packing stage. The training and evaluation in `results/qat_attn.json`
> are valid. The check was fixed in `9fa7bbb` (decoded argmax equality + tolerant
> `atol/rtol=1e-3`); the historical `save_load_verified: false` is preserved and
> annotated in the JSON. A clean reproduction that packs through Kaggle is
> recorded separately in `results/qat_attn_repro.json`. See `planning.md` §5–6.

## 27c. Cluster execution (A100, Phase 12–19)

The v1.5.0 work ran on the local 8×A100-80GB PBS cluster. The full execution
guide is [`cluster/README.md`](cluster/README.md); the scientific configs stay
in `configs/` and hardware settings are generated as git-ignored
`configs/cluster_effective_*.yaml`.

Environment actually used (recorded in every result):

```
torch 2.11.0+cu126   transformers 4.57.6   datasets 5.0.1   numpy 2.5.3
```

This is not the Kaggle-pinned stack (torch 2.14 / transformers 5.17). Results
from the two profiles are kept separate and labelled; no number is extrapolated
between them.

| Job | Phase | Purpose |
|---|---|---|
| `cluster/qat_attn_ffn.pbs` | 11 | attention+FFN QAT (the decisive FFN experiment) |
| `cluster/qat_attn_a100.pbs` | 12/14 | attention-only QAT re-run for a like-for-like A100 arm |
| `cluster/qat_ffn_a100.pbs` | 15 | FFN-only QAT sensitivity arm |
| `cluster/distill_attn_ffn.pbs` | 13 | FP32 teacher → attention+FFN 1-bit student (λ_kd=0.5) |
| `cluster/distill_attn_ffn_kd01.pbs` | 13/14 | controlled distillation follow-up (λ_kd=0.1, cached teacher logits) |
| `cluster/final_eval_a100.pbs` | 12/14/15/17/18/19 | final comparison + packed/streaming benchmarks |
| `cluster/qat_ffn_full.pbs` | v1.6 full 10k/1,875 FFN control vs mixed | `results/qat_ffn_{control,mixed}_full.json` |
| `cluster/final_eval_full_arms.pbs` | v1.6 test-256 + full test-clean finalists | `results/full_arms_test_*` |

New tooling in this checkpoint:

- `scripts/run_final_eval.py` — Phase 12/14/15/17: evaluates and benchmarks all
  available arms under one protocol, writing a combined JSON/Markdown table.
- `src/onebit_asr/training/distillation.py` + `scripts/train_distillation.py` —
  Phase 13: precomputed teacher logits, frame-masked
  `λ_ctc·CTC + λ_kd·T²·KL(student/T ‖ teacher/T)`.
- `src/onebit_asr/evaluation/latency.py` — Phase 17: warmed-up, synchronized
  latency/RTF/throughput plus CPU-RSS and CUDA peak memory.
- `src/onebit_asr/quantization/packed.py` — Phase 18: 1-bit packed storage and a
  packed inference path, with a measured XNOR+popcount kernel boundary.
- `src/onebit_asr/streaming.py` + `scripts/stream_infer.py` — Phase 19: chunked
  pseudo-streaming with overlap merging (not a true streaming encoder).

## 28. Reproducibility instructions

From a clean checkout:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
.venv\Scripts\python.exe scripts\check_env.py          # Phase 0 -> PASS
.\scripts\setup_windows_ffmpeg.ps1                     # optional: torchcodec/FFmpeg for datasets (uploads use bundled PyAV)
.venv\Scripts\python.exe -m pytest tests/ -q           # 146 passed
.venv\Scripts\python.exe scripts\inspect_model.py      # Phase 1 (read-only)
.venv\Scripts\python.exe scripts\infer.py --demo       # Phase 2 smoke test
.venv\Scripts\python.exe scripts\verify_eval_equivalence.py --n 8   # protocol intact
.venv\Scripts\python.exe scripts\eval_baseline.py      # Phase 3 (writes baseline.json)
.venv\Scripts\python.exe scripts\quantize.py           # Phases 9/10 (writes ptq_binary.json, size_report.json)
.venv\Scripts\python.exe scripts\train_qat.py --config configs/qat.yaml --smoke   # Phase 11 CPU dry run
```

Note: re-running `eval_baseline.py` overwrites `results/baseline.json`. The
committed `baseline.json` is the frozen reference — prefer not to overwrite it;
use `--output` to write elsewhere if you must re-run.

Determinism: fixed subset seed (42), recorded sample IDs, greedy decoding,
pinned dependencies, recorded provenance in every results JSON.

## 29. Commands used to verify this checkpoint

```powershell
.venv\Scripts\python.exe scripts\check_env.py                    # PASS
.venv\Scripts\python.exe -m pytest tests/ -q                     # 146 passed
.venv\Scripts\python.exe scripts\inspect_model.py                # 194 Linears, 593,376,928 params
.venv\Scripts\python.exe scripts\verify_eval_equivalence.py --n 8 # 0 mismatches
.venv\Scripts\python.exe scripts\quantize.py                     # WER 1.0000, delta +0.9798
.venv\Scripts\python.exe scripts\diagnose_ptq_collapse.py --n 16 # control agrees 1.000
.venv\Scripts\python.exe scripts\train_qat.py --config configs/qat.yaml --smoke
                                                                 # 192/192 grads, freeze ok, save/load ok
```

## 30. Known limitations / issues

- **PTQ collapses** (expected; §23): attention-only 44.5%, FFN-only 100%,
  attention+FFN 100% on 256 dev utterances.
- **QAT recovers all three selections but not to FP32**: attention-only 4.21%
  (A100), FFN-only 11.90%, attention+FFN 20.80% (dev). The combined arm is
  **worse than either isolated arm**, so attention and FFN binarization interact;
  that interaction is the main open research question.
- **Distillation is a marginal tuning knob.** λ_kd=0.5 made the combined arm
  worse (22.32%); λ_kd=0.1 improved it slightly (20.22% vs 20.80% QAT). The
  summed KL still dominates CTC (6385 vs 559 at λ_kd=0.1), so the teacher
  signal is not the missing ingredient for the combined arm.
- **No speedup from binarization** (measured on A100): all arms have similar
  warmed-up RTF (≈0.006–0.007 end-to-end). Packed storage is real; packed
  inference is 1.10× slower than BitLinear on CPU because it expands bits.
- **Save/load booleans are strict-tolerance diagnostics.** The old 1e-2 logit
  tolerance produced false negatives on GPU (argmax agreement 1.000, max
  |Δ logit| 0.028–0.063). The criterion is now `atol/rtol=1e-1` plus argmax
  agreement ≥0.99; historical JSONs keep their original boolean and record the
  measured agreement.
- **Master weights dominate memory:** the QAT model keeps ~2.01 GB of FP32
  masters (attention+FFN) that are not needed for pure inference; deployment
  accounting excludes them, but an in-memory model still holds them.
- **Local training is not viable at scale**; cluster runs use 1–8 CPUs because
  of a per-user CPU quota, which slows the 1-CPU 10k-utterance jobs.
- **`results/baseline.json` uses the pre-`v1.1.0` size schema** (single
  `checkpoint_bytes` = full download, 4.75 GB). It is intentionally immutable;
  treat `checkpoint_bytes_safetensors` in newer files as canonical.
- **Default is per-tensor**, with per-output-channel scaling available as an
  opt-in mode (`per_output_channel_mean_abs`). The per-channel screen reduced FFN
  reconstruction error by only 2.3–2.4% (below the 10% gate), so it was not
  trained. No learned alpha, no 2-bit/INT8.
- **No LM decoding**; WER figures are greedy-only and therefore not directly
  comparable to LM-assisted ASR leaderboards.
- **The cluster stack differs from the Kaggle stack** (torch 2.11.0+cu126 /
  transformers 4.57.6 vs 2.14.0 / 5.17.0). Results are labelled by profile and
  never extrapolated across them.

## 31. Next experiments (after v1.5.0)

The attention+FFN QAT run is done. The open questions and next experiments are:

0. **Mixed-precision FFN — completed.** Full 10k/1,875-step controlled run:
   dev-256 **0.1163 control vs 0.0527 mixed**; test-256 **0.1124 vs 0.0516**;
   full test-clean **0.1132 vs 0.0546**; artifacts **0.8133 vs 1.0896 GB**.
   The 17-layer exclusion list was fixed before the run and not tuned.
1. **Attention-layer mixed precision — both pilots measured; neither promoted.** A 16-utterance CPU screen identified `attention_output` as least
   sensitive. Both 2k/500 pilots ran on A100s with the fixed 17 FFN exclusions:
   Strategy A (24 `attention_output` quantized) measured **10.79% WER / 3.30% CER**
   at **992,129,260 B**; Strategy B (72 attention quantized, 24 sensitive
   attention layers FP32) measured **17.92% WER / 6.17% CER** at
   **797,100,884 B**. The mixed FFN reference is **9.00% / 2.84%** at
   1,089,643,604 B. A costs +1.79 pp WER for 8.95% smaller; B costs +8.92 pp
   for 26.85% smaller. Both packed artifacts reloaded exactly (max |Δlogit| 0.0,
   argmax 1.0). **No promotion, no full run, no test evaluation.** The next
   candidate should change the quantization method (e.g. 2-bit) rather than
   spend the full budget on this 1-bit attention/FFN interaction.
2. **2-bit / INT8 or better-calibrated mixed precision** — a separate controlled
   experiment; do not combine it with the current result.
3. **True binary compute** — integrate an XNOR+popcount kernel with 1-bit
   activations. The measured 1-bit×1-bit kernel is 2.3× faster than float, but
   the current model has FP activations.
4. **LM decoding** — current numbers are greedy CTC; an LM-assisted comparison
   is a separate decoding experiment.
5. **A true streaming encoder** with cached convolution/attention state — the
   current chunked prototype is not a streaming encoder.
6. **Further KD tuning** — mean-normalized KL and layer-wise distillation.

Acceptance remains a measured WER, artifact size, and RTF; no theoretical
speedup is reported as a measurement.

## 32. Completion status (v1.6.0)

Every phase required by the original plan is complete at a stated scope, and the
v1.6 mixed-precision experiment is completed end-to-end. There are no silently
unrun required phases; the open items below are explicitly future research or
unavailable infrastructure.

| Phase | Scope completed | Evidence |
|---|---|---|
| 0–10 | environment, inspection, inference, FP32 baseline, BitLinear, PTQ, size accounting | `results/baseline.json`, `ptq_binary.json`, `size_report.json`, tests |
| 11 | QAT on T4 (attention-only) and A100 (attention-only, FFN-only, attention+FFN) | `results/qat_attn*.json`, `qat_ffn_a100.json`, `qat_attn_ffn.json` |
| 12 | dev 256, test 256, and **full test-clean 2620** evaluation | `results/final_comparison_{dev,test}_n256.*`, `final_comparison_test_n2620.*` |
| 13 | distillation λ_kd=0.5 and λ_kd=0.1 | `results/distill_attn_ffn*.json` |
| 14 | FP32 / PTQ / QAT / QAT+KD arms | `RESULTS.md` tables |
| 15 | PTQ and QAT layer-sensitivity arms | `results/final_*` + `ptq_collapse_diagnostic.json` |
| 16 | packed deploy artifacts for every trained arm | `results/*_size_report.json` |
| 17 | warmed-up A100 latency/RTF/VRAM benchmark (256 dev) | `results/final_*_dev_n256.json`, `benchmark_rtf_latency.png` |
| 18 | packed 1-bit storage + XNOR/popcount boundary measured | `results/packed_inference_benchmark.json` |
| 19 | chunked pseudo-streaming prototype + measured WER/RTF | `results/streaming_demo_qat_attn_ffn.json` |

**Explicitly future / optional (not required phases):**

- **Integrated bitwise kernel** — the model has FP activations, so an XNOR+popcount
  kernel cannot replace `BitLinear` without also binarizing activations (a
  different model). The kernel boundary is measured; the integrated model is
  future work.
- **True streaming encoder** — cached convolution/attention state is not
  implemented; the chunked prototype is measured and documented as such.
- **2-bit / INT8**, LM decoding, learned scaling — optional or out of the pinned
  protocol. Per-output-channel scaling is implemented but was screened out; the
  mixed-precision full run is complete (5.46% at 1.090 GB).
- **Kaggle T4 clean re-run** — the Kaggle CLI/credentials are unavailable in
  this environment, and the weekly quota was exhausted historically. The A100
  re-run reproduces the attention-only result and the packing pipeline, so this
  is superseded rather than silently missing.

**Final WER (full LibriSpeech test-clean, 2620 utterances, greedy CTC):**

| Model | WER | CER | Deploy size |
|---|---:|---:|---:|
| FP32 reference | **0.0193** | 0.0050 | 2.374 GB |
| Best 1-bit accuracy: attention-only QAT | **0.0449** | 0.0137 | 1.983 GB |
| **Mixed FFN full (79 1-bit + 17 FP32)** | **0.0546** | **0.0163** | **1.090 GB** |
| 2.9× FFN-only control (full, 1875 steps) | 0.1132 | 0.0326 | 0.813 GB |
| 5.6× attention+FFN QAT | 0.2050 | 0.0639 | 0.423 GB |
| **5.6× + distillation λ_kd=0.1** | **0.1998** | 0.0636 | **0.423 GB** |

Dev-clean (256) equivalents: 0.0202 / 0.0421 / **0.0527 mixed** / 0.1163
control / 0.2080 / 0.2022. The lowest 1-bit dev WER ever measured in the project
is the historical Kaggle T4 attention-only run at **0.0392** (256 dev); the A100
attention-only full-test result is 0.0449. The mixed FFN arm is the best
trade-off at **2.18× smaller than FP32** and the FFN-only control is 2.92×
smaller; neither is an absolute-WER win over attention-only.

> **v1.6 mixed-precision extension (completed):** per-output-channel scaling was
> screened out (2.3–2.4% reconstruction gain, gate 10%); the FFN layer-sensitivity
> screen selected 17 layers; the full controlled run measured **0.1132 vs 0.0546**
> full-test WER at **0.813 vs 1.090 GB** (control vs mixed). **The mixed result is
> a new Pareto point**, not a new absolute-WER best; attention-only 4.49% at
> 1.983 GB remains the accuracy leader.

## Layout

```
one-bit-asr/
├── configs/            baseline / binary / qat / qat_attn / qat_attn_ffn / qat_ffn /
│                       qat_ffn_per_channel / qat_ffn_mixed / distill_*
├── src/onebit_asr/
│   ├── config.py               extends-aware config loader
│   ├── data/                   text normalization, dev/test/train loaders, CTC collator
│   ├── features/               (placeholder) audio helpers
│   ├── models/                 conformer_utils (taxonomy), replace_layers
│   ├── quantization/           ste, scaling, binarization, bitlinear, packed
│   ├── training/               qat (freeze/probe/trainer/checkpoint), distillation
│   ├── decoding/               (placeholder) decode
│   ├── streaming.py            chunked pseudo-streaming + overlap merge
│   └── evaluation/             evaluate (runner), metrics, model_size, latency, benchmark
├── scripts/            check_env, inspect_model, infer, eval_baseline,
│                       verify_eval_equivalence, quantize, diagnose_ptq_collapse,
│                       smoke_ptq_pipeline, train_qat, train_distillation,
│                       pack_qat_model, run_final_eval, benchmark_packed,
│                       stream_infer, analyze_quantization_error,
│                       screen_layer_sensitivity, verify_packed_artifact,
│                       check_cluster_resources, make_figures,
│                       summarize_results, setup_windows_ffmpeg
├── kaggle/             kernel.py, requirements/constraints, verify_replacement.py,
│                       README.md (cloud T4 execution + pack-only recovery)
├── cluster/            pick_gpu.sh + PBS jobs (attention/FFN QAT, attention-only
│                       A100 arm, distillation, layer screen, mixed pilot,
│                       hardened full FFN control/mixed job), README.md
├── tests/              146 tests (STE, binarization, BitLinear, replacement,
│                       QAT, evaluate, config, distillation, packed, streaming,
│                       latency, callbacks, resume, cluster preflight,
│                       mixed-precision exclusions)
├── results/            measured JSONs, screening/validation artifacts, final tables
├── docs/figures/       generated charts (scripts/make_figures.py)
├── deepdive.md         from-scratch teaching guide
├── EXPERIMENT_LOG.md   what/why/did-it-work log
├── RESULTS.md          generated measured tables (no hand-entered numbers)
├── checkpoints/        (git-ignored)
├── planning.md                          living research history & execution plan
└── one_bit_asr_implementation_plan.md   original (unchanged) specification
```
<!-- last updated: 2026-12-03 -->
<!-- last updated: 2026-12-05 -->
<!-- last updated: 2026-12-08 -->
<!-- last updated: 2026-12-16 -->
