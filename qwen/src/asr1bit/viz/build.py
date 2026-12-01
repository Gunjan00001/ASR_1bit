"""Deterministic build for every figure in ``docs/figures``."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless, deterministic rendering

from . import data, theme
from .plots import (
    comparison,
    compression,
    decision,
    history,
    runtime,
    sensitivity,
    size,
    training,
)

FigureBuilder = Callable[[data.Dataset], tuple[object, dict]]

FIGURES: OrderedDict[str, FigureBuilder] = OrderedDict(
    [
        ("01_experiment_comparison", comparison.fig_experiment_comparison),
        ("02_accuracy_vs_size", size.fig_accuracy_vs_size),
        ("03_split_tradeoff", comparison.fig_split_tradeoff),
        ("04_delta_vs_baseline", comparison.fig_delta_vs_baseline),
        ("05_quantization_compression", compression.fig_quantization_compression),
        ("06_training_stability", training.fig_training_stability),
        ("07_streaming_runtime", runtime.fig_streaming_runtime),
        ("08_research_decision", decision.fig_research_decision),
        ("09_layer_sensitivity", sensitivity.fig_layer_sensitivity),
        ("10_streaming_recipe_history", history.fig_streaming_recipe_history),
    ]
)

RETIRED = [
    {
        "file": "wer_trajectories.png",
        "reason": "Read untracked stage-1/2 logs; replaced by the data-driven current-matrix stability figure 06.",
    },
    {
        "file": "final_wer.png",
        "reason": "Most values were hardcoded; the current matrix and historical quantization arms are now 01/05.",
    },
    {
        "file": "quantizer_error.png",
        "reason": "Duplicated the reconstruction panel now embedded in 05; kept as a diagnostic, not a WER proxy.",
    },
    {
        "file": "fp16_drift.png",
        "reason": "Read untracked logs; the committed current-matrix shadow readout is panel D of 06.",
    },
    {
        "file": "roadmap.png",
        "reason": "Hardcoded status percentages; replaced by the evidence-based decision card 08.",
    },
    {
        "file": "streaming_results.png",
        "reason": "Split across the current comparison (01/03), runtime (07) and the 0.6B recipe history (10).",
    },
    {
        "file": "stage3_offline.png",
        "reason": "Per-step trajectories came from untracked logs; not reproducible from committed artifacts. "
                  "Final-state metrics remain in the committed JSONs and reports.",
    },
    {
        "file": "stage3_streaming.png",
        "reason": "Merged into the current split trade-off (03) and decision card (08); historical "
                  "single-split records are documented rather than promoted.",
    },
]

MISSING = [
    ("The 100-utt baseline rows exist in docs/experiment_results.csv but their artifacts are not present "
    "on this branch (they live on state-distill); they are deliberately not plotted."),
    "Per-step stage-3 offline recovery curves are not regenerated because the underlying logs are untracked.",
    ("g64 / 2-bit / FFN-only packed sizes were not separately measured; only their WER and computed effective "
    "bits are shown."),
    "The 1.7B binary arm was never trained; it is shown as NOT RUN.",
    "Runtime memory, latency distributions and deployment throughput were not measured.",
]


def _manifest_figure(name: str, meta: Mapping[str, object], paths: Iterable[Path]) -> dict:
    files = [path.name for path in paths]
    sources = [source for source in meta.get("data_sources", []) if source]
    return {
        "file": files[0] if files else name,
        "files": files,
        "question": meta.get("question"),
        "title": meta.get("title"),
        "data_sources": theme.ordered_unique(sources),
        "caveats": list(meta.get("caveats", [])),
    }


def build_all(
    out_dir: Path = data.FIGURES,
    *,
    dpi: int = 220,
    only: Iterable[str] | None = None,
    formats: tuple[str, ...] = ("png",),
) -> dict:
    """Render every figure and write ``manifest.json`` into ``out_dir``.

    The dataset is loaded and fully validated once, so every figure in one run
    draws from the same verified records.
    """
    theme.apply_theme()
    dataset = data.load_dataset()
    selected = set(only) if only else None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    figures = []
    for name, builder in FIGURES.items():
        if selected and name not in selected:
            continue
        fig, meta = builder(dataset)
        paths = theme.save_figure(fig, name, out_dir, dpi=dpi, formats=formats)
        figures.append(_manifest_figure(name, meta, paths))
        print(f"wrote {', '.join(path.name for path in paths)}")

    summary = data.summarize(dataset)
    manifest = {
        "generated_by": "scripts/make_plots.py",
        "protocol": (
            "Qwen3-ASR official prefix algorithm; 320 ms chunks; greedy; 32 tokens/chunk; "
            "LSP margin 3 with loop truncation; 50-utt fixed diagnostic subset (seed 0); "
            "not full LibriSpeech."
        ),
        "baseline": summary["baseline"],
        "baseline_100": summary["baseline_100"],
        "gate": summary["gate"],
        "best_clean": summary["best_clean"],
        "best_other": summary["best_other"],
        "best_joint": summary["best_joint"],
        "promotion": summary["promotion"],
        "experiments": summary["experiments"],
        "figures": figures,
        "retired": RETIRED,
        "missing": MISSING,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path}")
    return manifest
