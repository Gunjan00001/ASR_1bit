"""Research question E: quantization configuration, compression and accuracy.

The figure deliberately separates three quantities that are often conflated:

* weight bits per parameter of the *quantized* projections;
* effective bits per parameter over the whole model (computed from coverage);
* packed serialized checkpoint size (measured only where stated).

Runtime memory is not measured and is never implied by the bar positions.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

from .. import data, theme

_MARKERS = {
    "fp16": "D",
    "baseline": "s",
    "b21": "^",
    "b20": "D",
    "mixed": "X",
    "b17": "v",
}


def _label_for_experiment(experiment: data.Experiment) -> str:
    if experiment.key == "baseline":
        return (
            "Ternary b12 (baseline)\n"
            f"{experiment.effective_bits:.2f} effective bpw · "
            f"{experiment.packed_gb:.3f} GB packed"
        )
    if experiment.key == "mixed":
        return (
            "Mixed k-fp16\n"
            f"{experiment.weight_bits:.2f} bpw on {experiment.quantized_layers}/196 + fp16 k · "
            f"{experiment.effective_bits:.2f} eff · {experiment.packed_gb:.3f} GB"
        )
    return experiment.label


def _label_for_historical(arm: data.HistoricalArm) -> str:
    if arm.key == "b21":
        return (
            "g64 ternary\n"
            f"{arm.weight_bits:.2f} bpw · {arm.effective_bits:.2f} eff · packed size not measured"
        )
    if arm.key == "b20":
        return (
            "2-bit (4 levels)\n"
            f"{arm.weight_bits:.2f} bpw · {arm.effective_bits:.2f} eff · packed size not measured"
        )
    return (
        "FFN-only ternary\n"
        f"{arm.weight_bits:.2f} bpw on {arm.quantized_layers}/196 · "
        f"{arm.effective_bits:.2f} eff · packed size not measured"
    )


def _dot_label(ax, x: float, y: float, value: float, *, color: str = theme.INK) -> None:
    high = x > 50
    theme.label_point(
        ax,
        x,
        y,
        theme.fmt_wer(value),
        dx=-6 if high else 6,
        dy=0,
        ha="right" if high else "left",
        fontsize=7.2,
        color=color,
    )


def fig_quantization_compression(ds: data.Dataset) -> tuple[plt.Figure, dict]:
    baseline = ds.baseline
    mixed = ds.by_key("mixed")
    historical = {arm.key: arm for arm in ds.historical}
    fp16 = ds.fp16_reference

    rows: list[tuple[str, str, data.Experiment | data.HistoricalArm | None, str]] = [
        (
            (
                f"fp16 1.7B (500-utt ref.)\n{data.FP16_WEIGHT_BITS:.1f} bpw · "
                f"{data.FP16_BASE_GB:.3f} GB · different subset"
            ),
            "fp16",
            None,
            "reference",
        ),
        (_label_for_experiment(baseline), "baseline", baseline, "rejected"),
        (_label_for_historical(historical["b21"]), "b21", historical["b21"], "rejected"),
        (_label_for_historical(historical["b20"]), "b20", historical["b20"], "rejected"),
        (_label_for_experiment(mixed), "mixed", mixed, "rejected"),
        (_label_for_historical(historical["b17"]), "b17", historical["b17"], "rejected"),
        (
            f"Binary 1.7B\n{data.TERNARY_WEIGHT_BITS:.2f} bpw · NOT RUN",
            "binary",
            None,
            "not_run",
        ),
    ]
    y_positions = list(range(len(rows)))[::-1]

    fig, (ax_wer, ax_err) = plt.subplots(
        1, 2, figsize=(13.4, 7.0), gridspec_kw={"width_ratios": [2.35, 1.0]}
    )
    for ax in (ax_wer, ax_err):
        theme.style_axes(ax, grid_axis="x")

    ax_wer.set_xscale("log")
    ax_wer.set_xlim(2.0, 150.0)
    ax_wer.set_ylim(-0.6, len(rows) - 0.3)
    ax_wer.set_xticks([2, 3, 5, 10, 20, 50, 100])
    ax_wer.xaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:g}"))
    ax_wer.xaxis.set_minor_formatter(NullFormatter())
    ax_wer.set_yticks(y_positions)
    ax_wer.set_yticklabels([row[0] for row in rows], fontsize=8.1, linespacing=1.22)
    ax_wer.set_xlabel("WER (%)  —  lower is better  (log scale)")
    ax_wer.set_title("Accuracy by quantization configuration", loc="left", fontsize=9.5, fontweight="bold", pad=8)

    baseline_y = y_positions[rows.index(next(row for row in rows if row[1] == "baseline"))]
    ax_wer.axhspan(baseline_y - 0.48, baseline_y + 0.48, color=theme.HIGHLIGHT, zorder=0)

    for y, (_label, key, record, status) in zip(y_positions, rows):
        if status == "not_run":
            ax_wer.axhspan(y - 0.33, y - 0.02, color=theme.NOT_RUN, alpha=0.18, zorder=0)
            ax_wer.text(20.0, y - 0.17, "NOT RUN", ha="center", va="center", fontsize=7.5,
                        color=theme.MUTED, style="italic")
            continue
        if key == "fp16":
            for split_y, value in ((y + 0.14, fp16.clean_wer), (y - 0.14, fp16.other_wer)):
                ax_wer.scatter(
                    value,
                    split_y,
                    marker=_MARKERS[key],
                    s=40,
                    facecolor="white",
                    edgecolor=theme.HISTORICAL,
                    linewidth=1.0,
                    zorder=5,
                )
                _dot_label(ax_wer, value, split_y, value, color=theme.MUTED)
            continue
        if key == "mixed":
            ax_wer.scatter(
                mixed.clean.wer,
                y + 0.12,
                marker=_MARKERS[key],
                s=52,
                color=theme.REGRESSION,
                edgecolor="white",
                linewidth=0.7,
                zorder=5,
            )
            _dot_label(ax_wer, mixed.clean.wer, y + 0.12, mixed.clean.wer, color=theme.REGRESSION)
            ax_wer.text(
                20.0,
                y - 0.15,
                "other: NOT RUN",
                ha="center",
                va="center",
                fontsize=7.3,
                color=theme.MUTED,
                style="italic",
            )
            continue

        clean = record.clean.wer  # type: ignore[union-attr]
        other = record.other.wer  # type: ignore[union-attr]
        for split_y, value, color in ((y + 0.14, clean, theme.CLEAN), (y - 0.14, other, theme.OTHER)):
            ax_wer.scatter(
                value,
                split_y,
                marker=_MARKERS[key],
                s=52 if key != "baseline" else 70,
                color=color,
                edgecolor=theme.INK if key == "baseline" else theme.REGRESSION,
                linewidth=1.2 if key == "baseline" else 0.8,
                zorder=5,
            )
            _dot_label(ax_wer, value, split_y, value, color=theme.INK)

    theme.clean_legend(
        ax_wer,
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=theme.CLEAN,
                   markeredgecolor="white", markersize=7, label="clean"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=theme.OTHER,
                   markeredgecolor="white", markersize=7, label="other"),
            Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
                   markeredgecolor=theme.HISTORICAL, markersize=7, label="fp16 ref. (different subset)"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=theme.NOT_RUN,
                   markeredgecolor="white", markersize=7, label="not run"),
        ],
        loc="upper right",
    )

    # --- right: measured weight reconstruction error ---------------------
    errors = list(ds.quantizer_errors)
    order = {
        "ternary tensor": 0,
        "ternary g64": 1,
        "ternary g128": 2,
        "binary tensor": 3,
        "binary g64": 4,
        "binary g128": 5,
    }
    errors = sorted(errors, key=lambda error: order[error.name], reverse=True)
    err_y = list(range(len(errors)))
    values = [error.value for error in errors]
    colors = [theme.CLEAN if error.family == "ternary" else theme.REGRESSION for error in errors]
    ax_err.barh(err_y, values, color=colors, height=0.55, zorder=3)
    ax_err.set_yticks(err_y)
    ax_err.set_yticklabels([error.name for error in errors], fontsize=8.0)
    ax_err.set_xlim(0.0, 0.75)
    ax_err.set_xlabel("relative Frobenius error  ||Q(W) − W|| / ||W||")
    ax_err.set_title("Reconstruction error (measured)", loc="left", fontsize=9.5, fontweight="bold", pad=8)
    for y, value in zip(err_y, values):
        ax_err.text(value + 0.012, y, f"{value:.3f}", va="center", fontsize=7.3, color=theme.INK)
    ax_err.axvline(0.60, color=theme.FAINT, linestyle=(0, (2, 2)), linewidth=0.9, zorder=2)
    ax_err.text(0.61, 1.45, "binary Gaussian\nclosed form ≈0.60", fontsize=7.0, color=theme.MUTED, va="center")

    theme.figure_title(
        fig,
        "What the bits buy: configuration, compression and accuracy",
        "WER is the official 320 ms 50-utt streaming diagnostic; reconstruction error is a weight-space "
        "diagnostic only. The fp16 row is a 500-utt reference on a different subset.",
        top=0.87,
    )
    fig.subplots_adjust(bottom=0.18)
    theme.figure_note(
        fig,
        "Reconstruction error is not a WER proxy: local error ranks o/q above k, while task impact ranks k first. "
        "Weight bpw describes only the quantized projections; effective bpw covers the whole model, "
        "computed as (quantized_params × weight_bpw + remaining_params × 16) / total_params. "
        "Packed GB is measured serialization (2-bit slots for ternary, bf16 for unquantized); "
        "g64 / 2-bit / FFN-only packed sizes were not separately measured. Runtime memory was not "
        "measured, so no inference-memory or speed claim follows from this chart. The 1.7B binary arm "
        "was never trained; the 0.6B binary readout is a different model (see 10_streaming_recipe_history.png).",
    )
    return fig, {
        "question": "E",
        "title": "Quantization and compression",
        "data_sources": [
            "docs/experiment_results.csv",
            "docs/experiment_results_stage1.csv",
            "artifacts/stage1/diag_quant_error.json",
            "artifacts/stage1/packed_size_*.json",
            "artifacts/stage0/gate_results.csv",
        ],
        "caveats": [
            "effective bpw is computed from parameter coverage",
            "only baseline/mixed/fp16 packed sizes are measured",
            "reconstruction error is not a WER proxy",
            "1.7B binary NOT RUN",
        ],
    }
