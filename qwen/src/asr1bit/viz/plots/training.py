"""Research question F: training stability across the current matrix."""

from __future__ import annotations

import statistics

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .. import data, theme


def _rolling_median(steps: list[int], values: list[float], window: int = 21) -> tuple[list[int], list[float]]:
    """Centered rolling median for display only; raw lines remain visible."""
    result: list[float] = []
    half = window // 2
    for index in range(len(values)):
        lo = max(0, index - half)
        hi = min(len(values), index + half + 1)
        result.append(statistics.median(values[lo:hi]))
    return steps, result


def _draw_run(ax, run: data.TrainingRun, field: str, *, log: bool = False) -> None:
    steps, values = run.series(field)
    if not steps:
        return
    color = theme.RUN_COLORS[run.color_key]
    style = theme.RUN_LINESTYLES[run.color_key]
    # Per-step spikes from five runs are visually unreadable when overlaid;
    # plot the centered rolling median and leave the raw records in the logs.
    smooth_steps, smooth_values = _rolling_median(steps, values)
    ax.plot(smooth_steps, smooth_values, color=color, linewidth=2.1, linestyle=style, zorder=3)
    if log:
        ax.set_yscale("log")


def fig_training_stability(ds: data.Dataset) -> tuple[plt.Figure, dict]:
    runs = {run.key: run for run in ds.training}
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.8), sharex=True)
    ax_ce, ax_kl, ax_grad = axes[0]
    ax_read, ax_qec, ax_notes = axes[1]
    for ax in (ax_ce, ax_kl, ax_grad, ax_read):
        theme.style_axes(ax, grid_axis="y")
        ax.set_xlim(0, 2050)
        ax.set_xticks([0, 500, 1000, 1500, 2000])
    for ax in (ax_ce, ax_kl, ax_grad):
        ax.tick_params(labelbottom=False)

    for key in ("baseline", "qec", "ct25", "ct125", "mixed"):
        _draw_run(ax_ce, runs[key], "ce", log=True)
        _draw_run(ax_kl, runs[key], "kl")
        _draw_run(ax_grad, runs[key], "max_grad_norm", log=True)

    ax_ce.set_ylim(0.005, 20)
    ax_ce.set_ylabel("cross-entropy loss (log)")
    ax_ce.set_title("Cross-entropy", loc="left", fontsize=9.5, fontweight="bold", pad=7)
    ax_kl.set_ylim(0, 10)
    ax_kl.set_ylabel("KL loss")
    ax_kl.set_title("Distillation KL", loc="left", fontsize=9.5, fontweight="bold", pad=7)
    ax_grad.set_ylim(0.5, 300)
    ax_grad.set_ylabel("max grad norm (log)")
    ax_grad.set_title("Gradient norm", loc="left", fontsize=9.5, fontweight="bold", pad=7)

    for ax in (ax_ce, ax_kl, ax_grad):
        ax.axvline(1600, color=theme.GATE, linewidth=0.9, linestyle=(0, (3, 2)), zorder=1)
        ax.axvline(2000, color=theme.REGRESSION, linewidth=0.8, linestyle=(0, (1, 2)), zorder=1)
    ax_ce.text(1600, 9.6, " selected 1600", fontsize=7.1, color=theme.GATE, va="top", ha="left")
    ax_ce.text(1990, 0.014, "end 2000 ", fontsize=7.1, color=theme.REGRESSION, va="bottom", ha="right")

    # --- training-time offline fp16 shadow readout -------------------------
    for key in ("baseline", "qec", "ct25", "ct125", "mixed"):
        run = runs[key]
        steps, values = run.readout_series("fp16_wer")
        if not steps:
            continue
        color = theme.RUN_COLORS[key]
        ax_read.plot(steps, values, color=color, linewidth=1.2, linestyle=theme.RUN_LINESTYLES[key],
                     marker="o", markersize=3.4, zorder=3)
    ax_read.set_ylim(0, 100)
    ax_read.set_ylabel("offline fp16 readout WER (%)")
    ax_read.set_xlabel("QAT step")
    ax_read.set_title("Validation: fp16 shadow readout", loc="left", fontsize=9.5, fontweight="bold", pad=7)
    ax_read.axvline(1600, color=theme.GATE, linewidth=0.9, linestyle=(0, (3, 2)), zorder=1)
    ax_read.axvline(2000, color=theme.REGRESSION, linewidth=0.8, linestyle=(0, (1, 2)), zorder=1)
    if runs["ct125"].readout_series("fp16_wer")[1]:
        steps, values = runs["ct125"].readout_series("fp16_wer")
        worst_step = steps[max(range(len(values)), key=lambda index: values[index])]
        worst_value = max(values)
        ax_read.annotate(
            f"CT12.5 shadow readout\n{worst_value:.1f} at step {worst_step}",
            xy=(worst_step, worst_value),
            xytext=(960, 70),
            fontsize=7.0,
            color=theme.MUTED,
            arrowprops={"arrowstyle": "->", "color": theme.FAINT, "linewidth": 0.7},
        )
    ax_read.text(
        0.01,
        0.98,
        "offline, n=50 — not the official streaming subset",
        transform=ax_read.transAxes,
        va="top",
        fontsize=7.0,
        color=theme.MUTED,
    )

    # --- QEC auxiliary term -------------------------------------------------
    theme.style_axes(ax_qec, grid_axis="y")
    ax_qec.set_xlim(0, 2050)
    ax_qec.set_xticks([0, 500, 1000, 1500, 2000])
    steps, values = runs["qec"].series("qec")
    if steps:
        ax_qec.plot(steps, values, color=theme.RUN_COLORS["qec"], linewidth=1.3, marker="o", markersize=2.2)
        ax_qec.set_ylim(min(values) - 0.002, max(values) + 0.002)
        ax_qec.text(
            0.02,
            0.08,
            f"flat at ≈{statistics.mean(values):.3f}  (λ=0.5)\nnot evidence of learning",
            transform=ax_qec.transAxes,
            fontsize=7.2,
            color=theme.MUTED,
            va="bottom",
        )
    ax_qec.axvline(1600, color=theme.GATE, linewidth=0.9, linestyle=(0, (3, 2)), zorder=1)
    ax_qec.axvline(2000, color=theme.REGRESSION, linewidth=0.8, linestyle=(0, (1, 2)), zorder=1)
    ax_qec.set_ylabel("QEC auxiliary loss")
    ax_qec.set_xlabel("QAT step")
    ax_qec.set_title("Auxiliary: QEC term (QEC arm only)", loc="left", fontsize=9.5, fontweight="bold", pad=7)

    # --- notes panel --------------------------------------------------------
    ax_notes.axis("off")
    ax_notes.text(
        0.0,
        1.0,
        "Reading the panels\n\n"
        "Selected state: step 1600 for every arm.\n"
        "Step 2000: loss/gradient rise; never a promotion candidate.\n"
        "QEC term is flat; the arm is rejected — flatness is not success.\n"
        "CT12.5 and mixed summaries were reconstructed from the\n"
        "committed logs after the trainer was stopped in end-of-run ablation.\n"
        "Readout is the offline fp16 shadow at n=50, not official streaming.\n"
        "Official loop/RTF evidence is in 07_streaming_runtime.png.",
        transform=ax_notes.transAxes,
        va="top",
        ha="left",
        fontsize=7.7,
        color=theme.INK,
        linespacing=1.65,
    )

    handles = [
        Line2D([0], [0], color=theme.RUN_COLORS[key], lw=1.9, linestyle=theme.RUN_LINESTYLES[key],
               label=runs[key].label)
        for key in ("baseline", "qec", "ct25", "ct125", "mixed")
    ]
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.988, 0.97),
        ncol=3,
        frameon=False,
        fontsize=7.4,
        handlelength=2.0,
        columnspacing=1.1,
    )
    fig.text(0.012, 0.985, "Training stability across the current matrix", ha="left", va="top",
             fontsize=13, fontweight="bold", color=theme.INK)
    fig.text(
        0.012,
        0.945,
        "Committed records · centered rolling median (window 21) · selected checkpoint at step 1600 · "
        "raw per-step spikes remain in the logs",
        ha="left",
        va="top",
        fontsize=8.2,
        color=theme.MUTED,
    )
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.15, top=0.82, hspace=0.34, wspace=0.28)
    theme.figure_note(
        fig,
        "Sources: committed result JSONs for baseline/QEC/CT25 and the reconstructed run summaries plus "
        "committed logs for CT12.5/mixed. The baseline JSON also contains a longer 6000-step resume; "
        "only the common 0–2000 window is plotted. The rolling median is a display of the committed "
        "records, not a new measurement; raw per-step spikes remain in the logs.",
    )
    return fig, {
        "question": "F",
        "title": "Training stability",
        "data_sources": [
            "artifacts/stage1/stage1_*_n2400*.json",
            "artifacts/stage1/run_summary_cotrain12_step1600.json",
            "artifacts/stage1/run_summary_mixed_k_step1600.json",
            "artifacts/stage3/qat_cotrain12_b12.log",
            "artifacts/stage3/qat_mixed_k.log",
        ],
        "caveats": [
            "training-time readout is offline n=50, not streaming",
            "CT12.5/mixed final summaries are reconstructed",
            "rolling median is display-only",
        ],
    }
