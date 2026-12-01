"""Research question G: loop truncations and decode RTF."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .. import data, theme


def _row_color(experiment: data.Experiment) -> str:
    return theme.INK if experiment.is_baseline else theme.REGRESSION


def _draw_panel(
    ax,
    ds: data.Dataset,
    *,
    field: str,
    xlim: float,
    xlabel: str,
    title: str,
    fmt: str,
    hatch: bool = False,
) -> None:
    experiments = list(ds.experiments)
    y_positions = list(range(len(experiments)))[::-1]
    theme.style_axes(ax, grid_axis="x")
    ax.set_xlim(0, xlim)
    ax.set_ylim(-0.6, len(experiments) - 0.4)
    baseline_y = y_positions[experiments.index(ds.baseline)]
    ax.axhspan(baseline_y - 0.48, baseline_y + 0.48, color=theme.HIGHLIGHT, zorder=0)

    for experiment, y in zip(experiments, y_positions):
        clean = getattr(experiment.clean, field) if experiment.clean is not None else None
        other = getattr(experiment.other, field) if experiment.other is not None else None
        for value, offset, color, label in (
            (clean, 0.17, theme.CLEAN, "clean"),
            (other, -0.17, theme.OTHER, "other"),
        ):
            if value is None:
                continue
            ax.barh(
                y + offset,
                value,
                height=0.30,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                hatch="////" if hatch else None,
                zorder=3,
            )
            ax.text(
                value + xlim * 0.012,
                y + offset,
                fmt.format(value),
                va="center",
                ha="left",
                fontsize=7.3,
                color=theme.INK,
            )
        if experiment.other is None:
            # A missing evaluation is not a zero bar.
            ax.axhspan(y - 0.32, y - 0.02, xmin=0, xmax=1, color=theme.NOT_RUN, alpha=0.18, zorder=0)
            ax.text(
                xlim * 0.5,
                y - 0.17,
                "other: NOT RUN",
                ha="center",
                va="center",
                fontsize=7.2,
                color=theme.MUTED,
                style="italic",
            )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([experiment.label for experiment in experiments], fontsize=8.0)
    for tick, experiment in zip(ax.get_yticklabels(), experiments):
        tick.set_color(_row_color(experiment))
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold", pad=7)
    ax.axvline(0, color=theme.INK, linewidth=0.8, zorder=2)


def fig_streaming_runtime(ds: data.Dataset) -> tuple[plt.Figure, dict]:
    fig, (ax_loops, ax_rtf) = plt.subplots(
        1, 2, figsize=(11.6, 5.5), sharey=True, gridspec_kw={"width_ratios": [1.0, 1.0]}
    )
    _draw_panel(
        ax_loops,
        ds,
        field="loops",
        xlim=6,
        xlabel="loop truncations (count)  —  lower is better",
        title="Streaming loop truncations",
        fmt="{:.0f}",
    )
    _draw_panel(
        ax_rtf,
        ds,
        field="rtf",
        xlim=26,
        xlabel="decode RTF  —  lower is better  (contention-dependent)",
        title="Decode throughput proxy",
        fmt="{:.2f}",
        hatch=True,
    )
    ax_rtf.tick_params(labelleft=False)

    theme.figure_title(
        fig,
        "Runtime and streaming behavior",
        "Same official prefix protocol (320 ms, greedy, 32 tokens/chunk). Loop counts are directly "
        "comparable; RTF was measured on a shared cluster at different load and is not a controlled "
        "speed benchmark.",
        top=0.85,
    )
    fig.subplots_adjust(bottom=0.20)
    theme.clean_legend(
        ax_loops,
        handles=[
            Line2D([0], [0], color=theme.CLEAN, lw=7, label="clean"),
            Line2D([0], [0], color=theme.OTHER, lw=7, label="other"),
            Line2D([0], [0], color=theme.NOT_RUN, lw=7, label="not run (no bar)"),
        ],
        loc="upper right",
        ncol=1,
        fontsize=7.5,
    )
    theme.figure_note(
        fig,
        "Loop counts are the LSP margin-3 / loop-truncation counts stored in each eval JSON. RTF is "
        "decode seconds per audio second from the same records; hatched RTF bars are descriptive only "
        "and were measured under different shared-cluster contention. No memory, latency distribution "
        "or deployment benchmark was measured.",
    )
    return fig, {
        "question": "G",
        "title": "Runtime and streaming behavior",
        "data_sources": [
            "docs/experiment_results.csv",
            *[
                artifact
                for experiment in ds.experiments
                for artifact in (
                    experiment.clean.artifact if experiment.clean else None,
                    experiment.other.artifact if experiment.other else None,
                )
                if artifact
            ],
        ],
        "caveats": [
            "RTF is contention-dependent, not controlled",
            "mixed other NOT RUN",
            "no memory/latency-distribution measurement",
        ],
    }
