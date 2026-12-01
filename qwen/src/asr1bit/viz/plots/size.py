"""Research question B: serialized checkpoint size versus WER."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

from .. import data, theme

_MARKERS = {
    "baseline": "s",
    "qec": "o",
    "ct25": "^",
    "ct125": "D",
    "mixed": "X",
}


def _cluster_labels(ax, points, *, y_start: float, step: float, x_text: float) -> None:
    """Leader-line label column for points that share a packed size.

    Four candidates all measure 2.232 GB; jittering them would misrepresent
    the measurement.  Instead the markers stay on their exact x/y and the
    labels are stacked in the empty space to the right with thin leaders.
    """
    for index, (experiment, x, y) in enumerate(points):
        label_y = y_start - index * step
        ax.annotate(
            f"{experiment.label}  {theme.fmt_wer(y)}",
            xy=(x, y),
            xytext=(x_text, label_y),
            textcoords="data",
            ha="left",
            va="center",
            fontsize=7.4,
            color=theme.INK,
            arrowprops={
                "arrowstyle": "-",
                "color": theme.FAINT,
                "linewidth": 0.65,
                "shrinkA": 2,
                "shrinkB": 4,
                "connectionstyle": "arc3,rad=0.0",
            },
            zorder=7,
        )


def fig_accuracy_vs_size(ds: data.Dataset) -> tuple[plt.Figure, dict]:
    experiments = list(ds.experiments)
    ternary = [e for e in experiments if e.key != "mixed"]
    mixed = ds.by_key("mixed")
    fp16 = ds.fp16_reference

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.8), sharex=True)
    for ax, split in zip(axes, ("clean", "other")):
        theme.style_axes(ax, grid_axis="both")
        ax.set_xscale("log")
        ax.set_xlim(2.0, 5.6)
        ax.set_ylim(0, 40)
        ax.set_xticks([2.0, 2.2, 2.3, 2.5, 3.0, 4.0, 5.0])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:.1f}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("packed checkpoint size (GB, decimal; serialized weights + scales)")
        ax.set_ylabel("WER (%)  —  lower is better")
        ax.set_title("clean split" if split == "clean" else "other split",
                     loc="left", fontsize=9.5, fontweight="bold", pad=6)

        # All current ternary-family candidates share the same measured size.
        cluster = []
        for experiment in ternary:
            value = experiment.clean_wer if split == "clean" else experiment.other_wer
            if value is None or experiment.packed_gb is None:
                continue
            color = theme.BASELINE if experiment.is_baseline else theme.REGRESSION
            size = 95 if experiment.is_baseline else 58
            ax.scatter(
                experiment.packed_gb,
                value,
                marker=_MARKERS[experiment.key],
                s=size,
                color=color,
                edgecolor="white" if not experiment.is_baseline else theme.INK,
                linewidth=0.9 if not experiment.is_baseline else 1.3,
                zorder=5,
            )
            cluster.append((experiment, experiment.packed_gb, value))

        if cluster:
            # Stack labels above the points; the y ordering is preserved.
            top = max(point[2] for point in cluster)
            _cluster_labels(
                ax,
                sorted(cluster, key=lambda item: item[2], reverse=True),
                y_start=min(38.0, top + 4.0),
                step=1.35,
                x_text=2.55,
            )

        if split == "clean" and mixed.clean_wer is not None and mixed.packed_gb is not None:
            ax.scatter(
                mixed.packed_gb,
                mixed.clean_wer,
                marker=_MARKERS["mixed"],
                s=72,
                color=theme.REGRESSION,
                edgecolor="white",
                linewidth=0.8,
                zorder=5,
            )
            theme.label_point(
                ax,
                mixed.packed_gb,
                mixed.clean_wer,
                f"Mixed k-fp16  {theme.fmt_wer(mixed.clean_wer)}",
                dx=8,
                dy=0,
                fontsize=7.5,
                color=theme.INK,
            )
        elif split == "other":
            # No point, no zero: a shaded marker at the measured size plus an
            # explicit NOT RUN note.
            if mixed.packed_gb is not None:
                ax.axvline(mixed.packed_gb, color=theme.NOT_RUN, linewidth=1.0, linestyle=(0, (2, 2)), zorder=1)
                ax.text(
                    mixed.packed_gb + 0.02,
                    37.0,
                    "Mixed k-fp16\nother: NOT RUN",
                    fontsize=7.4,
                    color=theme.MUTED,
                    va="top",
                    ha="left",
                )

        # fp16 reference: measured size, different evaluation subset.
        ax.scatter(
            data.FP16_BASE_GB,
            fp16.clean_wer if split == "clean" else fp16.other_wer,
            marker="D",
            s=44,
            facecolor="white",
            edgecolor=theme.HISTORICAL,
            linewidth=1.1,
            zorder=5,
        )
        theme.label_point(
            ax,
            data.FP16_BASE_GB,
            fp16.clean_wer if split == "clean" else fp16.other_wer,
            f"fp16 1.7B  {theme.fmt_wer(fp16.clean_wer if split == 'clean' else fp16.other_wer)}",
            dx=-7,
            dy=9,
            ha="right",
            fontsize=7.3,
            color=theme.MUTED,
        )

        if split == "clean":
            family_size = ds.baseline.packed_gb
            family_clean = ds.baseline.clean_wer
            if family_size is not None and family_clean is not None:
                ax.annotate(
                    "ternary family: identical packed size",
                    xy=(family_size, family_clean),
                    xytext=(2.42, 10.8),
                    fontsize=7.2,
                    color=theme.MUTED,
                    arrowprops={"arrowstyle": "->", "color": theme.FAINT, "linewidth": 0.8},
                )
                ax.axvspan(family_size - 0.04, family_size + 0.04, color=theme.CLEAN, alpha=0.05, zorder=0)

    theme.figure_title(
        fig,
        "Accuracy versus packed checkpoint size",
        "Measured serialized size (not runtime memory) against the 50-utt diagnostic WER. "
        "The fp16 marker is the Stage-0 500-utt reference and is shown for scale only.",
        top=0.87,
    )
    fig.subplots_adjust(bottom=0.20)
    theme.clean_legend(
        axes[1],
        handles=[
            Line2D([0], [0], marker="s", color="none", markerfacecolor=theme.BASELINE,
                   markeredgecolor="white", markersize=8, label="baseline"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=theme.REGRESSION,
                   markeredgecolor="white", markersize=7, label="rejected candidate"),
            Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
                   markeredgecolor=theme.HISTORICAL, markersize=7, label="fp16 reference (500-utt)"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=theme.NOT_RUN,
                   markeredgecolor="white", markersize=7, label="not run"),
        ],
        loc="lower left",
    )
    theme.figure_note(
        fig,
        "Size is the measured packed serialization: ternary weights use 2-bit slots, non-quantized "
        "parameters remain bf16.  There is no packed inference runtime in this repository, so this is "
        "not inference memory, latency, throughput or a deployment claim.  The fp16 WER is from a "
        "different 500-utt subset and is not comparable to the 50-utt diagnostic.",
    )
    return fig, {
        "question": "B",
        "title": "Accuracy versus packed checkpoint size",
        "data_sources": [
            "docs/experiment_results.csv",
            *[e.packed_source for e in experiments if e.packed_source],
            ds.fp16_reference.source,
        ],
        "caveats": [
            "packed serialization only; no runtime measurement",
            "fp16 reference is a different 500-utt subset",
            "mixed other NOT RUN",
        ],
    }
