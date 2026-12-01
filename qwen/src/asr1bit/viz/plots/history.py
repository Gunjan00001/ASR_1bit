"""Historical streaming recipe (0.6B) and the separate 1.7B baseline."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

from .. import data, theme


def fig_streaming_recipe_history(ds: data.Dataset) -> tuple[plt.Figure, dict]:
    points = [point for point in ds.streaming_history if point.split == "clean" and point.kind == "ternary"]
    binary = next((point for point in ds.streaming_history if point.kind == "binary"), None)
    best_other = next(
        (point for point in ds.streaming_history if point.split == "other" and point.model == "0.6B"),
        None,
    )
    baseline = ds.baseline

    # Top-to-bottom: the sequential 0.6B recipe, with the binary side readout
    # inserted at its actual aligned stage, then the current 1.7B baseline.
    # The 1.7B row is deliberately not connected.
    aligned_index = next(
        (index for index, point in enumerate(points) if point.stage.startswith("Aligned targets")),
        len(points) - 1,
    )
    rows: list[tuple[str, str, float | None, str]] = []
    for point in points[: aligned_index + 1]:
        rows.append((point.stage, "path", point.wer, point.artifact))
    rows.append(("Aligned + binary readout", "binary", binary.wer if binary else None,
                 binary.artifact if binary else ""))
    for point in points[aligned_index + 1 :]:
        rows.append((point.stage, "path", point.wer, point.artifact))
    rows.append(("1.7B b12 baseline (current control)", "current", baseline.clean.wer, baseline.clean.artifact))  # type: ignore[union-attr]
    # ``baseline.other`` is a second value on its own row; keep it separately.
    y_positions = list(range(len(rows)))[::-1]
    fig, ax = plt.subplots(figsize=(11.2, 6.6))
    theme.style_axes(ax, grid_axis="x")
    ax.set_xscale("log")
    ax.set_xlim(7, 1500)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xticks([10, 20, 50, 100, 200, 500, 1000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())

    # The sequential 0.6B ternary path: connect only these related stages.
    seq_y = [y for y, row in zip(y_positions, rows) if row[1] == "path"]
    seq_x = [row[2] for row in rows if row[1] == "path"]
    ax.plot(seq_x, seq_y, color=theme.CLEAN, linewidth=1.3, marker="o", markersize=4.5,
            markerfacecolor=theme.CLEAN, markeredgecolor="white", zorder=4)

    for y, (label, kind, value, artifact) in zip(y_positions, rows):
        if value is None:
            continue
        if kind == "path":
            theme.label_point(ax, value, y, f"{value:.2f}", dx=6, dy=0, fontsize=7.4, color=theme.INK)
        elif kind == "binary":
            ax.scatter(value, y, marker="D", s=55, facecolor="white", edgecolor=theme.OTHER,
                       linewidth=1.3, zorder=5)
            theme.label_point(ax, value, y, f"{value:.2f}  binary readout (not promoted)",
                              dx=6, dy=0, fontsize=7.3, color=theme.MUTED)
        elif kind == "current":
            # Clean and other are separate dots on the same baseline row.
            for split_y, split_value, color, split_label in (
                (y + 0.13, baseline.clean.wer, theme.CLEAN, "clean"),  # type: ignore[union-attr]
                (y - 0.13, baseline.other.wer, theme.OTHER, "other"),  # type: ignore[union-attr]
            ):
                ax.scatter(split_value, split_y, marker="s", s=62, color=color,
                           edgecolor=theme.INK, linewidth=1.1, zorder=5)
                theme.label_point(ax, split_value, split_y, f"{split_value:.2f} {split_label}",
                                  dx=6, dy=0, fontsize=7.4, color=theme.INK)

    labels = []
    for label, kind, _value, _artifact in rows:
        if kind == "current":
            labels.append("1.7B b12 baseline\n(current control)")
        else:
            labels.append(label)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=8.0, linespacing=1.2)
    for tick, row in zip(ax.get_yticklabels(), rows):
        tick.set_color(theme.BASELINE if row[1] == "current" else theme.INK)

    ax.set_xlabel("WER (%)  —  lower is better  (log scale)")
    theme.figure_title(
        fig,
        "Streaming recipe history: 0.6B path and the current 1.7B baseline",
        "Official prefix algorithm · 320 ms · greedy · 50-utt diagnostic. The 0.6B stages are a sequential "
        "recipe history; the 1.7B baseline is a different model and is not connected.",
        top=0.86,
    )
    if best_other is not None:
        ax.annotate(
            f"best 0.6B pair: {points[-1].wer:.2f} clean / {best_other.wer:.2f} other",
            xy=(points[-1].wer, y_positions[rows.index(next(row for row in rows if row[0] == points[-1].stage))]),
            xytext=(10, 20),
            textcoords="offset points",
            fontsize=7.2,
            color=theme.MUTED,
            arrowprops={"arrowstyle": "->", "color": theme.FAINT, "linewidth": 0.8},
        )
    theme.clean_legend(
        ax,
        handles=[
            Line2D([0], [0], color=theme.CLEAN, marker="o", lw=1.2, markersize=5,
                   label="0.6B ternary recipe (clean)"),
            Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
                   markeredgecolor=theme.OTHER, markersize=7, label="0.6B binary readout (clean)"),
            Line2D([0], [0], marker="s", color="none", markerfacecolor=theme.BASELINE,
                   markeredgecolor="white", markersize=7, label="1.7B baseline (clean / other)"),
        ],
        loc="lower right",
    )
    fig.subplots_adjust(bottom=0.14)
    theme.figure_note(
        fig,
        "Every point is read from a committed streaming JSON. The 0.6B history is clean-only; its best pair "
        "is annotated with the committed other result. The binary readout is a different precision of the "
        "same aligned recipe and is not on the ternary path. The 160 ms and 1000 ms chunk ablations are "
        "omitted because they are different protocols. The 1.7B baseline is the current control, not a "
        "continuation of the 0.6B curve.",
    )
    return fig, {
        "question": "history",
        "title": "Streaming recipe history",
        "data_sources": [point.artifact for point in ds.streaming_history] + [baseline.clean.artifact],  # type: ignore[union-attr]
        "caveats": [
            "0.6B and 1.7B are different models",
            "0.6B history is clean-only; best other annotated",
            "binary readout is not the ternary path",
        ],
    }
