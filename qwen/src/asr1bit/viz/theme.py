"""Shared visual language for every figure under ``docs/figures``.

The palette is deliberately small and semantic:

* neutral dark = baseline / control
* blue / orange = clean / other split
* vermillion = regression or a rejected candidate
* green = a verified improvement (never used for a rejected candidate)
* light gray = not run / no measurement

Keeping these meanings fixed across figures is more useful than giving every
experiment its own colour.  The module also centralises figure sizes, fonts,
grid treatment and the save path so a change in one place updates every figure.
"""

from __future__ import annotations

import textwrap
from collections.abc import Iterable, Sequence
from pathlib import Path

import matplotlib as mpl

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
INK = "#1F1F1F"
MUTED = "#666666"
FAINT = "#8C8C8C"
GRID = "#E4E4E4"
PANEL_BG = "#F7F7F7"

BASELINE = "#2B2B2B"          # control / reference
CLEAN = "#0072B2"             # test-clean series (Okabe-Ito blue)
OTHER = "#E69F00"             # test-other series (Okabe-Ito orange)
REGRESSION = "#D55E00"        # worse than baseline / rejected
IMPROVEMENT = "#009E73"       # better than baseline (verified split only)
NOT_RUN = "#BDBDBD"           # no measurement; never draw it at zero
HISTORICAL = "#8C8C8C"        # retired / context-only record
GATE = "#4D4D4D"              # acceptance threshold
HIGHLIGHT = "#F3F3F3"

# Identities for the current experiment matrix.  These are used for training
# curves and point markers; status is still encoded separately with the
# semantic colours above.
RUN_COLORS = {
    "baseline": "#2B2B2B",
    "qec": "#CC79A7",
    "ct25": "#8C6D31",
    "ct125": "#56B4E9",
    "mixed": "#D55E00",
}
RUN_LINESTYLES = {
    "baseline": "-",
    "qec": "--",
    "ct25": "-.",
    "ct125": "-",
    "mixed": "-",
}

STATUS_COLORS = {
    "CONTROL": BASELINE,
    "REJECTED": REGRESSION,
    "NOT_RUN": NOT_RUN,
    "COMPLETED": MUTED,
}


# ---------------------------------------------------------------------------
# Typography and layout
# ---------------------------------------------------------------------------
BASE_RC = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#777777",
    "axes.linewidth": 0.7,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def apply_theme() -> None:
    """Apply the shared rcParams.  Safe to call repeatedly."""
    mpl.rcParams.update(BASE_RC)


def style_axes(
    ax,
    *,
    grid_axis: str | None = "y",
    zero_line: str | None = None,
    hide_top_right: bool = True,
) -> None:
    """Apply the common axis treatment (white ground, faint grid, no box)."""
    if hide_top_right:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7)
    else:
        ax.grid(False)
    if zero_line == "x":
        ax.axvline(0.0, color=INK, linewidth=0.9, zorder=1)
    elif zero_line == "y":
        ax.axhline(0.0, color=INK, linewidth=0.9, zorder=1)
    ax.tick_params(length=3, width=0.7, colors=INK)


def figure_title(fig, title: str, subtitle: str | None = None, *, top: float = 0.90) -> None:
    """Left-aligned title block with a smaller explanatory subtitle."""
    fig.text(0.012, 0.985, title, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    if subtitle:
        fig.text(
            0.012,
            0.945,
            subtitle,
            ha="left",
            va="top",
            fontsize=8.5,
            color=MUTED,
            linespacing=1.35,
        )
    fig.subplots_adjust(top=top)


def figure_note(fig, text: str, *, y: float = 0.012) -> None:
    """Small source/caveat note at the bottom of a figure."""
    fig.text(
        0.012,
        y,
        textwrap.fill(text, 165),
        ha="left",
        va="bottom",
        fontsize=7.2,
        color=MUTED,
        linespacing=1.35,
    )


def panel_title(ax, letter: str, title: str) -> None:
    """Consistent small-caps panel heading."""
    ax.set_title(f"{letter}   {title}", loc="left", fontsize=9.5, fontweight="bold", pad=7)


def label_point(
    ax,
    x: float,
    y: float,
    text: str,
    *,
    dx: float = 6,
    dy: float = 0,
    ha: str = "left",
    va: str = "center",
    color: str = INK,
    fontsize: float = 7.8,
    **kwargs,
) -> None:
    """Direct annotation placed in offset points, never over the marker."""
    ax.annotate(
        text,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha,
        va=va,
        fontsize=fontsize,
        color=color,
        clip_on=False,
        **kwargs,
    )


def value_label(
    ax,
    x: float,
    y: float,
    text: str,
    *,
    dx: float = 0,
    dy: float = 3,
    ha: str = "center",
    va: str = "bottom",
    color: str = INK,
    fontsize: float = 7.5,
) -> None:
    """Convenience wrapper for bar/value labels."""
    ax.annotate(
        text,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha,
        va=va,
        fontsize=fontsize,
        color=color,
        clip_on=False,
    )


def save_figure(
    fig,
    stem: str,
    out_dir: Path,
    *,
    dpi: int = 220,
    formats: Sequence[str] = ("png",),
) -> list[Path]:
    """Save a figure under ``out_dir`` and close it.

    ``bbox_inches='tight'`` is inherited from the theme; the explicit
    facecolor prevents transparent/black exports in some viewers.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for fmt in formats:
        path = out_dir / f"{stem}.{fmt}"
        fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.08)
        paths.append(path)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return paths


def fmt_wer(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "NOT RUN"
    return f"{value:.{digits}f}"


def fmt_delta(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "NOT RUN"
    return f"{value:+.{digits}f}"


def fmt_gb(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f} GB"


def fmt_bits(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def clean_legend(ax, **kwargs):
    """Legend with the shared typography and no frame.

    ``ax`` may be an Axes or a Figure.  Callers may override ``fontsize`` or
    ``frameon`` without triggering a duplicate keyword.
    """
    kwargs.setdefault("frameon", False)
    kwargs.setdefault("fontsize", 8)
    kwargs.setdefault("handlelength", 1.6)
    legend = ax.legend(**kwargs)
    for text in legend.get_texts():
        text.set_color(INK)
    return legend


def truncate(text: str, width: int) -> str:
    return textwrap.shorten(text, width=width, placeholder="…")


def ordered_unique(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out
