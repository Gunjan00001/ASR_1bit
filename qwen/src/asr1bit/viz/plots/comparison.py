"""Research questions A, C and D: comparison, split trade-off, change."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .. import data, theme


def _row_label(experiment: data.Experiment) -> str:
    status = "control" if experiment.status == "CONTROL" else "rejected"
    return f"{experiment.label}\n{status}"


def fig_experiment_comparison(ds: data.Dataset) -> tuple[plt.Figure, dict]:
    """A. Baseline and every evaluated candidate, clean and other separately."""
    experiments = list(ds.experiments)
    y_positions = list(range(len(experiments)))[::-1]
    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    theme.style_axes(ax, grid_axis="x")
    ax.set_xlim(0, 40)
    ax.set_ylim(-0.6, len(experiments) - 0.4)

    baseline = ds.baseline
    baseline_y = y_positions[experiments.index(baseline)]
    ax.axhspan(baseline_y - 0.48, baseline_y + 0.48, color=theme.HIGHLIGHT, zorder=0)

    for experiment, y in zip(experiments, y_positions):
        if experiment.clean is not None:
            ax.scatter(
                experiment.clean.wer,
                y + 0.17,
                s=58 if experiment.is_baseline else 42,
                color=theme.CLEAN,
                edgecolor=theme.INK if experiment.is_baseline else "white",
                linewidth=1.4 if experiment.is_baseline else 0.8,
                zorder=4,
            )
            theme.label_point(
                ax,
                experiment.clean.wer,
                y + 0.17,
                theme.fmt_wer(experiment.clean.wer),
                dx=0,
                dy=8,
                ha="center",
                va="bottom",
                color=theme.INK,
                fontsize=7.4,
            )
        if experiment.other is not None:
            ax.scatter(
                experiment.other.wer,
                y - 0.17,
                s=58 if experiment.is_baseline else 42,
                color=theme.OTHER,
                edgecolor=theme.INK if experiment.is_baseline else "white",
                linewidth=1.4 if experiment.is_baseline else 0.8,
                zorder=4,
            )
            theme.label_point(
                ax,
                experiment.other.wer,
                y - 0.17,
                theme.fmt_wer(experiment.other.wer),
                dx=0,
                dy=-8,
                ha="center",
                va="top",
                color=theme.INK,
                fontsize=7.4,
            )
        else:
            # Do not drop a NOT_RUN split at zero.  A shaded band plus an
            # explicit label keeps the row honest.
            ax.axhspan(y - 0.32, y - 0.02, xmin=0.0, xmax=1.0, color=theme.NOT_RUN, alpha=0.18, zorder=0)
            ax.text(
                20.0,
                y - 0.17,
                "other split: NOT RUN",
                ha="center",
                va="center",
                fontsize=7.5,
                color=theme.MUTED,
                style="italic",
            )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([_row_label(experiment) for experiment in experiments], fontsize=8.2, linespacing=1.25)
    for tick, experiment in zip(ax.get_yticklabels(), experiments):
        tick.set_color(theme.INK if experiment.is_baseline else theme.REGRESSION)

    ax.set_xlabel("WER (%)  —  lower is better")
    theme.figure_title(
        fig,
        "Every candidate is worse than the baseline on at least one split",
        "Official Qwen3-ASR prefix algorithm · 320 ms chunks · greedy · 50-utt diagnostic subset (seed 0) · not full LibriSpeech",
    )
    fig.subplots_adjust(bottom=0.17)
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=theme.CLEAN, markeredgecolor="white",
               markersize=7, label="clean WER"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=theme.OTHER, markeredgecolor="white",
               markersize=7, label="other WER"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=theme.NOT_RUN, markeredgecolor="white",
               markersize=7, label="not run (no value)"),
    ]
    theme.clean_legend(ax, handles=legend_handles, loc="upper right", ncol=1)
    theme.figure_note(
        fig,
        "Values read from docs/experiment_results.csv and verified against each evaluation JSON. "
        "The mixed k-fp16 other split was not run after the clean collapse; it is not a zero. "
        f"Gate: clean ≤{data.GATE_CLEAN:.2f} / other ≤{data.GATE_OTHER:.2f} "
        "(see 08_research_decision.png). "
        "Only the 50-utt diagnostic is plotted; the 100-utt baseline rows are a different subset.",
    )
    return fig, {
        "question": "A",
        "title": "Baseline versus each evaluated candidate",
        "data_sources": [
            "docs/experiment_results.csv",
            *[
                artifact
                for experiment in experiments
                for artifact in (
                    experiment.clean.artifact if experiment.clean else None,
                    experiment.other.artifact if experiment.other else None,
                )
                if artifact
            ],
        ],
        "caveats": [
            "50-utt diagnostic subset, not full LibriSpeech",
            "mixed k-fp16 other = NOT RUN (not zero)",
        ],
    }


def fig_split_tradeoff(ds: data.Dataset) -> tuple[plt.Figure, dict]:
    """C. Clean versus other: arrows make one-split regressions obvious."""
    baseline = ds.baseline
    candidates = [e for e in ds.experiments if not e.is_baseline]
    fig, (ax, ax_table) = plt.subplots(
        1, 2, figsize=(11.8, 6.6), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )
    theme.style_axes(ax, grid_axis="both")
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 24)

    # Acceptance gate: a neutral target box, not a green "success" mark.
    gate = Rectangle(
        (0, 0),
        data.GATE_CLEAN,
        data.GATE_OTHER,
        facecolor=theme.CLEAN,
        alpha=0.07,
        edgecolor=theme.GATE,
        linewidth=1.0,
        linestyle=(0, (3, 2)),
        zorder=1,
    )
    ax.add_patch(gate)
    ax.text(
        data.GATE_CLEAN + 0.35,
        data.GATE_OTHER + 0.55,
        f"acceptance gate\n≤{data.GATE_CLEAN:.2f} clean / ≤{data.GATE_OTHER:.2f} other",
        fontsize=7.3,
        color=theme.MUTED,
        va="bottom",
    )

    # Quadrant guidance, deliberately faint so the data stays primary.
    ax.text(0.4, 23.3, "other better\nclean worse", ha="left", va="top", fontsize=7.3, color=theme.FAINT)
    ax.text(0.4, 0.6, "better on both", ha="left", va="bottom", fontsize=7.3, color=theme.FAINT)

    baseline_color = theme.BASELINE
    ax.scatter(
        baseline.clean.wer,
        baseline.other.wer,
        s=120,
        marker="s",
        color=baseline_color,
        edgecolor="white",
        linewidth=1.2,
        zorder=6,
    )
    theme.label_point(
        ax,
        baseline.clean.wer,
        baseline.other.wer,
        f"Baseline\n{theme.fmt_wer(baseline.clean.wer)} / {theme.fmt_wer(baseline.other.wer)}",
        dx=-9,
        dy=10,
        ha="right",
        fontsize=7.4,
        color=theme.INK,
    )

    for experiment in candidates:
        if not experiment.has_both:
            continue
        x = experiment.clean.wer
        y = experiment.other.wer
        ax.annotate(
            "",
            xy=(x, y),
            xytext=(baseline.clean.wer, baseline.other.wer),
            arrowprops={
                "arrowstyle": "->",
                "color": theme.REGRESSION,
                "linewidth": 1.1,
                "shrinkA": 6,
                "shrinkB": 5,
                "alpha": 0.9,
            },
            zorder=3,
        )
        ax.scatter(x, y, s=58, color=theme.REGRESSION, edgecolor="white", linewidth=0.8, zorder=5)
        # Numbers map to the ledger; the cluster is too tight for inline text.
        number = {"qec": "1", "ct25": "2", "ct125": "3"}.get(experiment.key, "?")
        ax.text(x, y, number, ha="center", va="center", fontsize=7.0, fontweight="bold",
                color="white", zorder=6)

    mixed = next((e for e in candidates if e.key == "mixed"), None)
    if mixed is not None:
        ax.text(
            0.98,
            0.96,
            f"Mixed k-fp16: clean {theme.fmt_wer(mixed.clean_wer)}, other NOT RUN\n"
            "(off-scale; not plotted as a point)",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.4,
            color=theme.REGRESSION,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": theme.NOT_RUN, "linewidth": 0.8},
        )

    ax.set_xlabel("clean WER (%)  —  lower is better  →")
    ax.set_ylabel("other WER (%)  —  lower is better  →")
    theme.figure_title(
        fig,
        "No candidate moves toward the gate on both splits",
        "Arrows start at the baseline; numbered points map to the ledger. Δ = candidate − baseline. "
        "Every candidate is a rejection, not a promotion. 50-utt diagnostic subset.",
    )
    fig.subplots_adjust(bottom=0.12)
    theme.clean_legend(
        ax,
        handles=[
            Line2D([0], [0], marker="s", color="none", markerfacecolor=theme.BASELINE, markeredgecolor="white",
                   markersize=8, label="baseline"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=theme.REGRESSION, markeredgecolor="white",
                   markersize=7, label="rejected candidate"),
        ],
        loc="lower right",
    )
    gap_clean = baseline.clean.wer - data.GATE_CLEAN  # type: ignore[union-attr]
    gap_other = baseline.other.wer - data.GATE_OTHER  # type: ignore[union-attr]
    ax.annotate(
        f"remaining gap\n≥{gap_clean:.1f} clean / ≥{gap_other:.1f} other",
        xy=(data.GATE_CLEAN, data.GATE_OTHER),
        xytext=(7.0, 1.2),
        fontsize=7.3,
        color=theme.MUTED,
        arrowprops={"arrowstyle": "->", "color": theme.MUTED, "linewidth": 0.8},
    )
    # --- candidate ledger --------------------------------------------------
    ax_table.axis("off")
    ax_table.set_xlim(0, 1)
    ax_table.set_ylim(0, 1)
    ax_table.text(0.0, 1.0, "Candidate ledger", fontsize=9.5, fontweight="bold", va="top")
    ax_table.text(0.0, 0.92, "Δ = candidate − baseline (points)", fontsize=7.2, color=theme.MUTED, va="top")
    columns = [0.0, 0.38, 0.54, 0.69, 0.84]
    for x, header in zip(columns, ("candidate", "clean", "other", "Δ clean", "Δ other")):
        ax_table.text(x, 0.82, header, fontsize=7.0, color=theme.MUTED, va="top")
    ax_table.plot([0.0, 1.0], [0.79, 0.79], transform=ax_table.transAxes, color=theme.GRID, linewidth=0.7)

    ledger = [
        ("Baseline", ds.baseline, theme.BASELINE),
        ("1  QEC", ds.by_key("qec"), theme.REGRESSION),
        ("2  Co-training 25%", ds.by_key("ct25"), theme.REGRESSION),
        ("3  Co-training 12.5%", ds.by_key("ct125"), theme.REGRESSION),
        ("Mixed k-fp16", ds.by_key("mixed"), theme.REGRESSION),
    ]
    y = 0.73
    for name, experiment, color in ledger:
        ax_table.text(0.0, y, name, fontsize=7.3, color=color, va="center")
        if experiment.clean is not None:
            ax_table.text(0.38, y, f"{experiment.clean.wer:.2f}", fontsize=7.3, color=theme.INK, va="center")
            delta_clean = experiment.clean.wer - ds.baseline.clean.wer  # type: ignore[union-attr]
            ax_table.text(
                0.69,
                y,
                f"{delta_clean:+.2f}" if not experiment.is_baseline else "—",
                fontsize=7.3,
                color=theme.REGRESSION if delta_clean > 0 and not experiment.is_baseline else theme.INK,
                va="center",
            )
        else:
            ax_table.text(0.38, y, "—", fontsize=7.3, color=theme.MUTED, va="center")
            ax_table.text(0.69, y, "—", fontsize=7.3, color=theme.MUTED, va="center")
        if experiment.other is not None:
            ax_table.text(0.54, y, f"{experiment.other.wer:.2f}", fontsize=7.3, color=theme.INK, va="center")
            delta_other = experiment.other.wer - ds.baseline.other.wer  # type: ignore[union-attr]
            ax_table.text(
                0.84,
                y,
                f"{delta_other:+.2f}" if not experiment.is_baseline else "—",
                fontsize=7.3,
                color=theme.IMPROVEMENT if delta_other < 0 else theme.REGRESSION,
                va="center",
            )
        else:
            ax_table.text(0.54, y, "NOT RUN", fontsize=7.0, color=theme.MUTED, va="center")
            ax_table.text(0.84, y, "NOT RUN", fontsize=7.0, color=theme.MUTED, va="center")
        ax_table.plot([0.0, 1.0], [y - 0.045, y - 0.045], transform=ax_table.transAxes,
                      color=theme.GRID, linewidth=0.5)
        y -= 0.105

    ax_table.text(
        0.0,
        0.05,
        "All candidates are rejected. Green Δ marks a verified single-split\n"
        "improvement, never a joint win. Mixed other is NOT RUN.",
        fontsize=6.9,
        color=theme.MUTED,
        va="bottom",
        linespacing=1.4,
    )
    theme.figure_note(
        fig,
        "Δ is not averaged into a score: clean and other are separate acceptance criteria. "
        "CT25 and CT12.5 improve other but regress clean; QEC regresses both. "
        "The mixed other split is NOT RUN and is excluded from the joint decision.",
    )
    return fig, {
        "question": "C",
        "title": "Clean versus other trade-off",
        "data_sources": [
            "docs/experiment_results.csv",
            *[
                artifact
                for experiment in [baseline, *candidates]
                for artifact in (
                    experiment.clean.artifact if experiment.clean else None,
                    experiment.other.artifact if experiment.other else None,
                )
                if artifact
            ],
        ],
        "caveats": ["no averaging of splits", "mixed other NOT RUN"],
    }


def fig_delta_vs_baseline(ds: data.Dataset) -> tuple[plt.Figure, dict]:
    """D. Signed change relative to baseline, with the outlier separated."""
    deltas = data.delta_vs_baseline(ds)
    ordered = [key for key in ("qec", "ct25", "ct125") if key in deltas]
    mixed = deltas.get("mixed", {"clean": None, "other": None})
    fig, (ax_main, ax_out) = plt.subplots(
        1, 2, figsize=(10.6, 5.5), gridspec_kw={"width_ratios": [1.9, 1.0]}
    )
    for ax in (ax_main, ax_out):
        theme.style_axes(ax, grid_axis="y", zero_line="y")

    # --- main panel: candidates that fit within ±3 WER ---
    x = list(range(len(ordered)))
    width = 0.34
    clean_values = [deltas[key]["clean"] for key in ordered]
    other_values = [deltas[key]["other"] for key in ordered]
    clean_colors = [
        theme.REGRESSION if value is None or value > 0 else theme.IMPROVEMENT for value in clean_values
    ]
    other_colors = [
        theme.REGRESSION if value is None or value > 0 else theme.IMPROVEMENT for value in other_values
    ]
    clean_bars = ax_main.bar(
        [i - width / 2 for i in x],
        [value if value is not None else 0 for value in clean_values],
        width,
        color=clean_colors,
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
    )
    other_bars = ax_main.bar(
        [i + width / 2 for i in x],
        [value if value is not None else 0 for value in other_values],
        width,
        color=other_colors,
        edgecolor="white",
        linewidth=0.5,
        hatch="///",
        zorder=3,
    )
    for bars, values in ((clean_bars, clean_values), (other_bars, other_values)):
        for bar, value in zip(bars, values):
            if value is None:
                continue
            y = bar.get_height()
            va = "bottom" if y >= 0 else "top"
            theme.value_label(
                ax_main,
                bar.get_x() + bar.get_width() / 2,
                y,
                theme.fmt_delta(value),
                dy=3 if y >= 0 else -3,
                va=va,
                fontsize=7.3,
                color=theme.INK,
            )
    ax_main.axhline(0, color=theme.INK, linewidth=0.9, zorder=2)
    ax_main.set_ylim(-3.0, 3.0)
    ax_main.set_xticks(x)
    ax_main.set_xticklabels(
        ["QEC\nλ=0.5", "Co-training 25%", "Co-training 12.5%"], fontsize=8.4
    )
    ax_main.set_ylabel("Δ WER (candidate − baseline, points)")
    ax_main.set_title("Candidates within ±3 WER", loc="left", fontsize=9.5, fontweight="bold")
    ax_main.text(
        0.02,
        0.95,
        "negative = better\nzero = unchanged",
        transform=ax_main.transAxes,
        va="top",
        fontsize=7.4,
        color=theme.MUTED,
    )

    # --- outlier panel: mixed clean, with the unrun other split shown as such ---
    ax_out.set_xlim(-0.6, 0.9)
    ax_out.set_ylim(0, 25)
    mixed_clean = mixed.get("clean")
    if mixed_clean is not None:
        bar = ax_out.bar(
            [0],
            [mixed_clean],
            width=0.45,
            color=theme.REGRESSION,
            zorder=3,
        )[0]
        theme.value_label(
            ax_out,
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            theme.fmt_delta(mixed_clean),
            dy=4,
            va="bottom",
            fontsize=8,
            color=theme.INK,
        )
    ax_out.axhline(0, color=theme.INK, linewidth=0.9, zorder=2)
    ax_out.set_xticks([0])
    ax_out.set_xticklabels(["Mixed k-fp16\nclean"], fontsize=8.4)
    ax_out.set_ylabel("Δ WER (points)")
    ax_out.set_title("Off-scale candidate", loc="left", fontsize=9.5, fontweight="bold")
    ax_out.text(
        0.04,
        0.92,
        "other: NOT RUN\nno zero is implied",
        transform=ax_out.transAxes,
        va="top",
        fontsize=7.6,
        color=theme.MUTED,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": theme.NOT_RUN, "linewidth": 0.8},
    )

    fig.text(
        0.012,
        0.93,
        "Change relative to the baseline",
        ha="left",
        va="top",
        fontsize=12.5,
        fontweight="bold",
        color=theme.INK,
    )
    fig.text(
        0.012,
        0.895,
        "Δ WER = candidate − baseline. Negative bars are improvements; green is used only for a "
        "verified split improvement and the hatch marks a single-split result, not a promotion.",
        ha="left",
        va="top",
        fontsize=8.3,
        color=theme.MUTED,
    )
    fig.subplots_adjust(top=0.83, bottom=0.22)
    fig.legend(
        handles=[
            Line2D([0], [0], color=theme.REGRESSION, lw=7, label="regression (worse)"),
            Line2D([0], [0], color=theme.IMPROVEMENT, lw=7, label="improvement (single split, hatched)"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.012, 0.065),
        frameon=False,
        fontsize=8,
    )
    theme.figure_note(
        fig,
        "Baseline = 0 on both panels. Mixed k-fp16 other was not run after the clean collapse; it is "
        "not a zero change and cannot contribute to a joint decision. Values from the validated CSV/JSON records.",
        y=0.012,
    )
    return fig, {
        "question": "D",
        "title": "Change relative to baseline",
        "data_sources": ["docs/experiment_results.csv"],
        "caveats": ["mixed other NOT RUN; not zero", "green = verified split improvement only"],
    }
