"""Research question H: the decision card and the remaining gate gap."""

from __future__ import annotations

import matplotlib.pyplot as plt

from .. import data, theme


def fig_research_decision(ds: data.Dataset) -> tuple[plt.Figure, dict]:
    baseline = ds.baseline
    best = data.best_candidates(ds)
    best_other = best["other"]
    gap_clean = baseline.clean.wer - data.GATE_CLEAN  # type: ignore[union-attr]
    gap_other = baseline.other.wer - data.GATE_OTHER  # type: ignore[union-attr]

    fig, (ax_gap, ax_card) = plt.subplots(
        1, 2, figsize=(11.6, 5.8), gridspec_kw={"width_ratios": [1.0, 1.15]}
    )
    theme.style_axes(ax_gap, grid_axis="x")
    ax_gap.set_xlim(0, 20)
    ax_gap.set_ylim(-0.7, 1.8)

    rows = [("clean", 1.0, baseline.clean.wer, data.GATE_CLEAN, gap_clean),  # type: ignore[union-attr]
            ("other", 0.0, baseline.other.wer, data.GATE_OTHER, gap_other)]  # type: ignore[union-attr]
    for label, y, baseline_wer, gate_wer, gap in rows:
        ax_gap.axhline(y, color=theme.GRID, linewidth=13, zorder=0)
        ax_gap.scatter(gate_wer, y, marker="|", s=210, color=theme.GATE, linewidth=1.8, zorder=4)
        ax_gap.scatter(
            baseline_wer,
            y,
            marker="s",
            s=95,
            color=theme.BASELINE,
            edgecolor="white",
            linewidth=1.2,
            zorder=5,
        )
        theme.label_point(
            ax_gap, gate_wer, y, f"gate {gate_wer:.2f}", dx=0, dy=15, ha="center", fontsize=7.3,
            color=theme.MUTED,
        )
        theme.label_point(
            ax_gap, baseline_wer, y, f"baseline {baseline_wer:.2f}", dx=-8, dy=15, ha="right",
            fontsize=7.4, color=theme.INK,
        )
        ax_gap.annotate(
            "",
            xy=(gate_wer, y - 0.18),
            xytext=(baseline_wer, y - 0.18),
            arrowprops={"arrowstyle": "<->", "color": theme.REGRESSION, "linewidth": 1.0},
            zorder=4,
        )
        ax_gap.text(
            (gate_wer + baseline_wer) / 2,
            y - 0.34,
            f"gap {gap:.2f} WER",
            ha="center",
            va="top",
            fontsize=7.4,
            color=theme.REGRESSION,
        )

    ax_gap.set_yticks([1.0, 0.0])
    ax_gap.set_yticklabels(["clean", "other"], fontsize=9)
    ax_gap.set_xlabel("WER (%)  —  lower is better")
    ax_gap.set_title("Baseline versus the acceptance gate", loc="left", fontsize=9.5,
                     fontweight="bold", pad=8)
    ax_gap.text(
        0.02,
        0.98,
        "The gap is the remaining distance, not a score.",
        transform=ax_gap.transAxes,
        va="top",
        fontsize=7.3,
        color=theme.MUTED,
    )

    # --- decision card -----------------------------------------------------
    ax_card.axis("off")
    # Keep the text coordinates bounded.  Without explicit limits, the row
    # separators autoscale the axes to their y values and the text above them
    # lands outside the axes, producing a gigantic tight bounding box.
    ax_card.set_xlim(0, 1)
    ax_card.set_ylim(0, 1)
    ax_card.text(0.0, 1.0, "Current research decision", fontsize=9.5, fontweight="bold", va="top")
    ax_card.text(0.0, 0.93, "Promotion status", fontsize=8.2, color=theme.MUTED, va="top")
    ax_card.text(0.0, 0.86, "NONE", fontsize=25, fontweight="bold", color=theme.REGRESSION, va="top")
    ax_card.text(0.0, 0.75, "No candidate improves both splits.", fontsize=8.8, color=theme.INK, va="top")

    card_rows = [
        (
            "Best clean · current matrix",
            f"Baseline  {baseline.clean.wer:.2f}",  # type: ignore[union-attr]
            "every candidate is worse on clean",
            theme.BASELINE,
        ),
        (
            "Best other · current matrix",
            f"{best_other.label if best_other else '—'}  {best_other.other.wer:.2f}" if best_other else "—",
            (
                f"clean {best_other.clean.wer:.2f} — fails clean; single-split only"
                if best_other and best_other.clean
                else "no verified other result"
            ),
            theme.REGRESSION,
        ),
        (
            "Best jointly acceptable",
            "None",
            "the both-splits criterion is not met",
            theme.REGRESSION,
        ),
        (
            "Mixed k-fp16 other",
            "NOT RUN",
            "excluded from the joint decision",
            theme.MUTED,
        ),
        (
            "Original target",
            f"≤{data.GATE_CLEAN:.2f} / ≤{data.GATE_OTHER:.2f}",
            "fp16 anchors 2.24 / 4.61 + X = 1.5",
            theme.MUTED,
        ),
        (
            "Remaining gap from baseline",
            f"{gap_clean:.2f} / {gap_other:.2f}",
            "clean / other WER points",
            theme.REGRESSION,
        ),
    ]
    y = 0.66
    for label, value, note, color in card_rows:
        ax_card.text(0.0, y, label, fontsize=7.8, color=theme.MUTED, va="top")
        ax_card.text(0.44, y, value, fontsize=8.8, color=color, fontweight="bold", va="top")
        ax_card.text(0.0, y - 0.042, note, fontsize=7.3, color=theme.INK, va="top")
        ax_card.plot([0.0, 1.0], [y - 0.072, y - 0.072], transform=ax_card.transAxes,
                     color=theme.GRID, linewidth=0.6, clip_on=False)
        y -= 0.11

    ax_card.text(
        0.0,
        0.0,
        "Historical single-split records outside this matrix (b16 clean, b13 other) were never promoted; "
        "see docs/visualization_audit.md.",
        fontsize=6.8,
        color=theme.MUTED,
        va="bottom",
    )

    theme.figure_title(
        fig,
        "Research decision: no promotion",
        "The baseline remains the best joint result in the current matrix. Best-other is a single-split "
        "record and does not satisfy the clean criterion; the mixed other split is NOT RUN.",
        top=0.84,
    )
    fig.subplots_adjust(bottom=0.24)
    theme.figure_note(
        fig,
        "Gate = the fp16 1.7B 500-utt streaming anchors (2.24 clean / 4.61 other) plus X = 1.5. "
        "All baseline/candidate numbers are the 50-utt diagnostic subset, not full LibriSpeech. "
        "The best-other label is not an overall winner. Older single-split records (b16 clean, b13 other) "
        "are outside the current controlled matrix and were not promoted; state-distill F "
        "(14.62/18.18 at 50 utt) failed the 100-utt other confirmation (20.05 vs 19.99) and is "
        "documented in the audit but is not part of this matrix.",
    )
    return fig, {
        "question": "H",
        "title": "Research decision summary",
        "data_sources": ["docs/experiment_results.csv", "docs/experiment_results_stage1.csv"],
        "caveats": [
            "no candidate promoted",
            "best-other is single-split",
            "mixed other NOT RUN",
            "50-utt diagnostic, not full LibriSpeech",
        ],
    }
