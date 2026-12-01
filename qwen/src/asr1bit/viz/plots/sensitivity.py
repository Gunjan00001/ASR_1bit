"""Layer/component sensitivity: task impact versus parameter and reconstruction share."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .. import data, theme

_COMPONENT_LABELS = {
    "k": "k_proj",
    "ffn_in": "FFN in",
    "o": "o_proj",
    "v": "v_proj",
    "ffn_out": "FFN out",
    "q": "q_proj",
}
_COMPONENT_COLORS = {
    "k": theme.CLEAN,
    "ffn_in": theme.HISTORICAL,
    "o": "#56B4E9",
    "v": theme.OTHER,
    "ffn_out": "#CC79A7",
    "q": theme.NOT_RUN,
}


def fig_layer_sensitivity(ds: data.Dataset) -> tuple[plt.Figure, dict]:
    components = sorted(ds.sensitivity_components, key=lambda component: component.task_impact_share, reverse=True)
    fig, (ax_comp, ax_layers) = plt.subplots(
        1, 2, figsize=(12.4, 6.6), gridspec_kw={"width_ratios": [1.2, 1.0]}
    )
    for ax in (ax_comp, ax_layers):
        theme.style_axes(ax, grid_axis="x")

    # --- component-level shares -------------------------------------------
    y = list(range(len(components)))[::-1]
    shares = [component.task_impact_share for component in components]
    ax_comp.barh(y, shares, height=0.56, color=theme.CLEAN, alpha=0.82, zorder=3)
    ax_comp.scatter(
        [component.param_share for component in components],
        y,
        marker="D",
        s=38,
        color=theme.BASELINE,
        edgecolor="white",
        linewidth=0.8,
        zorder=5,
        label="parameter share",
    )
    for yi, component in zip(y, components):
        ax_comp.text(
            component.task_impact_share + 0.008,
            yi + 0.13,
            f"{component.task_impact_share * 100:.1f}% impact",
            va="center",
            fontsize=7.3,
            color=theme.INK,
        )
        param_x = (
            component.param_share - 0.008
            if component.param_share > 0.4
            else component.param_share + 0.008
        )
        ax_comp.text(
            param_x,
            yi - 0.34,
            f"{component.param_share * 100:.1f}% params",
            ha="right" if component.param_share > 0.4 else "left",
            va="center",
            fontsize=7.0,
            color=theme.MUTED,
        )
    ax_comp.set_yticks(y)
    ax_comp.set_yticklabels([_COMPONENT_LABELS.get(component.name, component.name) for component in components],
                            fontsize=8.4)
    ax_comp.set_xlim(0, 0.56)
    ax_comp.set_ylim(-0.7, len(components) - 0.2 + 0.7)
    ax_comp.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax_comp.set_xlabel("share of first-order task impact / parameters (%)")
    ax_comp.set_title("Component share", loc="left", fontsize=9.5, fontweight="bold", pad=8)

    k_component = next(component for component in components if component.name == "k")
    k_y = y[components.index(k_component)]
    ax_comp.annotate(
        f"k_proj: {k_component.impact_per_param:.1f}× impact per parameter",
        xy=(k_component.task_impact_share, k_y),
        xytext=(0.31, k_y + 0.42),
        fontsize=7.3,
        color=theme.INK,
        arrowprops={"arrowstyle": "->", "color": theme.FAINT, "linewidth": 0.8},
    )
    theme.clean_legend(
        ax_comp,
        handles=[
            Line2D([0], [0], color=theme.CLEAN, lw=7, label="task-impact share"),
            Line2D([0], [0], marker="D", color="none", markerfacecolor=theme.BASELINE,
                   markeredgecolor="white", markersize=6, label="parameter share"),
        ],
        loc="lower right",
    )

    # --- top layers --------------------------------------------------------
    layers = sorted(ds.sensitivity_layers, key=lambda layer: layer.task_impact_share, reverse=True)[:12]
    layer_y = list(range(len(layers)))[::-1]
    layer_values = [layer.task_impact_share for layer in layers]
    layer_colors = [_COMPONENT_COLORS.get(layer.component, theme.HISTORICAL) for layer in layers]
    ax_layers.barh(layer_y, layer_values, height=0.58, color=layer_colors, zorder=3)
    for yi, layer in zip(layer_y, layers):
        ax_layers.text(
            layer.task_impact_share + 0.0004,
            yi,
            f"{layer.task_impact_share * 100:.2f}%",
            va="center",
            fontsize=7.1,
            color=theme.INK,
        )
    ax_layers.set_yticks(layer_y)
    ax_layers.set_yticklabels(
        [f"L{layer.layer_index:02d} · {_COMPONENT_LABELS.get(layer.component, layer.component)}" for layer in layers],
        fontsize=7.7,
    )
    ax_layers.set_xlim(0, max(layer_values) * 1.22)
    ax_layers.set_xticks([0.0, 0.01, 0.02, 0.03, 0.04])
    ax_layers.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax_layers.set_xlabel("share of first-order task impact (%)")
    ax_layers.set_title("Top 12 projections", loc="left", fontsize=9.5, fontweight="bold", pad=8)

    meta = ds.sensitivity_meta
    theme.figure_title(
        fig,
        "Layer sensitivity: task impact, not reconstruction error",
        "First-order screen on "
        f"{meta.get('calibration_examples')} streaming chunks from {meta.get('calibration_utterances')} utterances "
        f"({meta.get('policy')}, {meta.get('bit_width')} bpw). This is a screening measurement, not a WER.",
        top=0.86,
    )
    fig.subplots_adjust(bottom=0.16)
    theme.figure_note(
        fig,
        "Method: quantize one decoder projection at a time, measure its output error and multiply by the "
        "first-order task-loss gradient; shares are normalized per batch. Local reconstruction error ranks "
        "o/q above k, while task impact ranks k first — the reason the sensitivity screen selected k_proj "
        "rather than the largest local-error layers. The screen is not a promotion result.",
    )
    return fig, {
        "question": "sensitivity",
        "title": "Layer sensitivity",
        "data_sources": ["artifacts/stage1/layer_sensitivity.json"],
        "caveats": [
            "first-order screen on 16 chunks; not WER",
            "used to shortlist k_proj",
        ],
    }
