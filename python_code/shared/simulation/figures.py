"""Draw the simulated-game figures from participant-level measurements and statistics."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import statistics as st

COLORS = {"BPD": "#009E73", "HC": "#EE9933"}
BLUE = "#4477AA"


def options(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--output-dir", "--output", type=Path, default=Path(__file__).resolve().parents[2] / "outputs"
    )
    parser.add_argument(
        "--simulation-data", type=Path, help="Optional simulation archive created by the training module"
    )
    return parser.parse_args()


# Keep panel lettering as editable SVG text and use the manuscript's plotting style.
def style():
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 15,
            "axes.titlesize": 16,
            "axes.labelsize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "axes.edgecolor": ".5",
            "xtick.color": ".2",
            "ytick.color": ".2",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "lines.linewidth": 1.5,
        }
    )


# Export the same three scientific figure formats as the original delivery.
def save(fig, output, name, dpi=300):
    output.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(output / f"{name}.{ext}", dpi=dpi, facecolor="white")
    plt.close(fig)


# Draw one estimate and its pointwise interval at each round or game count.
def curve(ax, x, triplets, color, label, alpha=0.15):
    center, lower, upper = triplets.T
    ax.fill_between(x, lower, upper, color=color, alpha=alpha, linewidth=0)
    ax.plot(x, center, color=color, linewidth=1.5, label=label)


# Place a bracket above a pair of model readouts.
def bracket(ax, left, right, y, height, p, color):
    ax.plot([left, left, right, right], [y, y + height, y + height, y], color=color, lw=0.9)
    ax.text((left + right) / 2, y + height, st.stars(p), color=color, ha="center", va="bottom", fontsize=11)


# Use the printed tick coordinates to retain the original axis bounds across renderer versions.
def y_bounds(panel, height):
    ticks = [(float(label.replace("−", "-")), pos) for label, pos in panel["y"]]
    v0, p0 = ticks[0]
    v1, p1 = ticks[-1]
    slope = (v1 - v0) / (p1 - p0)
    _, y, _, h = panel["axes"]
    return tuple(v0 + ((1 - y - offset) * height - p0) * slope for offset in (0, h))


# Show individual synthetic participants, matched contrasts and bootstrap intervals.
def fixed_panels(axes, data):
    means, group_q, style_q = st.fixed_statistics(data)
    rng = np.random.default_rng(2026111207)
    titles = {
        "N1": "Mean reciprocity gap",
        "N3": "Mean Investor value",
        "N5": "Mean Investor policy entropy",
        "N10": "Investor log inverse temperature",
        "N11": "Trustee log inverse temperature",
    }
    for ax, (name, title) in zip(axes, titles.items()):
        limits = []
        for j, partner in enumerate(st.PARTNERS):
            for group, offset in zip(st.GROUPS, (-0.18, 0.18)):
                pts, mu, lo, hi = means[name, partner, group]
                x = j + offset
                color = COLORS[group]
                ax.bar(x, mu, width=0.30, color=color, alpha=0.23, label=group if j == 0 else None)
                ax.scatter(
                    x + rng.uniform(-0.11, 0.11, len(pts)), pts, s=13, color=color, alpha=0.65, linewidths=0
                )
                ax.errorbar(x, mu, yerr=[[mu - lo], [hi - mu]], fmt="_", capsize=3, color=color, lw=1.5)
                limits.extend([pts.min(), pts.max(), lo, hi])
        span = max(max(limits) - min(limits), 0.01)
        base = max(limits) + (0.10 if name == "N3" else 0.045) * span
        for j, partner in enumerate(st.PARTNERS):
            bracket(ax, j - 0.18, j + 0.18, base, 0.025 * span, group_q[name, partner], ".35")
        for level, (group, partner) in enumerate(
            (("BPD", "affiliative"), ("HC", "affiliative"), ("BPD", "aggressive"), ("HC", "aggressive"))
        ):
            off = -0.18 if group == "BPD" else 0.18
            a, b = sorted([1 + off, st.PARTNERS.index(partner) + off])
            bracket(
                ax,
                a,
                b,
                base + (0.25 if name == "N3" else 0.14) * (1 + level) * span,
                0.025 * span,
                style_q[name, partner, group],
                COLORS[group],
            )
        ax.set(
            xticks=[0, 1, 2],
            xticklabels=[p.capitalize() for p in st.PARTNERS],
            ylabel=name,
            xlim=(-0.5, 2.5),
        )
        ax.set_title(title, fontsize=14, pad=7)
        ax.tick_params(axis="x", labelsize=11)
        if name == "N1":
            ax.legend(frameon=False, fontsize=10.5, loc="upper left")


# Reproduce the paper's three rows with the plotting areas measured from its final vector figure.
def main_figure(data):
    style()
    layout = json.loads((st.HERE / "layout.json").read_text(encoding="utf8"))
    width, height = layout["size"]
    fig = plt.figure(figsize=(width / 72, height / 72))
    axes = [fig.add_axes(row["axes"]) for row in layout["panels"]]
    for ax, variable in zip(axes, ("investment", "sensitivity")):
        for phase, name, col in zip(range(3), st.PARTNERS, ("#009E73", ".5", "#D65A58")):
            left = phase * 10 + 0.5
            ax.axvspan(left, left + 10, alpha=0.055, color=col, zorder=0)
            ax.text(
                left + 5,
                0.985,
                name.capitalize(),
                ha="center",
                va="top",
                transform=ax.get_xaxis_transform(),
                fontsize=11,
            )
        for group, vals in st.round_curves(data, variable).items():
            curve(ax, np.arange(1, 31), vals, COLORS[group], group, alpha=0.17)
        ax.set(
            xlabel="Round",
            xlim=(0.5, 30.5),
            ylabel="Simulated investment proportion" if variable == "investment" else "ΔEIP/ΔRP",
        )
        if variable == "sensitivity":
            ax.axhline(0, color=".65", ls=":", lw=0.7)
            ax.set_title("Input sensitivity")
        ax.legend(
            frameon=False,
            fontsize=14,
            loc="lower left" if variable == "investment" else "upper left",
            bbox_to_anchor=None if variable == "investment" else (0.015, 0.88),
        )

    # Compare one three-stage protocol and three fixed-partner ten-round protocols.
    ax = axes[2]
    for name, col in zip(("stage_10", *st.PARTNERS), (BLUE, "#AA3377", "#888888", "#CC9900")):
        label = "10–10–10 (29)" if name == "stage_10" else name.capitalize() + " 10 rounds (11)"
        curve(ax, np.arange(1, 11), st.fisher_curve(data, name), col, label)
    ax.set(
        xlim=(1, 10),
        xticks=range(1, 11),
        xlabel="Games per simulated person",
        ylabel="Fisher criterion (between / within)",
    )
    ax.set_title("Fisher discriminant analysis", fontsize=14)
    ax.legend(frameon=False, fontsize=10, loc="upper left")

    # Plot paired half-sample ablations and the five fixed-partner index panels.
    ax = axes[3]
    wide, ci, _, q = st.ablation(data)
    xx = np.arange(wide.shape[1])
    jitter = np.random.default_rng(2026111206).uniform(-0.14, 0.14, len(wide))
    for offset, row in zip(jitter, wide):
        ax.plot(xx + offset, row, color=BLUE, alpha=0.14, lw=0.45)
    span = wide.max() - wide.min()
    for k in xx:
        mu = wide[:, k].mean()
        ax.bar(k, mu, width=0.62, color=BLUE, alpha=0.22)
        ax.scatter(k + jitter, wide[:, k], s=11, color=BLUE, alpha=0.65, linewidths=0)
        ax.errorbar(k, mu, yerr=[[mu - ci[0, k]], [ci[1, k] - mu]], fmt="_", capsize=3, color=BLUE, lw=1.2)
        if k:
            ax.text(
                k,
                max(wide[:, k].max(), ci[1, k]) + 0.035 * span,
                st.stars(q[k - 1]),
                ha="center",
                fontsize=13,
            )
    ax.set(
        xlim=(-0.6, 11.6),
        xticks=xx,
        xticklabels=["All"] + ["−" + n for n in st.FAMILIES],
        xlabel="removed index",
        ylabel="Fisher criterion (between / within)",
        title="Half-sample FDA",
    )
    fixed_panels(axes[4:], data)
    for index, (ax, settings) in enumerate(zip(axes, layout["panels"])):
        ax.set_ylim(y_bounds(settings, height))
        x, y = layout["letters"][index]
        fig.text(
            x / width, 1 - y / height, chr(97 + index), weight="bold", size=24, ha="left", va="baseline"
        )
    return fig


# Either compare three stage lengths or compare neural with behavioral features on identical trials.
def supplement(data, number):
    style()
    if number == 6:
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        curves = [
            (f"stage_{n}", f"{n}–{n}–{n}", col) for n, col in [(10, BLUE), (30, "#aa3377"), (50, "#228833")]
        ]
    else:
        fig, ax = plt.subplots(figsize=(7.2, 4.65))
        fig.subplots_adjust(left=0.126, right=0.975, bottom=0.15, top=0.90)
        curves = [("stage_10", "29 neural indices", BLUE), ("behavior", "12 behavioral indices", "#AA3377")]
    upper = 0
    for design, label, col in curves:
        vals = st.fisher_curve(data, design)
        upper = max(upper, vals[:, 2].max())
        curve(ax, np.arange(1, 11), vals, col, label)
    ax.set(
        xlim=(1, 10),
        xticks=range(1, 11),
        ylim=(0, upper * (1.06 if number == 6 else 1.09)),
        xlabel="Games per simulated person",
        ylabel="Fisher criterion (between / within)",
    )
    if number == 6:
        ax.set_title("Fisher discriminant analysis", fontsize=15)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.1),
            frameon=False,
            ncols=3,
            columnspacing=1.5,
            fontsize=12,
        )
    else:
        ax.set_title("Fisher discriminant analysis · 10–10–10", fontsize=14)
        ax.legend(loc="upper left", frameon=False, fontsize=12)
    return fig
