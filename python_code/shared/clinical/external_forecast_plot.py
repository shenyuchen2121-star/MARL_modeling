"""Render the six external-test MAE curves with the pointwise SEM used for Figure 3b."""

from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


# Draw the six forecast curves and their pointwise standard error bands.
def render(data, output):
    # Share colors across models for each K10 diagnostic group.
    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 18,
            "axes.labelsize": 19.5,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "axes.edgecolor": "#666666",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "svg.hashsalt": "supp1-k08-k10",
        }
    )
    # A common hue identifies the test group; line and marker styles identify the model.
    colors = {"ADHD": "#4477AA", "ASD": "#AA4466", "MDD": "#228833"}
    styles = {
        "BPD": dict(ls="-", marker="o", mfc=None),
        "HC": dict(ls=(0, (4, 2)), marker="s", mfc="white"),
    }
    fig, ax = plt.subplots(figsize=(6.7, 4.6))
    fig.subplots_adjust(left=0.145, right=0.975, bottom=0.185, top=0.705)
    handles = []
    for group, color in colors.items():
        for model, style in styles.items():
            q = data.loc[data.test_group.eq(group) & data.train_group.eq(model)].sort_values("k")
            x = q.k.to_numpy()
            y = q["mean"].to_numpy()
            se = q["sem"].to_numpy()
            assert np.array_equal(x, np.arange(1, 10))
            band = ax.fill_between(x, y - se, y + se, color=color, alpha=0.15, lw=0, zorder=1)
            band.set_gid(f"sem-{model}-{group}")
            (line,) = ax.plot(
                x,
                y,
                color=color,
                ls=style["ls"],
                marker=style["marker"],
                mfc=style["mfc"] or color,
                mec=color,
                ms=4.0,
                mew=0.9,
                lw=1.55,
                zorder=3,
                label=f"{model} → {group}",
            )
            line.set_gid(f"mae-{model}-{group}")
            handles.append(line)
    ax.set(
        xlim=(0.7, 9.3),
        xticks=np.arange(1, 10),
        xlabel="Number of unobserved final rounds",
        ylabel="Mean absolute repayment error",
    )
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.margins(y=0.065)
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.018),
        ncol=3,
        fontsize=16.5,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.35,
        columnspacing=0.8,
        labelspacing=0.22,
        borderaxespad=0,
    )

    center = (fig.subplotpars.left + fig.subplotpars.right) / 2
    height = 0.906
    half_arrow = 0.068
    for label, x, align in (
        ("K08 dataset", center - half_arrow - 0.012, "right"),
        ("K10 dataset", center + half_arrow + 0.012, "left"),
    ):
        fig.text(x, height, label, fontsize=18, ha=align, va="center")
    arrow = FancyArrowPatch(
        (center - half_arrow, height),
        (center + half_arrow, height),
        transform=fig.transFigure,
        arrowstyle="->",
        mutation_scale=12,
        linewidth=1.15,
        color="black",
        shrinkA=0,
        shrinkB=0,
    )
    arrow.set_gid("title-prediction-arrow")
    fig.add_artist(arrow)
    fig.text(center, height + 0.009, "predict", ha="center", va="bottom", fontsize=18)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(output / f"Supplementary Figure 1.{ext}", dpi=360, facecolor="white")
    plt.close(fig)
