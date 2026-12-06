"""Draw the D14 forecast, effect-size heat map and five split-level comparisons."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from .figure2_panels import style, stars, FONT_RC


# Use the same axes extents and letter baselines as the final vector artwork.
def render(example, curves, points, tests, output):
    w, h = 2063.682232, 946.142753
    plt.rcParams.update(FONT_RC)
    plt.rcParams.update({"font.size": 26, "axes.labelsize": 26, "axes.titlesize": 26})
    fig = plt.figure(figsize=(w / 72, h / 72))
    a = fig.add_axes([0.0382943, 0.5441579, 0.2750063, 0.3695178])
    b = fig.add_axes([0.3567078, 0.5441579, 0.3000063, 0.3695178])
    c = fig.add_axes([0.7347091, 0.4860908, 0.2597087, 0.3853543])
    for key, x, y in zip(
        "abcdefgh",
        [11.52, 679.172, 1390.687, 43.537, 443.623, 846.575, 1246.660, 1646.746],
        [41.996] * 3 + [541.979] * 5,
    ):
        fig.text(x / w, 1 - y / h, key, va="baseline", fontweight="bold", fontsize=45)
    style(a, 24)
    style(b, 24)

    # Display the observed first investment at the start of all three traces.
    a.axvline(5.5, c="#7A7A7A", ls="--", lw=1)
    for x, txt in [(3, "Model-observed"), (8, "Model-unobserved")]:
        a.text(x, 22.7, txt, ha="center", va="center", fontsize=22, color="#555555")
    a.plot(
        example["round"], example.actual, "o-", c="#252525", ms=4, lw=1.8, label="Observed HC investment"
    )
    for g, color in [("BPD", "#EE9933"), ("HC", "#228833")]:
        a.plot(
            example["round"].iloc[1:],
            example[g].iloc[1:],
            "s-",
            c=color,
            ms=4,
            lw=1.8,
            label=f"{g} network → HC",
        )
        a.plot([1, 2], [example.actual.iloc[0], example[g].iloc[1]], c=color, lw=1.8, zorder=1.9)
    a.set(
        xlim=(0.6, 10.4),
        ylim=(-1, 24),
        xticks=range(1, 11),
        yticks=range(0, 21, 5),
        xlabel="Round",
        ylabel="Investor investment",
    )
    a.legend(frameon=False, loc="lower right", fontsize=19, handlelength=1.5)

    # Under every horizon show mean error and one record-level SEM.
    for train, test, color in [
        ("BPD", "BPD", "#CC6677"),
        ("HC", "BPD", "#4477AA"),
        ("BPD", "HC", "#EE9933"),
        ("HC", "HC", "#228833"),
    ]:
        subset = curves[curves.train_group.eq(train) & curves.test_group.eq(test)].sort_values("unobserved")
        b.fill_between(
            subset.unobserved,
            subset.mae - subset["sem"],
            subset.mae + subset["sem"],
            color=color,
            alpha=0.15,
            lw=0,
        )
        b.plot(subset.unobserved, subset.mae, "o-", c=color, lw=1.8, ms=4, label=f"{train} → {test}")
    b.set(
        xticks=range(1, 10),
        xlim=(0.6, 9.4),
        xlabel="Number of unobserved final rounds",
        ylabel="Mean absolute error",
    )
    b.legend(frameon=False, loc="upper left", ncol=2, fontsize=20, columnspacing=0.8, handlelength=1.4)

    # Color encodes the split-mean difference divided by its across-split SD.
    c.set_xlim(0, 2)
    c.set_ylim(7.95, -0.55)
    c.axis("off")
    ss = tests.set_index("feature")
    vmax = max(4.5, np.ceil(ss.standardized_difference.abs().max()))
    norm = Normalize(-vmax, vmax)
    cmap = LinearSegmentedColormap.from_list("groups", ["#4477AA", "#F8F7F5", "#CC6677"])

    def cell(feature, x, y, width):
        val = ss.at[feature, "standardized_difference"]
        c.add_patch(Rectangle((x, y), width, 1, fc=cmap(norm(val)), ec="white", lw=2))
        c.text(
            x + width / 2,
            y + 0.5,
            stars(ss.at[feature, "q"]),
            ha="center",
            va="center",
            fontsize=27,
            color="white" if abs(val) > 0.52 * vmax else "#252525",
        )

    for y, (n1, n2) in enumerate([("N1", "N2"), ("N3", "N4"), ("N5", "N6"), ("N12", "N13")]):
        c.text(-0.06, y + 0.5, f"{n1} / {n2}", ha="right", va="center")
        cell(n1, 0, y, 1)
        cell(n2, 1, y, 1)
    for x, title in [(0.5, "Mean"), (1.5, "MASD")]:
        c.text(x, -0.20, title, ha="center", va="bottom")
    c.text(1, 4.475, "Parameters", ha="center", va="center", fontsize=24)
    for i, n in enumerate(["N7", "N10", "N11"]):
        c.text(-0.06, 5.45 + i, n, ha="right", va="center")
        cell(n, 0, 4.95 + i, 2)
    cax = fig.add_axes([1516.206016 / w, 1 - 68.689367 / h, 535.956216 / w, 14.983569 / h])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.tick_params(labelsize=21, length=3)
    cb.ax.xaxis.set_major_locator(MaxNLocator(5))
    fig.text(1516.206 / w, 1 - 93.175 / h, "HC higher", ha="left", fontsize=23, c="#4477AA")
    fig.text(2052.162 / w, 1 - 93.175 / h, "BPD higher", ha="right", fontsize=23, c="#B35265")

    # Each point is one held-out group mean; columns retain the figure's fixed index order.
    rng = np.random.default_rng(108)
    # The published row assigns the last two display-jitter streams in reverse order.
    jitters = rng.uniform(-0.17, 0.17, (5, points.split.nunique()))
    for x, n, slot in zip(
        [0.0476752, 0.241545, 0.4368039, 0.6306737, 0.8245435],
        ["N1", "N3", "N10", "N11", "N12"],
        [0, 1, 2, 4, 3],
    ):
        ax = fig.add_axes([x, 0.0421081, 0.1543598, 0.3431237])
        style(ax, 24)
        values = points.pivot(index="split", columns="group", values=n)[["BPD", "HC"]].sort_index()
        offsets = jitters[slot]
        ax.bar([0, 1], values.mean(), width=0.6, color=["#EE9933", "#228833"], alpha=0.58, ec="none")
        for j, (group, color) in enumerate([("BPD", "#EE9933"), ("HC", "#228833")]):
            ax.scatter(j + offsets, values[group], s=27, c=color, ec="white", lw=0.35, alpha=0.8, zorder=3)
        lo = min(0, values.to_numpy().min())
        hi = max(0, values.to_numpy().max())
        span = hi - lo
        y = hi + 0.12 * span
        ax.plot([0, 0, 1, 1], [y, y + 0.03 * span, y + 0.03 * span, y], c="#444444", lw=1.1)
        ax.text(0.5, y + 0.05 * span, stars(ss.at[n, "q"]), ha="center", va="bottom")
        ax.set(
            xticks=[0, 1],
            xticklabels=["BPD", "HC"],
            xlim=(-0.55, 1.55),
            ylim=(lo - 0.03 * span if lo < 0 else 0, hi + 0.35 * span),
        )
        ax.set_title(n, pad=17)
        ax.yaxis.set_major_locator(MaxNLocator(5))
    for ext in ("svg", "pdf", "png"):
        fig.savefig(output / f"Main Figure 3.{ext}", dpi=210)
    plt.close(fig)
