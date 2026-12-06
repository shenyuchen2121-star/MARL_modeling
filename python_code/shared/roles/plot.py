"""Draw all six panels from the fitted readouts and calculated contrasts."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from .statistics import COHORTS, GROUPS, LABELS

# Labels and colours follow the five-figure manuscript.
COL = COLORS = {"BPD": "#009E73", "HC": "#EE9933"}
METRICS = ["N1", "N3", "human_log_inverse_temperature", "human_observed_payoff"]
TITLES = [
    "Mean reciprocity gap",
    "Mean human agent value",
    "Human agent log inverse temperature",
    "Observed human agent payoff per round",
]
YLABELS = ["N1", "N3", "Log inverse temperature", "observed payoff"]


# Display Fisher quotients and individual discriminant scores.
def draw_f(ax, points, summary, tests):
    colors = ["#4477AA", "#AA4499", "#999933"]
    rng = np.random.default_rng(2026111721)  # Display jitter only.
    lower = min(0.0, float((summary["mean"] - summary.sd).min()))
    upper = max(float(points.fisher_J.max()), float((summary["mean"] + summary.sd).max()))
    span = upper - lower
    for i, c in enumerate(COHORTS):
        values = points[points.cohort.eq(c)].fisher_J.to_numpy()
        row = summary[summary.cohort.eq(c)].iloc[0]
        assert len(values) == 56
        ax.bar(i, row["mean"], width=0.45, color=colors[i], alpha=0.23, zorder=1)
        ax.scatter(
            i + rng.uniform(-0.17, 0.17, len(values)),
            values,
            s=16,
            color=colors[i],
            alpha=0.6,
            linewidths=0,
            zorder=2,
        )
        ax.errorbar(
            i,
            row["mean"],
            yerr=row.sd,
            fmt="_",
            markersize=11,
            capsize=3,
            color=colors[i],
            lw=1.5,
            zorder=3,
        )
    for level, (a, b) in enumerate([(0, 1), (1, 2)]):
        row = tests[tests.cohort_a.eq(COHORTS[a]) & tests.cohort_b.eq(COHORTS[b])].iloc[0]
        y = upper + (0.07 + 0.09 * level) * span
        h = 0.015 * span
        ax.plot([a, a, b, b], [y, y + h, y + h, y], color=".35", lw=0.9, zorder=5)
        ax.text(
            (a + b) / 2, y + h, row.stars, ha="center", va="bottom", color=".35", fontsize=10.7, zorder=6
        )
    ax.set(
        xticks=[0, 1, 2],
        xticklabels=list(LABELS.values()),
        xlim=(-0.5, 2.5),
        ylim=(0.0, upper + 0.36 * span),
        ylabel="Fisher criterion (between / within)",
    )
    ax.set_title("Fisher separation (11 indices)", pad=12)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(axis="x", length=3, pad=5)
    ax.axhline(0, color=".75", lw=0.5, zorder=0)
    ax.text(-0.14, 1.105, "e", transform=ax.transAxes, va="top", ha="left", fontsize=21, fontweight="bold")


# Display the two groups on the common FDA axis, with vertical jitter for visibility.
def draw_projection(ax, frame, result, letter, xlim):
    # Two classes give one FDA axis. Vertical offsets only avoid overlapping
    rng = np.random.default_rng(2026111724)
    for group, row in [("BPD", 1.0), ("HC", 0.0)]:
        values = frame[frame.group.eq(group)].FDA_score.to_numpy()
        ax.scatter(
            values,
            row + rng.uniform(-0.16, 0.16, len(values)),
            s=24,
            c=COLORS[group],
            alpha=0.65,
            linewidths=0,
            zorder=2,
        )
        ax.errorbar(
            values.mean(),
            row - 0.31,
            xerr=values.std(ddof=1),
            fmt="o",
            markersize=4,
            capsize=3,
            color=COLORS[group],
            lw=1.5,
            zorder=3,
        )
    nb = int(result["n_BPD"])
    nh = int(result["n_HC"])
    assert len(frame) == nb + nh and frame.record.nunique() == len(frame)
    ax.set(yticks=[0, 1], yticklabels=[f"HC (n={nh})", f"BPD (n={nb})"], ylim=(-0.62, 1.58), xlim=xlim)
    ax.set_xlabel("FDA score (pooled within-group SD)", labelpad=2)
    ax.set_title(result["condition"], pad=12)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.axvline(0, color=".85", lw=0.65, zorder=0)
    ax.text(
        0.98,
        0.985,
        f"J = {result['fisher_J']:.4f}\n11 indices",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10.5,
        linespacing=1.2,
    )
    ax.text(
        -0.14, 1.105, letter, transform=ax.transAxes, va="top", ha="left", fontsize=21, fontweight="bold"
    )


# Assemble cohort comparisons and individual profiles.
def render(points, summary, tests, fda_points, fda_summary, fda_tests, scores, full, xlim, out):
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 12,
            "axes.titlesize": 13.5,
            "axes.labelsize": 12.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": ".5",
            "axes.linewidth": 0.8,
            "xtick.color": ".25",
            "ytick.color": ".25",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.dpi": 140,
        }
    )
    # Preserve the final six axes' published physical dimensions and spacing.
    from matplotlib.gridspec import GridSpec

    old_width = 22
    grid = GridSpec(2, 4, left=0.044, right=0.994, bottom=0.065, top=0.945, wspace=0.18, hspace=6 / 19)
    fig = plt.figure(figsize=(old_width, 2 * 5.6 * 2 / 3))
    pos = [grid[i].get_position(fig) for i in range(8)]
    step = pos[1].x0 - pos[0].x0
    fig.set_figwidth(old_width * (1 - step))
    axes = []
    for j in range(6):
        source = pos[0 if j < 3 else 4]
        axes.append(
            fig.add_axes(
                [
                    (pos[0].x0 + (j % 3) * step) / (1 - step),
                    source.y0,
                    source.width / (1 - step),
                    source.height,
                ]
            )
        )
    # Each point in panels a-d is a group fit or the matching subset payoff.
    rng = np.random.default_rng(2026111719)
    jitter = {j: float(rng.uniform(-0.11, 0.11)) for j in points.job.unique()}

    def bracket(ax, x0, x1, y, h, txt, color):
        ax.plot([x0, x0, x1, x1], [y, y + h, y + h, y], color=color, lw=0.9, zorder=5)
        ax.text((x0 + x1) / 2, y + h, txt, ha="center", va="bottom", color=color, fontsize=10.7, zorder=6)

    dots = 0
    for k, (ax, n, title, ylabel) in enumerate(zip(axes, METRICS, TITLES, YLABELS)):
        p = points[points["index"].eq(n)]
        s = summary[summary["index"].eq(n)]
        lo = min(float(p.value.min()), float(s.lower.min()))
        hi = max(float(p.value.max()), float(s.upper.max()))
        span = max(hi - lo, 0.01)
        base = hi + 0.06 * span
        for ci, c in enumerate(COHORTS):
            for gi, g in enumerate(GROUPS):
                x = ci + (-0.18 if gi == 0 else 0.18)
                a = p[p.cohort.eq(c) & p.group.eq(g)]
                r = s[s.cohort.eq(c) & s.group.eq(g)].iloc[0]
                ax.bar(
                    x,
                    r["mean"],
                    width=0.30,
                    color=COL[g],
                    alpha=0.23,
                    zorder=1,
                    label=g if ci == 0 else None,
                )
                ax.scatter(
                    [x + jitter[j] for j in a.job],
                    a.value,
                    s=20,
                    color=COL[g],
                    alpha=0.65,
                    linewidths=0,
                    zorder=2,
                )
                ax.errorbar(
                    x,
                    r["mean"],
                    yerr=r.sd,
                    fmt="_",
                    markersize=9,
                    capsize=3,
                    color=COL[g],
                    lw=1.5,
                    zorder=3,
                )
                dots += len(a)
            row = tests[tests["index"].eq(n) & tests.family.eq("BPD_vs_HC") & tests.position.eq(ci)].iloc[0]
            bracket(ax, ci - 0.18, ci + 0.18, base, 0.025 * span, row.stars, ".35")
        for level, (g, target) in enumerate([("BPD", 0), ("HC", 0), ("BPD", 2), ("HC", 2)]):
            row = tests[
                tests["index"].eq(n) & tests.family.eq("Across_conditions") & tests.position.eq(level)
            ].iloc[0]
            off = -0.18 if g == "BPD" else 0.18
            x0, x1 = sorted([1 + off, target + off])
            bracket(ax, x0, x1, base + 0.16 * (level + 1) * span, 0.025 * span, row.stars, COL[g])
        ax.set(
            xticks=[0, 1, 2],
            xticklabels=list(LABELS.values()),
            xlim=(-0.5, 2.5),
            ylim=(min(0, lo - 0.045 * span), base + 0.85 * span),
            ylabel=ylabel,
        )
        ax.set_title(title, pad=12)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis="x", length=3, pad=5)
        ax.text(
            -0.14,
            1.105,
            chr(97 + k),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=21,
            fontweight="bold",
        )
        if lo < 0:
            ax.axhline(0, color=".7", lw=0.5, zorder=0)
        if k == 0:
            ax.legend(
                frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0, fontsize=10
            )

    # Panel e uses a shared in-sample FDA axis for each matched cohort.
    draw_f(axes[4], fda_points, fda_summary, fda_tests)
    cohort = "trustee_computer"
    draw_projection(axes[5], scores[scores.cohort.eq(cohort)], full[cohort], "f", xlim)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(out / ("Main Figure 4." + ext), dpi=300)
    plt.close(fig)
