"""Matching GRU and tanh-RNN panels used for the public M18 comparison."""
import re
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as PlotPath
from scipy.stats import false_discovery_control, ks_2samp
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from .artists import BLUE, ORANGE, TEAL, RED, GREY, clean, dots, draw_bands, hist_mass, interval_table
from .settings import NEURAL, SUMMARY_ORDER, TARGETS
from .statistics import correlation_table, ks2d


def draw_architecture(ax, layout):
    # The architecture is a fixed vector diagram. Quantitative panels below are calculated afresh.
    ax.set_axis_off()
    width, height = layout["size"]
    fig = ax.figure
    commands = {"M": PlotPath.MOVETO, "L": PlotPath.LINETO, "Q": PlotPath.CURVE3, "C": PlotPath.CURVE4}
    for index, item in enumerate(layout["architecture_paths"]):
        vertices, codes = [], []
        for command, coordinates in re.findall(r"([MLQCz])([^MLQCz]*)", item["path"]):
            if command == "z":
                vertices.append(vertices[0])
                codes.append(PlotPath.CLOSEPOLY)
            else:
                values = np.fromstring(coordinates.strip(), sep=" ").reshape(-1, 2)
                vertices.extend(values)
                codes.extend([commands[command]] * len(values))
        vertices = np.asarray(vertices, dtype=float) / [width, height]
        vertices[:, 1] = 1 - vertices[:, 1]
        patch = PathPatch(
            PlotPath(vertices, codes),
            facecolor=item["fill"],
            edgecolor=item["edge"],
            linewidth=item["lw"],
            capstyle={"square": "projecting"}.get(item["cap"], item["cap"]),
            joinstyle=item["join"],
            transform=fig.transFigure,
            clip_on=False,
        )
        patch.set_gid(f"network_shape_{index}")
        fig.add_artist(patch)


def draw_training(axes, trace):
    # The learning trace belongs to one investor; the right axis has its own scale.
    loss, reward = axes
    clean(loss)
    loss.plot(trace.epoch, trace.loss, color=BLUE, lw=0.7)
    loss.set(xlabel="Training iteration", ylabel="Joint loss", xlim=(0, 500))
    loss.yaxis.label.set_color(BLUE)
    loss.tick_params(axis="y", colors=BLUE)
    reward.patch.set_visible(False)
    reward.spines[["left", "top", "bottom"]].set_visible(False)
    reward.spines["right"].set_color("#888888")
    reward.spines["right"].set_linewidth(0.6)
    reward.xaxis.set_visible(False)
    reward.yaxis.tick_right()
    reward.yaxis.set_label_position("right")
    reward.set(xlim=(0, 500), ylabel="Joint reward")
    reward.yaxis.label.set_color(ORANGE)
    reward.tick_params(axis="y", colors=ORANGE, length=0)
    reward.plot(trace.epoch, trace.reward_joint, color=ORANGE, lw=0.7)


def draw_associations(axes, f):
    # Move all four ratings belonging to a participant as one block in each permutation.
    cor = correlation_table(f, repeats=999)
    cor["adjusted_p"] = false_discovery_control(cor.p, method="bh")
    records = cor.set_index(["feature", "target"])
    for j, feature in enumerate(("N1", "N11", "N13")):
        for k, target in enumerate(TARGETS):
            ax = axes[2 * j + k]
            clean(ax)
            dots(ax, f[feature], f[target], TEAL, size=18)
            draw_bands(ax, interval_table(f[feature], f[target], f.subject), TEAL)
            row = records.loc[(feature, target)]
            ax.set(xlabel=feature, ylabel="Reported trustworthiness" if k == 0 else "Reported return (%)")
            ax.set_title(f"r = {row.r:.3f}; p = {row.adjusted_p:.4f}", loc="left", fontsize=18, pad=12)

    return cor


def draw_summary(ax, cor, large):
    # Display the two correlations for each of the nineteen indices in the fixed order.
    records = cor.set_index(["feature", "target"])
    clean(ax)
    xs = np.arange(19, dtype=float)
    xs[13:] += 0.9
    for k, (target, color) in enumerate(zip(TARGETS, (BLUE, ORANGE))):
        sub = records.xs(target, level="target").loc[SUMMARY_ORDER]
        bars = ax.bar(xs + (k - 0.5) * 0.36, sub.r, width=0.36, color=color, edgecolor="#333333", lw=0.3)
        for bar, q in zip(bars, sub.adjusted_p):
            if q < 0.05:
                bar.set_hatch("////")
    ax.axhline(0, color=GREY, lw=0.7)
    ax.set_xticks(xs, SUMMARY_ORDER, rotation=0, ha="center", fontsize=14)
    ax.set(
        xlim=(-0.8, xs[-1] + 0.8),
        ylim=(min(-0.2, cor.r.min() - 0.2), max(0.55, cor.r.max() + 0.28)),
        ylabel="Spearman r",
    )
    ax.text(6, ax.get_ylim()[1] - 0.08, "Neural indices (13)", ha="center", va="top")
    ax.text(16.4, ax.get_ylim()[1] - 0.08, "Behavioral indices (6)", ha="center", va="top")
    ax.legend(
        handles=[
            Patch(facecolor=BLUE, label="Reported trustworthiness"),
            Patch(facecolor=ORANGE, label="Reported return (%)"),
            Patch(facecolor="white", edgecolor=GREY, hatch="////", label="BH-adjusted p < 0.05"),
        ],
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        frameon=False,
        fontsize=15 * large,
        columnspacing=0.7,
        handlelength=1.0,
    )


def draw_group_separation(axes, f, large, legend_columns):
    # Use all thirteen median summaries for j and the fixed two-index projection for k,l.
    med = f.groupby(["subject", "group"], sort=True)[NEURAL].median().reset_index()
    embedding = TSNE(
        n_components=2,
        perplexity=8,
        init="random",
        learning_rate="auto",
        random_state=1,
        max_iter=1500,
        method="exact",
    ).fit_transform(StandardScaler().fit_transform(med[NEURAL]))
    pair = f[["N4", "N7"]].to_numpy()
    direction = np.array([0.6299229027778247, -0.7766576701198278])
    scale = np.maximum(pair.std(0), 1e-12)
    projected = (pair - pair.mean(0)) / scale @ direction
    label = f.group.eq("ASD").to_numpy()
    d2 = ks2d(pair[label], pair[~label])
    d1 = ks_2samp(projected[label], projected[~label]).statistic
    k, top, right, l, j = axes
    for ax in (j, k):
        clean(ax)
    for group, color, display in (("ASD", RED, "ASD"), ("HC", BLUE, "Control")):
        xy = embedding[med.group.eq(group)]
        j.scatter(*xy.T, s=38, c=color, edgecolor="white", lw=0.4, label=display)
        xy = pair[f.group.eq(group)]
        k.scatter(*xy.T, s=17, alpha=0.8, c=color, edgecolor="white", lw=0.3, label=display)
    j.set(xlabel="t-SNE 1", ylabel="t-SNE 2", xticks=[], yticks=[])
    j.legend(
        frameon=False,
        loc="upper left",
        fontsize=16 * large,
        ncol=legend_columns,
        handletextpad=0.3,
        columnspacing=0.4,
    )
    hist_mass(top, f.N4, f.group)
    hist_mass(right, f.N7, f.group, horizontal=True)
    top.tick_params(axis="x", labelbottom=False)
    right.tick_params(axis="y", labelleft=False)
    top.set_ylabel("Probability", fontsize=16)
    right.set_xlabel("Probability", fontsize=16)
    k.set(xlabel="N4", ylabel="N7", xlim=top.get_xlim(), ylim=right.get_ylim())
    line = pair.mean(0) + np.linspace(-20, 20, 500)[:, None] * direction * scale
    k.plot(*line.T, ls="--", c=GREY, lw=0.8)
    k.text(0.05, 0.96, f"2D KS D = {d2:.3f}", transform=k.transAxes, va="top", fontsize=16)
    k.legend(frameon=False, loc="upper right", fontsize=14 * large)
    hist_mass(l, projected, f.group)
    l.set(xlabel="Projection onto selected axis", ylabel="Probability")
    l.set_title(f"KS D = {d1:.3f}", loc="left", fontsize=18, pad=14)
    l.legend(
        handles=[Line2D([], [], c=RED, label="ASD"), Line2D([], [], c=BLUE, label="Control")],
        loc="upper right",
        frameon=False,
        fontsize=16,
    )
    return med[["subject", "group"]].assign(x=embedding[:, 0], y=embedding[:, 1])
