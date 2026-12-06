"""Render the M18 study and its sensitivity panels from per-condition model readouts."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as PlotPath
from scipy.stats import false_discovery_control, ks_2samp
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .artists import BLUE, ORANGE, TEAL, PINK, RED, GREY, clean, dots, draw_bands, hist_mass, interval_table
from .ratings import fit_reports, metrics
from .settings import (
    DATA,
    NEURAL,
    BEHAVIOR,
    TARGETS,
    REPORT_FEATURES,
    SUMMARY_ORDER,
    REGRESSION_ROWS,
    TRAINING_ROWS,
)
from .statistics import correlation_table, ks2d

NAMES = {
    "main": "Main Figure 1",
    "rnn": "Supplementary Figure 2",
    "behavior": "Supplementary Figure 3",
    "regression": "Supplementary Figure 4",
    "training": "Supplementary Figure 5",
}


def data_source(kind, options, changed=None, key=None):
    """Use public fitted readouts for rendering, or refit from the upstream observations."""
    if options.retrain:
        from .training import train

        cache = options.output / "M18_fits" / (key or kind)
        return train(kind, cache, changed)
    if key:
        return pd.read_csv(DATA / "training" / (key + ".csv")), None
    return pd.read_csv(DATA / (kind + ".csv")), pd.read_csv(DATA / (kind + "_trace.csv"))


def canvas(kind):
    """Lay out the axes at their measured publication positions in typographic points."""
    layout = json.loads((DATA / (kind + "_layout.json")).read_text())
    width, height = layout["size"]
    rects = layout["axes"]
    labels = layout["labels"]
    fig = plt.figure(figsize=(width / 72, height / 72), dpi=72)
    for label in labels:
        fig.text(
            label["x"] / width,
            1 - label["y"] / height,
            label["text"],
            fontsize=label["size"],
            ha=label["ha"],
            va="baseline",
            weight=label["weight"],
        )
    axes = []
    for x, y, w, h in rects:
        axes.append(fig.add_axes([x / width, 1 - (y + h) / height, w / width, h / height]))
    return fig, axes


def draw_report(ax, frame, target, multiplier):
    """Draw paired subjective-report predictions with the participant-bootstrap intervals."""
    x, y = frame[target], frame["predicted_" + target]
    dots(ax, x, y, PINK, size=25)
    draw_bands(ax, interval_table(x, y, frame.subject), BLUE)
    ax.plot([0, x.max()], [0, x.max()], ls="--", color=GREY, lw=0.6)
    name = "trustworthiness" if target == "trustworthiness" else "return (%)"
    ax.set(xlabel="Reported " + name, ylabel="Predicted " + name)
    clean(ax, 18 * multiplier)
    ax.xaxis.label.set_size(20 * multiplier)
    ax.yaxis.label.set_size(20 * multiplier)
    rho, error = metrics(frame, target)
    ax.set_title(f"r = {rho:.3f}  RMSE = {error:.2f}", fontsize=18 * multiplier, pad=9)
    return {"target": target, "r": rho, "rmse": error}


def main_panels(axes, f, trace, kind):
    """Draw architecture, training, report associations, embedding and projections."""
    large = 1.5 if kind == "rnn" else 1.0
    # The architecture is a fixed vector diagram. Quantitative panels below are calculated afresh.
    axes[0].set_axis_off()
    layout = json.loads((DATA / (kind + "_layout.json")).read_text())
    width, height = layout["size"]
    fig = axes[0].figure
    for item in layout["architecture_paths"]:
        vertices = np.asarray(item["xy"], dtype=float) / [width, height]
        vertices[:, 1] = 1 - vertices[:, 1]
        patch = PathPatch(
            PlotPath(vertices, item["codes"]),
            facecolor=item["fill"],
            edgecolor=item["edge"],
            linewidth=item["lw"],
            capstyle={"square": "projecting"}.get(item["cap"], item["cap"]),
            joinstyle=item["join"],
            transform=fig.transFigure,
            clip_on=False,
        )
        fig.add_artist(patch)

    # The learning trace belongs to one investor; the right axis has its own scale.
    loss, reward = axes[1:3]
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

    # Move all four ratings belonging to a participant as one block in each permutation.
    cor = correlation_table(f, repeats=999)
    cor["adjusted_p"] = false_discovery_control(cor.p, method="bh")
    records = cor.set_index(["feature", "target"])
    for j, feature in enumerate(("N1", "N11", "N13")):
        for k, target in enumerate(TARGETS):
            ax = axes[3 + 2 * j + k]
            clean(ax)
            dots(ax, f[feature], f[target], TEAL, size=18)
            draw_bands(ax, interval_table(f[feature], f[target], f.subject), TEAL)
            row = records.loc[(feature, target)]
            ax.set(xlabel=feature, ylabel="Reported trustworthiness" if k == 0 else "Reported return (%)")
            ax.set_title(f"r = {row.r:.3f}; p = {row.adjusted_p:.4f}", loc="left", fontsize=18, pad=12)

    # Display the two correlations for each of the nineteen indices in the fixed order.
    ax = axes[9]
    clean(ax)
    xs = np.arange(19, dtype=float)
    xs[13:] += 0.9
    for k, (target, color) in enumerate(zip(TARGETS, (BLUE, ORANGE))):
        sub = records.xs(target, level="target").loc[SUMMARY_ORDER]
        bars = ax.bar(xs + (k - 0.5) * 0.36, sub.r, width=0.36, color=color, edgecolor="#333333", lw=0.3)
        for bar, q in zip(bars, sub.adjusted_p):
            if q < 0.05:
                bar.set_hatch("////")
    ax.axhline(0, color=GREY, lw=0.6)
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
    k, top, right, l, j = axes[10:15]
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
        ncol=2 if kind == "rnn" else 1,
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
    # Apply the supplementary figure's typography to the data axes as well.
    if kind == "rnn":
        for ax in axes[1:15]:
            for text in [
                ax.xaxis.label,
                ax.yaxis.label,
                ax.title,
                ax._left_title,
                *ax.texts,
                *ax.get_xticklabels(),
                *ax.get_yticklabels(),
            ]:
                text.set_fontsize(text.get_fontsize() * large)
    return cor, med[["subject", "group"]].assign(x=embedding[:, 0], y=embedding[:, 1])


def place_publication_labels(fig, axes, kind):
    """Place the recomputed statistics and unchanged labels at the published anchors."""
    layout = json.loads((DATA / (kind + "_layout.json")).read_text())
    w, h = layout["size"]
    annotation_groups = layout["annotations"]
    for index, (ax, labels) in enumerate(zip(axes, annotation_groups, strict=True)):
        # Resolve numerical titles from the newly rendered data rather than preserving values in templates.
        artists = [ax.title, ax._left_title, *ax.texts]
        computed = next(
            (t.get_text() for t in artists if "KS D = " in t.get_text() or "r = " in t.get_text()), None
        )
        for artist in [
            ax.xaxis.label,
            ax.yaxis.label,
            *artists,
            *ax.get_xticklabels(),
            *ax.get_yticklabels(),
        ]:
            artist.set_visible(False)
        if ax.get_legend():
            ax.get_legend().set_visible(False)
        for label in labels:
            s = dict(label)
            x, y, caption = s.pop("x"), s.pop("y"), s.pop("text")
            if s.pop("legend", False):
                # Draw the corresponding key at the same printed scale as its legend text.
                size = s["size"]
                cy = y - 0.33 * size
                if index == 9:
                    color = {"Reported trustworthiness": BLUE, "Reported return (%)": ORANGE}.get(
                        caption, "white"
                    )
                    rect = Rectangle(
                        ((x - 1.67 * size) / w, 1 - (cy + 0.35 * size) / h),
                        1.18 * size / w,
                        0.70 * size / h,
                        transform=fig.transFigure,
                        facecolor=color,
                        edgecolor=GREY if color == "white" else "none",
                        linewidth=0.5,
                        hatch="////" if color == "white" else None,
                    )
                    fig.add_artist(rect)
                else:
                    color = RED if caption == "ASD" else BLUE
                    line = index == 13
                    mark = Line2D(
                        [(x - 2.3 * size) / w, (x - 0.55 * size) / w] if line else [(x - 0.75 * size) / w],
                        [1 - cy / h, 1 - cy / h] if line else [1 - cy / h],
                        transform=fig.transFigure,
                        linestyle="-" if line else "none",
                        linewidth=0.8,
                        color=color,
                        marker=None if line else "o",
                        markersize=4.4,
                    )
                    fig.add_artist(mark)
            if caption == "$metric":
                if computed is None:
                    raise ValueError("Missing recomputed statistic for an annotated axis.")
                caption = computed
            fig.text(x / w, 1 - y / h, caption, va="baseline", rotation_mode="anchor", **s)


def run(kind):
    """Read arguments, render each fixed specification and write figure files and audit tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", "--output-dir", type=Path, default=Path(__file__).resolve().parents[2] / "output"
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Refit the public participant-level networks on CPU before plotting.",
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    name = NAMES[kind]
    audit = args.output / (name.replace(" ", "_") + "_tables")
    audit.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 18,
            "axes.labelsize": 20,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    fig, axes = canvas(kind)
    all_axes = axes
    scores, predictions = [], []
    with threadpool_limits(1):
        # Build input readouts for either the main model or the requested sensitivity experiments.
        if kind != "training":
            frame, trace = data_source("rnn" if kind == "rnn" else "gru", args)
        if kind in ("main", "rnn"):
            associations, embedding = main_panels(axes, frame, trace, kind)
            associations.to_csv(audit / "associations.csv", index=False)
            embedding.to_csv(audit / "embedding.csv", index=False)
            jobs = [("mn", fit_reports(frame, REPORT_FEATURES))]
            axes = axes[15:]
        elif kind == "behavior":
            jobs = [("ab", fit_reports(frame, BEHAVIOR))]
        elif kind == "regression":
            jobs = []
            for family, parameters in REGRESSION_ROWS:
                for value in parameters:
                    jobs.append((f"{family}_{value}", fit_reports(frame, REPORT_FEATURES, family, value)))
        else:
            jobs = []
            for parameter, values in TRAINING_ROWS:
                for value in values:
                    setting = f"{parameter}_{value}"
                    fit, _ = data_source("gru", args, {parameter: value}, setting)
                    jobs.append((setting, fit_reports(fit, REPORT_FEATURES)))
        for index, (setting, pred) in enumerate(jobs):
            predictions.append(
                pred[
                    ["subject", "condition", "group", *TARGETS, *["predicted_" + t for t in TARGETS]]
                ].assign(setting=setting)
            )
            for k, target in enumerate(TARGETS):
                multiple = 1.5 if kind in ("rnn", "regression", "training") else 1.0
                scores.append(
                    {"setting": setting, **draw_report(axes[2 * index + k], pred, target, multiple)}
                )
    pd.DataFrame(scores).to_csv(audit / "report_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(audit / "report_predictions.csv", index=False)
    place_publication_labels(fig, all_axes, kind)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(args.output / (name + "." + ext), facecolor="white", dpi=210)
    plt.close(fig)
    print(args.output / (name + ".svg"))
