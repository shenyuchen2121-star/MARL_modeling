"""Train the fixed D14 investor models and draw conditional forecasts and eleven indices."""

import numpy as np
import pandas as pd
from scipy import stats
from io import BytesIO

import matplotlib
import pymupdf
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from shared.clinical.study import ClinicalStudy, options
from shared.clinical.forecast import batch, forecast, split_records
from shared.marl.engine import neural_indices
from shared.clinical.style import FONT_RC, save_layered_png, stars, style


GROUPS = ("BPD", "HC")
FEATURES = ["N1", "N2", "N3", "N4", "N5", "N6", "N7", "N10", "N11", "N12", "N13"]


# Shared uniforms are pinned by diagnosis for each D14 split.
def d14(study, seed, test_fraction):
    train, test = split_records(study.records("D14"), seed, test_fraction)
    groups = [[r for r in train if r["group"] == g] for g in ("BPD", "HC")]
    keys = [f"D14/f{test_fraction:.1f}_s{seed:03d}/{g}" for g in ("BPD", "HC")]
    return study.paired_models(keys, groups, "investor", sampler="fixed_uniform_inverse_cdf"), test


# Panel a uses an observed HC record
def illustrative_trace(study):
    models, test = d14(study, 589, 0.2)
    ix = next(i for i, r in enumerate(test) if r["id"] == "sheet2_315")
    example = pd.DataFrame(dict(round=range(1, 11), actual=test[ix]["investments"]))
    for g, model in zip(GROUPS, models):
        example[g] = forecast(model, test, 5)["mean"][ix, 0]
    return example


# Panel b uses the 3:2 split and always scores rounds 2 through 10.
def forecast_errors(study):
    models, test = d14(study, 605, 0.4)
    actual = np.array([r["investments"] for r in test])
    labels = np.array([r["group"] for r in test])
    rows = []
    for g, model in zip(GROUPS, models):
        for horizon in range(1, 10):
            forecast_mean = forecast(model, test, 10 - horizon)["mean"][:, 0]
            mae = abs(forecast_mean[:, 1:] - actual[:, 1:]).mean(axis=1)
            for diagnosis in GROUPS:
                errors = mae[labels == diagnosis]
                rows.append(
                    dict(
                        train_group=g,
                        test_group=diagnosis,
                        unobserved=horizon,
                        mae=errors.mean(),
                        sem=stats.sem(errors),
                    )
                )
    return pd.DataFrame(rows)


# Compute one held-out group average per split and jointly sign-flip the 100 split differences.
def partition_summary(study):
    rows = []
    for seed in range(1, 101):
        models, test = d14(study, seed, 0.2)
        for group, model in zip(GROUPS, models):
            subset = [r for r in test if r["group"] == group]
            values = neural_indices(model, batch(subset, model.cfg))[FEATURES].astype(float)
            rows.append(dict(split=seed, group=group, **values.mean().to_dict()))
    data = pd.DataFrame(rows)
    differences = (
        data.query("group=='BPD'").set_index("split")[FEATURES]
        - data.query("group=='HC'").set_index("split")[FEATURES]
    )
    differences = differences.sort_index().to_numpy()
    signs = np.random.default_rng(2026111205).choice([-1.0, 1.0], size=(49999, len(differences)))
    observed = differences.mean(axis=0)
    null = signs @ differences / len(differences)
    p = ((np.abs(null) >= np.abs(observed) - 1e-14).sum(axis=0) + 1) / 50000
    q = stats.false_discovery_control(p, method="bh")
    return data, pd.DataFrame(
        dict(feature=FEATURES, standardized_difference=observed / differences.std(axis=0, ddof=1), p=p, q=q)
    )


# Draw the typeset heatmap annotations from the live test results. The published
# artwork used PDF glyphs for these nine cells; the two other cells use normal axes text.
def save_heatmap_png(fig, significance, output, dpi):
    anchors = {
        "N1": (1650.195070, 773.011169), "N2": (1918.173178, 773.025818),
        "N3": (1650.195070, 730.117030), "N4": (1918.173178, 730.117030),
        "N5": (1650.195070, 687.222891),
        "N12": (1650.195070, 644.343400), "N13": (1918.173178, 644.343400),
        "N10": (1784.184124, 517.805689), "N11": (1784.184124, 474.896901),
    }
    w, h = fig.get_size_inches() * 72
    glyphs = plt.figure(figsize=fig.get_size_inches())
    glyphs.patch.set_visible(False)
    try:
        for feature, (x, y) in anchors.items():
            artist = significance[feature]
            glyphs.text(
                x / w, y / h, artist.get_text(), fontsize=27, color=artist.get_color(),
                fontfamily="Times New Roman", va="baseline", ha="center",
            )
            artist.set_visible(False)
        with BytesIO() as pdf:
            glyphs.savefig(pdf, format="pdf", dpi=dpi)
            with pymupdf.open(stream=pdf.getvalue(), filetype="pdf") as document:
                image = save_layered_png(fig, None, fig.axes[-5:], dpi)
                for feature, (x, y) in anchors.items():
                    baseline = h - y
                    tile = document[0].get_pixmap(
                        matrix=pymupdf.Matrix(dpi / 72, dpi / 72), alpha=True,
                        clip=pymupdf.Rect(x - 34, baseline - 24, x + 34, baseline + 2),
                    )
                    alpha = np.frombuffer(tile.samples, np.uint8).reshape(tile.height, tile.width, 4)[:, :, 3]
                    color = tuple(round(v * 255) for v in to_rgba(significance[feature].get_color()))
                    image.paste(color, (tile.x, tile.y, tile.x + tile.width, tile.y + tile.height), Image.fromarray(alpha))
                image.save(output, dpi=(dpi, dpi))
    finally:
        plt.close(glyphs)
        for feature in anchors:
            significance[feature].set_visible(True)


# Use the same axes extents and letter baselines as the final vector artwork.
def render(example, curves, points, tests, output):
    w, h = 2063.682232, 946.142753
    plt.rcParams.update(FONT_RC)
    plt.rcParams.update({"font.size": 26, "axes.labelsize": 26, "axes.titlesize": 26})
    fig = plt.figure(figsize=(w / 72, h / 72))
    a = fig.add_axes([0.0382942677798792, 0.544157854758678, 0.275006341416594, 0.36951782842588077])
    b = fig.add_axes([0.3567078113768261, 0.544157854758678, 0.30000634141659405, 0.36951782842588077])
    c = fig.add_axes([0.7347090519360365, 0.486090767434611, 0.25970869328555557, 0.38535430678699])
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

    significance = {}

    def cell(feature, x, y, width):
        val = ss.at[feature, "standardized_difference"]
        c.add_patch(Rectangle((x, y), width, 1, fc=cmap(norm(val)), ec="white", lw=2))
        significance[feature] = c.text(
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
    cax = fig.add_axes([0.7347090519360365, 0.9274006310975202, 0.25970869328555557, 0.01583647836110924])
    style(cax, 24)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.tick_params(labelsize=21, length=3)
    cb.ax.xaxis.set_major_locator(MaxNLocator(5))
    box = cax.get_position()
    fig.text(box.x0, box.y0 - 0.009, "HC higher", ha="left", va="top", fontsize=23, c="#4477AA")
    fig.text(box.x1, box.y0 - 0.009, "BPD higher", ha="right", va="top", fontsize=23, c="#B35265")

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
    for ext in ("svg", "pdf"):
        fig.savefig(output / f"Main Figure 3.{ext}", dpi=210)
    # The published lower row was rasterized on transparent stock.
    save_heatmap_png(fig, significance, output / "Main Figure 3.png", 210)
    plt.close(fig)


# Write figure panels and the numerical summaries used in them.
def main():
    study = ClinicalStudy(options(__doc__))
    example = illustrative_trace(study)
    curves = forecast_errors(study)
    points, tests = partition_summary(study)
    curves.to_csv(study.output / "figure3_forecast_curves.csv", index=False)
    tests.to_csv(study.output / "figure3_index_tests.csv", index=False)
    points.to_csv(study.output / "figure3_partition_means.csv", index=False)
    render(example, curves, points, tests, study.output)


if __name__ == "__main__":
    main()
