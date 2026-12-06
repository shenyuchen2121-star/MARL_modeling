"""Plot Main Figure 5: simulated trust games, input sensitivity and group separation."""
import json
from pathlib import Path
from io import BytesIO
import numpy as np
from scipy.stats import false_discovery_control
from PIL import Image
import pymupdf
from matplotlib.transforms import Bbox
from shared.simulation.plotting import BLUE, options, style
from shared.simulation.statistics import fisher_curve, load
from shared.simulation.settings import GROUPS, PARTNERS, FAMILIES, STAGE_NAMES
from shared.simulation.statistics import fisher_scores, quotient
import matplotlib.pyplot as plt

COLORS = {"BPD": "#009E73", "HC": "#EE9933"}
LAYOUT = Path(__file__).resolve().parent / "assets/main_figure_5/layout.json"


# Resample entire trajectories; replace undefined bootstrap means in panel b only.
def round_curves(data, variable):
    a = data["I10"][:, 0].astype(float) / 20 if variable == "investment" else data["sensitivity"]
    rng = np.random.default_rng(2026111202)
    draws = rng.integers(0, 25, (999, 2, 25))
    values = [a[data["group"] == g] for g in GROUPS]
    if variable == "sensitivity":
        while any(
            np.any(np.isfinite(vals[draws[:, k], 1:]).any(1).sum(0) < 999) for k, vals in enumerate(values)
        ):
            draws = np.concatenate([draws, rng.integers(0, 25, (128, 2, 25))])
    result = {}
    for k, (group, vals) in enumerate(zip(GROUPS, values)):
        # Round one and some resampled groups can have no defined sensitivity.
        samples = vals[draws[:, k]]
        def finite_mean(values, axis):
            total = np.nansum(values, axis=axis)
            count = np.isfinite(values).sum(axis=axis)
            return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)

        mean = finite_mean(vals, 0)
        boot = finite_mean(samples, 1)
        intervals = np.full((len(mean), 2), np.nan)
        for j, observed in enumerate(mean):
            if np.isfinite(observed):
                good = boot[np.isfinite(boot[:, j]), j][:999]
                intervals[j] = np.quantile(np.r_[observed, good], [0.025, 0.975])
        result[group] = np.column_stack([mean, intervals])
    return result


# Score the same 40 stratified half samples for each omitted family on its own full-cohort axis.
def ablation(data):
    rows = []
    for name in ["All", *FAMILIES]:
        include = [col.split("_")[0] != name for col in STAGE_NAMES]
        scores = fisher_scores(data["ablation"][:, include], data["group"])
        subset_scores = []
        for draw in data["subsets"]:
            g = data["group"][draw]
            subset_scores.append(quotient(*[scores[draw][g == group] for group in GROUPS]))
        rows.append(subset_scores)
    wide = np.array(rows).T
    diff = wide[:, 1:] - wide[:, :1]
    boot = np.random.default_rng(2026111204).integers(0, 40, (4000, 40))
    intervals = np.quantile(wide[boot].mean(1), [0.025, 0.975], axis=0)
    flips = np.random.default_rng(2026111205).choice([-1.0, 1.0], size=(49999, 40))
    p = (1 + (abs(flips @ diff / 40) >= abs(diff.mean(0)) - 1e-14).sum(0)) / 50000
    return wide, intervals, p, false_discovery_control(p)


# Paired simulator quantiles define the blocks for both group and within-partner comparisons.
def fixed_statistics(data):
    rng = np.random.default_rng(2026111119)
    flips = rng.choice([-1, 1], (49999, 25))
    boot = rng.integers(0, 25, (10000, 25))
    p_group, p_style, means = {}, {}, {}

    def sign_test(x):
        return (1 + (abs(flips @ x / 25) >= abs(x.mean()) - 1e-14).sum()) / 50000

    for j, name in enumerate(FAMILIES):
        for partner in PARTNERS:
            a, b = [data[f"points_{g}_{partner}"][:, j] for g in GROUPS]
            p_group[name, partner] = sign_test(b - a)
            for group, x in zip(GROUPS, (a, b)):
                means[name, partner, group] = (x, x.mean(), *np.quantile(x[boot].mean(1), [0.025, 0.975]))
                if partner != "neutral":
                    p_style[name, partner, group] = sign_test(x - data[f"points_{group}_neutral"][:, j])
    adjusted = [dict(zip(p, false_discovery_control(list(p.values())))) for p in (p_group, p_style)]
    return means, *adjusted


# Use the same four star thresholds in all supplementary and main plots.
def stars(p):
    return next(
        (s for limit, s in [(1e-4, "****"), (0.001, "***"), (0.01, "**"), (0.05, "*")] if p < limit), "ns"
    )


# Place a bracket above a pair of model readouts.
def bracket(ax, left, right, y, height, p, color):
    ax.plot([left, left, right, right], [y, y + height, y + height, y], color=color, lw=0.9)
    ax.text((left + right) / 2, y + height, stars(p), color=color, ha="center", va="bottom", fontsize=11)


# Show individual synthetic participants, matched contrasts and bootstrap intervals.
def fixed_panels(axes, data):
    means, group_q, style_q = fixed_statistics(data)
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
        for j, partner in enumerate(PARTNERS):
            for group, offset in zip(GROUPS, (-0.18, 0.18)):
                pts, mu, lo, hi = means[name, partner, group]
                x = j + offset
                color = COLORS[group]
                ax.bar(x, mu, width=0.30, color=color, alpha=0.23, label=group if j == 0 else None)
                ax.scatter(
                    x + rng.uniform(-0.11, 0.11, len(pts)), pts, s=13, color=color, alpha=0.65, linewidths=0, zorder=2
                )
                ax.errorbar(x, mu, yerr=[[mu - lo], [hi - mu]], fmt="_", capsize=3, color=color, markersize=9, lw=1.5, zorder=3)
                limits.extend([pts.min(), pts.max(), lo, hi])
        span = max(max(limits) - min(limits), 0.01)
        base = max(limits) + (0.10 if name == "N3" else 0.045) * span
        for j, partner in enumerate(PARTNERS):
            bracket(ax, j - 0.18, j + 0.18, base, 0.025 * span, group_q[name, partner], ".35")
        for level, (group, partner) in enumerate(
            (("BPD", "affiliative"), ("HC", "affiliative"), ("BPD", "aggressive"), ("HC", "aggressive"))
        ):
            off = -0.18 if group == "BPD" else 0.18
            a, b = sorted([1 + off, PARTNERS.index(partner) + off])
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
            xticklabels=[p.capitalize() for p in PARTNERS],
            ylabel=name,
            xlim=(-0.5, 2.5),
        )
        ax.set_title(title, fontsize=14, pad=7)
        ax.tick_params(axis="x", labelsize=11)
        if name == "N1":
            ax.legend(frameon=False, fontsize=10.5, loc="upper left", bbox_to_anchor=(0.01, 0.99), borderaxespad=0)


# The ten-game panel also has an independently registered final print layer.
def draw_partner_curves(ax, data):
    for name, col in zip(("stage_10", *PARTNERS), (BLUE, "#AA3377", "#888888", "#CC9900")):
        label = "10–10–10 (29)" if name == "stage_10" else name.capitalize() + " 10 rounds (11)"
        values = fisher_curve(data, name)
        x = np.arange(1, 11)
        ax.fill_between(x, values[:, 1], values[:, 2], color=col, alpha=0.15, lw=0)
        ax.plot(x, values[:, 0], color=col, label=label, lw=1.4)
    ax.set(
        xlim=(1, 10),
        xticks=range(1, 11),
        xlabel="Games per simulated person",
        ylabel="Fisher criterion (between / within)",
    )
    ax.set_title("Fisher discriminant analysis", fontsize=14)
    ax.axhline(0, color=".65", ls=":", lw=0.7)
    ax.legend(frameon=False, fontsize=10, loc="upper left")


# Reproduce the paper's three rows with the plotting areas measured from its final vector figure.
def main_figure(data, layout):
    style()
    fig = plt.figure(figsize=layout["figure_inches"], dpi=150)
    axes = [fig.add_axes(row["axes"]) for row in layout["panels"]]
    for ax, variable in zip(axes, ("investment", "sensitivity")):
        for phase, name, col in zip(range(3), PARTNERS, ("#009E73", ".5", "#D65A58")):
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
        for group, vals in round_curves(data, variable).items():
            x = np.arange(1, 31)
            sensitivity = variable == "sensitivity"
            ax.fill_between(x, vals[:, 1], vals[:, 2], color=COLORS[group],
                            alpha=0.18 if sensitivity else 0.17, zorder=2 if sensitivity else 1)
            ax.plot(x, vals[:, 0], color=COLORS[group], label=group, zorder=3 if sensitivity else 2)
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

    draw_partner_curves(axes[2], data)

    # Plot paired half-sample ablations and the five fixed-partner index panels.
    ax = axes[3]
    wide, ci, _, q = ablation(data)
    xx = np.arange(wide.shape[1])
    jitter = np.random.default_rng(2026111206).uniform(-0.14, 0.14, len(wide))
    for offset, row in zip(jitter, wide):
        ax.plot(xx + offset, row, color=BLUE, alpha=0.14, lw=0.45, zorder=1)
    span = wide.max() - wide.min()
    for k in xx:
        mu = wide[:, k].mean()
        ax.bar(k, mu, width=0.62, color=BLUE, alpha=0.22, zorder=2)
        ax.scatter(k + jitter, wide[:, k], s=11, color=BLUE, alpha=0.65, linewidths=0, zorder=3)
        ax.errorbar(k, mu, yerr=[[mu - ci[0, k]], [ci[1, k] - mu]], fmt="_", capsize=3, color=BLUE, markersize=10, lw=1.2, zorder=4)
        if k:
            ax.text(
                k,
                max(wide[:, k].max(), ci[1, k]) + 0.035 * span,
                stars(q[k - 1]),
                ha="center", va="bottom",
                fontsize=13,
            )
    ax.set(
        xlim=(-0.6, 11.6),
        xticks=xx,
        xticklabels=["All"] + ["−" + n for n in FAMILIES],
        xlabel="removed index",
        ylabel="Fisher criterion (between / within)",
        title="Half-sample FDA",
    )
    ax.axhline(0, color=".65", ls=":", lw=0.7)
    ax.title.set_fontsize(14)
    fixed_panels(axes[4:], data)
    for index, (ax, settings) in enumerate(zip(axes, layout["panels"])):
        ax.set_ylim(settings["ylim"])
        letter, (x, y) = layout["letters"][index]
        fig.text(x, y, letter, weight="bold", size=24, ha="left", va="top")
    return fig


# Align the two tall ablation labels beside their bars, just inside the visible y range.
def place_high_labels(figure, positions):
    for index, (x, y) in zip((6, 7), positions):
        label = figure.axes[3].texts[index - 1]
        label.set_position((x, y))
        label.set_ha("left")


# Register the ten-game panel on the final page independently, as in the published layout.
def final_curve_panel(data, layout):
    width, height = layout["panel_c_final_canvas_points"]
    panel = plt.figure(figsize=(width / 72, height / 72), dpi=150)
    panel.patch.set_visible(False)
    axes = layout["panel_c_final_axes"]
    ax = panel.add_axes(axes)
    draw_partner_curves(ax, data)
    ax.set_ylim(layout["panels"][2]["ylim"])
    return panel


# Attach the same freshly computed vector layer to the PDF without rasterizing the curves.
def save_pdf(figure, panel, layout, path):
    with BytesIO() as base, BytesIO() as overlay:
        figure.axes[2].set_visible(False)
        try:
            figure.savefig(base, format="pdf", bbox_inches=Bbox.from_bounds(*layout["pdf_bounds_inches"]),
                           facecolor="white")
        finally:
            figure.axes[2].set_visible(True)
        panel.savefig(overlay, format="pdf", dpi=220)
        with pymupdf.open(stream=base.getvalue(), filetype="pdf") as page_doc, \
             pymupdf.open(stream=overlay.getvalue(), filetype="pdf") as panel_doc:
            region = pymupdf.Rect(819.5, 0, page_doc[0].rect.width, 278)
            page_doc[0].show_pdf_page(region, panel_doc, 0, clip=region, keep_proportion=False)
            page_doc.save(path, garbage=3, deflate=True)


# Preserve lettering around the new x-axis on the original raster canvas.
def save_raster(figure, panel, layout, path):
    dpi = 220
    bounds = Bbox.from_bounds(*layout["raster_bounds_inches"])
    with BytesIO() as buffer:
        figure.savefig(buffer, format="png", dpi=dpi, bbox_inches=bounds, facecolor="white")
        buffer.seek(0)
        raster = Image.open(buffer).convert("RGBA")
    width, height = layout["panel_c_final_canvas_points"]
    axes = layout["panel_c_final_axes"]
    with BytesIO() as buffer:
        panel.savefig(buffer, format="png", dpi=dpi)
        buffer.seek(0)
        layer = Image.open(buffer).convert("RGBA")
    x, y, w, h = axes[0]*width, (1-axes[1]-axes[3])*height, axes[2]*width, axes[3]*height
    sx, sy = raster.width/width, raster.height/height
    for left, top, right, bottom in ((x-1, y-1, x+w+1, y+h+1), (x-5, y+h-1, width, y+h+22)):
        box = (max(0,int(left*sx)), max(0,int(top*sy)),
               min(raster.width,int(np.ceil(right*sx))), min(raster.height,int(np.ceil(bottom*sy))))
        tile = Image.new("RGBA", (box[2]-box[0], box[3]-box[1]), "white")
        tile.alpha_composite(layer.crop(box))
        raster.paste(tile, box)
    raster.save(path, dpi=(dpi, dpi))


def main():
    """Compute every statistic and export the three publication formats."""
    args = options(__doc__)
    data = load(args.simulation_data)
    layout = json.loads(LAYOUT.read_text(encoding="utf-8"))
    fig = main_figure(data, layout)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    place_high_labels(fig, layout["high_annotation_positions"]["vector"])
    bounds = Bbox.from_bounds(*layout["vector_bounds_inches"])
    fig.savefig(output / "Main Figure 5.svg", bbox_inches=bounds, facecolor="white")
    panel = final_curve_panel(data, layout)
    save_pdf(fig, panel, layout, output / "Main Figure 5.pdf")
    place_high_labels(fig, layout["high_annotation_positions"]["raster"])
    save_raster(fig, panel, layout, output / "Main Figure 5.png")
    plt.close(panel)
    plt.close(fig)


if __name__ == "__main__":
    main()
