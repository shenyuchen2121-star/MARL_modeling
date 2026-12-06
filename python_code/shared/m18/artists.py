"""Publication drawing primitives and whole-participant uncertainty bands."""

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

BLUE = "#2878A5"
ORANGE = "#CE791F"
TEAL = "#237A71"
PINK = "#AA3974"
RED = "#B6524D"
GREY = "#6F7378"


# Compute pointwise fitted-mean and predictive intervals.
def interval_table(x, y, subjects, repeats=2000):
    """Original descriptive OLS and whole-participant bootstrap interval recipe."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    subjects = np.asarray(subjects)
    people = np.unique(subjects)
    ix = [np.flatnonzero(subjects == s) for s in people]
    assert len(set(map(len, ix))) == 1, "Equal rows per participant are required."
    ix = np.stack(ix)
    rng = np.random.default_rng(1)
    selected = ix[rng.integers(0, len(people), (repeats, len(people)))].reshape(repeats, -1)
    xb = x[selected]
    yb = y[selected]
    xm = xb.mean(1)
    ym = yb.mean(1)
    xc = xb - xm[:, None]
    yc = yb - ym[:, None]
    den = (xc * xc).sum(1)
    valid = den > 1e-14
    assert valid.sum() > repeats * 0.9
    slopes = (xc[valid] * yc[valid]).sum(1) / den[valid]
    intercepts = ym[valid] - slopes * xm[valid]
    xx = np.linspace(x.min(), x.max(), 100)
    fit = np.polyfit(x, y, 1)
    yy = np.polyval(fit, xx)
    curves = intercepts[:, None] + slopes[:, None] * xx
    ci = np.quantile(curves, [0.025, 0.975], axis=0)
    residual = y - np.polyval(fit, x)
    residual = (residual - residual.mean()) * np.sqrt(len(y) / (len(y) - 2))
    pi = np.array([np.quantile(curves[:, j, None] + residual, [0.025, 0.975]) for j in range(len(xx))]).T
    return pd.DataFrame(dict(x=xx, fit=yy, ci_low=ci[0], ci_high=ci[1], pi_low=pi[0], pi_high=pi[1]))


# Paint the prediction interval first and the confidence interval on top.
def draw_bands(ax, table, color):
    ax.fill_between(table.x, table.pi_low, table.pi_high, color="#FFF0DC", zorder=0)
    ax.plot(table.x, table.pi_low, color="#BB7A31", ls="-.", lw=0.55)
    ax.plot(table.x, table.pi_high, color="#BB7A31", ls="-.", lw=0.55)
    ax.fill_between(table.x, table.ci_low, table.ci_high, color="#DCECF2", zorder=1)
    ax.plot(table.x, table["fit"], color=color, lw=1.2, zorder=2)


# Use the publication axis and tick convention.
def clean(ax, labelsize=18):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#888888")
    ax.spines[["left", "bottom"]].set_linewidth(0.6)
    ax.tick_params(axis="both", labelsize=labelsize, length=0, pad=3)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.grid(False)


# Consolidate exact duplicates and encode their frequencies by marker area.
def dots(ax, x, y, color, size=25):
    q = (
        pd.DataFrame({"x": np.asarray(x), "y": np.asarray(y)})
        .groupby(["x", "y"], sort=False)
        .size()
        .reset_index(name="count")
    )
    ax.scatter(
        q.x, q.y, s=size * q["count"], c=color, edgecolor="white", linewidth=0.4, alpha=0.85, zorder=4
    )
    return q


# Normalize each diagnostic histogram by its own group size.
def hist_mass(ax, values, groups, horizontal=False, show_kde=True):
    values = np.asarray(values)
    groups = np.asarray(groups)
    lo, hi = values.min(), values.max()
    pad = max(hi - lo, 1e-9) * 0.08
    edges = np.linspace(lo - pad, hi + pad, 11)
    width = edges[1] - edges[0]
    centers = (edges[1:] + edges[:-1]) / 2
    grid = np.linspace(edges[0], edges[-1], 240)
    bandwidth = max(values.std(ddof=1) * len(values) ** (-1 / 5), 1e-8)
    rows = []
    for j, (group, col) in enumerate([("ASD", RED), ("HC", BLUE)]):
        v = values[groups == group]
        mass = np.histogram(v, edges)[0] / len(v)
        pos = centers + (j - 0.5) * 0.40 * width
        if horizontal:
            ax.barh(pos, mass, height=0.40 * width, color=col, alpha=0.55, linewidth=0)
        else:
            ax.bar(pos, mass, width=0.40 * width, color=col, alpha=0.55, linewidth=0)
        if show_kde:
            density = np.exp(-0.5 * ((grid[:, None] - v[None, :]) / bandwidth) ** 2).mean(1) / (
                np.sqrt(2 * np.pi) * bandwidth
            )
            if horizontal:
                ax.plot(density * width, grid, c=col, lw=0.8)
            else:
                ax.plot(grid, density * width, c=col, lw=0.8)
        rows.extend(
            dict(
                group=group,
                left=edges[k],
                right=edges[k + 1],
                probability=mass[k],
                n=len(v),
                bandwidth=bandwidth,
            )
            for k in range(10)
        )
    clean(ax, 15)
    if horizontal:
        ax.set_ylim(edges[0], edges[-1])
        ax.xaxis.set_major_locator(MaxNLocator(2))
    else:
        ax.set_xlim(edges[0], edges[-1])
        ax.yaxis.set_major_locator(MaxNLocator(3))
    return pd.DataFrame(rows)
