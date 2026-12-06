"""Main Figure 4. Compare investor and trustee roles across partner types."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.stats import false_discovery_control, mannwhitneyu, rankdata

from shared.marl import engine

# Index order and diagnostic groups used throughout this figure.
FEATURES = ["N1", "N2", "N3", "N4", "N5", "N6", "N7", "N10", "N11", "N12", "N13"]
COHORTS = ["investor_computer", "trustee_computer", "trustee_human"]
GROUPS = ["BPD", "HC"]
LABELS = dict(zip(COHORTS, ["participant–computer", "computer–participant", "HC–participant"]))
_allocations = {}


# Exact two-sided label allocations and significance symbols.
def stars(q):
    return "****" if q < 0.0001 else "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "ns"


def exact_mwu(a, b):
    """Enumerate the full conditional rank-label distribution, also with ties."""
    na, nb = len(a), len(b)
    key = (na, nb)
    if key not in _allocations:
        _allocations[key] = np.asarray(list(itertools.combinations(range(na + nb), na)), dtype=np.int16)
    ranks = rankdata(np.r_[a, b], method="average")
    observed = float(ranks[:na].sum() - na * (na + 1) / 2)
    null = ranks[_allocations[key]].sum(1) - na * (na + 1) / 2
    low = float(np.mean(null <= observed + 1e-12))
    high = float(np.mean(null >= observed - 1e-12))
    pv = min(1.0, 2 * min(low, high))
    ties = len(np.unique(np.r_[a, b])) < na + nb
    if not ties:
        check = mannwhitneyu(a, b, alternative="two-sided", method="exact")
        np.testing.assert_allclose(observed, float(check.statistic), rtol=0, atol=1e-12)
        np.testing.assert_allclose(pv, float(check.pvalue), rtol=0, atol=1e-12)
    return observed, pv, len(null), ties


# Fit a common discriminant axis, then evaluate between/within scatter.
def projected_criterion(scores, labels):
    za = scores[np.asarray(labels) == "BPD"]
    zb = scores[np.asarray(labels) == "HC"]
    na, nb = len(za), len(zb)
    assert na >= 2 and nb >= 2
    sw = float(((za - za.mean()) ** 2).sum() + ((zb - zb.mean()) ** 2).sum())
    sb = float(na * nb / (na + nb) * (zb.mean() - za.mean()) ** 2)
    assert sw > 0
    return dict(
        n_BPD=na,
        n_HC=nb,
        within_scatter=sw,
        between_scatter=sb,
        fisher_J=sb / sw,
        within_over_between=sw / sb,
        projected_mean_BPD=float(za.mean()),
        projected_mean_HC=float(zb.mean()),
        projected_SD_BPD=float(za.std(ddof=1)),
        projected_SD_HC=float(zb.std(ddof=1)),
    )


# Standardize eleven indices and solve the unregularized two-group discriminant problem.
def fit_full_fda(data, cohort):
    raw = data[FEATURES].to_numpy(float)
    mean, sd = raw.mean(0), raw.std(0, ddof=0)
    assert np.all(sd > 0)
    x = (raw - mean) / sd
    mask = data.group.eq("HC").to_numpy()
    a, b = x[~mask], x[mask]
    na, nb = len(a), len(b)
    ma, mb = a.mean(0), b.mean(0)
    residual = np.r_[a - ma, b - mb]
    sw = residual.T @ residual
    delta = mb - ma
    sb = (na * nb / (na + nb)) * np.outer(delta, delta)
    ev = np.linalg.eigvalsh(sw)
    assert np.linalg.matrix_rank(sw) == 11 and ev[0] > 0
    w = np.linalg.solve(sw, delta)
    w /= np.sqrt(w @ sw @ w / (len(data) - 2))
    assert w @ delta > 0
    midpoint = (ma + mb) / 2
    scores = (x - midpoint) @ w
    result = projected_criterion(scores, data.group.to_numpy())
    optimum = float(eigh(sb, sw, eigvals_only=True)[-1])
    assert np.isclose(result["fisher_J"], optimum, rtol=1e-10, atol=1e-10)
    assert np.isclose(result["within_scatter"], len(data) - 2, rtol=1e-10)
    # Unit invariance: the classical full-rank optimum is unchanged in raw units.
    ra, rb = raw[~mask], raw[mask]
    re = np.r_[ra - ra.mean(0), rb - rb.mean(0)]
    rd = rb.mean(0) - ra.mean(0)
    rw = np.linalg.solve(re.T @ re, rd)
    raw_j = na * nb / (na + nb) * (rw @ rd) ** 2 / (rw @ (re.T @ re) @ rw)
    assert np.isclose(result["fisher_J"], raw_j, rtol=1e-8, atol=1e-10)
    result.update(
        cohort=cohort,
        condition=LABELS[cohort],
        dimensions=11,
        within_rank=11,
        within_condition_number=float(ev[-1] / ev[0]),
        min_within_eigenvalue=float(ev[0]),
        features=",".join(FEATURES),
        direction_fitted_on="All original records of this condition",
        regularization=False,
        per_record_MARL_fitting_uses_diagnosis=False,
    )
    coefficients = pd.DataFrame(
        dict(
            cohort=cohort,
            index=FEATURES,
            standardization_mean=mean,
            standardization_SD=sd,
            coefficient_z=w,
            midpoint_z=midpoint,
            coefficient_raw=w / sd,
        )
    )
    coefficients["raw_intercept"] = -float((mean / sd + midpoint) @ w)
    scores_frame = data[["record", "cohort", "group"]].copy()
    scores_frame["FDA_score"] = scores
    x_frame = data[["record", "cohort", "group"]].copy()
    x_frame[FEATURES] = x
    return result, coefficients, scores_frame, x_frame, w


# Reuse the acquisition order of the private export when applying fixed partitions.
SETS = dict(zip(COHORTS, ["D14", "unresolved_32", "K08"]))
SIZES = dict(zip(COHORTS, [(195, 284), (7, 8), (55, 38)]))


def load_records(path):
    """Read the external canonical JSON; preserve its row order and stable IDs."""
    rows = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    cells = {}
    for cohort, dataset in SETS.items():
        for group, count in zip(GROUPS, SIZES[cohort]):
            cell = [r for r in rows if r["dataset"] == dataset and r["group"] == group]
            if len(cell) != count or len({r["id"] for r in cell}) != count:
                raise ValueError(
                    f"{cohort}/{group} needs {count} uniquely identified records in source order."
                )
            for row in cell:
                i, r = np.asarray(row["investments"]), np.asarray(row["returns"])
                if (
                    i.shape != (10,)
                    or r.shape != (10,)
                    or row["endowment"] != 20
                    or row["multiplier"] != 3
                    or not np.isfinite([i, r]).all()
                    or (i < 0).any()
                    or (i > 20).any()
                    or (r < 0).any()
                    or (r > 3 * i + 1e-6).any()
                ):
                    raise ValueError(f"Invalid ten-round interaction in {cohort}/{group}.")
            cells[cohort, group] = cell
    return cells


def configuration(role):
    """Load the shared model coefficients and set the role of interest."""
    settings = Path(__file__).resolve().parent / "assets" / "main_figure_4" / "model_config.json"
    cfg = json.loads(settings.read_text(encoding="utf-8"))
    return engine.ModelConfig(**dict(cfg, interested_role=role))


def group_fits(cells, work, device, private_dir):
    """Fit group policies to disjoint subsets or whole-group-minus-one subsets."""
    memberships = json.loads((private_dir / "group_memberships.json").read_text())
    out = []
    for cohort in COHORTS:
        role = "investor" if cohort == "investor_computer" else "trustee"
        cfg = configuration(role)
        jobs = [j for j in memberships if j["cohort"] == cohort]
        # Leave-one-out fits each start from the same CPU sampler state.
        batches = [[j] for j in jobs] if cohort == "trustee_computer" else [jobs]
        for batch_number, jobs_in_batch in enumerate(batches):
            dest = work / "group" / cohort / str(batch_number)
            dest.mkdir(parents=True, exist_ok=True)
            inputs, payoffs = [], []
            for job in jobs_in_batch:
                cell = cells[cohort, job["group"]]
                subset = [cell[k] for k in job["positions"]]
                i = np.asarray([r["investments"] for r in subset], dtype=float)
                r = np.asarray([r["returns"] for r in subset], dtype=float)
                inputs.append(engine.make_batch(i, r, cfg))
                payoffs.append(np.mean(20 - i + r if role == "investor" else 3 * i - r))
            ids = [j["job"] for j in jobs_in_batch]
            checkpoints = engine.train_many(inputs, cfg, dest, ids, device=device)
            for job, cp, model_input, payoff in zip(jobs_in_batch, checkpoints, inputs, payoffs):
                model = engine.load_model(cp)
                values = engine.neural_indices(model, model_input).mean().to_dict()
                values["human_log_inverse_temperature"] = values["N10" if role == "investor" else "N11"]
                values["human_observed_payoff"] = payoff
                for key, value in values.items():
                    out.append(
                        dict(
                            cohort=cohort,
                            group=job["group"],
                            replicate=job["replicate"],
                            job=job["job"],
                            index=key,
                            value=value,
                        )
                    )
    return pd.DataFrame(out)


def augment(row):
    """Keep one observed history and draw 29 feasible local perturbations."""
    key = hashlib.sha256(("2026111720|" + row["id"]).encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
    i = np.tile(np.asarray(row["investments"], float), (30, 1))
    r = np.tile(np.asarray(row["returns"], float), (30, 1))
    for t, (iv, rv) in enumerate(zip(i[0], r[0])):
        # Draw uniformly from the joint feasible tenth-unit grid.
        ig = (
            np.arange(
                max(0, int(np.ceil(10 * (iv - 0.5) - 1e-8))),
                min(200, int(np.floor(10 * (iv + 0.5) + 1e-8))) + 1,
            )
            / 10
        )
        rg = (
            np.arange(
                max(0, int(np.ceil(10 * (rv - 0.5) - 1e-8))), int(np.floor(10 * (rv + 0.5) + 1e-8)) + 1
            )
            / 10
        )
        ai, ar = np.meshgrid(ig, rg, indexing="ij")
        valid = ar <= 3 * ai + 1e-10
        pairs = np.column_stack([ai[valid], ar[valid]])
        i[1:, t], r[1:, t] = pairs[rng.integers(len(pairs), size=29)].T
    return i, r


def individual_fits(cells, work, device):
    """Fit records independently, then use diagnosis to form matched FDA panels."""
    means = []
    for role in ["investor", "trustee"]:
        group_rows = [
            (r, cohort, group)
            for (cohort, group), records in cells.items()
            if (cohort == "investor_computer") == (role == "investor")
            for r in records
        ]
        group_rows.sort(key=lambda v: hashlib.sha256(("order|" + v[0]["id"]).encode()).hexdigest())
        cfg = configuration(role)
        for start in range(0, len(group_rows), 64):
            current = group_rows[start : start + 64]
            folder = work / "individual" / role / str(start)
            folder.mkdir(parents=True, exist_ok=True)
            inputs = []
            for row, _, _ in current:
                i, r = augment(row)
                observed = np.zeros_like(r)
                observed[0] = 1
                inputs.append(
                    engine.make_batch(
                        i, r, cfg, return_observed=observed, return_likelihood_weight=np.ones_like(r)
                    )
                )
            ids = ["individual_" + row["id"] for row, _, _ in current]
            checkpoints = engine.train_many(inputs, cfg, folder, ids, device=device)
            for (row, cohort, group), model_input, cp in zip(current, inputs, checkpoints):
                model = engine.load_model(cp, device=device)
                fitted = engine.neural_indices(model, model_input)[FEATURES].mean().to_dict()
                means.append(dict(record=row["id"], cohort=cohort, group=group, **fitted))
    # Draw one fixed matched sample per setting, using the original identifier sort.
    fitted = pd.DataFrame(means)
    rng = np.random.default_rng(20261122)
    matched = []
    for cohort in COHORTS:
        for group, n in zip(GROUPS, [7, 8]):
            cell = fitted[fitted.cohort.eq(cohort) & fitted.group.eq(group)].sort_values("record")
            which = np.arange(n) if len(cell) == n else np.sort(rng.choice(len(cell), n, replace=False))
            matched.append(cell.iloc[which])
    return pd.concat(matched, ignore_index=True)


# Calculate group comparisons and their uncertainty.
def group_statistics(points):
    """Compute mean ± sample SD and the two families of exploratory rank tests."""
    summary = (
        points.groupby(["index", "cohort", "group"])
        .value.agg(["mean", "std"])
        .rename(columns={"std": "sd"})
    )
    summary["lower"], summary["upper"] = summary["mean"] - summary.sd, summary["mean"] + summary.sd
    rows = []
    for metric in FEATURES + ["human_log_inverse_temperature", "human_observed_payoff"]:
        table = points[points["index"].eq(metric)]
        comparisons = [("BPD_vs_HC", i, c, "BPD", c, "HC") for i, c in enumerate(COHORTS)]
        for i, (group, target) in enumerate([("BPD", 0), ("HC", 0), ("BPD", 2), ("HC", 2)]):
            comparisons.append(("Across_conditions", i, COHORTS[target], group, COHORTS[1], group))
        for family, position, c1, g1, c2, g2 in comparisons:
            a = table[table.cohort.eq(c1) & table.group.eq(g1)].value.to_numpy()
            b = table[table.cohort.eq(c2) & table.group.eq(g2)].value.to_numpy()
            _, p, _, _ = exact_mwu(a, b)
            rows.append(dict(index=metric, family=family, position=position, p=p))
    tests = pd.DataFrame(rows)
    tests["q"] = tests.groupby("family").p.transform(false_discovery_control)
    tests["stars"] = tests.q.map(stars)
    return summary.reset_index(), tests


def discriminant_statistics(matched):
    """Fit each FDA direction on all 15 records; reuse it on all 56 retained subsets."""
    values, projected, full = [], [], {}
    for cohort in COHORTS:
        group = matched[matched.cohort.eq(cohort)].reset_index(drop=True)
        result, _, scores, _, _ = fit_full_fda(group, cohort)
        full[cohort] = result
        projected.append(scores)
        bpd = scores.index[scores.group.eq("BPD")]
        hc = scores.index[scores.group.eq("HC")]
        if (len(bpd), len(hc)) != (7, 8):
            raise ValueError("Each matched panel requires seven BPD and eight HC records.")
        for i, j in itertools.product(bpd, hc):
            kept = scores.drop(index=[i, j])
            row = projected_criterion(kept.FDA_score.to_numpy(), kept.group.to_numpy())
            values.append(dict(cohort=cohort, fisher_J=row["fisher_J"]))
    values = pd.DataFrame(values)
    summary = (
        values.groupby("cohort", sort=False)
        .fisher_J.agg(["mean", "std"])
        .rename(columns={"std": "sd"})
        .reset_index()
    )
    # These tests describe overlapping subset scores; they are not independent subject tests.
    contrasts = []
    for a, b in itertools.combinations(COHORTS, 2):
        test = mannwhitneyu(
            values.loc[values.cohort.eq(a), "fisher_J"],
            values.loc[values.cohort.eq(b), "fisher_J"],
            method="asymptotic",
        )
        contrasts.append(dict(cohort_a=a, cohort_b=b, p=test.pvalue))
    tests = pd.DataFrame(contrasts)
    tests["stars"] = [stars(q) for q in false_discovery_control(tests.p)]
    scores = pd.concat(projected, ignore_index=True)
    extent = 1.1 * scores.loc[scores.cohort.isin(COHORTS[:2]), "FDA_score"].abs().max()
    return values, summary, tests, scores, full, (-extent, extent)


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


# Read the requested private inputs and generate all six panels.
def main():
    """Plot the published readouts or refit from a separately supplied private file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--output", type=Path, help="Output directory beside the private readouts by default.")
    parser.add_argument(
        "--records", type=Path, help="Optional authorized canonical interaction JSON for a complete refit."
    )
    parser.add_argument(
        "--work-dir", type=Path, help="Directory for private refit checkpoints. Required with --records."
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--private-dir", type=Path, required=True,
                        help="External folder with fitted readouts or the group membership specification for refitting.")
    args = parser.parse_args()
    if args.records:
        if args.work_dir is None:
            parser.error("Specify --work-dir for private refit artifacts.")
        cells = load_records(args.records)
        points = group_fits(cells, args.work_dir, args.device, args.private_dir)
        features = individual_fits(cells, args.work_dir, args.device)
    else:
        points = pd.read_csv(args.private_dir / "group_readouts.csv")
        features = pd.read_csv(args.private_dir / "matched_model_indices.csv")
    # Reproduce the jitter order assigned to the archived fitted groups.
    summary, tests = group_statistics(points)
    fda = discriminant_statistics(features)
    render(points, summary, tests, *fda, args.output_dir or args.private_dir.resolve() / "figure_outputs")


if __name__ == "__main__":
    main()
