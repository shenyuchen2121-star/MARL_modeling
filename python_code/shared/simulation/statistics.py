"""Compute participant-level contrasts, Fisher scores and intervals for the simulated games."""

from pathlib import Path
import json
import warnings

import numpy as np
from scipy.stats import false_discovery_control

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
GROUPS = ("BPD", "HC")
PARTNERS = ("affiliative", "neutral", "aggressive")
FAMILIES = PROTOCOL["indices"]
STAGE_NAMES = PROTOCOL["stage_indices"]


# This archive contains only simulated trajectories and model readouts for simulated people.
def load(path=None):
    with np.load(path or HERE / "simulated_cohort.npz", allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


# Project observations onto the unregularized axis estimated from the full cohort.
def fisher_scores(x, groups):
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    a, b = (x[groups == group] for group in GROUPS)
    residual = np.vstack([b - b.mean(0), a - a.mean(0)])
    if np.linalg.matrix_rank(residual) < x.shape[1]:
        raise ValueError("The within-group scatter has insufficient rank for classical FDA")
    _, singular, v = np.linalg.svd(residual, full_matrices=False)
    w = v.T @ ((v @ (b.mean(0) - a.mean(0))) / singular**2)
    w /= np.sqrt(np.sum((residual @ w) ** 2) / (len(x) - 2))
    return (x - (a.mean(0) + b.mean(0)) / 2) @ w


# Compute the between-class sum of squares relative to the pooled within-class sum.
def quotient(a, b):
    ma, mb = a.mean(-1, keepdims=True), b.mean(-1, keepdims=True)
    within = np.sum((a - ma) ** 2, -1) + np.sum((b - mb) ** 2, -1)
    n, m = a.shape[-1], b.shape[-1]
    return (n * m / (n + m)) * (ma - mb)[..., 0] ** 2 / within


# Preserve group membership and participant identity across all points on a curve.
def fisher_curve(dataset, design):
    group = dataset["group"]
    draws = np.random.default_rng(2026111202).integers(0, 25, (999, 2, 25))
    results = []
    for games in range(1, 11):
        x = behavior(dataset, games) if design == "behavior" else dataset[f"{design}_{games}"]
        scores = fisher_scores(x, group)
        a, b = (scores[group == g] for g in GROUPS)
        observed = quotient(a, b)
        boot = quotient(a[draws[:, 0]], b[draws[:, 1]])
        results.append([observed, *np.quantile(np.r_[observed, boot], [0.025, 0.975])])
    return np.array(results)


# Summarize each stage and game separately before averaging games within each person.
def behavior(data, games):
    i = data["I10"][:, :games]
    t = data["T10"][:, :games]
    ip = (i / 20).reshape(len(i), games, 3, 10)
    rp = np.divide(t, 3 * i, out=np.zeros_like(t), where=i > 0).reshape(ip.shape)
    phases = []
    for phase in range(3):
        a, b = ip[:, :, phase], rp[:, :, phase]
        phases.extend(
            [
                a.mean((1, 2)),
                np.abs(np.diff(a, axis=2)).mean((1, 2)),
                b.mean((1, 2)),
                np.abs(np.diff(b, axis=2)).mean((1, 2)),
            ]
        )
    return np.column_stack(phases).astype(float)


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
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(vals, axis=0)
            boot = np.nanmean(vals[draws[:, k]], axis=1)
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
