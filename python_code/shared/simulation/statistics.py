"""Load external simulation readouts and compute the common Fisher curves."""
import numpy as np
from .settings import GROUPS


def load(path):
    """Read authorized, externally supplied simulation measurements."""
    with np.load(path, allow_pickle=False) as archive:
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
def fisher_curve(dataset, design, feature_reader=None):
    group = dataset["group"]
    draws = np.random.default_rng(2026111202).integers(0, 25, (999, 2, 25))
    results = []
    for games in range(1, 11):
        x = dataset[f"{design}_{games}"] if feature_reader is None else feature_reader(dataset, games)
        scores = fisher_scores(x, group)
        a, b = (scores[group == g] for g in GROUPS)
        observed = quotient(a, b)
        boot = quotient(a[draws[:, 0]], b[draws[:, 1]])
        results.append([observed, *np.quantile(np.r_[observed, boot], [0.025, 0.975])])
    return np.array(results)
