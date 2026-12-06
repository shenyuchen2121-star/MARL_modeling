"""Statistical comparisons and discriminant projection for Figure 4."""

import itertools
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.stats import rankdata, mannwhitneyu, false_discovery_control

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
