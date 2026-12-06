"""Compute all displayed Figure 4 contrasts from fitted indices and subset outcomes."""

import itertools
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu
from .statistics import COHORTS, GROUPS, FEATURES, exact_mwu, fit_full_fda, projected_criterion, stars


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
