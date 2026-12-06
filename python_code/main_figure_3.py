"""Train the fixed D14 investor models and draw conditional forecasts and eleven indices."""

import numpy as np
import pandas as pd
from scipy import stats
from shared.clinical.study import ClinicalStudy, options
from shared.clinical.forecast import batch, forecast
from shared.clinical.figure3_panels import render
from shared.marl.engine import neural_indices

GROUPS = ("BPD", "HC")
FEATURES = ["N1", "N2", "N3", "N4", "N5", "N6", "N7", "N10", "N11", "N12", "N13"]


# Panel a uses an observed HC record
def illustrative_trace(study):
    models, test = study.d14(589, 0.2)
    ix = next(i for i, r in enumerate(test) if r["id"] == "sheet2_315")
    example = pd.DataFrame(dict(round=range(1, 11), actual=test[ix]["investments"]))
    for g, model in zip(GROUPS, models):
        example[g] = forecast(model, test, 5)["mean"][ix, 0]
    return example


# Panel b uses the 3:2 split and always scores rounds 2 through 10.
def forecast_errors(study):
    models, test = study.d14(605, 0.4)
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
        models, test = study.d14(seed, 0.2)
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
