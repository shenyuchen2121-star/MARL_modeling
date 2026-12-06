"""Predict K10 repayments with the two full K08 trustee fits used for Main Figure 2."""

import numpy as np
import pandas as pd

from shared.clinical.study import ClinicalStudy, options
from shared.clinical.forecast import forecast
from shared.clinical.external_forecast_plot import render


# Convert predicted repayment proportions to currency before averaging absolute errors.
def curves(models, target):
    investment = np.asarray([r["investments"] for r in target], dtype=float)
    repayment = np.asarray([r["returns"] for r in target], dtype=float)
    diagnosis = np.asarray([r["group"] for r in target])
    rows = []
    for train, model in zip(("BPD", "HC"), models):
        for horizon in range(1, 10):
            proportion = forecast(model, target, 10 - horizon, role="trustee")["mean"][:, 0, :]
            absolute = abs(3 * investment * proportion - repayment)
            error = absolute[:, 1:].mean(axis=1)
            for test in ("ADHD", "ASD", "MDD"):
                data = error[diagnosis == test]
                rows.append(
                    dict(
                        k=horizon,
                        train_group=train,
                        test_group=test,
                        mean=data.mean(),
                        sem=data.std(ddof=1) / np.sqrt(len(data)),
                        count=len(data),
                    )
                )
    return pd.DataFrame(rows)


# Apply each frozen policy to the same 40 records and display record-level SEM.
def main():
    study = ClinicalStudy(options(__doc__))
    table = curves(study.full_k08(), study.records("K10"))
    table.to_csv(study.output / "supplementary_1_curves.csv", index=False)
    render(table, study.output)


if __name__ == "__main__":
    main()
