"""Train K08, K05 and T06 group models and render the twelve panels of Main Figure 2."""

import numpy as np
import pandas as pd
from shared.clinical.study import ClinicalStudy, options
from shared.clinical.forecast import batch, forecast
from shared.clinical.figure2_panels import draw_fig2
from shared.marl.engine import readout


def event_matrices(models, test):
    outcomes = {"coax": [], "repair": []}
    for group, model in zip(("BPD", "HC"), models):
        rows = [r for r in test if r["group"] == group]
        invest = np.array([r["investments"] for r in rows])
        repay = np.array([r["returns"] for r in rows])
        ip = forecast(model, rows, 5, "investor")["mean"][:, 0, :].copy()
        rp = forecast(model, rows, 5, "trustee")["mean"][:, 0, :]
        ip[:, :5] = invest[:, :5]
        actual = (invest > 0) & (invest <= 5) & (repay >= invest)
        coax = (invest > 0) & (invest <= 5) & (3 * invest * rp >= invest)
        prior = (ip > 0) & (ip <= 5) & (repay >= ip)
        outcomes["coax"].extend(zip(actual[:, 5:].any(1), coax[:, 5:].any(1)))
        outcomes["repair"].extend(
            zip((actual[:, 4:9] & (invest[:, 5:] > 5)).any(1), (prior[:, 4:9] & (ip[:, 5:] > 5)).any(1))
        )
    matrices = []
    for task, rows in outcomes.items():
        actual, pred = np.asarray(rows).T
        matrices.append(
            dict(
                task=task,
                TN=sum(~actual & ~pred),
                FP=sum(~actual & pred),
                FN=sum(actual & ~pred),
                TP=sum(actual & pred),
                accuracy=(actual == pred).mean(),
            )
        )
    return pd.DataFrame(matrices)


# Use the full group models for descriptive readouts and the holdout fits for panel d.
def main():
    study = ClinicalStudy(options(__doc__))
    cohorts = {}
    pairs = list(zip((("K08", "BPD"), ("K08", "HC")), study.full_k08()))
    pairs.extend(zip((("K05", "HC"), ("T06", "HC")), study.full_partner_conditions()))
    for (ds, group), model in pairs:
        rows = [r for r in study.records(ds) if r["group"] == group]
        cohorts[ds, group] = rows, readout(model, batch(rows, model.cfg))
    models, test = study.event_models()
    matrices = event_matrices(models, test)
    matrices.to_csv(study.output / "figure2_confusion_matrices.csv", index=False)
    draw_fig2(cohorts, matrices, study.output)


if __name__ == "__main__":
    main()
