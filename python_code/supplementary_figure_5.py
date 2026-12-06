"""Render the six rows of training sensitivity analyses for both M18 ratings."""

from pathlib import Path
from contextlib import ExitStack
from zipfile import ZipFile

import pandas as pd
from threadpoolctl import threadpool_limits
from shared.m18.publication import rating_grid, read_options, plot_predictions, save_rating_grid
from shared.m18.ratings import fit_reports
from shared.m18.settings import REPORT_FEATURES

ASSETS = Path(__file__).resolve().parent / "assets" / "supplementary_figure_5"
FIGURE_NAME = "Supplementary Figure 5"

# Each row varies one parameter of the common M18 fit.
TRAINING_ROWS = [
    ("a2c_weight", (0.3, 1, 5)),
    ("scalar_weight", (0.01, 0.05, 0.1)),
    ("network_weight", (0.03, 0.3, 1)),
    ("rollouts", (10, 20, 50)),
    ("protocol_draws", (10, 20, 50)),
    ("epochs", (100, 300, 1000)),
]


def main():
    """Build this figure from the fixed settings and write its numerical tables."""
    args = read_options(__doc__)
    audit = args.output / (FIGURE_NAME.replace(" ", "_") + "_tables")
    audit.mkdir(parents=True, exist_ok=True)
    row_names = ("A2C weight", "Scalar penalty weight", "Network penalty weight",
                 "A2C rollouts", "Simulated trustee trajectories", "Adam updates")
    headings = [f"{label} = {value:g}" for label, (_, values) in zip(row_names, TRAINING_ROWS, strict=True)
                for value in values]
    # Preserve the six rows' physical anchors in the manuscript's final artwork.
    row_tops = (82.0, 458.398439, 834.796878, 1211.195317, 1587.593756, 1963.9921949999998)
    fig, axes = rating_grid(headings, page_width=2720.24, row_tops=row_tops)
    with threadpool_limits(1), ExitStack() as inputs:
        # Each archived CSV retains the original public readouts for one setting.
        if not args.retrain:
            tables = inputs.enter_context(ZipFile(ASSETS / "m18_training_readouts.zip"))
        # Fit both rating targets under each of the eighteen training settings.
        jobs = []
        for parameter, values in TRAINING_ROWS:
            for value in values:
                setting = f"{parameter}_{value}"
                if args.retrain:
                    from shared.m18.training import train

                    frame, _ = train(args.output / "M18_fits" / setting, {parameter: value})
                else:
                    with tables.open(setting + ".csv") as table:
                        frame = pd.read_csv(table)
                jobs.append((setting, fit_reports(frame, REPORT_FEATURES)))
        plot_predictions(axes, jobs, audit, 1.5)

    save_rating_grid(fig, axes, args.output, FIGURE_NAME)


if __name__ == "__main__":
    main()
