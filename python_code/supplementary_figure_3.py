"""Render the six behavioral indices and four-component PLS."""


import pandas as pd
from threadpoolctl import threadpool_limits
from shared.m18.publication import rating_grid, read_options, plot_predictions, save_rating_grid
from shared.m18.ratings import fit_reports
from shared.m18.settings import DATA, BEHAVIOR

FIGURE_NAME = "Supplementary Figure 3"


def main():
    """Build this figure from the fixed settings and write its numerical tables."""
    args = read_options(__doc__)
    audit = args.output / (FIGURE_NAME.replace(" ", "_") + "_tables")
    audit.mkdir(parents=True, exist_ok=True)
    fig, axes = rating_grid()
    with threadpool_limits(1):
        # Load the fitted M18 indices, or reproduce them from the participant trajectories.
        if args.retrain:
            from shared.m18.training import train

            frame, trace = train(args.output / "M18_fits" / "gru")
        else:
            frame = pd.read_csv(DATA / "gru.csv")

        # a–b: behavioral predictors for the two held-out ratings.
        jobs = [("ab", fit_reports(frame, BEHAVIOR))]
        plot_predictions(axes, jobs, audit, 1.0)

    save_rating_grid(fig, axes, args.output, FIGURE_NAME)


if __name__ == "__main__":
    main()
