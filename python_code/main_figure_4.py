"""Main Figure 4. Compare BPD and HC across participant roles and partner types."""

import argparse
from pathlib import Path

import pandas as pd
from shared.roles.analysis import group_statistics, discriminant_statistics
from shared.roles.plot import render

# Included files contain fitted indices and plotted aggregate outcomes only.
DATA = Path(__file__).resolve().parent / "shared" / "roles"


def main():
    """Plot the published readouts or refit from a separately supplied private file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--output", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--records", type=Path, help="Optional authorized canonical interaction JSON for a complete refit."
    )
    parser.add_argument(
        "--work-dir", type=Path, help="Directory for private refit checkpoints. Required with --records."
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if args.records:
        if args.work_dir is None:
            parser.error("Specify --work-dir for private refit artifacts.")
        from shared.roles.training import load_records, group_fits, individual_fits

        cells = load_records(args.records)
        points = group_fits(cells, args.work_dir, args.device)
        features = individual_fits(cells, args.work_dir, args.device)
    else:
        points = pd.read_csv(DATA / "group_readouts.csv")
        features = pd.read_csv(DATA / "matched_model_indices.csv")
    # Reproduce the jitter order assigned to the archived fitted groups.
    summary, tests = group_statistics(points)
    fda = discriminant_statistics(features)
    render(points, summary, tests, *fda, args.output_dir)


if __name__ == "__main__":
    main()
