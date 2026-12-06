"""Simulated trust games, neural sensitivity and differences between simulated groups."""

from shared.simulation.figures import main_figure, options, save
from shared.simulation.statistics import load


# Recalculate statistics from individual simulated records and render all three figure formats.
def main():
    args = options(__doc__)
    data = load(args.simulation_data)
    figure = main_figure(data)
    save(figure, args.output_dir, "Main Figure 5", dpi=220)


if __name__ == "__main__":
    main()
