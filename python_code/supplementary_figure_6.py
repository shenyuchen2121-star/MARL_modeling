"""Fisher separation across three durations of the staged game."""

from shared.simulation.figures import supplement, options, save
from shared.simulation.statistics import load


# Recalculate statistics from individual simulated records and render all three figure formats.
def main():
    args = options(__doc__)
    data = load(args.simulation_data)
    figure = supplement(data, 6)
    save(figure, args.output_dir, "Supplementary Figure 6")


if __name__ == "__main__":
    main()
