"""Fisher separation across three durations of the staged game."""
import numpy as np
from shared.simulation.plotting import BLUE, curve, options, save, style
from shared.simulation.statistics import fisher_curve, load
import matplotlib.pyplot as plt


def draw_figure(data):
    style()
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    curves = [
        (f"stage_{n}", f"{n}–{n}–{n}", col) for n, col in [(10, BLUE), (30, "#aa3377"), (50, "#228833")]
    ]
    upper = 0
    for design, label, col in curves:
        vals = fisher_curve(data, design)
        upper = max(upper, vals[:, 2].max())
        curve(ax, np.arange(1, 11), vals, col, label)
    ax.set(
        xlim=(1, 10),
        xticks=range(1, 11),
        ylim=(0, upper * 1.06),
        xlabel="Games per simulated person",
        ylabel="Fisher criterion (between / within)",
    )
    ax.set_title("Fisher discriminant analysis", fontsize=15)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.1),
        frameon=False,
        ncols=3,
        columnspacing=1.5,
        fontsize=12,
    )
    return fig


def main():
    args = options(__doc__)
    data = load(args.simulation_data)
    figure = draw_figure(data)
    save(figure, args.output_dir, "Supplementary Figure 6")


if __name__ == "__main__":
    main()
