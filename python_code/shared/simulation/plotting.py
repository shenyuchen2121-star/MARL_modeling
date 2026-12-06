"""Shared styles, interval curves and export options for the simulated-game figures."""
import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BLUE = "#4477AA"


def options(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--output-dir", "--output", type=Path, help="Output directory beside the simulation archive by default."
    )
    parser.add_argument(
        "--simulation-data", type=Path, required=True, help="Path to the authorized external simulation archive"
    )
    args = parser.parse_args()
    args.output_dir = args.output_dir or args.simulation_data.resolve().parent / "figure_outputs"
    return args


# Keep panel lettering as editable SVG text and use the manuscript's plotting style.
def style():
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 15,
            "axes.titlesize": 16,
            "axes.labelsize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "axes.edgecolor": ".5",
            "xtick.color": ".2",
            "ytick.color": ".2",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "lines.linewidth": 1.5,
        }
    )


# Export the same three scientific figure formats as the original delivery.
def save(fig, output, name, dpi=300):
    output.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(output / f"{name}.{ext}", dpi=dpi, facecolor="white")
    plt.close(fig)


# Draw one estimate and its pointwise interval at each round or game count.
def curve(ax, x, triplets, color, label, alpha=0.15):
    center, lower, upper = triplets.T
    ax.fill_between(x, lower, upper, color=color, alpha=alpha, linewidth=0)
    ax.plot(x, center, color=color, linewidth=1.5, label=label)
