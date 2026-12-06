"""Fisher separation from 29 neural and 12 behavioral indices in identical simulated games."""
import numpy as np
from shared.simulation.plotting import BLUE, curve, options, save, style
from shared.simulation.statistics import fisher_curve, load
import matplotlib.pyplot as plt


# Summarize each stage and game separately before averaging games within each person.
def behavior(data, games):
    i = data["I10"][:, :games]
    t = data["T10"][:, :games]
    ip = (i / 20).reshape(len(i), games, 3, 10)
    rp = np.divide(t, 3 * i, out=np.zeros_like(t), where=i > 0).reshape(ip.shape)
    phases = []
    for phase in range(3):
        a, b = ip[:, :, phase], rp[:, :, phase]
        phases.extend(
            [
                a.mean((1, 2)),
                np.abs(np.diff(a, axis=2)).mean((1, 2)),
                b.mean((1, 2)),
                np.abs(np.diff(b, axis=2)).mean((1, 2)),
            ]
        )
    return np.column_stack(phases).astype(float)


def draw_figure(data):
    style()
    fig, ax = plt.subplots(figsize=(7.2, 4.65))
    fig.subplots_adjust(left=0.126, right=0.975, bottom=0.15, top=0.90)
    curves = [("stage_10", "29 neural indices", BLUE), ("behavior", "12 behavioral indices", "#AA3377")]
    upper = 0
    for design, label, col in curves:
        vals = fisher_curve(data, design, behavior if design == "behavior" else None)
        upper = max(upper, vals[:, 2].max())
        curve(ax, np.arange(1, 11), vals, col, label)
    ax.set(
        xlim=(1, 10),
        xticks=range(1, 11),
        ylim=(0, upper * 1.09),
        xlabel="Games per simulated person",
        ylabel="Fisher criterion (between / within)",
    )
    ax.set_title("Fisher discriminant analysis · 10–10–10", fontsize=14)
    ax.legend(loc="upper left", frameon=False, fontsize=12)
    return fig


def main():
    args = options(__doc__)
    data = load(args.simulation_data)
    figure = draw_figure(data)
    save(figure, args.output_dir, "Supplementary Figure 7")


if __name__ == "__main__":
    main()
