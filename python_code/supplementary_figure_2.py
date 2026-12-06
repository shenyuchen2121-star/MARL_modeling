"""Render the tanh RNN comparator with the published GRU analysis settings."""

import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits
from shared.m18.network_panels import (
    draw_architecture, draw_training, draw_associations, draw_summary, draw_group_separation,
)
from shared.m18.publication import (
    format_network_svg, prepare_canvas, print_svg_region, read_options, plot_predictions, place_publication_labels,
)
from matplotlib import pyplot as plt
from PIL import Image
from shared.m18.ratings import fit_reports
import torch
from torch import nn
from torch.nn import functional as F
from shared.marl import engine
from shared.m18.settings import REPORT_FEATURES

ASSETS = Path(__file__).resolve().parent / "assets" / "supplementary_figure_2"
FIGURE_NAME = "Supplementary Figure 2"


# The tanh comparator uses the candidate weights of the same untrained initializer.
class TanhCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.weight_ih = nn.Parameter(torch.empty(hidden_size, input_size))
        self.weight_hh = nn.Parameter(torch.empty(hidden_size, hidden_size))
        self.bias = nn.Parameter(torch.empty(hidden_size))

    def forward(self, x, h):
        return torch.tanh(F.linear(x, self.weight_ih, self.bias) + F.linear(h, self.weight_hh))


# Initialize the RNN from the candidate rows of the shared untrained weights.
class TanhModel(engine.RoleAwareModel):
    def load_untrained_initializer(self):
        super().load_untrained_initializer()
        source = torch.load(engine.INITIAL, weights_only=False, map_location="cpu")["state"]
        with torch.no_grad():
            for role in ("investor", "trustee"):
                cell = getattr(self, role).cell
                for key, parameter in cell.named_parameters():
                    tensor = source[f"{role}.cell.{key}"]
                    # Historical custom GRU stacks update/reset/candidate rows in this order.
                    rows = tensor[2 * self.cfg.hidden :]
                    assert rows.shape == parameter.shape
                    parameter.copy_(rows)




def export_comparison(fig, axes, layout, output):
    """Print the recomputed vector scene with Chromium, as in the published RNN comparison."""
    import pymupdf

    place_publication_labels(fig, axes, layout)
    svg = output / (FIGURE_NAME + ".svg")
    fig.savefig(svg, facecolor="white", dpi=210)
    plt.close(fig)
    # The enlarged RNN page resized the data panels as whole vector groups.
    # Applying their original transforms also scales marker outlines and hatch spacing.
    source = format_network_svg(svg.read_text(encoding="utf-8"), layout, hatch_offset=110.692427)
    for group, transform in layout["panel_transforms"].items():
        tag = f'<g id="{group}">'
        if source.count(tag) != 1:
            raise ValueError(f"Missing RNN panel: {group}")
        source = source.replace(tag, f'<g id="{group}" transform="{transform}">')
    svg.write_text(source, encoding="utf-8")
    w, h = layout["size"]
    printed = print_svg_region(source, (0, 0, w, h), browser_name="chrome")
    svg.with_suffix(".pdf").write_bytes(printed)

    # Rasterize the printed page at the same pixel dimensions as the other M18 network figure.
    width, height = round(w * 210 / 72), round(h * 210 / 72)
    with pymupdf.open(svg.with_suffix(".pdf")) as pdf:
        page = pdf[0]
        matrix = pymupdf.Matrix(width / page.rect.width, height / page.rect.height)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        image.crop((0, 0, width, height)).save(svg.with_suffix(".png"), dpi=(210, 210))
    print(svg)


def main():
    """Build this figure from the fixed settings and write its numerical tables."""
    args = read_options(__doc__)
    audit = args.output / (FIGURE_NAME.replace(" ", "_") + "_tables")
    audit.mkdir(parents=True, exist_ok=True)
    layout = json.loads((ASSETS / "layout.json").read_text(encoding="utf-8"))
    fig, axes = prepare_canvas(layout)
    with threadpool_limits(1):
        # Load the fitted M18 indices, or reproduce them from the participant trajectories.
        if args.retrain:
            from shared.m18.training import train

            frame, trace = train(args.output / "M18_fits" / "rnn", cell_types=(TanhCell, TanhModel))
        else:
            frame = pd.read_csv(ASSETS / "rnn.csv")
            trace = pd.read_csv(ASSETS / "rnn_trace.csv")

        # a–b: network architecture and the example participant's learning trace.
        draw_architecture(axes[0], layout)
        draw_training(axes[1:3], trace)

        # c–i: associations with trustworthiness and perceived repayment.
        correlations = draw_associations(axes[3:9], frame)
        draw_summary(axes[9], correlations, 1.5)
        # Use the GRU panel's axis limits for direct comparison of bar heights.
        axes[9].set_ylim(-0.6070196668486104, 0.9202425022890672)
        correlations.to_csv(audit / "associations.csv", index=False)

        # j–l: participant embedding and group separation.
        embedding = draw_group_separation(axes[10:15], frame, 1.5, legend_columns=2)
        embedding.to_csv(audit / "embedding.csv", index=False)

        # Match the printed RNN comparison typography.
        for ax in axes[1:15]:
            for text in [
                ax.xaxis.label,
                ax.yaxis.label,
                ax.title,
                ax._left_title,
                *ax.texts,
                *ax.get_xticklabels(),
                *ax.get_yticklabels(),
            ]:
                text.set_fontsize(text.get_fontsize() * 1.5)

        # m–n: predict both ratings in the held-out partner condition.
        jobs = [("mn", fit_reports(frame, REPORT_FEATURES))]
        plot_predictions(axes[15:], jobs, audit, 1.5)

    export_comparison(fig, axes, layout, args.output)


if __name__ == "__main__":
    main()
