"""Render the M18 GRU analyses of reported trustworthiness and repayment."""

import json
from pathlib import Path

import pandas as pd
import pymupdf
from matplotlib import pyplot as plt
from PIL import Image
from threadpoolctl import threadpool_limits
from shared.m18.network_panels import (
    draw_architecture, draw_training, draw_associations, draw_summary, draw_group_separation,
)
from shared.m18.publication import (
    bind_fonts, format_network_svg, place_publication_labels, plot_predictions, prepare_canvas,
    print_svg_region, read_options,
)
from shared.m18.ratings import fit_reports
from shared.m18.settings import DATA, REPORT_FEATURES

ASSETS = Path(__file__).resolve().parent / "assets" / "main_figure_1"
FIGURE_NAME = "Main Figure 1"


def export_figure(fig, axes, layout, output):
    """Assemble the correlation and embedding windows from the independently computed plots."""
    name = output / FIGURE_NAME
    bind_fonts(fig)
    for ext in (".png", ".pdf"):
        fig.savefig(name.with_suffix(ext), facecolor="white", dpi=210)
    # The correlation chart was typeset at this size, then widened and raised with its hatches.
    w, h = layout["size"]
    x, y, dx, dy = 467.867776, 884.096828, 786.24, 235.3728
    axes[9].set_position([x/w, 1-(y+dy)/h, dx/w, dy/h])
    svg = name.with_suffix(".svg")
    fig.savefig(svg, dpi=210, facecolor="white")
    plt.close(fig)
    source = format_network_svg(svg.read_text(encoding="utf-8"), layout, hatch_offset=82.692427)
    transform = ("matrix(1 0 0 1.1679442017089485 0 -188.0084330118736) "
                 "matrix(1.3260483363858366 0 0 1 -198.03120501334132 0)")
    source = source.replace('<g id="axes_10">', f'<g id="axes_10" transform="{transform}">')
    svg.write_text(source, encoding="utf-8")
    # The separate print windows preserve the original panel sizes and editable text.
    windows = ((388, 778, 1454, 370), (373, 841, 1099, 304))
    pdf = name.with_suffix(".pdf")
    with pymupdf.open(stream=pdf.read_bytes(), filetype="pdf") as document:
        page = document[0]
        for x, y, width, height in windows:
            printed = print_svg_region(source, (x, y, width, height), browser_name="edge")
            area = pymupdf.Rect(x, y, x+width, y+height)
            with pymupdf.open(stream=printed, filetype="pdf") as tile:
                # Page content outside the replacement windows remains native Matplotlib output.
                page.add_redact_annot(area, fill=(1, 1, 1))
                page.apply_redactions(images=0, graphics=1)
                page.show_pdf_page(area, tile, 0, keep_proportion=False)
        pdf.write_bytes(document.tobytes(garbage=4,deflate=True))
        png = name.with_suffix(".png")
        with Image.open(png) as raw:
            image = raw.copy()
        box = pymupdf.Rect(388, 778, 1842, 1148)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(210/72,210/72), clip=box, alpha=False)
        image.paste(Image.frombytes("RGB",(pix.width,pix.height),pix.samples),(pix.x,pix.y))
        image.save(png, dpi=(210,210))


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

            frame, trace = train(args.output / "M18_fits" / "gru")
        else:
            frame = pd.read_csv(DATA / "gru.csv")
            trace = pd.read_csv(ASSETS / "gru_trace.csv")

        # a–b: network architecture and the example participant's learning trace.
        draw_architecture(axes[0], layout)
        draw_training(axes[1:3], trace)

        # c–i: associations with trustworthiness and perceived repayment.
        correlations = draw_associations(axes[3:9], frame)
        draw_summary(axes[9], correlations, 1.0)
        correlations.to_csv(audit / "associations.csv", index=False)

        # j–l: participant embedding and group separation.
        embedding = draw_group_separation(axes[10:15], frame, 1.0, legend_columns=1)
        embedding.to_csv(audit / "embedding.csv", index=False)

        # m–n: predict both ratings in the held-out partner condition.
        jobs = [("mn", fit_reports(frame, REPORT_FEATURES))]
        plot_predictions(axes[15:], jobs, audit, 1.0)

    # The training, correlation and rating axes retain native labels in the original.
    for ax, rect in zip(axes[15:], layout["axes"][15:], strict=True):
        metric = ax.get_title()
        ax.set_title("")
        ax.text(0.5, 1 + 9/rect[3], metric, transform=ax.transAxes,
                ha="center", va="baseline", fontsize=18)
    place_publication_labels(fig, axes, layout, native_axes={*range(1, 9), 15, 16})
    export_figure(fig, axes, layout, args.output)


if __name__ == "__main__":
    main()
