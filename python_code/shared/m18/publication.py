"""Shared canvas, paired subjective-rating plots and publication exports."""
import argparse
import base64
from io import BytesIO
import math
import os
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.text import Text
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Rectangle
from fontTools import subset
from fontTools.ttLib import TTFont
import pandas as pd

from .artists import BLUE, ORANGE, PINK, RED, GREY, clean, dots, draw_bands, interval_table
from .ratings import metrics
from .settings import TARGETS


def read_options(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--output", "--output-dir", type=Path, default=Path(__file__).resolve().parents[2] / "output"
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Refit the public participant-level networks on CPU before plotting.",
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    return args


def prepare_canvas(layout):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 18,
            "axes.labelsize": 20,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    return canvas(layout)


def canvas(layout):
    """Lay out the axes at their measured publication positions in typographic points."""
    width, height = layout["size"]
    rects = layout["axes"]
    labels = layout["labels"]
    fig = plt.figure(figsize=(width / 72, height / 72), dpi=72)
    for label in labels:
        fig.text(
            label["x"] / width,
            1 - label["y"] / height,
            label["text"],
            fontsize=label["size"],
            ha=label["ha"],
            va="baseline",
            weight=label["weight"],
        )
    axes = []
    for x, y, w, h in rects:
        axes.append(fig.add_axes([x / width, 1 - (y + h) / height, w / width, h / height]))
    return fig, axes


def draw_report(ax, frame, target, multiplier):
    """Draw paired subjective-report predictions with the participant-bootstrap intervals."""
    x, y = frame[target], frame["predicted_" + target]
    dots(ax, x, y, PINK, size=25)
    draw_bands(ax, interval_table(x, y, frame.subject), BLUE)
    ax.plot([0, x.max()], [0, x.max()], ls="--", color=GREY, lw=0.6)
    name = "trustworthiness" if target == "trustworthiness" else "return (%)"
    ax.set(xlabel="Reported " + name, ylabel="Predicted " + name)
    clean(ax, 18 * multiplier)
    ax.xaxis.label.set_size(20 * multiplier)
    ax.yaxis.label.set_size(20 * multiplier)
    rho, error = metrics(frame, target)
    ax.set_title(f"r = {rho:.3f}  RMSE = {error:.2f}", fontsize=18 * multiplier, pad=9)
    return {"target": target, "r": rho, "rmse": error}


def place_publication_labels(fig, axes, layout, native_axes=()):
    """Place the recomputed statistics and unchanged labels at the published anchors."""
    w, h = layout["size"]
    annotation_groups = layout["annotations"]
    for index, (ax, labels) in enumerate(zip(axes, annotation_groups, strict=True)):
        if index in native_axes:
            continue
        # Resolve numerical titles from the newly rendered data rather than preserving values in templates.
        artists = [ax.title, ax._left_title, *ax.texts]
        computed = next(
            (t.get_text() for t in artists if "KS D = " in t.get_text() or "r = " in t.get_text()), None
        )
        for artist in [
            ax.xaxis.label,
            ax.yaxis.label,
            *artists,
            *ax.get_xticklabels(),
            *ax.get_yticklabels(),
        ]:
            artist.set_visible(False)
        if ax.get_legend():
            ax.get_legend().set_visible(False)
        for label in labels:
            s = dict(label)
            x, y, caption = s.pop("x"), s.pop("y"), s.pop("text")
            if s.pop("legend", False):
                # Draw the legend key using its anchor and printed dimensions in points.
                key = s.pop("key")
                palette = {"ASD": RED, "Control": BLUE, "Reported trustworthiness": BLUE,
                           "Reported return (%)": ORANGE}
                color = palette.get(caption, "white")
                if key["shape"] == "rect":
                    left, top, right, bottom = key["bounds"]
                    mark = Rectangle((left/w, 1-bottom/h), (right-left)/w, (bottom-top)/h,
                                     facecolor=color, edgecolor=key["edge"],
                                     hatch="////" if color == "white" else None,
                                     linewidth=key["lw"], transform=fig.transFigure)
                elif key["shape"] == "ellipse":
                    cx, cy = key["center"]
                    dx, dy = key["diameter"]
                    mark = Ellipse((cx/w, 1-cy/h), dx/w, dy/h, facecolor=color,
                                   edgecolor=key["edge"], linewidth=key["lw"],
                                   transform=fig.transFigure)
                else:
                    start, end = key["points"]
                    mark = Line2D([start[0]/w, end[0]/w], [1-start[1]/h, 1-end[1]/h],
                                  linewidth=key["lw"], color=color, transform=fig.transFigure)
                if key["shape"] == "ellipse":
                    mark.set_gid(f"legend_marker_{index}_{caption}")
                fig.add_artist(mark)
            if caption == "$metric":
                if computed is None:
                    raise ValueError("Missing recomputed statistic for an annotated axis.")
                caption = computed
            fig.text(x / w, 1 - y / h, caption, va="baseline", rotation_mode="anchor", **s)


def plot_predictions(axes, jobs, audit, multiple):
    """Draw and tabulate the two report predictions for each setting."""
    scores, predictions = [], []
    for index, (setting, pred) in enumerate(jobs):
        predictions.append(
            pred[
                ["subject", "condition", "group", *TARGETS, *["predicted_" + t for t in TARGETS]]
            ].assign(setting=setting)
        )
        for k, target in enumerate(TARGETS):
            scores.append(
                {"setting": setting, **draw_report(axes[2 * index + k], pred, target, multiple)}
            )

    pd.DataFrame(scores).to_csv(audit / "report_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(audit / "report_predictions.csv", index=False)


def bind_fonts(fig):
    """Use the same local font files for native plots and publication labels."""
    fig.canvas.draw()
    for label in fig.findobj(Text):
        font = label.get_fontproperties().copy()
        font.set_family("Times New Roman")
        font.set_file(font_manager.findfont(font, fallback_to_default=False))
        label.set_fontproperties(font)


def network_figure_fonts(source):
    """Embed the two local glyph subsets used for the companion network diagrams."""
    glyphs = {
        "bold": " ()-ACGLMRUabcdefghijklmnortu",
        "normal": " %()-.0123456789:;<=>ABCDEIJKMNPRSTabcdefghijlmnoprstuvwxy−",
    }
    styles = []
    for weight, letters in glyphs.items():
        props = font_manager.FontProperties(family="Times New Roman", weight=weight)
        path = font_manager.findfont(props, fallback_to_default=False)
        with TTFont(path) as font:
            options = subset.Options()
            options.recalc_timestamp = False
            options.drop_tables.append("meta")
            glyph_subset = subset.Subsetter(options=options)
            glyph_subset.populate(text=letters)
            glyph_subset.subset(font)
            with BytesIO() as stream:
                font.save(stream)
                data = base64.b64encode(stream.getvalue()).decode("ascii")
        styles.append(f"@font-face {{font-family:'Times New Roman'; font-style:normal; "
                      f"font-weight:{weight}; src:url(data:font/ttf;base64,{data}) format('truetype');}}")
    source = re.sub(r"font-family: 'Times New Roman'[^;\"]*", "font-family: 'Times New Roman'", source)
    return source.replace("<defs>", "<defs><style type=\"text/css\">" + "".join(styles) + "</style>", 1)


def format_network_svg(source, layout, hatch_offset):
    """Keep labels rigid while scaling the chart frames and the correlation hatching."""
    svg_ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", svg_ns)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    root = ET.fromstring(network_figure_fonts(source))
    groups = {e.attrib["id"]: e for e in root.iter() if "id" in e.attrib}
    # The fixed network schematic is defined in page coordinates at the original precision.
    defs = root.find(f"{{{svg_ns}}}defs")
    clip = ET.SubElement(defs, f"{{{svg_ns}}}clipPath", {"id": "network_frame"})
    ET.SubElement(clip, f"{{{svg_ns}}}rect", {"x":"18.217229", "y":"39.6",
                                              "width":"1132.56", "height":"376.322791"})
    for index, item in enumerate(layout["architecture_paths"]):
        path = groups[f"network_shape_{index}"][0]
        path.set("d", item["path"])
        path.set("style", item["svg_style"])
        path.set("clip-path", "url(#network_frame)")
    # Each scatter legend uses the same marker as its source. The manual two-group
    # key uses native SVG circles; the embedding key reuses the scatter marker.
    for entry in layout["marker_anchors"]:
        group = groups[entry["name"]]
        group.remove(group[0])
        if entry["kind"] == "circle":
            ET.SubElement(group, f"{{{svg_ns}}}circle", entry["attrs"])
        else:
            candidates = groups["axes_15"].findall(f".//{{{svg_ns}}}use")
            sample = next(node for node in candidates if entry["color"] in node.get("style", ""))
            attrs = {**sample.attrib, **entry["attrs"]}
            ET.SubElement(group, f"{{{svg_ns}}}use", attrs)
        group.set("transform", entry["transform"])
    for name, (x, y, transform) in layout["text_anchors"].items():
        label = groups[name].find(f"{{{svg_ns}}}text")
        label.attrib.update(x=x, y=y, transform=transform)
    # The resized t-SNE frame scales horizontally while the data markers retain their diameter.
    frame = [g for g in groups["axes_15"] if g.get("id", "").startswith("patch_")]
    left, right, top, bottom = 1303.29154, 1827.45154, 844.567331, 1119.469628
    paths = (f"M {left} {bottom} L {right} {bottom} L {right} {top} L {left} {top} z",
             f"M {left} {bottom} L {left} {top}", f"M {left} {bottom} L {right} {bottom}")
    for group, path in zip(frame, paths, strict=True):
        group.set("transform", "matrix(0.5868133413461537 0 0 1 759.7474616644257 0)")
        group[0].set("d", path)
    # Keep the legend's hatch phase after the legend is translated along the page.
    for path in root.iter(f"{{{svg_ns}}}path"):
        if "fill: url(" in path.get("style", "") and "clip-path" not in path.attrib:
            coords = [float(value) for value in re.findall(r"-?[\d.]+", path.attrib["d"])]
            points = [(x-hatch_offset, y) for x, y in zip(coords[::2], coords[1::2])]
            path.set("d", "M " + " L ".join(f"{x:.6f} {y:.6f}" for x, y in points) + " z")
            path.set("transform", f"translate({hatch_offset} 0)")
    return ET.tostring(root, encoding="unicode")


def print_svg_region(source, region, *, browser_name):
    """Print a point-coordinate SVG window and preserve editable vector paths and text."""
    from playwright.sync_api import sync_playwright

    x, y, width, height = region
    root = ET.fromstring(source)
    root.set("width", f"{width}pt")
    root.set("height", f"{height}pt")
    root.set("viewBox", f"{x} {y} {width} {height}")
    drawing = ET.tostring(root, encoding="unicode")
    html = (f'<html><head><meta charset="utf-8"><style>@page{{size:{width}pt {height}pt;margin:0}}'
            'html,body{margin:0;padding:0;font-family:"Times New Roman";print-color-adjust:exact;'
            '-webkit-print-color-adjust:exact}svg{display:block}</style></head><body>'
            + drawing + "</body></html>")
    if browser_name == "edge":
        installed = Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft/Edge/Application/msedge.exe"
        fallback = "microsoft-edge"
    else:
        installed = Path(os.environ.get("ProgramFiles", "")) / "Google/Chrome/Application/chrome.exe"
        fallback = "google-chrome"
    executable = str(installed) if installed.is_file() else shutil.which(fallback)
    with sync_playwright() as pw:
        with pw.chromium.launch(executable_path=executable, headless=True) as browser:
            page = browser.new_page(viewport={"width": math.ceil(width*4/3), "height": math.ceil(height*4/3)})
            page.set_content(html, wait_until="load")
            page.evaluate("document.fonts.ready")
            return page.pdf(print_background=True, prefer_css_page_size=True)


def save_formats(fig, output, name):
    """Write the computed figure in the three publication formats."""
    for ext in ("svg", "pdf", "png"):
        fig.savefig(output / (name + "." + ext), facecolor="white", dpi=210)
    plt.close(fig)
    print(output / (name + ".svg"))


# Shared page geometry for the M18 behavioral, regression and training comparisons.
def rating_grid(headings=(), *, page_width=None, row_tops=None):
    """Position paired ratings at the original figure coordinates, in points."""
    width, height = 365.04, 243.398439
    axes, labels = [], []
    if not headings:
        page = [913.811898, 363.398439]
        for letter, x in zip("ab", (74, 530.771898)):
            axes.append([x, 55, width, height])
            labels.append(dict(text=letter, x=x-63, y=38, size=28, weight="bold", ha="left"))
    else:
        rows, surplus = divmod(len(headings), 3)
        if surplus:
            raise ValueError("Each sensitivity row needs three settings.")
        pair_width = 2*width + 78
        page = [page_width or (84 + 3*pair_width + 2*99 + 14), 82 + rows*height + (rows-1)*133 + 69]
        for panel, heading in enumerate(headings):
            row, column = divmod(panel, 3)
            x = 84 + column*(pair_width + 99)
            y = row_tops[row] if row_tops is not None else 82 + row*(height + 133)
            labels.append(dict(text=chr(97+panel), x=x-73, y=y-41, size=42, weight="bold", ha="left"))
            labels.append(dict(text=heading, x=x+pair_width/2, y=y-38, size=36, weight="normal", ha="center"))
            for offset in (0, width+78):
                axes.append([x+offset, y, width, height])
    layout = dict(size=page, axes=axes, labels=labels)
    return prepare_canvas(layout)


def save_rating_grid(fig, axes, output, name):
    """Use native axis labels and anchor each recomputed metric above its panel."""
    large = len(axes) > 2
    for ax in axes:
        ax.xaxis.label.set_fontsize(30 if large else 20)
        ax.yaxis.label.set_fontsize(30 if large else 20)
        title = ax.get_title()
        ax.set_title("")
        ax.text(0.5, 1 + (4 if large else 9)/243.398439, title, transform=ax.transAxes,
                ha="center", va="baseline", fontsize=27 if large else 18)
        if large:
            ax.xaxis.labelpad = 7.5
            ax.yaxis.labelpad = 1
            ax.tick_params(axis="both", pad=2)
    bind_fonts(fig)
    save_formats(fig, output, name)
