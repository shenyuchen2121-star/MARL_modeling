"""Axis styling and significance notation shared by the two clinical main figures."""

from io import BytesIO
from PIL import Image

FONT_RC = {"font.family": "Times New Roman", "pdf.fonttype": 42, "svg.fonttype": "none"}


def stars(p):
    return "****" if p < 0.0001 else "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


# Apply the shared axis and spine styles.
def style(ax, size=18):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#888888")
    ax.spines[["bottom", "left"]].set_linewidth(0.7)
    ax.tick_params(length=3, color="#888888", labelsize=size)
    ax.grid(False)


def save_layered_png(fig, output, axes, dpi, crops=None):
    """Composite newly drawn panels at publication DPI, preserving edge antialiasing."""
    def raster(background):
        with BytesIO() as buffer:
            fig.savefig(buffer, format="png", facecolor=background, dpi=dpi)
            with Image.open(buffer) as image:
                return image.convert("RGBA")

    visibility = [(item, item.get_visible()) for item in (*fig.axes, *fig.texts)]
    try:
        if crops is None:
            for ax in axes:
                ax.set_visible(False)
        base = raster("white")
        for item, visible in visibility:
            item.set_visible(visible and item in axes)
        layer = raster("none")
        if crops is None:
            base.alpha_composite(layer)
        else:
            for box in crops:
                tile = Image.new("RGBA", (box[2] - box[0], box[3] - box[1]), "white")
                tile.alpha_composite(layer.crop(box))
                base.paste(tile, box)
        if output is not None:
            base.save(output, dpi=(dpi, dpi))
        return base
    finally:
        for item, visible in visibility:
            item.set_visible(visible)
