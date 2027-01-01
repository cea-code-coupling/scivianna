"""Matplotlib plotting of the scivianna logo via the public API, makes the images of scivianna/icon."""

from io import BytesIO
from pathlib import Path
from typing import Union

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

import scivianna
from scivianna.constants import GEOMETRY
from scivianna.plotter_2d.api import plot_frame_in_axes
from scivianna.slave import ComputeSlave
from scivianna_example.logo.logo import DISPLAY_TEXT, IMAGE_COLORS, LOGO_FILE, LogoInterface

ICON_FOLDER = Path(scivianna.__file__).parent / "icon"
ICON_SIZES = (16, 20, 24, 32, 40, 48, 64, 128)
"""Sizes of the images in the .ico file, for the different screen scalings"""
FIGURE_SIZE = 4.0
"""Size of the figure (inches)"""


def plot_logo(slave: ComputeSlave, tile: bool = False, margin: float = 0.02) -> plt.Figure:
    """Plot the logo without its text in a square figure.

    Parameters
    ----------
    slave : ComputeSlave
        Slave in which the logo is loaded
    tile : bool
        Plot the logo on a white rounded square, to be readable on a dark background
    margin : float
        Space around the logo, relative to its size

    Returns
    -------
    plt.Figure
        Figure containing the logo
    """
    fig = plt.figure(figsize=(FIGURE_SIZE, FIGURE_SIZE))
    axes = fig.add_axes([0, 0, 1, 1])
    plot_frame_in_axes(
        slave,
        coloring_label=IMAGE_COLORS,
        axes=axes,
        edge_width=0.6,
        options={DISPLAY_TEXT: False},
        plot_options={"joinstyle": "round"},
    )

    x_min, y_min, x_max, y_max = axes.dataLim.extents
    size = max(x_max - x_min, y_max - y_min) * (1 + 2 * margin)
    x, y = (x_min + x_max - size) / 2, (y_min + y_max - size) / 2
    axes.set_xlim(x, x + size)
    axes.set_ylim(y, y + size)
    axes.set_axis_off()

    if tile:
        radius = size / 6
        axes.add_patch(
            FancyBboxPatch(
                (x + radius, y + radius),
                size - 2 * radius,
                size - 2 * radius,
                boxstyle=f"round,pad={radius}",
                facecolor="white",
                edgecolor="none",
                zorder=0,
            )
        )

    return fig


def save_icons(folder: Union[str, Path] = ICON_FOLDER):
    """Save logo.svg, and logo_tile.svg and logo.ico in which the logo is on a white tile.

    Parameters
    ----------
    folder : Union[str, Path]
        Folder in which save the images
    """
    folder = Path(folder)
    slave = ComputeSlave(LogoInterface)

    try:
        slave.read_file(str(LOGO_FILE), GEOMETRY)
        logo = plot_logo(slave)
        logo_tile = plot_logo(slave, tile=True, margin=0.06)
    finally:
        slave.terminate()

    # Fixed identifiers and no date: the files only change with the logo
    with matplotlib.rc_context({"svg.hashsalt": "scivianna"}):
        for name, figure in [("logo.svg", logo), ("logo_tile.svg", logo_tile)]:
            figure.savefig(
                folder / name, transparent=True, metadata={"Date": None, "Title": "Scivianna logo"}
            )

    images = []
    for size in ICON_SIZES:
        buffer = BytesIO()
        # Rendered 8 times larger, then reduced, for the thin lines to be smooth
        logo_tile.savefig(buffer, format="png", transparent=True, dpi=8 * size / FIGURE_SIZE)
        images.append(Image.open(buffer).resize((size, size), Image.LANCZOS))
    # The bmp format is the one read by every Windows version at small sizes
    images[-1].save(
        folder / "logo.ico",
        sizes=[(size, size) for size in ICON_SIZES],
        append_images=images[:-1],
        bitmap_format="bmp",
    )
    plt.close("all")


if __name__ == "__main__":
    save_icons()
