"""Main demo page: a front page presenting the example apps, each created when it is opened."""

from importlib import import_module
from pathlib import Path
from typing import Callable, List, NamedTuple, Tuple, Union

import panel as pn
import panel_material_ui as pmui

from scivianna import theme
from scivianna.icon import get_icon
from scivianna.logging_config import get_logger
from scivianna.panel.demo import DemoApp, Demonstrator
from scivianna.slave import ComputeSlave

logger = get_logger(__name__)

FOLDER = Path(__file__).parent


class Example(NamedTuple):
    """Example app of the demo"""

    name: str
    summary: str
    icon: str
    picture: str
    """Name of its pictures in image/demo, without the theme"""
    function: str
    """Function creating it: ``module:function``"""
    description: str
    """File displayed next to the app"""
    requires: Tuple[str, ...] = ()
    """Modules to import, some examples only fail once they are created"""
    extra: str = ""
    """Extra of the scivianna package installing its dependencies"""


# icons can be downloaded at https://composables.com/icons/icon-libraries/material-symbols
EXAMPLES = [
    Example(
        "Europe grid",
        "Electricity by country, week by week.",
        "line_axis",
        "europe",
        "europe_grid.europe_grid:make_europe_panel",
        "europe_grid/description.md",
    ),
    Example(
        "Mandelbrot set",
        "Recomputed at each zoom.",
        "grid_4x4",
        "mandelbrot",
        "mandelbrot.mandelbrot:make_panel",
        "mandelbrot/description.md",
        ("rasterio",),
        "grid",
    ),
    Example(
        "MED slices",
        "Three linked cuts of one mesh.",
        "dashboard",
        "med",
        "med.split_item_example:get_panel",
        "med/description.md",
        ("medcoupling",),
        "medcoupling",
    ),
    Example(
        "C3PO coupling",
        "Results of a running calculation.",
        "player-play",
        "coupling",
        "c3po_coupling.coupling:get_panel",
        "c3po_coupling/description.md",
        extra="coupling",
    ),
    Example(
        "MED in 3D",
        "A mesh in 3D with its slice.",
        "view_in_ar",
        "med_3d",
        "med.demo_3d:get_panel",
        "med/description_3d.md",
        ("medcoupling",),
        "3d,medcoupling",
    ),
    Example(
        "VTK in 3D",
        "A VTK file in 3D with its slice.",
        "vtk",
        "vtk_3d",
        "vtk_example.demo_3d:get_panel",
        "vtk_example/description.md",
        extra="3d",
    ),
    Example(
        "Heat network",
        "Generators, pipes and factories.",
        "flow_graph",
        "graph",
        "graph.heat_network:make_graph_panel",
        "graph/description.md",
        extra="graph",
    ),
]
"""Examples, in the order of the front page"""


def _find_function(example: Example) -> Union[Callable, None]:
    """Returns the function creating an example, None if its dependencies are not installed"""
    module, function = example.function.split(":")
    try:
        for name in example.requires:
            import_module(name)
        return getattr(import_module(f"scivianna_example.{module}"), function)
    except ImportError as e:
        logger.info(f"Could not import {example.name}, {e}")
        return None


def _make_example(
    example: Example, function: Callable, slaves: List[ComputeSlave]
) -> pn.viewable.Viewable:
    """Creates an example next to its description, and adds its slaves to the list"""
    if example.picture == "graph":
        gui = function()
        slaves.append(gui.slave)
    elif example.picture == "coupling":
        gui, new_slaves = function(
            computation_time=0.01, return_slaves=True, start=False, use_server=False
        )
        slaves.extend(new_slaves)
    else:
        gui, new_slaves = function(None, return_slaves=True)
        slaves.extend(new_slaves)

    description = (FOLDER / example.description).read_text(encoding="utf-8")
    page = pmui.Row(gui.main_frame, pmui.Typography(description, width=300))

    if example.picture == "graph":

        def refit(event):
            """Fits the graph again: its size is null when it is created, as it is hidden"""
            if event.new and pn.state.curdoc is not None:
                pn.state.curdoc.add_timeout_callback(gui.plotter.fit_view, 150)

        page.param.watch(refit, "visible")

    return page


def _make_interface_help() -> pn.viewable.Viewable:
    """Returns the page presenting the interface"""
    return pn.Column(
        pmui.Typography(
            (FOLDER / "interface_description.md").read_text(encoding="utf-8"),
            sx={"color": theme.colors["text"]},
        ),
        pn.pane.Image(FOLDER / "image/main_page.png", sizing_mode="stretch_both"),
        sizing_mode="stretch_both",
    )


def make_demo(return_slaves=False) -> Union[Demonstrator, Tuple[Demonstrator, List[ComputeSlave]]]:
    """Build the demo page.

    The examples whose dependencies are not installed are displayed with the command to install
    them, and can not be opened.

    Parameters
    ----------
    return_slaves : bool
        Creates all the examples now, and returns their slaves

    Returns
    -------
    Union[Demonstrator, Tuple[Demonstrator, List[ComputeSlave]]]
        Demonstrator, and the slaves if requested
    """
    pictures = FOLDER / "image/demo"
    slaves = []
    apps = [
        DemoApp(
            "How the interface works",
            "Tools, settings, names and buttons.",
            get_icon("question_mark"),
            pictures / "interface.jpg",
            _make_interface_help,
        )
    ]

    for example in EXAMPLES:
        function = _find_function(example)
        apps.append(
            DemoApp(
                example.name,
                example.summary,
                get_icon(example.icon),
                pictures / f"{example.picture}_{theme.get_theme()}.jpg",
                lambda example=example, function=function: _make_example(
                    example, function, slaves
                ),
                f"pip install scivianna[{example.extra}]" if function is None else "",
            )
        )

    demo = Demonstrator(
        apps, "Scivianna", "Choose an example to explore simulation geometries and results."
    )

    if return_slaves:
        for app in apps:
            if not app.install:
                demo.open(app.name)
        return demo, slaves
    return demo


if __name__ == "__main__":
    import socket

    ip_adress = socket.gethostbyname(socket.gethostname())

    """
        Catching a free port to provide to pn.serve
    """
    sock = socket.socket()
    sock.bind((ip_adress, 0))
    port = sock.getsockname()[1]
    sock.close()

    pn.serve(
        make_demo,
        address=ip_adress,
        websocket_origin=f"{ip_adress}:{port}",
        port=port,
    )
