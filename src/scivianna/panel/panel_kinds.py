"""Types of panel available in a layout, and the interface each one requires."""

import importlib
from typing import Dict, List, Optional, Tuple, Type

from scivianna.constants import GEOMETRY, MESH
from scivianna.interface.generic_interface import (
    DataFrameInterface,
    GenericInterface,
    Geometry2D,
    Geometry3D,
    GraphInterface,
    Value1DAtLocation,
)
from scivianna.panel.visualisation_panel import VisualizationPanel
from scivianna.slave import ComputeSlave

PANEL_KINDS: Dict[str, Tuple[Type[GenericInterface], str, str]] = {
    "2D": (Geometry2D, "scivianna.panel.panel_2d", "Panel2D"),
    "3D": (Geometry3D, "scivianna.panel.panel_3d", "Panel3D"),
    "Curve": (Value1DAtLocation, "scivianna.panel.panel_1d", "Panel1D"),
    "Table": (DataFrameInterface, "scivianna.panel.panel_dataframe", "PanelDataFrame"),
    "Graph": (GraphInterface, "scivianna.panel.panel_graph", "PanelGraph"),
}
"""Displayed name: (required interface, module, panel class). Modules are imported on use, as 3D
and graph are optional"""


def get_panel_kinds(slave: ComputeSlave) -> List[str]:
    """Returns the types of panel able to display a slave.

    Parameters
    ----------
    slave : ComputeSlave
        Slave to display

    Returns
    -------
    List[str]
        Names of the panel types, keys of PANEL_KINDS
    """
    return [
        kind
        for kind, (interface, _, _) in PANEL_KINDS.items()
        if issubclass(slave.code_interface, interface)
    ]


def get_panel_kind(panel: VisualizationPanel) -> Optional[str]:
    """Returns the type of a panel.

    Parameters
    ----------
    panel : VisualizationPanel
        Panel

    Returns
    -------
    Optional[str]
        Key of PANEL_KINDS, None if the panel is of another type
    """
    parents = [parent.__name__ for parent in type(panel).__mro__]
    return next((k for k, (_, _, class_name) in PANEL_KINDS.items() if class_name in parents), None)


def make_panel(
    slave: ComputeSlave, kind: str, name: str, field: Optional[str] = None
) -> VisualizationPanel:
    """Builds a panel displaying a slave.

    Parameters
    ----------
    slave : ComputeSlave
        Slave to display
    kind : str
        Key of PANEL_KINDS
    name : str
        Panel name
    field : Optional[str]
        Field to display. If the slave does not have it, its first field is displayed.

    Returns
    -------
    VisualizationPanel
        New panel

    Raises
    ------
    ValueError
        The slave can not be displayed in this type of panel
    """
    if kind not in get_panel_kinds(slave):
        raise ValueError(
            f"{slave.code_interface.__name__} can not be displayed as {kind}, "
            f"available types: {get_panel_kinds(slave)}"
        )
    _, module, class_name = PANEL_KINDS[kind]
    panel = getattr(importlib.import_module(module), class_name)(slave, name=name)

    if kind != "Table":
        fields = [
            f for f in slave.get_labels(panel.panel_type) or [] if f not in (MESH, GEOMETRY)
        ]
        if fields:
            panel.set_field(field if field in fields else fields[0])

    return panel
