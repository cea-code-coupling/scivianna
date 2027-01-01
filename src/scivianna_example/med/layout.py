"""Helper building a 2D panel from a MED file."""

from pathlib import Path
from typing import Optional, Union

import scivianna
from scivianna.constants import GEOMETRY
from scivianna.panel.panel_2d import Panel2D
from scivianna.slave import ComputeSlave


def get_med_panel(geo: Optional[Union[str, Path]] = None, title: str = "MED") -> Panel2D:
    """Get the visualisation panel for a MEDCoupling .med file path

    Parameters
    ----------
    geo : Union[str, Path], optional
        .med file path, by default None to open the example file
    title : str, optional
        Panel title, by default "MED"

    Returns
    -------
    Panel2D
        Geometry visualisation panel

    Raises
    ------
    TypeError
        Argument type not implemented
    """
    # Imported here for this module to be importable without medcoupling
    from scivianna.interface.med_interface import MEDInterface

    if geo is None:
        geo = Path(scivianna.__file__).parent / "input_file" / "power.med"
    elif not isinstance(geo, (str, Path)):
        raise TypeError(f"Provided type {type(geo)} not implemented")

    slave = ComputeSlave(MEDInterface)
    slave.read_file(geo, GEOMETRY)
    return Panel2D(slave, name=title)
