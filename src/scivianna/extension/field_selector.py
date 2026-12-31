"""
FieldSelector extension for Scivianna.

This module provides field selection and colormap configuration for visualization panels.
"""

import hashlib
import time
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, Union
from random import randint

import numpy as np
import panel as pn
import panel_material_ui as pmui

from scivianna.constants import OUTSIDE
from scivianna import theme
from scivianna.component.tool_widgets import (
    action_button,
    caption,
    compact,
    fields_row,
    segmented,
    settings_column,
    text_html,
)
from scivianna.data.data2d import Data2D
from scivianna.data.data3d import Data3D
from scivianna.enums import VisualizationMode
from scivianna.extension.extension import Extension
from scivianna.icon import get_icon
from scivianna.logging_config import get_logger
from scivianna.plotter_2d.generic_plotter import Plotter2D
from scivianna.utils.color_tools import (
    beautiful_color_maps,
    get_edges_colors,
    interpolate_cmap_at_values,
)

logger = get_logger(__name__)

if TYPE_CHECKING:
    from scivianna.panel.visualisation_panel import VisualizationPanel
    from scivianna.slave import ComputeSlave
    from scivianna.data.data_graph import DataGraph

profile_time = False


def hash_string(s: str, seed: int = 42) -> int:
    """Hashes the string using a given seed for reproductibility

    Parameters
    ----------
    s : str
        String to hash
    seed : int, optional
        Random seed, by default 42

    Returns
    -------
    int
        Hashed string
    """
    data = f"{seed}:{s}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(data).digest(), "big")

def check_interface_colors(data: Data2D, offset: int = -20):
    """Checks that the colors of a Data2D were set by the interface (``FROM_COLOR`` mode).

    The cell colors are left untouched. If the edge colors are missing, they are
    derived from the cell colors.

    Parameters
    ----------
    data : Data2D
        Geometry data, whose ``cell_colors`` must be defined by the interface
    offset : int
        Offset used to compute the edge colors if the interface did not provide them

    Raises
    ------
    ValueError
        The cell colors are not defined, or do not match the number of cells.
    """
    n_cells = len(data.cell_ids)
    if data.cell_colors is None:
        raise ValueError(
            "Visualization mode FROM_COLOR requires the interface to define cell_colors in the data object."
        )
    cell_colors = np.asarray(data.cell_colors)
    if len(cell_colors) != n_cells or (n_cells > 0 and (cell_colors.ndim != 2 or cell_colors.shape[1] != 4)):
        raise ValueError(
            f"Visualization mode FROM_COLOR: cell_colors must have shape ({n_cells}, 4), found {cell_colors.shape}."
        )
    data.cell_colors = cell_colors

    if data.cell_edge_colors is None or len(data.cell_edge_colors) != n_cells:
        data.cell_edge_colors = get_edges_colors(cell_colors, offset=offset)


def set_colors_list(
    data: Data2D,
    slave: "ComputeSlave",
    coloring_label: str,
    color_map: str,
    center_colormap_on_zero: bool,
    options: Dict[str, Any],
    min_value: float = None,
    max_value: float = None,
    offset: int = -20,
    seed: int = 42,
    log_scale: bool = False
):
    """Sets in a Data2D the list of colors for a field per polygon.

    Parameters
    ----------
    data : Data2D
        Geometry data
    slave : ComputeSlave
        Slave to which request values
    coloring_label : str
        Field to color
    color_map : str
        Colormap in which select colors
    center_colormap_on_zero : bool
        Center the color map on zero
    options : Dict[str, Any]
        Plot extra options
    min_value : float
        Force scale minimum value
    max_value : float
        Force scale maximum value
    offset : int
        The colors are defined in RGB with colors from 0 to 255, this offset tells how many decrease the edge color
    seed : int
        String hasing seed for FROM_STRING display mode
    log_scale : int
        Sets colors from values logarithmic in FROM_VALUE display mode, by default False

    Raises
    ------
    NotImplementedError
        The field visualisation mode is not implemented.
    """
    if profile_time:
        start_time = time.time()

    coloring_mode = slave.get_label_coloring_mode(coloring_label)

    if coloring_mode == VisualizationMode.FROM_COLOR:
        # The interface is in charge of the colors: only check they are defined, no colorbar.
        check_interface_colors(data, offset=offset)
        return None, None

    cell_values = data.cell_values

    min_val = None
    min_max = None

    if profile_time:
        logger.debug("get color list prepare time: %.3fs", time.time() - start_time)
        start_time = time.time()

    if coloring_mode == VisualizationMode.FROM_STRING:
        """
        A random color is given for each string value.
        """
        sorted_values = np.sort(np.unique(list(cell_values)))
        map_to = np.array([hash_string(c, seed) % 255 for c in sorted_values]) / 255

        value_list = np.array(cell_values)

        _, inv = np.unique(value_list, return_inverse=True)

        cell_colors = interpolate_cmap_at_values(color_map, map_to[inv].astype(float))

        if OUTSIDE in data.cell_ids:
            for index_ in np.where(data.cell_ids == OUTSIDE):
                cell_colors[index_] = (255, 255, 255, 0)

    elif coloring_mode == VisualizationMode.FROM_VALUE:
        """
        The color is got from a color map set in the range (-max, max)
        """
        normalized_cell_values = np.array(cell_values).astype(float)
        no_nan_values = normalized_cell_values[~np.isnan(normalized_cell_values)]

        if profile_time:
            logger.debug("extracting no nan: %.3fs", time.time() - start_time)
            start_time = time.time()

        if center_colormap_on_zero:
            if len(no_nan_values) == 0 or max(abs(no_nan_values.min()), no_nan_values.max()) == 0.0:
                min_max = 1.0
                min_val = -1.0
            else:
                min_max = 2*max(abs(no_nan_values.min()), no_nan_values.max())
                min_val = -min_max / 2
            interpolate_cell_values = (normalized_cell_values - min_val) / min_max

        else:
            if len(no_nan_values) == 0 or max(abs(no_nan_values.min()), no_nan_values.max()) == 0.0:
                min_max = 1.0
                min_val = 0.0
            elif no_nan_values.min() == no_nan_values.max():
                min_max = 1.0
                min_val = no_nan_values.min()
            else:
                min_max = no_nan_values.max() - no_nan_values.min()
                min_val = no_nan_values.min()

            if min_value is not None:
                min_val = min_value
            if max_value is not None:
                min_max = max_value - min_val

            if min_max == 0:
                min_max = 1

            if log_scale:
                if min_val <= 0:
                    if pn.state.notifications is not None:
                        pn.state.notifications.error(
                            "Zero or negative values detected. Log transformation is undefined.",
                            duration=5000,
                        )
                        interpolate_cell_values = (normalized_cell_values - min_val) / min_max
                    else:
                        raise ValueError(
                            "Can't use a logarithmic scale if any value is 0 or below."
                        )
                else:
                    interpolate_cell_values = np.log(normalized_cell_values + min_val)
                    interpolate_cell_values -= np.nanmin(interpolate_cell_values)
                    if not np.nanmax(interpolate_cell_values) == 0:
                        interpolate_cell_values /= np.nanmax(interpolate_cell_values)
            else:
                interpolate_cell_values = (normalized_cell_values - min_val) / min_max

        if profile_time:
            logger.debug("Rescaling data: %.3fs", time.time() - start_time)
            start_time = time.time()

        cell_colors = interpolate_cmap_at_values(color_map, interpolate_cell_values)

        if profile_time:
            logger.debug("Extracting colors: %.3fs", time.time() - start_time)
            start_time = time.time()

        # Changing the main color from black to gray in case of Nan
        for c in range(len(cell_colors)):
            if cell_colors[c, 3] == 0.0:
                cell_colors[c] = (200, 200, 200, 0)

        if profile_time:
            logger.debug("Fixing nans: %.3fs", time.time() - start_time)
            start_time = time.time()

    elif coloring_mode == VisualizationMode.NONE:
        """
        No color, mesh displayed only
        """
        cell_colors = np.array([(200, 200, 200, 0)] * (len(data.cell_ids)))
    else:
        raise NotImplementedError(f"Visualization mode {coloring_mode} not implemented.")

    data.cell_colors = cell_colors

    edge_colors = get_edges_colors(cell_colors, offset=offset)

    if len(cell_values) > 0:
        if not isinstance(cell_values[0], str):
            edge_colors[:, 3] = np.where(np.isnan(np.array(cell_values)), 255, edge_colors[:, 3])
    else:
        data.cell_edge_colors = data.cell_colors

    data.cell_edge_colors = edge_colors

    return min_val, min_max


def set_graph_colors_list(
    graph: "DataGraph",
    color_map: str,
    coloring_mode: VisualizationMode = VisualizationMode.FROM_VALUE,
    color_scale: str = "linear",
    center_colormap_on_zero: bool = False,
    min_value: float = None,
    max_value: float = None,
    offset: int = -20,
    seed: int = 42,
) -> Tuple[Optional[float], Optional[float]]:
    """Sets the colors of every node of a DataGraph.

    All nodes share one global value range (the min/max over the whole graph),
    so their colors are comparable between nodes. With ``color_scale="log"`` only
    values > 0 are colored, the others are drawn as missing values.

    Parameters
    ----------
    graph : DataGraph
        Graph whose nodes are colored (in place).
    color_map : str
        Colormap in which to select the colors.
    coloring_mode : VisualizationMode
        How the cell values map onto colors, as in :func:`set_colors_list`.
        ``FROM_STRING`` assigns a random color to each distinct string value;
        ``FROM_VALUE`` (the default) maps numeric values through the colormap;
        ``FROM_COLOR`` only checks the colors set by the interface.
    color_scale : {"linear", "log"}
        How the values are mapped onto the colormap (``FROM_VALUE`` only).
    center_colormap_on_zero : bool
        Center the color map on zero, as in :func:`set_colors_list`. Ignored when
        ``color_scale`` is "log" (a log scale cannot span zero) or in
        ``FROM_STRING`` mode.
    min_value : float
        Force the global scale minimum value (``FROM_VALUE`` only).
    max_value : float
        Force the global scale maximum value (``FROM_VALUE`` only).
    offset : int
        Offset added to the edge colors, as in :func:`set_colors_list`.
    seed : int
        String hashing seed for ``FROM_STRING`` mode, as in :func:`set_colors_list`.

    Returns
    -------
    Tuple[Optional[float], Optional[float]]
        The global (vmin, vmax) used for normalization, or (None, None) if no
        finite value was found (or in ``FROM_STRING``/``FROM_COLOR`` mode).

    Raises
    ------
    NotImplementedError
        If ``coloring_mode`` is not one of FROM_VALUE, FROM_STRING, FROM_COLOR or NONE.
    """
    assert color_scale in ("linear", "log"), f"color_scale must be 'linear' or 'log', found {color_scale!r}"

    if coloring_mode == VisualizationMode.FROM_COLOR:
        # The interface is in charge of the colors: only check they are defined, no colorbar.
        for data in graph.datas.values():
            check_interface_colors(data, offset=offset)
        return None, None

    if coloring_mode == VisualizationMode.FROM_STRING:
        # A random color is given for each string value, as in set_colors_list.
        # The colors are independent of any numeric range, so none is returned.
        for data in graph.datas.values():
            cell_values = np.asarray(data.cell_values)

            if len(cell_values) == 0:
                continue

            sorted_values = np.sort(np.unique(list(cell_values)))
            map_to = np.array([hash_string(c, seed) % 255 for c in sorted_values]) / 255

            _, inv = np.unique(cell_values, return_inverse=True)

            cell_colors = interpolate_cmap_at_values(color_map, map_to[inv].astype(float))

            if OUTSIDE in data.cell_ids:
                for index_ in np.where(np.asarray(data.cell_ids) == OUTSIDE):
                    cell_colors[index_] = (255, 255, 255, 0)

            data.cell_colors = cell_colors.astype(np.int16)
            data.cell_edge_colors = get_edges_colors(cell_colors, offset=offset)
        return None, None

    elif coloring_mode == VisualizationMode.NONE:
        for data in graph.datas.values():
            cell_colors = np.array([(200, 200, 200, 0)] * (len(data.cell_ids)))
            data.cell_edge_colors = get_edges_colors(data.cell_colors, offset=offset)

    elif coloring_mode != VisualizationMode.FROM_VALUE:
        raise NotImplementedError(f"Visualization mode {coloring_mode} not implemented.")

    values = np.concatenate([np.asarray(d.cell_values, dtype=float).ravel() for d in graph.datas.values()])
    values = values[np.isfinite(values)]
    if color_scale == "log":
        values = values[values > 0]
    if len(values) == 0:
        return None, None

    vmin_global, vmax_global = float(values.min()), float(values.max())

    if center_colormap_on_zero and color_scale != "log":
        # Same symmetric range as in set_colors_list: (-minmax, minmax).
        minmax = max(abs(vmin_global), abs(vmax_global))
        if minmax == 0.0:
            minmax = 1.0
        vmin_global, vmax_global = -minmax, minmax

    if min_value is not None:
        vmin_global = float(min_value)
    if max_value is not None:
        vmax_global = float(max_value)
    if vmax_global - vmin_global < 1e-12:
        # Degenerate range (single value): keep a unit range so normalization stays finite.
        mid = 0.5 * (vmin_global + vmax_global)
        vmin_global, vmax_global = mid - 0.5, mid + 0.5

    for data in graph.datas.values():
        cell_values = np.asarray(data.cell_values, dtype=float)

        if not np.isfinite(cell_values).any():
            # No value to color: as in the 2D display, a transparent gray
            # fill and a visible gray edge.
            data.cell_colors = np.full((len(cell_values), 4), (200, 200, 200, 0))
            edge_colors = get_edges_colors(data.cell_colors, offset=offset)
            edge_colors[:, 3] = 255
            data.cell_edge_colors = edge_colors
            continue

        if color_scale == "log":
            with np.errstate(divide="ignore", invalid="ignore"):
                normalized = np.where(cell_values > 0, np.log10(cell_values), np.nan)
            vmin, vmax = np.log10(vmin_global), np.log10(vmax_global)
        else:
            vmin, vmax = vmin_global, vmax_global

        normalized = (cell_values - vmin) / (vmax - vmin)

        # Cells without a value to color (NaN, or <= 0 on a log scale) are
        # drawn as in the 2D display: a transparent gray fill and a visible
        # gray edge - e.g. the wall cells have no value for hydro fields and
        # must stay visible in the graph, not fade out.
        missing = np.isnan(normalized)

        cell_colors = interpolate_cmap_at_values(color_map, normalized).astype(np.int16)
        cell_colors[missing] = (200, 200, 200, 0)
        data.cell_colors = cell_colors
        edge_colors = get_edges_colors(data.cell_colors, offset=offset)
        edge_colors[missing, 3] = 255
        data.cell_edge_colors = edge_colors

    return vmin_global, vmax_global


class FieldSelector(Extension):
    """Extension used to select the displayed field and edit its colors."""

    short_title = "Colors"

    def __init__(self, slave: "ComputeSlave", plotter: Plotter2D, panel: "VisualizationPanel"):
        """Constructor of the extension, saves the slave and the panel

        Parameters
        ----------
        slave : ComputeSlave
            Slave computing the displayed data
        plotter : Plotter2D
            Figure plotter
        panel : VisualizationPanel
            Panel to which the extension is attached
        """
        super().__init__(
            "Color map",
            get_icon("palette"),
            slave,
            plotter,
            panel,
        )

        self.description = """
The color map extension lets you decide which field is being displayed on the cells, and what colorbar is used.

If a color bar is used, you can decide to center it on zero.
"""

        fields_list = self.slave.get_labels(self.panel.panel_type)
        self.field_color_selector = pmui.Select(
            label="Color field",
            options=fields_list,
            value=fields_list[0],
            width=280,
            searchable=True,
        )

        self.field_color_selector.param.watch(self.trigger_field_change, "value")
        self.panel.param.watch(self.receive_colormap_change, "colormap")

        self.color_map_selector = pn.widgets.ColorMap(
            options=beautiful_color_maps, swatch_width=60, width_policy="max"
        )

        self.coloring_seed = pmui.widgets.IntInput(
            label='Coloring seed', value=randint(0, 1000000), start=0, end=1000000,
            width=280,
            visible=slave.get_label_coloring_mode(self.field_color_selector.value)
                                    == VisualizationMode.FROM_STRING,
            description="Seed used to hash strings to colors, change to get different colors."
        )
        self.coloring_seed.param.watch(self.trigger_update, "value")

        self.color_map_selector.width = self.color_map_selector.height
        self.center_colormap_on_zero_tick = pmui.widgets.Checkbox(
            label="Center color map on zero.",
            value=False,
            visible=slave.get_label_coloring_mode(self.field_color_selector.value)
            == VisualizationMode.FROM_VALUE,
        )
        self.log_scale = pmui.widgets.Checkbox(
            label="Logarithmic scale",
            value=False,
            visible=slave.get_label_coloring_mode(self.field_color_selector.value)
            == VisualizationMode.FROM_VALUE,
        )

        self.color_map_selector.value_name = "BuRd"
        self.color_map_selector.value = beautiful_color_maps["BuRd"]

        self.color_map_selector.param.watch(self.trigger_colormap_change, "value")
        self.center_colormap_on_zero_tick.param.watch(self.trigger_update, "value")
        self.center_colormap_on_zero_tick.param.watch(self.update_widget_visibility, "value")
        self.log_scale.param.watch(self.trigger_update, "value")

        self.min_value = pmui.FloatInput(label="Min value", width=220, disabled=True)
        self.max_value = pmui.FloatInput(label="Max value", width=220, disabled=True)

        self.min_activated = pmui.Checkbox(value=False, description="Force minimum value.")
        self.max_activated = pmui.Checkbox(value=False, description="Force maximum value.")

        self.force_range_column = pmui.Column(
            pmui.Divider(),
            pmui.Typography("### Force value range"),
            pmui.Row(self.min_value, self.min_activated),
            pmui.Row(self.max_value, self.max_activated),
        )

        self.update_range_visibility()

        self.min_activated.param.watch(self.enable_disable_bounds, "value")
        self.max_activated.param.watch(self.enable_disable_bounds, "value")

        self.min_value.param.watch(self.trigger_update, "value")
        self.max_value.param.watch(self.trigger_update, "value")

        self.edge_offset = pmui.IntInput(
            label="Edge color offset",
            value=-20,
            start=-255,
            end=255,
            step=10,
            description="Offset added to the edges color, if 255, everything will be white, if -255, everything will be black.",
            width=280,
        )
        self.edge_offset_column = pmui.Column(
            pmui.Divider(), pmui.Typography("### Edge color offset"), self.edge_offset
        )
        self.edge_offset.param.watch(self.trigger_update, "value")

    def update_range_visibility(self, *args, **kwargs):
        """Updates range visibility based on the field type"""
        logger.debug("Setting visible for field: %s", self.field_color_selector.value)
        self.force_range_column.visible = (
            self.slave.get_label_coloring_mode(self.field_color_selector.value)
            == VisualizationMode.FROM_VALUE
        )

    def enable_disable_bounds(self, *args, **kwargs):
        """Enable/disable min max widgets"""
        self.min_value.disabled = not self.min_activated.value
        self.max_value.disabled = not self.max_activated.value

        self.trigger_update()

    def trigger_field_change(self, *args, **kwargs):
        """Trigger a field change in the visualization panel"""
        if self._restoring:
            return
        self.update_widget_visibility()
        self.panel.set_field(self.field_color_selector.value)

    def update_widget_visibility(self, *args, **kwargs):
        self.center_colormap_on_zero_tick.visible = (
            self.slave.get_label_coloring_mode(self.field_color_selector.value)
            == VisualizationMode.FROM_VALUE
        )
        self.log_scale.visible = (
            (self.slave.get_label_coloring_mode(self.field_color_selector.value)
            == VisualizationMode.FROM_VALUE)
            and
            (not self.center_colormap_on_zero_tick.value)
        )
        self.coloring_seed.visible = (
            self.slave.get_label_coloring_mode(self.field_color_selector.value)
            == VisualizationMode.FROM_STRING
        )

    def receive_colormap_change(self, *args, **kwargs):
        """Receive a field change from the visualization panel"""
        if self._restoring:
            return
        if self.panel.colormap != self.color_map_selector.value_name:
            self.color_map_selector.value_name = self.panel.colormap

    def trigger_colormap_change(self, *args, **kwargs):
        """Trigger a field change in the visualization panel"""
        if self._restoring:
            return
        self.panel.set_colormap(self.color_map_selector.value_name)
        self.plotter.set_color_map(self.color_map_selector.value_name)
        self.panel.recompute()

    def trigger_update(self, *args, **kwargs):
        """Trigger a color map change in the visualization panel"""
        if self._restoring:
            return
        self.panel.recompute()

    @pn.io.hold()
    def on_file_load(self, file_path: str, file_key: str):
        """Function called when the user loads a file. The displayed field is kept if the slave
        still has it.

        Parameters
        ----------
        file_path : str
            Path of the loaded file
        file_key : str
            Key associated to the loaded file
        """
        field = self.field_color_selector.value
        labels = list(self.slave.get_labels(self.panel.panel_type))
        self.field_color_selector.options = labels
        self.field_color_selector.value = field if field in labels else labels[0]

    def on_updated_data(self, data: Union[Data2D, "DataGraph"]):
        """Function called when the displayed data is being updated. Extension can edit the data on its way to the plotter.

        Parameters
        ----------
        data : Data2D or DataGraph
            Data to display. A DataGraph (graph panel) is colored node by node
            with a global value range, see :func:`set_graph_colors_list`.
        """
        if not isinstance(data, (Data2D, Data3D)):
            from scivianna.data.data_graph import DataGraph
            if isinstance(data, DataGraph):
                color_scale = getattr(self.plotter, "color_scale", "linear")
                coloring_mode = self.slave.get_label_coloring_mode(self.field_color_selector.value)
                vmin, vmax = set_graph_colors_list(
                    data,
                    self.color_map_selector.value_name,
                    coloring_mode=coloring_mode,
                    color_scale=color_scale,
                    center_colormap_on_zero=self.center_colormap_on_zero_tick.value,
                    min_value=self.min_value.value if self.min_activated.value else None,
                    max_value=self.max_value.value if self.max_activated.value else None,
                    offset=self.edge_offset.value,
                    seed=self.coloring_seed.value,
                )
                if vmin is not None and vmax is not None:
                    # A numeric range was returned (FROM_VALUE): show the colorbar.
                    self.panel.plotter.update_colorbar(True, value_range=(vmin, vmax))
                    self._restoring = True
                    if not self.min_activated.value:
                        self.min_value.value = vmin
                    if not self.max_activated.value:
                        self.max_value.value = vmax
                    self._restoring = False
                else:
                    # FROM_STRING/FROM_COLOR have no numeric range to display.
                    self.panel.plotter.update_colorbar(False, (None, None))
                return
            else:
                raise TypeError(f"Field selector received a data type {type(data)}, only Data2D and DataGraph are implemented")

        if self.log_scale.value and not self.is_log_possible(data):
            if pn.state.notifications is not None:
                pn.state.notifications.error(
                    "This field has zero or negative values: the scale is set back to linear.",
                    duration=5000,
                )
            restoring, self._restoring = self._restoring, True
            try:
                self.log_scale.value = False
            finally:
                self._restoring = restoring

        min_val, min_max = set_colors_list(
            data,
            self.slave,
            self.field_color_selector.value,
            self.color_map_selector.value_name,
            False
            if any([self.min_activated.value, self.max_activated.value])
            else self.center_colormap_on_zero_tick.value,
            {},
            min_value=self.min_value.value if self.min_activated.value else None,
            max_value=self.max_value.value if self.max_activated.value else None,
            offset=self.edge_offset.value,
            seed=self.coloring_seed.value,
            log_scale=self.log_scale.value
        )

        if min_val is not None and min_max is not None:
            if self.center_colormap_on_zero_tick.value:
                max_value = max(abs(min_val), abs(min_val + min_max))
                min_value = -max_value
            else:
                max_value = min_val + min_max
                min_value = min_val

            self.panel.plotter.update_colorbar(
                display=True,
                value_range=(min_value, max_value),
                log_scale=self.log_scale.value
            )

            self._restoring = True
            if not self.min_activated.value:
                self.min_value.value = min_value
            if not self.max_activated.value:
                self.max_value.value = max_value
            self._restoring = False
        else:
            self.plotter.update_colorbar(False, (None, None))

    def is_log_possible(self, data: Data2D) -> bool:
        """Tells whether the values can be displayed with a logarithmic scale

        The scale is only used by the fields colored from their values. The other ones ignore it:
        there is nothing to refuse, and the choice is kept for the next field.

        Parameters
        ----------
        data : Data2D
            Data to display

        Returns
        -------
        bool
            All the values are positive, or the field is not colored from its values
        """
        if (
            self.slave.get_label_coloring_mode(self.field_color_selector.value)
            != VisualizationMode.FROM_VALUE
        ):
            return True
        if self.min_activated.value and self.min_value.value is not None:
            return self.min_value.value > 0
        values = np.array(data.cell_values).astype(float)
        values = values[~np.isnan(values)]
        return len(values) == 0 or values.min() > 0

    def _make_scale_choice(self) -> pmui.RadioButtonGroup:
        """Returns the choice of scale, linked to the log scale and centered color map ticks"""

        def current_scale() -> str:
            if self.center_colormap_on_zero_tick.value:
                return "Around 0"
            return "Log" if self.log_scale.value else "Linear"

        editing = False
        scale = segmented(["Linear", "Log", "Around 0"], current_scale())

        def edit_ticks(event):
            if event.new is None or event.new == current_scale():
                return
            # Both ticks may change, the plot is updated once and the choice does not follow them
            nonlocal editing
            restoring, self._restoring = self._restoring, True
            editing = True
            try:
                self.log_scale.value = event.new == "Log"
                self.center_colormap_on_zero_tick.value = event.new == "Around 0"
            finally:
                editing = False
                self._restoring = restoring
            self.trigger_update()

        def edit_scale(*_):
            if not editing:
                scale.value = current_scale()

        scale.param.watch(edit_ticks, "value")
        self.log_scale.param.watch(edit_scale, "value")
        self.center_colormap_on_zero_tick.param.watch(edit_scale, "value")
        return scale

    def make_gui(
        self,
    ) -> pn.viewable.Viewable:
        """Returns a panel viewable to display in the extension tab.

        Returns
        -------
        pn.viewable.Viewable
            Viewable to display in the extension tab
        """
        self.field_color_selector.param.update(
            label="Field", width=None, sizing_mode="stretch_width", margin=theme.margins(6, 4)
        )
        self.color_map_selector.param.update(
            swatch_width=130, width=None, sizing_mode="stretch_width", margin=theme.margins(0, 4)
        )

        # Fields with a text value have no scale, but the colors given to each text can change. The
        # seed is displayed, to get the same colors in another session
        self.coloring_seed.param.update(
            label="Color seed",
            format="0",
            width=None,
            sizing_mode="stretch_width",
            margin=theme.margins(12, 4),
        )
        shuffle_button = action_button("Shuffle colors", visible=self.coloring_seed.visible)
        self.coloring_seed.param.watch(
            lambda event: shuffle_button.param.update(visible=event.new), "visible"
        )

        def shuffle_colors(_):
            self.coloring_seed.value = randint(0, 1000000)

        shuffle_button.on_click(shuffle_colors)

        range_column = pn.Column(
            caption("Scale"),
            self._make_scale_choice(),
            caption("Range"),
            fields_row(compact(self.min_value, "Min"), compact(self.max_value, "Max")),
            fields_row(
                *[
                    pmui.Switch.from_param(
                        tick.param.value,
                        label="Fixed",
                        width=None,
                        sizing_mode="stretch_width",
                        margin=0,
                    )
                    for tick in (self.min_activated, self.max_activated)
                ]
            ),
            margin=0,
            visible=self.force_range_column.visible,
        )
        self.force_range_column.param.watch(
            lambda event: range_column.param.update(visible=event.new), "visible"
        )

        border_slider = pmui.IntSlider(
            label="",
            start=-255,
            end=255,
            step=5,
            value=self.edge_offset.value,
            show_value=False,
            sizing_mode="stretch_width",
            margin=(0, 20),
        )
        border_slider.param.watch(
            lambda event: self.edge_offset.param.update(value=event.new), "value_throttled"
        )
        self.edge_offset.param.watch(
            lambda event: border_slider.param.update(value=event.new), "value"
        )
        border_ends = pn.Row(
            pn.pane.HTML(text_html("Darker"), margin=0),
            pn.layout.HSpacer(),
            pn.pane.HTML(text_html("Lighter"), margin=0),
            width=None, sizing_mode="stretch_width",
            margin=theme.margins(0, 0),
        )

        return settings_column(
            self.field_color_selector,
            caption("Color map"),
            self.color_map_selector,
            self.coloring_seed,
            shuffle_button,
            range_column,
            caption("Cell borders"),
            border_slider,
            border_ends,
        )

    def on_field_change(self, field_name: str):
        """Function called when the user requests a displayed field change

        Parameters
        ----------
        field_name : str
            Name of the new displayed field
        """
        self.field_color_selector.value = field_name
        self.update_range_visibility()

    def to_json(self) -> dict:
        """Returns a dictionary with the information required to rebuild the extension.

        Returns
        -------
        dict
            Information dictionary
        """
        return {
            "field": self.field_color_selector.value,
            "colormap": self.color_map_selector.value_name,
            "center_colormap_on_zero": self.center_colormap_on_zero_tick.value,
            "min_value": self.min_value.value,
            "max_value": self.max_value.value,
            "min_activated": self.min_activated.value,
            "max_activated": self.max_activated.value,
            "edge_offset": self.edge_offset.value,
            "coloring_seed": self.coloring_seed.value,
            "log_scale": self.log_scale.value
        }

    @classmethod
    def from_json(cls, extension: "FieldSelector", info_dict: dict) -> "FieldSelector":
        """Restores the extension from its information dict.

        Parameters
        ----------
        extension : FieldSelector
            Extension instance to restore
        info_dict : dict
            Dictionary containing extension state information

        Returns
        -------
        FieldSelector
            Restored extension
        """
        extension._restoring = True

        try:
            if info_dict.get("field") is not None:
                extension.field_color_selector.value = info_dict["field"]

            extension.color_map_selector.value_name = info_dict.get("colormap", "BuRd")
            extension.center_colormap_on_zero_tick.value = info_dict.get(
                "center_colormap_on_zero", False
            )

            # Restore force range bounds
            if "min_value" in info_dict:
                extension.min_value.value = info_dict["min_value"]
            if "max_value" in info_dict:
                extension.max_value.value = info_dict["max_value"]
            if "min_activated" in info_dict:
                extension.min_activated.value = info_dict["min_activated"]
            if "max_activated" in info_dict:
                extension.max_activated.value = info_dict["max_activated"]

            # Restore edge offset
            if "edge_offset" in info_dict:
                extension.edge_offset.value = info_dict["edge_offset"]

            if "coloring_seed" in info_dict:
                extension.coloring_seed.value = info_dict["coloring_seed"]
            if "log_scale" in info_dict:
                extension.log_scale.value = info_dict["log_scale"]

            # Update UI state for bounds enabled/disabled
            extension.enable_disable_bounds()

            # Update range visibility based on current field
            extension.update_range_visibility()
        finally:
            extension._restoring = False

        return extension

    def on_coupling_update(self):
        """Function called at the end of a coupling time step"""
        labels = self.slave.get_labels(self.panel.panel_type)
        if set(labels) != set(self.field_color_selector.options):
            self.field_color_selector.options = list(self.slave.get_labels(self.panel.panel_type))
