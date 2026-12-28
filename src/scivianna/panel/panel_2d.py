"""
Panel2D - 2D visualization panel for Scivianna.

This module implements Panel2D, a 2D visualization panel that renders
geometry slices with field coloring. It supports both polygon and grid
representations, with interactive zoom/pan capabilities.
"""

import os
from enum import Enum
from typing import Callable, Dict, List, Tuple, Type, Union

import numpy as np
import panel as pn
import param

import scivianna.utils
from scivianna.constants import DEFAULT_ORIGIN, DEFAULT_SIZE, MESH, X, Y, Z
from scivianna.data.data2d import Data2D
from scivianna.enums import UpdateEvent, VisualizationMode, PanelType
from scivianna.extension.ai_assistant import AIAssistant
from scivianna.extension.axes import Axes
from scivianna.extension.extension import Extension
from scivianna.extension.field_selector import FieldSelector
from scivianna.extension.file_loader import FileLoader
from scivianna.extension.slice_3d import Slice3D
from scivianna.interface.generic_interface import Geometry2D
from scivianna.logging_config import get_logger
from scivianna.panel.visualisation_panel import VisualizationPanel
from scivianna.plotter_2d.generic_plotter import Plotter2D
from scivianna.plotter_2d.grid.bokeh import Bokeh2DGridPlotter
from scivianna.plotter_2d.polygon.bokeh import Bokeh2DPolygonPlotter
from scivianna.slave import ComputeSlave
from scivianna.utils.polygon_sorter import PolygonSorter

try:
    from scivianna.plotter_2d.polygon.vtk_2d import VTK2DPolygonPlotter
    has_vtk = True
except (ImportError, ModuleNotFoundError) as e:
    has_vtk = False
    vtk_error = e


class PlotterBackend(Enum):
    """Enumeration of available 2D plotter backends."""

    BOKEH = "bokeh"
    """Bokeh-based 2D polygon renderer (default)."""

    VTK = "vtk"
    """VTK/vtk.js-based 2D polygon renderer with 2D top-down view mode."""

logger = get_logger(__name__)

profile_time = bool(os.environ["VIZ_PROFILE"]) if "VIZ_PROFILE" in os.environ else 0
if profile_time:
    import time

pn.config.inline = True

# Base default extensions for Bokeh backend
default_extensions_bokeh = [FileLoader, FieldSelector, Axes, AIAssistant]

# Default extensions for VTK backend (includes Slice3D for clipping features)
default_extensions_vtk = [FileLoader, FieldSelector, Slice3D, Axes, AIAssistant]


class Panel2D(VisualizationPanel):
    """2D Visualisation panel associated to a code."""

    panel_type: PanelType = PanelType.PLOT_2D
    """Kind of panel, given to the interface when requesting the labels"""

    plotter: Plotter2D
    """ 2D plotter displaying and updating the figure
    """
    current_data: Data2D
    """ Displayed data and their properties.
    """
    colormap = param.String()

    def __init__(
        self,
        slave: ComputeSlave,
        name="",
        display_polygons: bool = True,
        plotter_backend: PlotterBackend = PlotterBackend.BOKEH,
        extensions: List[Extension] = None,
        extension_jsons: dict[Type[Extension], dict] = {},
        data: Data2D = None,
        displayed_field: str = MESH,
        colormap: str = "BuRd",
        u: Tuple[float, float, float] = X,
        v: Tuple[float, float, float] = Y,
        origin: Tuple[float, float, float] = None,
        size_u: float = 1.0,
        size_v: float = 1.0,
    ):
        """Visualization panel constructor

        Parameters
        ----------
        slave : ComputeSlave
            ComputeSlave object to which request the plots.
        name : str
            Name of the panel.
        display_polygons : bool
            Display as polygons or as a 2D grid. Deprecated: use plotter_backend instead.
        plotter_backend : PlotterBackend
            Backend to use for rendering. BOKEH for Bokeh-based renderer, VTK for VTK/vtk.js-based renderer.
        extensions : List[Extension]
            Extensions to add to the panel
        extension_jsons : dict[Type[Extension], dict]
            Panel extensions initial options
        data : Data2D
            Data2D object with which the panel is initialized.
        displayed_field : str
            Name of the field to display initially, defaults to MESH.
        colormap : str
            Colormap name for coloring the data, defaults to "BuRd".
        u : Tuple[float, float, float]
            Direction vector for the horizontal axis, defaults to X.
        v : Tuple[float, float, float]
            Direction vector for the vertical axis, defaults to Y.
        origin : Tuple[float, float, float], optional
            Physical 3D position of the slice center
        size_u : float
            Size of the slice along the u axis, defaults to 1.0.
        size_v : float
            Size of the slice along the v axis, defaults to 1.0.
        """
        code_interface: Type[Geometry2D] = slave.code_interface
        assert issubclass(
            code_interface, Geometry2D
        ), f"A VisualizationPanel can only be given a Geometry2D interface slave, received {code_interface}."

        self.__data_to_update: bool = False
        self.__new_data = {}

        #
        #   Initializing attributes
        #
        self.update_polygons = False
        """Need to update the polygons geometry (vs just colors)"""
        self.display_polygons = display_polygons
        self.plotter_backend = plotter_backend

        self.polygon_sorter = PolygonSorter()

        self.field_change_callback: Callable = None
        """Function to call when the field is changed"""

        self.on_axes_change_callback: Callable = None
        """Function to call when the axes are changed"""

        self._pending_updates: Dict = {}
        """Pending visual updates to apply on next tick"""

        #
        #   Plotter creation
        #
        if self.plotter_backend == PlotterBackend.VTK:
            if not self.display_polygons:
                raise ValueError("VTK plotter can't be used for grid plots.")
            if not has_vtk:
                raise vtk_error
            self.plotter = VTK2DPolygonPlotter()
        elif self.display_polygons:
            self.plotter = Bokeh2DPolygonPlotter()
        else:
            self.plotter = Bokeh2DGridPlotter()

        # Use appropriate default extensions based on backend if none provided
        if extensions is None:
            if self.plotter_backend == PlotterBackend.VTK:
                extensions = default_extensions_vtk
            else:
                extensions = default_extensions_bokeh

        super().__init__(slave, name, extensions.copy(), extension_jsons)

        self.u = u
        self.v = v

        # Store coordinates in new style: origin, size_u, size_v
        # origin must be provided as a physical 3D position
        self.origin = origin if origin is not None else DEFAULT_ORIGIN.copy()

        self.size_u = size_u if size_u is not None else DEFAULT_SIZE
        self.size_v = size_v if size_v is not None else DEFAULT_SIZE

        #
        #   First plot on XY basic range
        #
        self.displayed_field = displayed_field
        for extension in self.extensions:
            extension.on_field_change(displayed_field)
            extension.on_frame_change(u, v)
            extension.on_range_change(self.origin, self.size_u, self.size_v)

        self.colormap = colormap

        if data is None:
            data_ = self.compute_fn(self.u, self.v, self.origin, self.size_u, self.size_v)
        else:
            logger.info(
                "Panel2D %s initialized with Data2D object, restoring %d cells",
                self.panel_name,
                len(data.cell_ids),
            )
            data_ = data
            self.update_polygons = True

        self.plotter.set_axes(self.u, self.v, self.origin)
        self.plotter.plot_2d_frame(data_)

        self.current_data = data_

        # Attach the range update callback to the event
        self.plotter._set_callback_on_range_update(self.ranges_callback)
        self.figure.range_events = self.updates_on_range()

        try:
            pn.state.on_session_created(self.recompute)
        except Exception:
            pass

    def key_pressed(self, *events):
        """Callback function triggered when a key is pressed in the overlay component.
        It updates the `key` parameter of the panel with the last key pressed.
        If the key is 'X', 'Y', or 'Z', it changes the axes accordingly. If the key is 'F', it flips the u axis.

        Parameters
        ----------
        *events : tuple
            Event information, not used in this function.
        """
        if self.figure.key:
            if self.figure.key == "x":
                logger.info("Key pressed: X - Changing axes to XZ for panel %s", self.panel_name)
                if np.array_equal(self.u, Y) and np.array_equal(self.v, Z):
                    self.set_coordinates(
                        u=(0, -1, 0),
                        v=Z,
                    )
                else:
                    self.set_coordinates(
                        u=Y,
                        v=Z,
                    )
            if self.figure.key == "y":
                logger.info("Key pressed: Y - Setting axes to Y and Z for panel %s", self.panel_name)
                if np.array_equal(self.u, X) and np.array_equal(self.v, Z):
                    self.set_coordinates(
                        u=(-1, 0, 0),
                        v=Z,
                    )
                else:
                    self.set_coordinates(
                        u=X,
                        v=Z,
                    )
            elif self.figure.key == "z":
                logger.info("Key pressed: Z - Setting axes to X and Y for panel %s", self.panel_name)
                if np.array_equal(self.u, X) and np.array_equal(self.v, Y):
                    self.set_coordinates(
                        u=(-1, 0, 0),
                        v=Y,
                    )
                else:
                    self.set_coordinates(
                        u=X,
                        v=Y,
                    )

            elif self.figure.key == "f":
                logger.info("Key pressed: F - Flipping u axis for panel %s", self.panel_name)
                self.set_coordinates(
                    u=[-e for e in self.u],
                    v=self.v,
                )
        super().key_pressed(*events)

    @pn.io.hold()
    def _apply_update(self):
        """Apply pending visual updates to the plotter.
        Called via add_next_tick_callback to ensure UI thread safety.
        """
        if profile_time:
            st = time.time()

        # Update data visualization if needed
        if self._pending_updates.get("data"):
            shapes_matching = (
                self.current_data.cell_ids.shape == self._pending_updates["data"].cell_ids.shape
            )
            self.current_data = self._pending_updates["data"]
            if self.update_polygons or not shapes_matching:
                self.plotter.update_2d_frame(self.current_data)
            else:
                self.plotter.update_colors(self.current_data)

            if isinstance(self.plotter, Bokeh2DGridPlotter):
                self.plotter.set_range(
                    (
                        self.current_data.u_values.min(),
                        self.current_data.u_values.max()
                    ),(
                        self.current_data.v_values.min(),
                        self.current_data.v_values.max()
                    )
                )

        # Clear pending updates
        self._pending_updates = {}
        self.marked_to_recompute = False

        if profile_time:
            logger.debug("Apply update: %.3fs", time.time() - st)

        # Force notebook refresh
        pn.io.push_notebook(self.figure)

    def _schedule_recompute(self):
        """Schedule a recompute on the next UI tick."""
        self.marked_to_recompute = True
        if pn.state.curdoc is not None:
            pn.state.curdoc.add_next_tick_callback(self._do_recompute)
        elif scivianna.utils._testing:
            self._do_recompute()

    def _schedule_update(self):
        """Schedule a visual update on the next UI tick (no data recompute)."""
        if pn.state.curdoc is not None:
            pn.state.curdoc.add_next_tick_callback(self._apply_update)
        elif scivianna.utils._testing:
            self._apply_update()

    def _do_recompute(self):
        """Perform the actual recompute and schedule visual update."""
        if not self.marked_to_recompute:
            return

        if profile_time:
            st = time.time()

        u, v = self.get_uv()

        logger.info(
            "%s - Recomputing for axes %s, %s, origin: %s, size_u: %.3f, size_v: %.3f, field: %s",
            self.panel_name,
            u,
            v,
            self.origin,
            self.size_u,
            self.size_v,
            self.displayed_field,
        )

        data = self.compute_fn(u, v, self.origin, self.size_u, self.size_v)

        if data is not None:
            if profile_time:
                logger.debug("Plot panel compute function: %.3fs", time.time() - st)
                st = time.time()

            # Build pending updates directly
            self._pending_updates = {"data": data}

            # if (
            #     self.slave.get_label_coloring_mode(self.displayed_field)
            #     == VisualizationMode.FROM_VALUE
            # ):
            #     self._pending_updates["colorbar"] = {
            #         "new_low": np.nanmin(np.array(data.cell_values).astype(float)),
            #         "new_high": np.nanmax(np.array(data.cell_values).astype(float)),
            #     }
            #     self._pending_updates["display_colorbar"] = True
            # else:
            #     self._pending_updates["display_colorbar"] = False

            if profile_time:
                logger.debug("Plot panel preparing data: %.3fs", time.time() - st)

            # Schedule visual update
            self._schedule_update()

    def compute_fn(
        self,
        u: Tuple[float, float, float],
        v: Tuple[float, float, float],
        origin: Tuple[float, float, float],
        size_u: float,
        size_v: float,
    ) -> Data2D:
        """Request the slave to compute a new frame, and updates the data to display

        Parameters
        ----------
        u : Tuple[float, float, float]
            Direction vector along the horizontal axis
        v : Tuple[float, float, float]
            Direction vector along the vertical axis
        origin : Tuple[float, float, float]
            Physical 3D position of the slice center
        size_u : float
            Size of the slice along the u axis
        size_v : float
            Size of the slice along the v axis

        Returns
        -------
        Data2D
            Geometry data.
        """
        options = {}
        for extension in self.extensions:
            ext_options = extension.provide_options()
            options.update(ext_options)

        if self.panel_coupling_extension is not None:
            coupling_options = self.panel_coupling_extension.provide_options()
            for key, value in coupling_options.items():
                options[key] = value

        computed_data = self.slave.compute_2D_data(
            list(u),
            list(v),
            list(origin),
            size_u,
            size_v,
            None,
            self.displayed_field,
            options,
            caller=self.panel_name,
        )

        if computed_data is None:
            logger.error(
                "Got None from computed data on %s, returning past values", self.panel_name
            )
            return None

        computed_data, polygons_updated = computed_data

        for extension in self.extensions:
            extension.on_updated_data(computed_data)

        if polygons_updated or (self.polygon_sorter.sort_indexes is None):
            self.polygon_sorter.sort_from_value(computed_data)
            self.update_polygons = True
        else:
            # sort_list recomputes the order if the cells differ from the previous frame
            self.update_polygons = self.polygon_sorter.sort_list(computed_data)

        return computed_data

    _update_event: Union[UpdateEvent, List[UpdateEvent]] = UpdateEvent.RECOMPUTE

    @property
    def update_event(self) -> Union[UpdateEvent, List[UpdateEvent]]:
        """Events on which the panel is recomputed"""
        return self._update_event

    @update_event.setter
    def update_event(self, update_event: Union[UpdateEvent, List[UpdateEvent]]):
        self._update_event = update_event
        if getattr(self, "figure", None) is not None:
            self.figure.range_events = self.updates_on_range()

    def updates_on_range(self) -> bool:
        """Tells if the panel is recomputed when its range changes

        Returns
        -------
        bool
            Whether the update events contain ``UpdateEvent.RANGE_CHANGE``
        """
        if isinstance(self.update_event, list):
            return UpdateEvent.RANGE_CHANGE in self.update_event
        return self.update_event == UpdateEvent.RANGE_CHANGE

    def ranges_callback(
        self,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
    ):
        """Updates the bounds FloatInput based on the current frame zoom.

        Parameters
        ----------
        x0 : float
            Horizontal axis minimum value
        x1 : float
            Horizontal axis maximum value
        y0 : float
            Vertical axis minimum value
        y1 : float
            Vertical axis maximum value
        """
        # Convert x0, x1, y0, y1 (center coordinates in physical space) to origin/size_u/size_v
        u_arr = np.array(self.u, dtype=float)
        v_arr = np.array(self.v, dtype=float)
        w_arr = np.cross(u_arr, v_arr)

        center_u = (x1 + x0) * 0.5
        center_v = (y0 + y1) * 0.5

        new_size_u = x1 - x0
        new_size_v = y1 - y0

        # Compute origin from center coordinates
        if self.updates_on_range():
            origin = center_u * u_arr + center_v * v_arr + np.dot(w_arr, self.origin) * w_arr
            if np.allclose(
                [*origin, new_size_u, new_size_v],
                [*self.origin, self.size_u, self.size_v],
                rtol=0,
                atol=1e-6 * max(abs(new_size_u), abs(new_size_v)),
            ):
                # Already displayed
                return
            self.origin = origin

            if new_size_u != self.size_u or new_size_v != self.size_v:
                self.size_u = new_size_u
                self.size_v = new_size_v

                for extension in self.extensions:
                    extension.on_range_change(self.origin, self.size_u, self.size_v)

            self._schedule_recompute()

    def get_uv(
        self,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Returns the normalized u and v axis direction vectors.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            Normalized vectors u, v
        """
        u = self.u / np.linalg.norm(self.u)
        v = self.v / np.linalg.norm(self.v)

        return u, v

    def recompute(self, *args, **kwargs):
        """Recomputes the figure based on the new bounds and parameters.
        Public method that triggers the recompute pipeline.
        """
        self._schedule_recompute()

    def duplicate(self, keep_name: bool = False) -> "VisualizationPanel":
        """Get a copy of the panel. A panel of the same type is generated, the current display too, but a new slave process is created.

        Parameters
        ----------
        keep_name : bool
            New panel name is the same as the current, if not, a number iterates at the end of the name

        Returns
        -------
        VisualizationPanel
            Copy of the visualisation panel
        """
        new_visualiser = Panel2D(
            slave=self.slave.duplicate(),
            name=self.panel_name,
            display_polygons=self.display_polygons,
            plotter_backend=self.plotter_backend,
            extensions=[e for e in self.extension_classes],
        )
        new_visualiser.copy_index = self.copy_index

        if isinstance(self.update_event, list):
            new_visualiser.update_event = self.update_event.copy()
        else:
            new_visualiser.update_event = self.update_event

        new_visualiser.sync_field = self.sync_field

        new_visualiser.set_coordinates(
            u=self.u, v=self.v, origin=self.origin, size_u=self.size_u, size_v=self.size_v
        )
        new_visualiser.set_field(self.displayed_field)
        new_visualiser.set_colormap(self.colormap)

        return new_visualiser

    def get_slave(
        self,
    ) -> ComputeSlave:
        """Returns the current panel code slave

        Returns
        -------
        ComputeSlave
            Panel slave
        """
        return self.slave

    def provide_on_mouse_move_callback(self, callback: Callable):
        """Stores a function to call everytime the user moves the mouse on the plot.
        Functions arguments are location, cell_id.

        Parameters
        ----------
        callback : Callable
            Function to call.
        """
        self.plotter.provide_on_mouse_move_callback(callback)

    def provide_on_clic_callback(self, callback: Callable):
        """Stores a function to call everytime the user clics on the plot.
        Functions arguments are location, cell_id.

        Parameters
        ----------
        callback : Callable
            Function to call.
        """
        self.plotter.provide_on_clic_callback(callback)

    def provide_field_change_callback(self, callback: Callable):
        """Stores a function to call everytime the displayed field is changed.
        the functions takes a string as argument.

        Parameters
        ----------
        callback : Callable
            Function to call.
        """
        self.field_change_callback = callback

    def recompute_at(self, position: Tuple[float, float, float], cell_id: Union[int, str]):
        """Triggers a panel recomputation at the provided location. Called by layout update event.

        Parameters
        ----------
        position : Tuple[float, float, float]
            Location to provide to the slave
        cell_id : Union[int, str]
            cell id to provide to the slave
        """
        if not np.allclose(position, self.origin):
            self.origin = position

            for extension in self.extensions:
                extension.on_range_change(self.origin, self.size_u, self.size_v)

            self.plotter.set_axes(self.u, self.v, self.origin)

            self._schedule_recompute()

    def set_coordinates(
        self,
        u: Tuple[float, float, float] = None,
        v: Tuple[float, float, float] = None,
        origin: Tuple[float, float, float] = None,
        size_u: float = None,
        size_v: float = None,
    ):
        """Updates the plot coordinates

        Parameters
        ----------
        u : Tuple[float, float, float], optional
            Horizontal axis direction vector, by default None
        v : Tuple[float, float, float], optional
            Vertical axis direction vector, by default None
        origin : Tuple[float, float, float], optional
            Physical 3D position of the slice center, by default None
        size_u : float, optional
            Size of the slice along the u axis, by default None
        size_v : float, optional
            Size of the slice along the v axis, by default None
        """
        update_axes = False
        if u is not None:
            if not type(u) in [tuple, list, np.ndarray]:
                raise TypeError(
                    f"u must have one of the following types: [tuple, list, np.ndarray], found {type(u)}"
                )
            if not len(u) == 3:
                raise ValueError(f"u must be of length 3, found {len(u)}")
            if not np.array_equal(u, self.u):
                self.u = u
                update_axes = True

        if v is not None:
            if not type(v) in [tuple, list, np.ndarray]:
                raise TypeError(
                    f"v must have one of the following types: [tuple, list, np.ndarray], found {type(v)}"
                )
            if not len(v) == 3:
                raise ValueError(f"v must be of length 3, found {len(v)}")
            if not np.array_equal(v, self.v):
                self.v = v
                update_axes = True

        if update_axes:
            for extension in self.extensions:
                extension.on_frame_change(self.u, self.v)

        update_range = False

        # Handle origin parameter (tuple of 3 floats representing the slice center)
        if origin is not None:
            if not type(origin) in [tuple, list, np.ndarray]:
                raise TypeError(
                    f"origin must be a tuple/list/ndarray of 3 floats, found type {type(origin)}"
                )
            if len(origin) != 3:
                raise ValueError(f"origin must be of length 3, found {len(origin)}")
            if not np.allclose(origin, self.origin):
                self.origin = list(origin)
                update_range = True

        # Handle size_u and size_v parameters
        if size_u is not None:
            if not type(size_u) in [float, int]:
                raise TypeError(f"size_u must be a number, found type {type(size_u)}")
            if size_u != self.size_u:
                self.size_u = size_u
                update_range = True

        if size_v is not None:
            if not type(size_v) in [float, int]:
                raise TypeError(f"size_v must be a number, found type {type(size_v)}")
            if size_v != self.size_v:
                self.size_v = size_v
                update_range = True

        if update_range:
            for extension in self.extensions:
                extension.on_range_change(self.origin, self.size_u, self.size_v)

        if update_axes or update_range:
            self.plotter.set_axes(self.u, self.v, self.origin)
            self._schedule_recompute()

            if self.update_event == UpdateEvent.AXES_CHANGE or (
                isinstance(self.update_event, list) and UpdateEvent.AXES_CHANGE in self.update_event
            ):
                if self.on_axes_change_callback is not None:
                    self.on_axes_change_callback(
                        u=self.u,
                        v=self.v,
                        origin=self.origin,
                        size_u=self.size_u,
                        size_v=self.size_v,
                    )

    def set_field(self, field_name: str):
        """Updates the plotted field

        Parameters
        ----------
        field_name : str
            New field to display

        Raises
        ------
        ValueError
            If the requested field is not available on the slave
        """
        if self.displayed_field != field_name:
            if field_name not in self.slave.get_labels(self.panel_type):
                raise ValueError(
                    f"Requested field {field_name} : field unavailable, available values : {self.slave.get_labels(self.panel_type)}."
                )

            self.displayed_field = field_name
            self.update_title()

            # Reseting indexes to prevent weird edges
            if pn.state.curdoc is not None:
                pn.state.curdoc.add_next_tick_callback(self.polygon_sorter.reset_indexes)
            elif scivianna.utils._testing:
                self.polygon_sorter.reset_indexes()

            for extension in self.extensions:
                extension.on_field_change(field_name)

            if pn.state.curdoc is not None:
                pn.state.curdoc.add_next_tick_callback(self.recompute)
            elif scivianna.utils._testing:
                self.recompute()

            if self.field_change_callback is not None:
                self.field_change_callback(field_name)

    def set_colormap(self, colormap: str):
        """Sets the current color map

        Parameters
        ----------
        colormap : str
            Color map name
        """
        if colormap != self.colormap:
            self.colormap = colormap
            self._schedule_recompute()

    def to_json(self) -> Dict:
        """Returns a dictionnary with the information about the visualization panel

        Returns
        -------
        Dict
            Information dict
        """
        return {
            "name": self.panel_name,
            "u": self.u,
            "v": self.v,
            "origin": self.origin,
            "size_u": self.size_u,
            "size_v": self.size_v,
            "displayed_field": self.displayed_field,
            "display_polygons": self.display_polygons,
            "plotter_backend": self.plotter_backend.value,
            "colormap": self.colormap,
            "sync_field": self.sync_field,
            "update_event": self.update_event,
        }

    @classmethod
    def from_json(
        cls,
        info_dict: Dict,
        slave: ComputeSlave,
        data: Data2D,
        extensions: List[Extension],
        extension_jsons: dict[Type[Extension], dict]
    ) -> "Panel2D":
        """Restores the visualization panel from its information dict

        Parameters
        ----------
        info_dict : Dict
            Dictionnary containing all required information to restore the panel
        slave : ComputeSlave
            Panel associated slave
        data : Data2D
            Initial state Data2D
        extensions : List[Extension]
            Extensions to add to the panel
        extension_jsons : dict[Type[Extension], dict]
            Panel extensions initial options

        Returns
        -------
        Panel2D
            Restored panel
        """
        # Get plotter_backend from info_dict, default to BOKEH for backward compatibility
        backend_value = info_dict.get("plotter_backend", "bokeh")
        plotter_backend = PlotterBackend(backend_value)

        panel = Panel2D(
            slave=slave,
            name=info_dict["name"],
            display_polygons=info_dict["display_polygons"],
            plotter_backend=plotter_backend,
            extensions=extensions,
            data=data,
            displayed_field=info_dict["displayed_field"],
            colormap=info_dict["colormap"],
            u=info_dict["u"],
            v=info_dict["v"],
            origin=info_dict.get("origin"),
            size_u=info_dict.get("size_u", 1.0),
            size_v=info_dict.get("size_v", 1.0),
            extension_jsons = extension_jsons
        )
        panel.sync_field = info_dict["sync_field"]
        panel.update_event = info_dict["update_event"]
        return panel

    def provide_on_axes_change_callback(self, callback: Callable):
        """Stores a function to call everytime the axes are changed.
        the functions takes two numpy arrays and three values (u, v, origin, size_u, size_v).

        Parameters
        ----------
        callback : Callable
            Function to call.
        """
        self.on_axes_change_callback = callback
