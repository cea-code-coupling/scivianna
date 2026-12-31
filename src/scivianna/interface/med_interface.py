"""
MEDCoupling interface for Scivianna.

This module provides an interface for reading and visualizing MED files
using the MEDCoupling library. It supports both 2D and 3D visualization
with field data extraction.
"""

import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Tuple, Union, Optional

import numpy as np
import panel as pn
import panel_material_ui as pmui

if TYPE_CHECKING:
    from scivianna.panel.visualisation_panel import VisualizationPanel
    from scivianna.slave import ComputeSlave
    from scivianna.plotter_2d.generic_plotter import Plotter2D

import medcoupling

import scivianna
from scivianna.component.tool_widgets import caption, note, settings_column
from scivianna.constants import CSV, DEFAULT_ORIGIN, GEOMETRY, MESH
from scivianna.data.data2d import Data2D
from scivianna.data.data3d import Data3D
from scivianna.enums import GeometryType, VisualizationMode, PanelType
from scivianna.extension.extension import Extension
from scivianna.icon import get_icon
from scivianna.interface.generic_interface import CouplingInterface, Geometry2DPolygon, Geometry3D
from scivianna.logging_config import get_logger
from scivianna.theme import margins
from scivianna.utils.polygonize_tools import PolygonCoords, PolygonElement

logger = get_logger(__name__)

profile_time = bool(os.environ["VIZ_PROFILE"]) if "VIZ_PROFILE" in os.environ else 0
if profile_time:
    import time

icon_svg = get_icon("salome")


class MEDCouplingExtension(Extension):
    """Extension to select the time step of a field, and the position of the slice."""

    short_title = "MED field"

    def __init__(self, slave: "ComputeSlave", plotter: "Plotter2D", panel: "VisualizationPanel"):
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
            "MEDCoupling",
            icon_svg,
            slave,
            plotter,
            panel,
        )

        self.description = """
This extension allows defining the medcoupling field display parameters.
"""

        self.iconsize = "1.0em"

        self.field_iterations = None
        self.field_iterations = self.slave.call_custom_function("get_iterations", {})

        if self.field_iterations is not None and len(self.field_iterations) > 0:
            self.field_name = list(self.field_iterations.keys())[0]
            default_iteration = self.field_iterations[self.field_name][0][0]
            default_order = self.field_iterations[self.field_name][0][1]
        else:
            self.field_name = MESH
            default_iteration = 0
            default_order = 0

        self.iteration_input = pmui.IntInput(
            label="Iteration",
            value=default_iteration,
            description="Med field iteration.",
            width=280,
            color="primary",
            sx={},
        )
        self.order_input = pmui.IntInput(
            label="Order", value=default_order, description="Med field order.", width=280
        )
        self.slider_w = pmui.FloatSlider(label="W coordinate", visible=False, width=280)

        self.step_select = pmui.Select(
            label="Time step", width=None, sizing_mode="stretch_width", margin=margins(6, 4)
        )
        self.step_select.param.watch(self.change_step, "value")
        self.single_step_note = note("This field has a single result.")
        self.position_slider = pmui.EditableFloatSlider(
            label="",
            step=0.01,
            format="0.00",
            width=None,
            sizing_mode="stretch_width",
            margin=(0, 16),
        )
        self.position_slider.param.watch(
            lambda event: self.slider_w.param.update(value=event.new), "value_throttled"
        )
        self.position_column = pn.Column(
            caption("Position along the normal axis"),
            self.position_slider,
            margin=0,
            sizing_mode="stretch_width",
            visible=False,
        )
        self.slider_w.param.watch(
            lambda event: self.position_column.param.update(visible=event.new), "visible"
        )
        self.slider_w.param.watch(self._update_position_slider, ["start", "end", "value"])

        self.valid = True

        self.iteration_input.param.watch(self.recompute, "value")
        self.order_input.param.watch(self.recompute, "value")
        self.iteration_input.param.watch(self._update_steps, "value")
        self.order_input.param.watch(self._update_steps, "value")
        self.slider_w.param.watch(self.on_slider_change, "value")

        self.u = (1, 0, 0)
        self.v = (0, 1, 0)

        self.origin = tuple(DEFAULT_ORIGIN)

        self.w = 0.01

        self.on_file_load(None, None)

    def provide_options(self) -> Dict[str, float]:
        """Provide the medcoupling interface options

        Returns
        -------
        Dict[str, float]
            MED options
        """
        return {
            "Iteration": self.iteration_input.value,
            "Order": self.order_input.value,
        }

    def on_field_change(self, field_name: str):
        """Saves field name and checks order/iteration values

        Parameters
        ----------
        field_name : str
            New displayed field
        """
        self.field_name = field_name
        self.check_int_inputs(force_valid_values=True)
        self._update_steps()

    @pn.io.hold()
    def _update_steps(self, *args):
        """Lists the time steps of the displayed field, and selects the current one"""
        steps = (self.field_iterations or {}).get(self.field_name) or []
        options = {
            "No time step"
            if (iteration, order) == (-1, -1)
            else f"Iteration {iteration}, order {order}": (iteration, order)
            for iteration, order in steps
        }
        current = (self.iteration_input.value, self.order_input.value)
        self.step_select.param.update(
            options=options,
            value=current if current in options.values() else None,
            disabled=len(options) < 2,
        )
        self.single_step_note.visible = len(options) == 1

    def change_step(self, event):
        """Displays the selected time step

        Parameters
        ----------
        event : Any
            Change event of the time step selector
        """
        if event.new is None:
            return
        iteration, order = event.new
        if (iteration, order) == (self.iteration_input.value, self.order_input.value):
            return

        # The couple is not valid between the two changes, the plot is updated once
        restoring, self._restoring = self._restoring, True
        try:
            self.iteration_input.value = iteration
            self.order_input.value = order
        finally:
            self._restoring = restoring
        self._update_steps()
        self.recompute()

    def _update_position_slider(self, *args):
        """Gives the slice position and its bounds to the displayed slider"""
        self.position_slider.param.update(
            start=self.slider_w.start, end=self.slider_w.end, value=self.slider_w.value
        )

    def on_file_load(self, file_path, file_key):
        """Catches the file load event to update its data"""
        self.field_iterations = self.slave.call_custom_function("get_iterations", {})
        self.check_int_inputs(force_valid_values=True)
        self._update_steps()
        self.update_slider_range()

    def on_slider_change(self, event):
        """Updates the panel w coordinate on slider change"""
        if self._restoring:
            return
        if self.slider_w.value != self.w:
            origin = np.array(self.origin) + np.cross(self.u, self.v) * (
                self.slider_w.value - self.w
            )
            logger.debug("Setting origin to %s", origin)
            self.panel.set_coordinates(origin=origin)

    @pn.io.hold()
    def update_slider_range(
        self,
    ):
        """Update slider bounds based on the mesh bounding box"""
        bounding_box = self.slave.call_custom_function("get_bounding_box", {})
        if bounding_box is None:
            return

        if len(bounding_box) == 2:
            # 2D geometry
            x_range, y_range = bounding_box
            z_range = 0, 0
        else:
            x_range, y_range, z_range = bounding_box

        w = np.cross(self.u, self.v).astype(float)
        w /= np.linalg.norm(w).astype(float)
        self.w = np.dot(w, self.origin)

        min_vect = np.array([x_range[0], y_range[0], z_range[0]])
        max_vect = np.array([x_range[1], y_range[1], z_range[1]])

        min_w = np.dot(w, min_vect)
        max_w = np.dot(w, max_vect)

        if self.slider_w.start != min(min_w, max_w):
            self.slider_w.start = min(min_w, max_w)

        if self.slider_w.end != max(min_w, max_w):
            self.slider_w.end = max(min_w, max_w)

        if self.w != self.slider_w.value:
            self.slider_w.value = self.w

        if not self.slider_w.visible:
            self.slider_w.visible = True

    def on_range_change(self, origin: Tuple[float, float, float], size_u: float, size_v: float):
        """Saves the frame bounds on both coordinates

        Parameters
        ----------
        origin : Tuple[float, float, float]
            Physical 3D position of the slice center
        size_u : float
            Size of the slice along the u axis
        size_v : float
            Size of the slice along the v axis
        """
        self.origin = origin
        self.update_slider_range()

    def on_frame_change(self, u_vector, v_vector):
        """Saves new u and v vectors

        Parameters
        ----------
        u_vector : np.ndarray
            Horizontal vector
        v_vector : np.ndarray
            Vertical vector
        """
        self.u = np.array(u_vector)
        self.v = np.array(v_vector)

        self.update_slider_range()

    @pn.io.hold()
    def check_int_inputs(self, force_valid_values: bool = False):
        """Checks iteration and order intinputs values

        Parameters
        ----------
        force_valid_values : bool
            Sets values to valid values if not valid
        """
        if self.field_name is None or (
            self.field_iterations is None or self.field_name not in self.field_iterations
        ):
            return

        tup = (self.iteration_input.value, self.order_input.value)

        if tup in self.field_iterations[self.field_name]:
            self.iteration_input.color = "primary"
            self.order_input.color = "primary"

            self.iteration_input.sx = {}
            self.order_input.sx = {}

        elif force_valid_values:
            self.iteration_input.value, self.order_input.value = self.field_iterations[
                self.field_name
            ][0]

        else:
            # https://panel-material-ui.holoviz.org/how_to/customize.html
            pn.state.notifications.error(
                "Iteration/order couple not valid, see console for available values."
            )
            logger.error(
                "Available iteration/order values for field '%s': %s",
                self.field_name,
                self.field_iterations[self.field_name],
            )

            self.iteration_input.color = "error"
            self.order_input.color = "error"
            self.iteration_input.sx = {
                # Target the notched outline (border) of the MUI OutlinedInput
                "& .MuiOutlinedInput-notchedOutline": {
                    "borderColor": "red",
                }
            }
            self.order_input.sx = {
                # Target the notched outline (border) of the MUI OutlinedInput
                "& .MuiOutlinedInput-notchedOutline": {
                    "borderColor": "red",
                }
            }

    def recompute(self, *args, **kwargs):
        """Recompute event on intinput changes"""
        if self._restoring:
            return
        self.check_int_inputs()
        if self.valid:
            self.panel.recompute()

    def make_gui(
        self,
    ) -> pn.viewable.Viewable:
        """Returns a panel viewable to display in the extension tab.

        Returns
        -------
        pn.viewable.Viewable
            Viewable to display in the extension tab
        """
        return settings_column(
            self.step_select,
            self.single_step_note,
            self.position_column,
        )

    def to_json(self) -> dict:
        """Returns a dictionary with the information required to rebuild the extension.

        Returns
        -------
        dict
            Information dictionary
        """
        return {
            "field_name": self.field_name,
            "iteration": self.iteration_input.value,
            "order": self.order_input.value,
            "origin": self.origin,
            "w": self.w,
        }

    @classmethod
    def from_json(
        cls, extension: "MEDCouplingExtension", info_dict: dict
    ) -> "MEDCouplingExtension":
        """Restores the extension from its information dict.

        Parameters
        ----------
        extension : MEDCouplingExtension
            Extension instance to restore
        info_dict : dict
            Dictionary containing extension state information

        Returns
        -------
        MEDCouplingExtension
            Restored extension
        """
        extension._restoring = True

        if info_dict.get("field_name") is not None:
            extension.field_name = info_dict["field_name"]

        if info_dict.get("iteration") is not None:
            extension.iteration_input.value = info_dict["iteration"]

        if info_dict.get("order") is not None:
            extension.order_input.value = info_dict["order"]

        if info_dict.get("origin") is not None:
            extension.origin = info_dict["origin"]

        if info_dict.get("w") is not None:
            extension.w = info_dict["w"]

        extension._restoring = False

        return extension


class MEDInterface(Geometry2DPolygon, Geometry3D, CouplingInterface):
    """Interface for MEDCoupling (.med) files: 2D slices, 3D meshes and C3PO coupling."""

    file_path: str
    """MEDCoupling .med file path saved to read MedCouplingFields later."""

    meshnames: List[str]
    """Names of the meshes stored in the .med file."""

    mesh: List[Tuple[medcoupling.MEDCouplingUMesh, float]]
    """List of (mesh, time) tuples read from the .med file."""

    fieldnames: List[str]
    """Names of the fields stored in the .med file at the selected mesh name."""

    fields_iterations: Dict[str, List[Tuple[int, int]]]
    """List containing for tuples storing the field name, and the associated iteration."""

    fields: Dict[str, List[Tuple[np.ndarray, float]]]
    """Dictionnary containing the list of (field_np_array, time) for each read field."""

    cell_dicts: Dict[int, int]
    """Dictionary with caller as key storing the cell_dict for each caller"""

    templates: Dict[str, medcoupling.MEDCouplingFieldDouble]

    """ Support mesh
    """
    geometry_type: GeometryType = GeometryType._3D_INFINITE
    extensions = [MEDCouplingExtension]

    def __init__(self):
        """MEDCoupling interface constructor."""
        self.data: Dict[str, Data2D] = {}
        """Dictionary with caller as key storing past computed data for each caller"""
        self.file_path = None
        """Read file path saved for lazy load"""
        self.meshnames = []
        """List of mesh names in the file"""
        self.mesh: List[Tuple[medcoupling.MEDCouplingUMesh, float]] = []
        """List of (mesh, time) tuples"""
        self.fieldnames = []
        """List of fields in the current mesh"""
        self.fields: Dict[str, List[Tuple[np.ndarray, float]]] = {}
        """Dictionary of field name to list of (np_array, time) tuples"""
        self.fields_iterations = {}
        """Dictionnary containing the med file available (iter, order) couples"""
        self.last_computed_frame = {}
        """Dictionary with caller as key storing parameters of the last computed frame"""
        self.current_time = 0.0
        """Current simulation time"""
        self.templates = {}

        self.last_label = None
        """Last called label"""

        self.data3d: Dict[str, Data3D] = {}
        """Dictionary with caller as key storing past computed data3D for each caller"""
        self.last_computed_3d_time = -1
        """Last computed 3D time"""

    def read_file(
        self,
        file_path: Union[
            str, Path, "medcoupling.MEDCouplingUMesh", "medcoupling.MEDCouplingFieldDouble"
        ],
        file_label: str,
    ):
        """Read a file and store its content in the interface

        Parameters
        ----------
        file_path : str, Path, MEDCouplingUMesh or MEDCouplingFieldDouble
            File to read, or a MEDCoupling mesh/field object provided directly.
            If a mesh or field object is given, it is stored as-is and no file I/O is performed.
        file_label : str
            Label to define the file type
        """
        if file_label == GEOMETRY:
            if profile_time:
                start_time = time.time()

            if isinstance(file_path, medcoupling.MEDCouplingFieldDouble):
                logger.info("Storing MEDCoupling field provided directly (no file read)")
                self.file_path = None
                mesh = file_path.getMesh()
                self.meshnames = [mesh.getName()]
                self.mesh = [(mesh, 0.0)]

                field_array: medcoupling.DataArrayDouble = file_path.getArray()
                key = file_path.getName() or MESH
                self.fields[key] = [(field_array.toNumPyArray(), 0.0)]
                self.fields_iterations[key] = [(-1, -1)]
                self.fieldnames += [key]

            elif isinstance(file_path, medcoupling.MEDCouplingUMesh):
                logger.info("Storing MEDCoupling mesh provided directly (no file read)")
                self.file_path = None
                self.meshnames = [file_path.getName()]
                self.fieldnames = []
                self.fields_iterations = {}
                self.mesh = [(file_path, 0.0)]

            else:
                logger.info("Reading MED file: %s", file_path)

                file_path = str(file_path)
                self.file_path = file_path

                if not os.path.isfile(file_path):
                    raise ValueError(f"Provided file name does not exist {file_path}")

                self._load_file_metadata()
                mesh_data = medcoupling.ReadMeshFromFile(self.file_path, 0)
                self.mesh = [(mesh_data, 0.0)]

            if profile_time:
                logger.debug("File reading time: %.3fs", time.time() - start_time)
        else:
            raise ValueError(f"File label '{file_label}' not implemented")

    def get_options_dictionnary(self) -> dict[str, Any]:
        """Returns a current interface state option dictionnary.

        Returns
        -------
        dict[str, Any]
            Option dictionnary to provide to the interface functions
        """
        return {
            "time": self.current_time,
            "Iteration": (
                self.fields_iterations[self.last_label][0][0]
                if self.last_label is not None and self.last_label in self.fields_iterations
                else -1
            ),
            "Order": (
                self.fields_iterations[self.last_label][0][0]
                if self.last_label is not None and self.last_label in self.fields_iterations
                else -1
            ),
        }

    def _load_file_metadata(self):
        """Loads mesh/field names and iteration metadata from the stored MED file.

        This is the lazy-load step that inspects the .med file on disk to build
        ``meshnames``, ``fieldnames`` and ``fields_iterations``. It does not read
        the mesh or field arrays themselves.

        Raises
        ------
        ValueError
            If no file path has been set (i.e., the interface was built from a
            directly-provided mesh instead of a file).
        """
        if self.file_path is None:
            raise ValueError(
                "No MED file path set. The interface was initialized with a direct "
                "mesh, so file-based metadata cannot be loaded."
            )

        self.meshnames = medcoupling.GetMeshNames(self.file_path)
        self.fieldnames = medcoupling.GetAllFieldNamesOnMesh(self.file_path, self.meshnames[0])

        self.fields_iterations = {}

        for field in self.fieldnames:
            components = medcoupling.GetComponentsNamesOfField(self.file_path, field)

            iterations = medcoupling.GetFieldIterations(
                medcoupling.ON_CELLS, self.file_path, self.meshnames[0], field
            )

            for component in components:
                for iteration in iterations:
                    self.fields_iterations[
                        ("@".join([field, component[0]]) if component[0] != "" else field)
                    ] = [tuple(iteration)]

    def _load_field_from_file(self, value_label: str, options: Dict[str, Any]) -> np.ndarray:
        """Lazily loads a single field array from the stored MED file.

        Parameters
        ----------
        value_label : str
            Field name to load (may include a component suffix ``"field@component"``)
        options : Dict[str, Any]
            Options providing at least ``Iteration`` and ``Order`` keys

        Returns
        -------
        np.ndarray
            Field values as a numpy array (single component if a component suffix is given)
        """
        logger.info("Reading MEDCouplingFieldDouble from %s", self.file_path)

        field_name = value_label.split("@")[0]
        field: medcoupling.MEDCouplingFieldDouble = medcoupling.ReadField(
            medcoupling.ON_CELLS,
            self.file_path,
            self.meshnames[0],
            0,
            field_name,
            options["Iteration"],
            options["Order"],
        )
        field_array: medcoupling.DataArrayDouble = field.getArray()
        field_np_array: np.ndarray = field_array.toNumPyArray()

        if "@" in value_label:
            components: List[str] = field_array.getInfoOnComponents()
            field_np_array = field_np_array[:, components.index(value_label.split("@")[1])]

        return field_np_array

    def _ensure_metadata_loaded(self):
        """Ensures file metadata is available, loading it from disk if needed.

        No-op when the interface was initialized with a directly-provided mesh
        (``file_path is None``).
        """
        if self.file_path is not None and len(self.meshnames) == 0:
            self._load_file_metadata()

    def set_mesh(
        self,
        mesh: "medcoupling.MEDCouplingUMesh",
        time: float = 0.0,
        replace: bool = True,
    ):
        """Stores a MEDCoupling mesh directly in the interface without file I/O.

        This allows providing the geometry from an in-memory mesh (e.g., built by
        another code) instead of reading it from a .med file on disk. Field data
        can then be associated with this mesh via ``append_data`` / ``update_data``
        or ``append_mesh`` / ``update_mesh``.

        Parameters
        ----------
        mesh : MEDCouplingUMesh
            Mesh to store
        time : float, optional
            Simulation time associated with the mesh (default: 0.0)
        replace : bool, optional
            If True (default), replaces the current mesh at the last time step.
            If False, appends a new mesh entry at the given time.
        """
        if not isinstance(mesh, medcoupling.MEDCouplingUMesh):
            raise TypeError(
                f"Expecting a MEDCouplingUMesh, found {type(mesh).__name__}"
            )

        if replace:
            if len(self.mesh) > 0:
                self.mesh[-1] = (mesh, time)
            else:
                self.mesh = [(mesh, time)]
        else:
            self.mesh.append((mesh, time))

        # Invalidate any cached frame since the mesh changed
        self.last_computed_frame = {}
        self.last_computed_3d_time = -1


    def _get_mesh_at_time(self, time: float) -> Tuple[medcoupling.MEDCouplingUMesh, float]:
        """Returns the mesh with the highest time below the specified time. If not found, return the last mesh.

        Parameters
        ----------
        time : float
            Time at which to get the mesh

        Returns
        -------
        Tuple[medcoupling.MEDCouplingUMesh, float]
            Mesh and its associated time
        """
        if len(self.mesh) == 0:
            return None

        # Try to find exact time match
        for m, t in self.mesh:
            if t >= time:
                return m, t

        # If no exact match, return the closest time (or first mesh)
        return self.mesh[-1]

    def _get_field_at_time(self, value_label: str, time: float) -> Tuple[np.ndarray, float]:
        """Returns the field data with the highest time below the specified time. If not found, return the last data.

        Parameters
        ----------
        value_label : str
            Field name
        time : float
            Time at which to get the field

        Returns
        -------
        Tuple[np.ndarray, float]
            Field data and its associated time
        """
        if value_label not in self.fields or len(self.fields[value_label]) == 0:
            return None

        # Try to find exact time match
        for arr, t in self.fields[value_label]:
            if t >= time:
                return arr, t

        # If no exact match, return the last (most recent) data
        return self.fields[value_label][-1]

    def compute_2D_data(
        self,
        u: Tuple[float, float, float],
        v: Tuple[float, float, float],
        origin: Tuple[float, float, float],
        size_u: float,
        size_v: float,
        q_tasks: mp.Queue,
        options: Dict[str, Any],
        caller: str = "API",
    ) -> Tuple[Data2D, bool]:
        """Returns a list of polygons that defines the geometry in a given frame

        Parameters
        ----------
        u : Tuple[float, float, float]
            Horizontal coordinate director vector
        v : Tuple[float, float, float]
            Vertical coordinate director vector
        origin : Tuple[float, float, float]
            Physical 3D position of the slice center
        size_u : float
            Size of the slice along the u axis
        size_v : float
            Size of the slice along the v axis
        q_tasks : mp.Queue
            Queue from which get orders from the master.
        options : Dict[str, Any]
            Additional options for frame computation.
        caller : str
            Identifier of the caller requesting the computation (default: "API")

        Returns
        -------
        Data2D
            Geometry to display
        bool
            Were the polygons updated compared to the past call
        """
        # Get time from options, default to 0 if absent
        options = {**self.get_options_dictionnary(), **options}
        time = options.get("time", 0.0)

        if len(self.mesh) == 0:
            self.data[caller] = Data2D.from_polygon_list([])
            return self.data[caller], True

        current_mesh, mesh_time = self._get_mesh_at_time(time)

        if (
            (caller in self.last_computed_frame)
            and (self.last_computed_frame.get(caller) == [*origin, *list(u), *list(v), mesh_time])
            and (caller in self.data)
        ):
            logger.debug("Skipping polygon computation (cached frame)")
            return self.data[caller], False

        if profile_time:
            start_time = time.time()

        mesh_dimension = current_mesh.getMeshDimension()

        use_cell_id = True

        if mesh_dimension == 2:
            mesh: medcoupling.MEDCouplingUMesh = current_mesh
            cell_ids = list(range(mesh.getNumberOfCells()))
        elif mesh_dimension == 3:
            vec = [float(e) for e in np.cross(u, v)]

            # The tolerance must not be zero: when the plane goes through cell faces
            # or vertices, buildSlice3D may then silently return an incomplete slice.
            eps = 1e-7
            origin = [float(e) for e in origin]
            vec = [float(e) for e in vec]
            mesh, cell_ids = current_mesh.buildSlice3D(origin, vec, eps)

            cell_ids = [
                int(e) for e in cell_ids
            ]
            if len(cell_ids) != mesh.getNumberOfCells():
                raise ValueError(f"Expecting {mesh.getNumberOfCells()} cell ids, found {len(cell_ids)}")

            # A face lying in the plane is returned once per adjacent cell: keep
            # only the one of the lowest cell id, to not draw it twice.
            mesh.mergeNodes(eps)
            kept: Dict[frozenset, int] = {}
            for cell, cell_id in enumerate(cell_ids):
                nodes = frozenset(mesh.getNodeIdsOfCell(cell))
                if nodes not in kept or cell_id < cell_ids[kept[nodes]]:
                    kept[nodes] = cell

            if len(kept) < len(cell_ids):
                kept_cells = sorted(kept.values())
                mesh = mesh[kept_cells]
                cell_ids = [cell_ids[cell] for cell in kept_cells]
        else:
            raise ValueError(
                f"Mesh dimension is {mesh_dimension}, should be either 2 or 3 to be displayed."
            )

        if profile_time:
            logger.debug("Compute mesh time: %.3fs", time.time() - start_time)
            start_time = time.time()

        cells_count = mesh.getNumberOfCells()

        polygons = []

        vertices_coords = [list(c) for c in list(mesh.getCoords())]

        for cell in range(len(cell_ids)):
            x_vals = [vertices_coords[cell_id][0] for cell_id in mesh.getNodeIdsOfCell(cell)]
            y_vals = [vertices_coords[cell_id][1] for cell_id in mesh.getNodeIdsOfCell(cell)]
            z_vals = [
                vertices_coords[cell_id][2] if mesh_dimension == 3 else 0.0
                for cell_id in mesh.getNodeIdsOfCell(cell)
            ]

            coords = np.array([x_vals, y_vals, z_vals])

            u_vals = np.matmul(coords.T, u)
            v_vals = np.matmul(coords.T, v)

            polygons.append(
                PolygonElement(
                    exterior_polygon=PolygonCoords(x_coords=u_vals, y_coords=v_vals),
                    holes=[],
                    cell_id=cell_ids[cell],
                )
            )

        if profile_time:
            logger.debug(
                "Gathering cells id time: %.3fs (using cell id: %s)",
                time.time() - start_time,
                use_cell_id,
            )

        self.last_computed_frame[caller] = [*origin, *list(u), *list(v), mesh_time]
        self.data[caller] = Data2D.from_polygon_list(polygons)
        return self.data[caller], True

    def get_labels(self, panel_type: Optional[PanelType] = None) -> List[str]:
        """Returns a list of fields names displayable with this interface

        Parameters
        ----------
        panel_type : Optional[PanelType]
            Kind of panel requesting the labels, None for an API call.

        Returns
        -------
        List[str]
            List of fields names
        """
        labels = list(self.fields_iterations.keys()) + [MESH] + list(self.templates.keys())
        return list(set(labels))

    def get_value_dict(
        self,
        value_label: str,
        cells: List[Union[int, str]],
        options: Dict[str, Any],
        caller: str = "API",
    ) -> Dict[Union[int, str], str]:
        """Returns a cell name - field value map for a given field name

        Parameters
        ----------
        value_label : str
            Field name to get values from
        cells : List[Union[int,str]]
            List of cells names
        options : Dict[str, Any]
            Additional options for frame computation.

        Returns
        -------
        Dict[Union[int,str], str]
            Field value for each requested cell names
        """
        if profile_time:
            start_time = time.time()

        self.last_label = value_label

        if value_label == MESH:
            return {int(v): np.nan for v in cells}

        if "Iteration" not in options:
            logger.warning(
                "Iteration not found in options for field '%s', using default: %s",
                value_label,
                self.fields_iterations[value_label][0][0],
            )
            options["Iteration"] = self.fields_iterations[value_label][0][0]

        if "Order" not in options:
            logger.warning(
                "Order not found in options for field '%s', using default: %s",
                value_label,
                self.fields_iterations[value_label][0][1],
            )
            options["Order"] = self.fields_iterations[value_label][0][1]

        # Get time from options, default to 0 if absent
        coupling_time = options.get("time", 0.0)

        self._ensure_metadata_loaded()

        field_np_array = None

        # Array already loaded in fields
        if value_label in self.fields and len(self.fields[value_label]) > 0:
            # Get field data at specified time
            field_np_array, _ = self._get_field_at_time(value_label, coupling_time)

        # Loading it lazily from file if available
        elif (
            value_label in self.fields_iterations
            and self.file_path is not None
            and len(self.meshnames) > 0
        ):
            field_np_array = self._load_field_from_file(value_label, options)
            # Store as list of (array, time) tuples
            self.fields[value_label] = [(field_np_array, coupling_time)]

        if field_np_array is not None:
            values = field_np_array[np.array(cells)].tolist()

            value_dict = dict(zip(np.array(cells), values))

            if profile_time:
                logger.debug("Get value dict time: %.3fs", coupling_time.time() - start_time)
            return value_dict

        # Allowing the field not to be defined at start, in which case we return only the mesh
        if "time" in options:
            return {int(v): np.nan for v in cells}

        raise NotImplementedError(
            f"The field {value_label} is not implemented, fields available : {self.get_labels()}"
        )

    def get_label_coloring_mode(self, label: str) -> VisualizationMode:
        """Returns wheter the given field is colored based on a string value or a float.

        Parameters
        ----------
        label : str
            Field to color name

        Returns
        -------
        VisualizationMode
            Coloring mode
        """
        if label == MESH:
            return VisualizationMode.NONE

        return VisualizationMode.FROM_VALUE

    def compute_3D_data(self, options: Dict[str, Any]) -> Tuple[Data3D, bool]:
        """Returns a list of polygons that defines the geometry in a given frame

        Parameters
        ----------
        options : Dict[str, Any]
            Additional options for frame computation.

        Returns
        -------
        Data3D
            Geometry to display
        bool
            Were the polygons updated compared to the past call
        """
        import pyvista as pv

        MC_TO_PV_CELLTYPE = {
            medcoupling.NORM_POINT1: pv.CellType.VERTEX,
            medcoupling.NORM_QUAD4: pv.CellType.QUAD,
            medcoupling.NORM_TRI3: pv.CellType.TRIANGLE,
            medcoupling.NORM_HEXA8: pv.CellType.HEXAHEDRON,
            medcoupling.NORM_SEG2: pv.CellType.LINE,
            medcoupling.NORM_SEG3: pv.CellType.QUADRATIC_EDGE,
            medcoupling.NORM_TETRA4: pv.CellType.TETRA,
            medcoupling.NORM_PYRA5: pv.CellType.PYRAMID,
            medcoupling.NORM_PENTA6: pv.CellType.WEDGE,
            medcoupling.NORM_POLYGON: pv.CellType.POLYGON,
            medcoupling.NORM_QPOLYG: pv.CellType.QUADRATIC_POLYGON,
            medcoupling.NORM_POLYHED: pv.CellType.POLYHEDRON,
        }

        MC_DIM = {
            medcoupling.NORM_POINT1: 0,
            medcoupling.NORM_QUAD4: 2,
            medcoupling.NORM_TRI3: 2,
            medcoupling.NORM_HEXA8: 3,
            medcoupling.NORM_SEG2: 1,
            medcoupling.NORM_SEG3: 1,
            medcoupling.NORM_TETRA4: 3,
            medcoupling.NORM_PYRA5: 3,
            medcoupling.NORM_PENTA6: 3,
            medcoupling.NORM_POLYGON: 2,
            medcoupling.NORM_QPOLYG: 3,  # only UnstructuredGrid
            medcoupling.NORM_POLYHED: 3,
        }

        # MED and VTK use opposite orientation conventions for linear 3D cells:
        # a well-oriented MED cell (positive MEDCoupling measure) is inverted in
        # VTK, and vice versa. The node order must therefore be permuted when
        # converting, otherwise VTK sees inside-out cells (wrong normals, broken
        # rendering/clipping, negative volumes). E.g. for an extruded triangle,
        # MED's PENTA6 base triangle is oriented away from the top face while
        # VTK's WEDGE base triangle is oriented towards it.
        # Each permutation gives, for each VTK node, the index of the MED node.
        MC_TO_VTK_NODE_PERMUTATION = {
            medcoupling.NORM_TETRA4: [0, 2, 1, 3],
            medcoupling.NORM_PYRA5: [0, 3, 2, 1, 4],
            medcoupling.NORM_PENTA6: [0, 2, 1, 3, 5, 4],
            medcoupling.NORM_HEXA8: [0, 3, 2, 1, 4, 7, 6, 5],
        }

        def _permute_nodes_mc_to_vtk(
            connectivity: np.ndarray, offsets: np.ndarray, mc_cell_types: np.ndarray
        ):
            """Reorder in place the nodes of the cells whose MED and VTK node
            orderings differ (see ``MC_TO_VTK_NODE_PERMUTATION``)."""
            for mc_type, perm in MC_TO_VTK_NODE_PERMUTATION.items():
                cells = np.flatnonzero(mc_cell_types == mc_type)
                if len(cells) == 0:
                    continue
                # Node positions in the connectivity array, one row per cell
                # (offsets point to the cell type, nodes start right after).
                node_idx = offsets[cells][:, None] + 1 + np.arange(len(perm))[None, :]
                connectivity[node_idx] = connectivity[node_idx[:, perm]]

        def _mc_ph_to_vtk_fast(connectivity: np.ndarray, offsets: np.ndarray) -> np.ndarray:
            """Convert polyhedron connectivity (with -1 face separators) to VTK format."""
            if len(connectivity) == 0:
                return np.array([], dtype=int)
            cell_length = offsets[1:] - offsets[:-1]
            face_delims = connectivity == -1  # all face seperator
            face_delims[offsets[:-1]] = True  # all cell seperator

            face_offsets = np.r_[np.flatnonzero(face_delims), len(connectivity)]

            # Compute number of face per cell
            cell_delim_in_face_offsets = face_offsets.searchsorted(offsets)
            num_faces = cell_delim_in_face_offsets[1:] - cell_delim_in_face_offsets[:-1]

            # Replace -1 and cell_type with face length
            face_length = face_offsets[1:] - face_offsets[:-1] - 1
            connectivity[face_delims] = face_length

            inds = np.empty((2 * len(cell_length),), dtype=int)
            inds[::2] = offsets[:-1]
            inds[1::2] = offsets[:-1]

            vals = np.empty((2 * len(cell_length),), dtype=int)
            vals[::2] = cell_length + 1
            vals[1::2] = num_faces

            return np.insert(connectivity, obj=inds, values=vals)

        def _to_unstructured(
            mesh: medcoupling.MEDCouplingUMesh, coords: np.ndarray
        ) -> pv.UnstructuredGrid:
            """Build a pyvista UnstructuredGrid from a MEDCoupling unstructured mesh."""
            offsets = mesh.getNodalConnectivityIndex().toNumPyArray()
            cell_length = offsets[1:] - offsets[:-1] - 1

            cell_types_idx = offsets[:-1]
            connectivity = np.array(mesh.getNodalConnectivity().toNumPyArray())
            mc_cell_types = np.array(connectivity[cell_types_idx])

            _permute_nodes_mc_to_vtk(connectivity, offsets, mc_cell_types)

            # Split off polyhedrons
            # NOTE: polyhedrons should be higher types id
            # TODO: I should check that and isolate the POLYHED case...
            ind_l = np.searchsorted(mc_cell_types, medcoupling.NORM_POLYHED, side="left")
            ind_r = np.searchsorted(mc_cell_types, medcoupling.NORM_POLYHED, side="right")
            cell_types = np.array(mc_cell_types)

            # Non polyhedron case
            types_idx = dict()
            for mc_type in MC_TO_PV_CELLTYPE:
                types_idx[mc_type] = cell_types == mc_type
            for mc_type, pv_type in MC_TO_PV_CELLTYPE.items():
                cell_types[types_idx[mc_type]] = pv_type

            connectivity_npl = connectivity[: offsets[ind_l]]
            connectivity_npl[cell_types_idx[:ind_l]] = cell_length[:ind_l]
            connectivity_npr = connectivity[offsets[ind_r] :]
            connectivity_npr[cell_types_idx[ind_r:]] = cell_length[ind_r:]

            # Polyhedron case
            connectivity_ph = _mc_ph_to_vtk_fast(
                connectivity[offsets[ind_l] : offsets[ind_r]],
                offsets=offsets[ind_l : ind_r + 1] - offsets[ind_l],
            )

            # Combination: keep the polyhedrons at their position so that the
            # connectivity stays aligned with cell_types
            connectivity = np.r_[connectivity_npl, connectivity_ph, connectivity_npr]

            pv_mesh = pv.UnstructuredGrid(connectivity, cell_types, coords)
            return pv_mesh

        def _to_polydata(mesh: medcoupling.MEDCouplingUMesh, coords: np.ndarray) -> pv.PolyData:
            """Build a pyvista PolyData from a MEDCoupling structured (regular) mesh."""
            offsets = mesh.getNodalConnectivityIndex().toNumPyArray()
            cell_length = offsets[1:] - offsets[:-1] - 1
            cell_types_idx = offsets[:-1]

            connectivity = np.array(mesh.getNodalConnectivity().toNumPyArray())
            any_type = connectivity[0]
            connectivity[cell_types_idx] = cell_length

            if MC_DIM[any_type] == 0:
                return pv.PolyData(coords, verts=connectivity)
            if MC_DIM[any_type] == 1:
                return pv.PolyData(coords, lines=connectivity)
            if MC_DIM[any_type] == 2:
                return pv.PolyData(coords, faces=connectivity)
            else:
                raise Exception(f"{any_type} if not in known types: {MC_DIM=}")

        def to_pv(
            mesh: medcoupling.MEDCouplingUMesh | medcoupling.MEDCouplingFieldDouble,
        ) -> pv.UnstructuredGrid | pv.PolyData:
            """Convert a MEDCoupling mesh or field into a pyvista dataset."""
            if isinstance(mesh, medcoupling.MEDCouplingFieldDouble):
                field: medcoupling.MEDCouplingFieldDouble = mesh
                mesh = mesh.getMesh()
            else:
                field = None
                fname = None

            # Prepare mesh : make copy and sort cell types
            mesh = mesh.deepCopyConnectivityOnly()
            permut = mesh.sortCellsInMEDFileFrmt()

            coords = np.array(mesh.getCoords().toNumPyArray())
            coords = np.c_[coords, np.zeros((coords.shape[0], 3 - coords.shape[1]))]

            offsets = mesh.getNodalConnectivityIndex().toNumPyArray()
            connectivity = np.array(mesh.getNodalConnectivity().toNumPyArray())
            last_cell_type = connectivity[offsets[-2]]

            # print(last_cell_type, type(last_cell_type))
            # max_type = MC_DIM[last_cell_type]
            max_type = 3

            if max_type == 3:
                pv_mesh = _to_unstructured(mesh, coords)
            elif max_type < 3:
                pv_mesh = _to_polydata(mesh, coords)
            else:
                raise Exception(f"The coords shape is not valid: {coords.shape=}")

            if field is not None:
                fname = mesh.getName()
                farr = field.getArray().toNumPyArray()
                if fname is None or fname == "":
                    fname = "Field"
                if field.getTypeOfField() == medcoupling.ON_CELLS:
                    permut = permut.toNumPyArray()
                    p = np.empty_like(permut)
                    p[permut] = np.arange(permut.size)
                    pv_mesh.cell_data[fname] = farr[p]
                elif field.getTypeOfField() == medcoupling.ON_NODES:
                    pv_mesh.point_data[fname] = farr
                else:
                    raise NotImplementedError(f"{field.getTypeOfField()=} is not supported.")

            return pv_mesh

        # Get time from options, default to 0 if absent
        time = options.get("time", 0.0)

        if len(self.mesh) == 0:
            self.data3d = Data3D.from_vtk(None)
            return self.data3d, True

        current_mesh, _ = self._get_mesh_at_time(time)

        if time == self.last_computed_3d_time and self.data3d is not None:
            logger.debug("Skipping 3D mesh computation (cached)")
            return self.data3d, False

        if profile_time:
            start_time = time.time()

        self.last_computed_3d_time = time
        pv_mesh = to_pv(current_mesh)
        pv_mesh.cell_data["cell_id"] = list(range(pv_mesh.GetNumberOfCells()))

        self.data3d = Data3D.from_vtk(pv_mesh)

        if profile_time:
            logger.debug("Compute 3D mesh time: %.3fs", time.time() - start_time)

        return self.data3d, True

    def get_3d_value_dict(
        self,
        value_label: str,
        cells: List[Union[int, str]],
        options: Dict[str, Any],
        caller: str = "API",
    ) -> Dict[Union[int, str], str]:
        """Returns a cell name - field value map for a given field name

        Parameters
        ----------
        value_label : str
            Field name to get values from
        cells : List[Union[int,str]]
            List of cells names
        options : Dict[str, Any]
            Additional options for frame computation.
        caller : str
            Identifier of the caller requesting the computation (default: "API")

        Returns
        -------
        Dict[Union[int,str], str]
            Field value for each requested cell names
        """
        if profile_time:
            start_time = time.time()

        if value_label == MESH:
            return {int(v): np.nan for v in cells}

        if "Iteration" not in options:
            logger.warning(
                "Iteration not found in options for field '%s', using default: %s",
                value_label,
                self.fields_iterations[value_label][0][0],
            )
            options["Iteration"] = self.fields_iterations[value_label][0][0]

        if "Order" not in options:
            logger.warning(
                "Order not found in options for field '%s', using default: %s",
                value_label,
                self.fields_iterations[value_label][0][1],
            )
            options["Order"] = self.fields_iterations[value_label][0][1]

        # Get time from options, default to 0 if absent
        coupling_time = options.get("time", 0.0)

        self._ensure_metadata_loaded()

        field_np_array = None

        # Array already loaded in fields
        if value_label in self.fields and len(self.fields[value_label]) > 0:
            # Get field data at specified time
            field_np_array, _ = self._get_field_at_time(value_label, coupling_time)

        # Loading it lazily from file if available
        elif (
            value_label in self.fields_iterations
            and self.file_path is not None
            and len(self.meshnames) > 0
        ):
            field_np_array = self._load_field_from_file(value_label, options)
            # Store as list of (array, time) tuples
            self.fields[value_label] = [(field_np_array, coupling_time)]

        if field_np_array is not None:
            values = field_np_array[cells.tolist()]

            value_dict = dict(zip(np.array(cells).astype(int), values.astype(np.float32)))

            if profile_time:
                logger.debug("Get value dict time: %.3fs", coupling_time.time() - start_time)

            return value_dict

        # Allowing the field not to be defined at start, in which case we return only the mesh
        if "time" in options:
            return {int(v): np.nan for v in cells}

        raise NotImplementedError(
            f"The field {value_label} is not implemented, fields available : {self.get_labels()}"
        )

    def get_file_input_list(self) -> List[Tuple[str, str]]:
        """Returns a list of file label and its description for the GUI

        Returns
        -------
        List[Tuple[str, str]]
            List of (file label, description)
        """
        return [(GEOMETRY, "MED file."), (CSV, "CSV result file.")]

    def set_time(self, time: float):
        """This non-Icoco function allows setting the current time in an interface to associate to the received value.

        Parameters
        ----------
        time : float
            Current time
        """
        self.current_time = time

    def update_data(self, key: str, data: Any):
        """Replaces the interface data by the current value

        Parameters
        ----------
        key : str
            Data associated key
        data : Any
            New value
        """
        if isinstance(data, medcoupling.MEDCouplingFieldDouble):
            field_array: medcoupling.DataArrayDouble = data.getArray()

            # Replace the last entry for this key, or add new one at time 0
            if key in self.fields and len(self.fields[key]) > 0:
                self.fields[key][-1] = (field_array.toNumPyArray(), self.current_time)
            else:
                self.fields[key] = [(field_array.toNumPyArray(), 0.0)]

    def append_data(self, key: str, data: Any):
        """Stores the data and associates it to the current time.
        Mesh is stored at every time step.

        Parameters
        ----------
        key : str
            Data associated key
        data : Any
            New value
        """
        if isinstance(data, medcoupling.MEDCouplingFieldDouble):
            field_array: medcoupling.DataArrayDouble = data.getArray()

            # Append new entry for this key
            if key not in self.fields:
                self.fields[key] = []
            self.fields[key].append((field_array.toNumPyArray(), self.current_time))

    def update_mesh(self, key: str, data: Any):
        """Replaces the interface data and mesh by the current value.
        Replaces the current mesh (last time step, which might be 0).

        Parameters
        ----------
        key : str
            Data associated key
        data : Any
            New value
        """
        if isinstance(data, medcoupling.MEDCouplingFieldDouble):
            field_array: medcoupling.DataArrayDouble = data.getArray()
            mesh = data.getMesh()

            # Replace the last entry for this key, or add new one at time 0
            if key in self.fields and len(self.fields[key]) > 0:
                self.fields[key][-1] = (field_array.toNumPyArray(), self.current_time)
            else:
                self.fields[key] = [(field_array.toNumPyArray(), self.current_time)]

            # Replace mesh at last time step or add at time 0
            if len(self.mesh) > 0:
                self.mesh[-1][0] = (mesh, self.current_time)
            else:
                self.mesh = [(mesh, 0.0)]

    def append_mesh(self, key: str, data: Any):
        """Stores the data and mesh and associate them to the current time.
        Mesh is stored at every time step.

        Parameters
        ----------
        key : str
            Data associated key
        data : Any
            New value
        """
        if isinstance(data, medcoupling.MEDCouplingFieldDouble):
            field_array: medcoupling.DataArrayDouble = data.getArray()
            mesh = data.getMesh()

            # Append new entry for this key
            if key not in self.fields:
                self.fields[key] = []
            self.fields[key].append((field_array.toNumPyArray(), self.current_time))

            self.mesh.append((mesh, self.current_time))

    def get_template(self, name: str):
        """Returns the template for the C3PO getOutputxxxFieldTemplate functions

        Parameters
        ----------
        name : str
            Field name
        """
        if name in self.templates:
            return self.templates[name]

        mcfield = medcoupling.MEDCouplingFieldDouble(medcoupling.ON_CELLS, medcoupling.ONE_TIME)
        mcfield.setName(name)
        mcfield.setTime(0.0, 0, 0)
        if len(self.mesh) > 0:
            mcfield.setMesh(self.mesh[0][0])
            array = medcoupling.DataArrayDouble([0.0] * self.mesh[0][0].getNumberOfCells())
        else:
            array = medcoupling.DataArrayDouble([])
        mcfield.setArray(array)
        return mcfield

    def set_template(self, name: str, template: Any):
        """Sets the template returned by C3PO getOutputxxxFieldTemplate functions

        Parameters
        ----------
        name : str
            Field name
        template : Any
            Object to set as template (a MED file path or a MEDCouplingUMesh)
        """
        self.templates[name] = template

        if isinstance(template, medcoupling.MEDCouplingUMesh):
            self.set_mesh(template, replace=False)
        else:
            self.read_file(template, GEOMETRY)

    def get_iterations(
        self,
    ) -> Dict[str, List[Tuple[int, int]]]:
        """Returns the fields iterations

        Returns
        -------
        Dict[str, List[Tuple[int, int]]]
            Iterations/orders per field
        """
        return self.fields_iterations

    def get_bounding_box(
        self, time: float = None
    ) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
        """Returns the mesh bounding box

        Parameters
        ----------
        time : float, optional
            Time at which to get the bounding box. If None, uses current_time or 0.

        Returns
        -------
        Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]
            Mesh bounding box : ((minx, maxx), (miny, maxy), (minz, maxz))
        """
        if time is None:
            time = getattr(self, "current_time", 0.0)

        if len(self.mesh) == 0:
            return ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0))

        mesh, mesh_time = self._get_mesh_at_time(time)
        if mesh is None:
            return ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0))
        return mesh.getBoundingBox()

    def save(self, file_path: Path, include_files: bool):
        """Pickle saves the slave content to a file, allows slave state reload.

        Two modes are available:
            -   If **include_files** is at True, all loaded data are saved, the pickled file can be loaded on its own to recover last session.
            -   If **include_files** is at False, only the computed data are loaded, enabling faster first computation allowing a smaller pickle file size.

        Parameters
        ----------
        file_path : Path
            File in which save the file
        include_files : bool
            Included loaded file
        """
        os.makedirs(Path(file_path).parent, exist_ok=True)
        with open(file_path, "wb") as f:
            if include_files:
                data = (
                    scivianna.__version__,
                    medcoupling.__version__,
                    sys.version,
                    include_files,
                    "MEDInterface",
                    self.file_path,
                    self.meshnames,
                    self.mesh,
                    self.fieldnames,
                    self.fields,
                    self.fields_iterations,
                    self.last_computed_frame,
                    self.data,
                    self.current_time,
                    self.templates,
                )
            else:
                data = (
                    scivianna.__version__,
                    medcoupling.__version__,
                    sys.version,
                    include_files,
                    "MEDInterface",
                    self.last_computed_frame,
                    self.data,
                )

            pickle.dump(data, f)

    def load(self, file_path: Path, include_files: bool):
        """Pickle loads the slave content to a file, allows slave state reload

        Two modes are available:
            -   If **include_files** is at True, all loaded data are saved, the pickled file can be loaded on its own to recover last session.
            -   If **include_files** is at False, only the computed data are loaded, enabling faster first computation allowing a smaller pickle file size.

        Parameters
        ----------
        file_path : Path
            File from which load the slave
        include_files : bool
            Included loaded file
        """
        if not os.path.isfile(file_path):
            raise ValueError(f"Provided path {file_path} does not exist")

        with open(file_path, "rb") as f:
            data = pickle.load(f)

            assert len(data) > 5, "Loaded data is not meant for MEDInterface"
            version, med_version, python_version, inc_files, interface_name = data[:5]
            if version != scivianna.__version__:
                logger.warning(
                    f"Loading file built with scivianna {version}, current version : {scivianna.__version__}."
                )
            if med_version != medcoupling.__version__:
                logger.warning(
                    f"Loading file built with medcoupling {med_version}, current version : {medcoupling.__version__}."
                )
            if python_version != sys.version:
                logger.warning(
                    f"Loading file built with Python {python_version}, current version : {sys.version}."
                )

            assert (
                inc_files == include_files
            ), f"Loaded file has in include_files at {inc_files}, currently calling with include_files at {include_files}."

            assert (
                interface_name == "MEDInterface"
            ), f"Loaded file is built by interface {interface_name}, trying to load with MEDInterface."

            if include_files:
                (
                    self.file_path,
                    self.meshnames,
                    self.mesh,
                    self.fieldnames,
                    self.fields,
                    self.fields_iterations,
                    self.last_computed_frame,
                    self.data,
                    self.current_time,
                    self.templates,
                ) = data[5:]

            else:
                (self.last_computed_frame, self.data) = data[5:]


if __name__ == "__main__":
    from scivianna.notebook_tools import _show_panel
    from scivianna.slave import ComputeSlave

    slave = ComputeSlave(MEDInterface)
    # slave.read_file("/volatile/catA/tmoulignier/Workspace/some_holoviz/jdd/mesh_hexa_3d.med", GEOMETRY)
    slave.read_file(
        "/volatile/catA/tmoulignier/Workspace/some_holoviz/src/scivianna/input_file/INTEGRATED_POWER.med",
        GEOMETRY,
    )

    _show_panel(VisualizationPanel(slave, name="MED visualizer"))
