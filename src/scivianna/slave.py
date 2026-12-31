"""
ComputeSlave and worker process for Scivianna.

This module implements the multiprocessing infrastructure that isolates heavy
data computation from the UI thread. The ComputeSlave class manages a background
worker process that executes interface methods, preventing GIL issues and keeping
large data structures (meshes, fields) in the worker process.

Key Components
--------------
ComputeSlave
    Manages the worker subprocess and provides IPC via multiprocessing Queues
worker
    Worker function that runs in the subprocess and executes interface methods
SlaveCommand
    Enum-like class defining available commands for the worker

Architecture
------------
Main Process                          Worker Process
┌───────────────┐                     ┌──────────────────┐
│  ComputeSlave │   ──send task── ►   │  code_interface()│
│  (UI thread)  │   ◄──return result  │  (worker func)   │
└───────────────┘                     └──────────────────┘
       │                                      │
       ├─ q_tasks (Queue)   ─────────►        │
       ├─ q_returns (Queue) ◄─────────        │
       └─ q_errors  (Queue) ◄─────────        │
"""

import atexit
import logging
import multiprocessing as mp
import os
import pickle
import queue
import traceback
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Type, Union

import dill
import numpy as np
import pandas as pd
import panel as pn

from scivianna.constants import (
    PROCESS_JOIN_TIMEOUT,
    QUEUE_TIMEOUT_MEDIUM,
    QUEUE_TIMEOUT_SHORT,
)
from scivianna.data.data2d import Data2D
from scivianna.data.data3d import Data3D
from scivianna.enums import GeometryType, PanelType, VisualizationMode
from scivianna.interface.generic_interface import (
    CouplingInterface,
    DataFrameInterface,
    GenericInterface,
    Geometry2D,
    Geometry3D,
    GraphInterface,
    Value1DAtLocation,
    ValueAtLocation,
)
from scivianna.logging_config import get_logger

if TYPE_CHECKING:
    from scivianna.data.data_graph import DataGraph
    import medcoupling

logger = get_logger(__name__)

profile_time = bool(os.environ["VIZ_PROFILE"]) if "VIZ_PROFILE" in os.environ else 0

pn.extension(notifications=True)


class SlaveCommand:
    """Class defining the available commands that are forwarded to the compute slaves"""

    #   GenericInterface functions
    READ_FILE = "read_file"
    """Reads an input file"""
    GET_LABELS = "get_labels"
    """Returns the list of displayable fields"""
    GET_LABEL_COLORING_MODE = "get_label_coloring_mode"
    """Returns the coloring mode of a field"""
    GET_FILE_INPUT_LIST = "get_file_input_list"
    """Returns the list of read input files"""
    SAVE = "save"
    """Pickle saves the slave state to a file"""
    LOAD = "load"
    """Pickle loads the slave state from a file"""
    GET_OPTIONS_DICTIONNARY = "get_options_dictionnary"
    """Returns the interface options dictionnary"""

    #   Geometry2D functions
    COMPUTE_2D_DATA = "compute_2d_data"
    """Compute a 2D slice of the geometry"""
    GET_VALUE_DICT = "get_value_dict"
    """Returns the values of a field at cells"""
    GET_GEOMETRY_TYPE = "get_geometry_type"
    """Returns the geometry type"""

    #   GraphInterface functions
    COMPUTE_GRAPH = "compute_graph"
    """Compute a graph of 2D plots connected by directed links"""
    GET_GRAPH_VALUE_DICT = "get_graph_value_dict"
    """Returns the values of a field at cells of a graph"""

    #   Geometry3D functions
    COMPUTE_3D_DATA = "compute_3d_data"
    """Compute a 3D slice of the geometry"""
    GET_3D_VALUE_DICT = "get_3d_value_dict"
    """Returns the values of a field at cells"""

    #   ValueAtLocation functions
    GET_VALUE = "get_value"
    """Returns the value at a location/cell"""
    GET_VALUES = "get_values"
    """Returns the value at a set of locations/cells"""

    #   Value1DAtLocation functions
    GET_1D_VALUE = "get_1D_value"
    """Returns the 1Dvalue at a location/cell"""

    #   DataFrameInterface functions
    GET_DATAFRAME = "get_dataframe"
    """Returns the data as a pandas DataFrame"""

    #   CouplingInterface functions
    UPDATE_DATA = "update_data"
    """Updates interface data"""
    APPEND_DATA = "append_data"
    """Appends interface data"""
    UPDATE_MESH = "update_mesh"
    """Updates interface mesh"""
    APPEND_MESH = "append_mesh"
    """Appends interface mesh"""
    GET_TEMPLATE = "get_template"
    """Gets field template"""
    SET_TEMPLATE = "set_template"
    """Sets field template"""
    SET_TIME = "set_time"
    """Sets the current time"""
    GET_UPDATE_POLICY = "get_update_policy"
    """Gets the update policy attribute"""
    SET_UPDATE_POLICY = "set_update_policy"
    """Sets the update policy attribute"""

    CUSTOM = "custom"
    """Custom call to transfer to the interface to ease extension development"""


def worker(
    q_tasks: mp.Queue,
    q_returns: mp.Queue,
    q_errors: mp.Queue,
    code_interface: Type[GenericInterface],
):
    """Creates a worker that will forward the panel requests to the GenericInterface on another process

    Parameters
    ----------
    q_tasks : mp.Queue
        Queue containing the tasks
    q_returns : mp.Queue
        Queue to return the results
    code_interface : Type[GenericInterface]
        GenericInterface to instanciate.
    """
    interface: GenericInterface = code_interface()

    while True:
        try:
            # Tasks are pickled by ComputeSlave.__get_function, block for up to 100ms
            task, data = pickle.loads(q_tasks.get(timeout=QUEUE_TIMEOUT_MEDIUM))

            #   GenericInterface functions
            if task == SlaveCommand.READ_FILE:
                file_path, file_label = data
                interface.read_file(file_path=file_path, file_label=file_label)
                q_returns.put("OK")

            elif task == SlaveCommand.GET_LABELS:
                labels = interface.get_labels(panel_type=data)
                q_returns.put(labels)

            elif task == SlaveCommand.GET_LABEL_COLORING_MODE:
                field_name = data
                set_return = interface.get_label_coloring_mode(label=field_name)
                q_returns.put(set_return)

            elif task == SlaveCommand.GET_FILE_INPUT_LIST:
                input_list = interface.get_file_input_list()
                q_returns.put(input_list)

            elif task == SlaveCommand.SAVE:
                file_path, include_files = data
                interface.save(file_path=file_path, include_files=include_files)
                q_returns.put("OK")

            elif task == SlaveCommand.LOAD:
                file_path, include_files = data
                interface.load(file_path=file_path, include_files=include_files)
                q_returns.put("OK")

            elif task == SlaveCommand.GET_OPTIONS_DICTIONNARY:
                options_dict = interface.get_options_dictionnary()
                q_returns.put(options_dict)

            #
            #   Geometry2D functions
            elif task == SlaveCommand.COMPUTE_2D_DATA:
                (
                    u,
                    v,
                    origin,
                    size_u,
                    size_v,
                    q_tasks_,
                    coloring_label,
                    options,
                    caller,
                ) = data

                if not isinstance(interface, Geometry2D):
                    raise TypeError(
                        f"The requested panel is not associated to an Geometry2D, found class {type(interface)}."
                    )
                data: Data2D
                data, polygons_updated = interface.compute_2D_data(
                    u=u,
                    v=v,
                    origin=origin,
                    size_u=size_u,
                    size_v=size_v,
                    q_tasks=q_tasks_,
                    options=options,
                    caller=caller,
                )

                dict_value_per_cell = interface.get_value_dict(
                    value_label=coloring_label,
                    cells=data.cell_ids,
                    options=options,
                    caller=caller,
                )

                data.cell_values = [dict_value_per_cell[v] for v in data.cell_ids]

                q_returns.put(
                    [
                        data,
                        polygons_updated,
                    ]
                )

            elif task == SlaveCommand.GET_VALUE_DICT:
                if not isinstance(interface, Geometry2D):
                    raise TypeError(
                        f"The requested panel is not associated to an Geometry2D, found class {type(interface)}."
                    )
                value_label, cells, options, caller = data
                set_return = interface.get_value_dict(
                    value_label=value_label,
                    cells=cells,
                    options=options,
                    caller=caller,
                )
                q_returns.put(set_return)

            elif task == SlaveCommand.GET_GEOMETRY_TYPE:
                q_returns.put(interface.geometry_type)

            #
            #   GraphInterface functions
            elif task == SlaveCommand.COMPUTE_GRAPH:
                q_tasks_, coloring_label, options, caller = data

                if not isinstance(interface, GraphInterface):
                    raise TypeError(
                        f"The requested panel is not associated to an GraphInterface, found class {type(interface)}."
                    )
                graph: "DataGraph"
                graph, graph_updated = interface.compute_graph(
                    q_tasks=q_tasks_,
                    options=options,
                    caller=caller,
                )

                cells = [cell for data in graph.datas.values() for cell in data.cell_ids]
                dict_value_per_cell = interface.get_graph_value_dict(
                    value_label=coloring_label,
                    cells=list(cells),
                    options=options,
                    caller=caller,
                )

                for key in graph.datas:
                    data_ = graph.datas[key]
                    data_.cell_values = np.array([dict_value_per_cell[v] for v in data_.cell_ids])

                q_returns.put(
                    [
                        graph,
                        graph_updated,
                    ]
                )

            elif task == SlaveCommand.GET_GRAPH_VALUE_DICT:
                if not isinstance(interface, GraphInterface):
                    raise TypeError(
                        f"The requested panel is not associated to an GraphInterface, found class {type(interface)}."
                    )
                value_label, cells, options, caller = data
                set_return = interface.get_graph_value_dict(
                    value_label=value_label,
                    cells=cells,
                    options=options,
                    caller=caller,
                )
                q_returns.put(set_return)

            #   Geometry3D functions
            elif task == SlaveCommand.COMPUTE_3D_DATA:
                coloring_label, options = data
                if not isinstance(interface, Geometry3D):
                    raise TypeError(
                        f"The requested panel is not associated to an Geometry3D, found class {type(interface)}."
                    )
                data: Data3D
                data, polygons_updated = interface.compute_3D_data(
                    options=options,
                )

                dict_value_per_cell = interface.get_3d_value_dict(
                    value_label=coloring_label,
                    cells=data.cell_ids,
                    options=options,
                    caller=options.get("caller", "API"),
                )

                data.cell_values = [dict_value_per_cell[v] for v in data.cell_ids]

                q_returns.put(
                    [
                        data,
                        polygons_updated,
                    ]
                )
            elif task == SlaveCommand.GET_3D_VALUE_DICT:
                if not isinstance(interface, Geometry3D):
                    raise TypeError(
                        f"The requested panel is not associated to an Geometry3D, found class {type(interface)}."
                    )
                value_label, cells, options, caller = data
                set_return = interface.get_3d_value_dict(
                    value_label=value_label,
                    cells=cells,
                    options=options,
                    caller=caller,
                )
                q_returns.put(set_return)

            #   ValueAtLocation functions
            elif task == SlaveCommand.GET_VALUE:
                if not isinstance(interface, ValueAtLocation):
                    raise TypeError(
                        f"The requested panel is not associated to an ValueAtLocation, found class {type(interface)}."
                    )
                position, cell_index, material_name, field, options = data
                set_return = interface.get_value(
                    position=position,
                    cell_index=cell_index,
                    material_name=material_name,
                    field=field,
                    options=options,
                )
                q_returns.put(set_return)

            elif task == SlaveCommand.GET_VALUES:
                if not isinstance(interface, ValueAtLocation):
                    raise TypeError(
                        f"The requested panel is not associated to an ValueAtLocation, found class {type(interface)}."
                    )
                positions, cell_indexes, material_names, field, options = data
                set_return = interface.get_values(
                    positions=positions,
                    cell_indexes=cell_indexes,
                    material_names=material_names,
                    field=field,
                    options=options,
                )
                q_returns.put(set_return)

            #
            #   Value1DAtLocation functions
            elif task == SlaveCommand.GET_1D_VALUE:
                if not isinstance(interface, Value1DAtLocation):
                    raise TypeError(
                        f"The requested panel is not associated to an Value1DAtLocation, found class {type(interface)}."
                    )
                position, cell_index, material_name, field, options = data
                input_list = interface.get_1D_value(
                    position=position,
                    cell_index=cell_index,
                    material_name=material_name,
                    field=field,
                    options=options,
                )
                q_returns.put(input_list)

            #
            #   DataFrameInterface functions
            elif task == SlaveCommand.GET_DATAFRAME:
                if not isinstance(interface, DataFrameInterface):
                    raise TypeError(
                        f"The requested panel is not associated to an DataFrameInterface, found class {type(interface)}."
                    )
                cell_id, origin, options = data
                input_list = interface.get_dataframe(
                    cell_id=cell_id,
                    origin=origin,
                    options=options,
                )
                q_returns.put(input_list)

            #   CouplingInterface functions
            elif task == SlaveCommand.UPDATE_DATA:
                key, data_value = data
                if not isinstance(interface, CouplingInterface):
                    raise TypeError(
                        f"The requested panel is not associated to an CouplingInterface, found class {type(interface)}."
                    )
                set_return = interface.update_data(key=key, data=data_value)
                q_returns.put(set_return)

            elif task == SlaveCommand.APPEND_DATA:
                key, data_value = data
                if not isinstance(interface, CouplingInterface):
                    raise TypeError(
                        f"The requested panel is not associated to an CouplingInterface, found class {type(interface)}."
                    )
                set_return = interface.append_data(key=key, data=data_value)
                q_returns.put(set_return)

            elif task == SlaveCommand.UPDATE_MESH:
                key, data_value = data
                if not isinstance(interface, CouplingInterface):
                    raise TypeError(
                        f"The requested panel is not associated to an CouplingInterface, found class {type(interface)}."
                    )
                set_return = interface.update_mesh(key=key, data=data_value)
                q_returns.put(set_return)

            elif task == SlaveCommand.APPEND_MESH:
                key, data_value = data
                if not isinstance(interface, CouplingInterface):
                    raise TypeError(
                        f"The requested panel is not associated to an CouplingInterface, found class {type(interface)}."
                    )
                set_return = interface.append_mesh(key=key, data=data_value)
                q_returns.put(set_return)

            elif task == SlaveCommand.GET_TEMPLATE:
                name = data
                if not isinstance(interface, CouplingInterface):
                    raise TypeError(
                        f"The requested panel is not associated to an CouplingInterface, found class {type(interface)}."
                    )
                set_return = interface.get_template(name=name)
                q_returns.put(set_return)

            elif task == SlaveCommand.SET_TEMPLATE:
                name, template = data
                if not isinstance(interface, CouplingInterface):
                    raise TypeError(
                        f"The requested panel is not associated to an CouplingInterface, found class {type(interface)}."
                    )
                set_return = interface.set_template(name=name, template=template)
                q_returns.put(set_return)

            elif task == SlaveCommand.SET_TIME:
                time_ = data[0]
                if not isinstance(interface, CouplingInterface):
                    raise TypeError(
                        f"The requested panel is not associated to an CouplingInterface, found class {type(interface)}."
                    )
                set_return = interface.set_time(time=time_)
                q_returns.put(set_return)

            elif task == SlaveCommand.GET_UPDATE_POLICY:
                if not isinstance(interface, CouplingInterface):
                    raise TypeError(
                        f"The requested panel is not associated to an CouplingInterface, found class {type(interface)}."
                    )
                set_return = interface.update_policy
                q_returns.put(set_return)

            elif task == SlaveCommand.SET_UPDATE_POLICY:
                if not isinstance(interface, CouplingInterface):
                    raise TypeError(
                        f"The requested panel is not associated to an CouplingInterface, found class {type(interface)}."
                    )
                interface.update_policy = data
                q_returns.put("OK")

            elif task == SlaveCommand.CUSTOM:
                function_name, arguments = data
                q_returns.put(interface.__getattribute__(function_name)(**arguments))

        except queue.Empty:
            continue

        except (KeyboardInterrupt, SystemExit):
            return

        except Exception as e:
            logger.error("Worker error: %s", e, exc_info=True)
            q_errors.put(e)


class ComputeSlave:
    """Class that creates a subprocess to interface with the code."""

    def __init__(self, code_interface: Type[GenericInterface], allow_errors: bool = False):
        """ComputeSlave constructor

        Parameters
        ----------
        code_interface : Type[GenericInterface]
            Class of the GenericInterface
        allow_errors : bool
            If True, a notification is sent when an error is reached, if False, the error is raised
        """
        self.p: mp.Process = None
        """ Subprocess hosting the worker
        """
        self.q_tasks: mp.Queue = None
        """ Queue in which the tasks are pushed
        """
        self.q_returns: mp.Queue = None
        """ Queue to get the results
        """
        self.code_interface: Type[GenericInterface] = code_interface
        """ Code interface class
        """
        self.file_read: List[Tuple[str, str]] = []
        """ List of file read and their associated key.
        """
        self.allow_errors = allow_errors
        self._lock = Lock()

        self.running = False
        self._start()

        def terminate_process():
            """Terminate the worker process when the interpreter exits."""
            self.terminate()

        atexit.register(terminate_process)

    def reset(
        self,
    ):
        """Kills the worker and create a new one, which has read no file."""
        self.file_read.clear()
        if self.p is not None:
            logger.info("Resetting ComputeSlave worker process")
            self.p.kill()
            self.p.join()

        self._start()

    def _start(self):
        """Create the task/return/error queues and spawn the worker process."""
        if self.p is not None and self.p.is_alive():
            raise RuntimeError("Slave starting a process before the past was closed.")

        self.q_tasks = mp.Queue()
        self.q_returns = mp.Queue()
        self.q_errors = mp.Queue()
        self.p = mp.Process(
            target=worker,
            args=(self.q_tasks, self.q_returns, self.q_errors, self.code_interface)
        )
        try:
            self.p.start()
        except RuntimeError as e:
            error_msg = f"""
{e}
\033[91m
The preceeding message error was caught. It can occur when the visualizer is launched on windows from a script main body.
Please move your code in a "if __name__ == "__main__":" bloc
See https://docs.python.org/3/library/__main__.html for more information.
"""
            raise RuntimeError(error_msg)

        self.running = True
        self.ongoing_request = False

    #
    #   GenericInterface functions
    def read_file(self, file_path: str, file_label: str):
        """Forwards to the worker a file path to read and its associated label

        Parameters
        ----------
        file_path : str
            File to read
        file_label : str
            File label
        """
        if isinstance(file_path, str) or isinstance(file_path, Path):
            logger.info("Reading file: %s as %s", file_path, file_label)
        else:
            logger.info("Reading object of type %s as %s", type(file_path).__name__, file_label)

        file_path = self.code_interface.serialize(file_path, file_label)

        unpicklables = dill.detect.baditems(file_path)

        if len(unpicklables) > 0:
            self.running = False
            raise TypeError(
                f"Found unpicklable item to send to the interface : {unpicklables[0]}.\nPlease redefine the {self.code_interface.__name__} serialize function to handle this error."
            )

        self.file_read.append((file_path, file_label))

        return self.__get_function((SlaveCommand.READ_FILE, [file_path, file_label]))

    def __get_function(self, argument: Tuple[SlaveCommand, Any]):
        """Sends a function call to the process, and forward its return.

        Parameters
        ----------
        argument : Tuple[SlaveCommand, Any]
            Command and arguments to send to the slave
        """
        # mp.Queue pickles in a background thread, where an error is only printed: the worker
        # would never receive the task and this function would wait forever for its result.
        try:
            task = bytes(ForkingPickler.dumps(argument))
        except Exception as e:
            error_msg = f"Could not send the {argument[0]} request to the worker process: {e}"
            if self.allow_errors and pn.state.notifications is not None:
                logger.error(error_msg, exc_info=True)
                pn.state.notifications.error(error_msg)
                return None
            raise TypeError(error_msg) from e

        with self._lock:
            self.ongoing_request = True
            self.q_tasks.put(task)
            value = self.get_result_or_error()
            self.ongoing_request = False
            return value

    def get_labels(
        self,
        panel_type: Optional[PanelType] = None,
    ) -> List[str]:
        """Get from the interface the list of displayable labels (fields list)

        Parameters
        ----------
        panel_type : Optional[PanelType]
            Kind of panel requesting the labels, None if the request does not
            come from a panel (API call).

        Returns
        -------
        List[str]
            List of labels
        """
        return self.__get_function([SlaveCommand.GET_LABELS, panel_type])

    def get_label_coloring_mode(self, field_name: str) -> VisualizationMode:
        """Returns the coloring mode of the plot

        Parameters
        ----------
        field_name : str
            Name of the displayed field

        Returns
        -------
        VisualizationMode
            Coloring mode
        """
        return self.__get_function([SlaveCommand.GET_LABEL_COLORING_MODE, field_name])

    def get_file_input_list(
        self,
    ) -> List[Tuple[str, str]]:
        """Get from the interface the list of files labels and their description

        Returns
        -------
        List[Tuple[str, str]]
            List of (file label, description)
        """
        return self.__get_function([SlaveCommand.GET_FILE_INPUT_LIST, None])

    def get_options_dictionnary(self) -> dict[str, Any]:
        """Returns a current interface state option dictionnary.

        Returns
        -------
        dict[str, Any]
            Option dictionnary to provide to the interface functions
        """
        return self.__get_function([SlaveCommand.GET_OPTIONS_DICTIONNARY, None])

    #   Geometry2D functions
    def compute_2D_data(
        self,
        u: Tuple[float, float, float],
        v: Tuple[float, float, float],
        origin: Tuple[float, float, float],
        size_u: float,
        size_v: float,
        q_tasks: mp.Queue,
        coloring_label: str,
        options: Dict[str, Any],
        caller: str = "API",
    ) -> Tuple[Data2D, bool]:
        """Get the geometry from the interface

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
        coloring_label : str
            Field label to display
        options : Dict[str, Any]
            Additional options for frame computation.
        caller : str
            Identifier of the caller requesting the computation (default: "API")

        Returns
        -------
        Tuple[Data2D, bool]
            Data2D object containing the geometry, whether the polygons were updated
        """
        return self.__get_function(
            [
                SlaveCommand.COMPUTE_2D_DATA,
                [
                    u,
                    v,
                    origin,
                    size_u,
                    size_v,
                    q_tasks,
                    coloring_label,
                    options,
                    caller,
                ],
            ]
        )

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
        caller : str
            Identifier of the caller requesting the computation (default: "API")

        Returns
        -------
        Dict[Union[int,str], str]
            Field value for each requested cell names
        """
        return self.__get_function(
            [SlaveCommand.GET_VALUE_DICT, [value_label, cells, options, caller]]
        )

    def get_geometry_type(
        self,
    ) -> GeometryType:
        """Returns the interface geometry type

        Returns
        -------
        GeometryType
            Interface geometry type
        """
        return self.__get_function([SlaveCommand.GET_GEOMETRY_TYPE, []])

    #   GraphInterface functions
    def compute_graph(
        self,
        q_tasks: mp.Queue,
        coloring_label: str,
        options: Dict[str, Any],
        caller: str = "API",
    ) -> Tuple["DataGraph", bool]:
        """Get the graph from the interface

        A graph has no slice: every node is fitted to its own content, so no
        u/v axes or origin have to be requested.

        Parameters
        ----------
        q_tasks : mp.Queue
            Queue from which get orders from the master.
        coloring_label : str
            Field label to display
        options : Dict[str, Any]
            Additional options for frame computation.
        caller : str
            Identifier of the caller requesting the computation (default: "API")

        Returns
        -------
        Tuple[DataGraph, bool]
            DataGraph object containing the graph, whether the nodes were updated
        """
        return self.__get_function(
            [
                SlaveCommand.COMPUTE_GRAPH,
                [
                    q_tasks,
                    coloring_label,
                    options,
                    caller,
                ],
            ]
        )

    def get_graph_value_dict(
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
        return self.__get_function(
            [SlaveCommand.GET_GRAPH_VALUE_DICT, [value_label, cells, options, caller]]
        )

    #   Geometry3D functions
    def compute_3D_data(self, coloring_label: str, options: Dict[str, Any]) -> Tuple[Data3D, bool]:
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
        return self.__get_function(
            [
                SlaveCommand.COMPUTE_3D_DATA,
                [
                    coloring_label,
                    options,
                ],
            ]
        )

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
        return self.__get_function(
            [
                SlaveCommand.GET_3D_VALUE_DICT,
                [
                    value_label,
                    cells,
                    options,
                    caller,
                ],
            ]
        )

    #   ValueAtLocation functions
    def get_value(
        self,
        position: Tuple[float, float, float],
        cell_index: Union[int, str],
        material_name: str,
        field: str,
        options: Dict[str, Any] = None,
    ) -> Union[str, float]:
        """Provides the result value of a field from either the (x, y, z) position, the cell index, or the material name.

        Parameters
        ----------
        position : Tuple[float, float, float]
            Position at which the value is requested
        cell_index : Union[int, str]
            Index of the requested cell
        material_name : str
            Name of the requested material
        field : str
            Requested field name
        options : Dict[str, Any], optional
            Additional options for value computation.

        Returns
        -------
        Union[str, float]
            Field value
        """
        return self.__get_function(
            [
                SlaveCommand.GET_VALUE,
                [
                    position,
                    cell_index,
                    material_name,
                    field,
                    options,
                ],
            ]
        )

    def get_values(
        self,
        positions: List[Tuple[float, float, float]],
        cell_indexes: List[Union[int, str]],
        material_names: List[str],
        field: str,
        options: Dict[str, Any] = None,
    ) -> List[Union[str, float]]:
        """Provides the result values at different positions from either the (x, y, z) positions, the cell indexes, or the material names.

        Parameters
        ----------
        positions : List[Tuple[float, float, float]]
            List of position at which the value is requested
        cell_indexes : List[Union[int, str]]
            Indexes of the requested cells
        material_names : List[str]
            Names of the requested materials
        field : str
            Requested field name
        options : Dict[str, Any], optional
            Additional options for value computation.

        Returns
        -------
        List[Union[str, float]]
            Field values
        """
        return self.__get_function(
            [
                SlaveCommand.GET_VALUES,
                [
                    positions,
                    cell_indexes,
                    material_names,
                    field,
                    options,
                ],
            ]
        )

    #
    #   Value1DAtLocation functions
    def get_1D_value(
        self,
        position: Tuple[float, float, float],
        cell_index: Union[int, str],
        material_name: str,
        field: str,
        options: Dict[str, Any] = None,
    ) -> Union[pd.Series, List[pd.Series]]:
        """Provides the 1D value of a field from either the (x, y, z) position, the cell index, or the material name.

        Parameters
        ----------
        position : Tuple[float, float, float]
            Position at which the value is requested
        cell_index : Union[int, str]
            Index of the requested cell
        material_name : str
            Name of the requested material
        field : str
            Requested field name
        options : Dict[str, Any], optional
            Additional options for 1D value computation.

        Returns
        -------
        Union[pd.Series, List[pd.Series]]
            Field value
        """
        return self.__get_function(
            [
                SlaveCommand.GET_1D_VALUE,
                [
                    position,
                    cell_index,
                    material_name,
                    field,
                    options,
                ],
            ]
        )

    #   DataFrameInterface functions
    def get_dataframe(
        self,
        cell_id: Union[int, str],
        origin: Tuple[float, float, float],
        options: Dict[str, Any] = None,
    ) -> pd.DataFrame:
        """Returns the data from the interface as a pandas DataFrame.

        Parameters
        ----------
        cell_id : Union[int, str]
            Cell identifier
        origin : Tuple[float, float, float]
            Origin position
        options : Dict[str, Any], optional
            Additional options for dataframe computation

        Returns
        -------
        pd.DataFrame
            Pandas DataFrame containing the data
        """
        return self.__get_function([SlaveCommand.GET_DATAFRAME, [cell_id, origin, options]])

    def set_time(self, time_: float):
        """Set the current time in an interface to associate to the received value.

        Parameters
        ----------
        time_ : float
            Current time
        """
        return self.__get_function([SlaveCommand.SET_TIME, [time_]])

    #   CouplingInterface functions
    def update_data(self, key: str, data: Any):
        """Replaces the interface data by the current value

        Parameters
        ----------
        key : str
            Data associated key
        data : Any
            New value
        """
        return self.__get_function([SlaveCommand.UPDATE_DATA, [key, data]])

    def append_data(self, key: str, data: Any):
        """Stores the data and associates it to the current time.

        Parameters
        ----------
        key : str
            Data associated key
        data : Any
            New value
        """
        return self.__get_function([SlaveCommand.APPEND_DATA, [key, data]])

    def update_mesh(self, key: str, data: Any):
        """Replaces the interface data and mesh by the current value

        Parameters
        ----------
        key : str
            Data associated key
        data : Any
            New value
        """
        return self.__get_function([SlaveCommand.UPDATE_MESH, [key, data]])

    def append_mesh(self, key: str, data: Any):
        """Stores the data and mesh and associate them to the current time.

        Parameters
        ----------
        key : str
            Data associated key
        data : Any
            New value
        """
        return self.__get_function([SlaveCommand.APPEND_MESH, [key, data]])

    def get_template(self, name: str):
        """Returns the template for the C3PO getOutputxxxFieldTemplate functions

        Parameters
        ----------
        name : str
            Field name
        """
        return self.__get_function([SlaveCommand.GET_TEMPLATE, name])

    def set_template(self, name: str, template: Any):
        """Sets the template returned by C3PO getOutputxxxFieldTemplate functions

        Parameters
        ----------
        name : str
            Field name
        template : Any
            Object to set as template
        """
        return self.__get_function([SlaveCommand.SET_TEMPLATE, [name, template]])

    @property
    def update_policy(self):
        """Returns the update_policy attribute from the interface

        Returns
        -------
        Any
            The update_policy value
        """
        return self.__get_function([SlaveCommand.GET_UPDATE_POLICY, None])

    @update_policy.setter
    def update_policy(self, value):
        """Sets the update_policy attribute on the interface

        Parameters
        ----------
        value : Any
            The update_policy value to set
        """
        return self.__get_function([SlaveCommand.SET_UPDATE_POLICY, value])

    def duplicate(
        self,
    ) -> "ComputeSlave":
        """Returns a duplicate of the current ComputeSlave. The copy is reseted, and reads the file history.

        Returns
        -------
        ComputeSlave
            ComputeSlave copy.
        """
        duplicate = ComputeSlave(self.code_interface)

        duplicate.reset()

        for f in self.file_read:
            duplicate.read_file(f[0], f[1])

        return duplicate

    def terminate(
        self,
    ):
        """Terminates the subprocess"""
        self.running = False
        if self.p is not None and self.p.is_alive():
            self.p.terminate()
            self.p.join(timeout=PROCESS_JOIN_TIMEOUT)

    def get_result_or_error(self):
        """Gets the return value from the process. If an error was sent, raise the error instead."""
        while self.p.is_alive():
            try:
                # Try to get a result with a short timeout
                return self.q_returns.get(block=True, timeout=QUEUE_TIMEOUT_SHORT)
            except queue.Empty:
                # No result yet, check for errors (non-blocking)
                try:
                    error = self.q_errors.get(block=False)
                    if self.allow_errors:
                        pn.state.notifications.error(f"Error {error}, restoring data.")
                    else:
                        raise error
                    return None
                except queue.Empty:
                    # No result or error, but process is still alive
                    continue

        # Process is no longer alive
        self.ongoing_request = False
        if not self.q_errors.empty():
            error = self.q_errors.get()
            warning_msg = f"Worker process terminated unexpectedly with error: {error}"
            if self.allow_errors:
                pn.state.notifications.error(warning_msg)
            else:
                raise RuntimeError(warning_msg) from error
            return None
        elif not self.q_returns.empty():
            return self.q_returns.get()
        else:
            warning_msg = (
                "Worker process terminated unexpectedly without returning a result or error"
            )
            if self.allow_errors:
                pn.state.notifications.warning(warning_msg)
            else:
                raise RuntimeError(warning_msg)
            return None

    def call_custom_function(self, function_name: str, arguments: Dict[str, Any]):
        """Call an custom function meant to ease extension developments

        Parameters
        ----------
        function_name : str
            Name of the interface function
        arguments : Dict[str, Any]
            Kwargs of the custom function

        Returns
        -------
        Any
            Function return
        """
        return self.__get_function([SlaveCommand.CUSTOM, [function_name, arguments]])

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
        return self.__get_function([SlaveCommand.SAVE, [file_path, include_files]])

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
        return self.__get_function([SlaveCommand.LOAD, [file_path, include_files]])


if __name__ == "__main__":
    pass
