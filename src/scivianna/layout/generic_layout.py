"""
Generic layout for Scivianna visualization panels.

This module provides the base layout class for arranging multiple visualization panels.
"""

from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional, Set, Tuple, Type, Union

import numpy as np
import panel as pn
import panel_material_ui as pmui

import scivianna.interface
import scivianna.utils
from scivianna import theme
from scivianna.enums import UpdateEvent
from scivianna.extension.coupling import CouplingExtension
from scivianna.extension.layout import LayoutExtension
from scivianna.interface.generic_interface import GenericInterface
from scivianna.logging_config import get_logger
from scivianna.panel.gui import GUI
from scivianna.panel.visualisation_panel import VisualizationPanel
from scivianna.slave import ComputeSlave
from scivianna.utils.interface_tools import GenericInterfaceEnum

logger = get_logger(__name__)

pn.extension(notifications=True)


card_style = {}


class GenericLayout:
    """Base layout arranging several VisualizationPanels, with a shared extensions sidebar."""

    main_frame: pn.Column
    """ Main frame : gridstack of different VisualizationPanel main_frame
    """

    available_interfaces: Dict[Union[str, GenericInterfaceEnum], Type[GenericInterface]]
    """ Available interface classes to switch from one to another
    """
    load_available_interfaces: Callable = None
    """ Function loading available interfaces.
    """

    visualisation_panels: Dict[str, VisualizationPanel]
    """ Dictionnary containing all visualisation panels.
    """

    def __init__(
        self,
        visualisation_panels: Dict[str, VisualizationPanel]
    ):
        """Constructor of the layout.

        Parameters
        ----------
        visualisation_panels : Dict[str, VisualizationPanel]
            Panels to arrange in the layout, keyed by name
        """
        self.visualisation_panels = visualisation_panels

        if self.load_available_interfaces is None:
            self.available_interfaces = scivianna.interface.INTERFACES
        else:
            self.available_interfaces = self.load_available_interfaces()

        #   Adding a play button at the beginning of the side bar
        #   It will trigger a periodic task to update the plot in case of code coupling simulation
        self.periodic_recompute_added = False
        self.current_frame = list(self.visualisation_panels.keys())[0]

        self.panels_to_recompute: List[str] = []

        self.keep_names = False
        """Display the name of the views even if the settings are closed"""
        self.enlarged_frame: Optional[str] = None
        """Name of the only displayed panel, None if they are all displayed"""
        self.fixed_panels: Set[str] = set()
        """Panels fed by a coupling: they can not be renamed, closed or given another slave"""
        self._slaves: List[ComputeSlave] = []

        self.layout_extension = LayoutExtension(self, None, None, None)

        self.button_columns: Dict[str, List[pmui.IconButton]] = {}
        self.side_bars: Dict[str, pn.Column] = {}

        self.gui = GUI([self.layout_extension])

        self.gui.param.watch(self.toggle_outlines, "open")

        for panel in self.visualisation_panels.values():
            self.register_panel(panel)

        self.change_current_frame()

        self.last_hover_id = None
        """Last hovered cell to trigger change if applicable"""

        self.notifications: List[Tuple[Literal["success", "info", "error"], str, float]] = []

    @pn.io.hold()
    def register_panel(self, panel: VisualizationPanel):
        """Registers a panel in the layout: wires its callbacks and adds its extension buttons to the shared sidebar.

        Parameters
        ----------
        panel : VisualizationPanel
            Panel to register
        """
        if isinstance(panel, VisualizationPanel):
            panel.provide_on_clic_callback(self.on_clic_callback)
            panel.provide_on_mouse_move_callback(self.mouse_move_callback)
            panel.provide_field_change_callback(self.field_change_callback)
            panel.provide_on_axes_change_callback(self.on_axes_change_callback)

            panel.provide_file_load_callback(self.file_load_callback)

            self.button_columns[panel.panel_name] = [b[0] for b in panel.gui.buttons]
            self.side_bars[panel.panel_name] = [b[1] for b in panel.gui.buttons]

            for button, side_bar in zip(
                self.button_columns[panel.panel_name], self.side_bars[panel.panel_name]
            ):
                self.gui.register_new_extension(button, side_bar)

            panel.gui_panel.visible = False

            panel.figure.param.watch(lambda _: self.select_panel(panel.panel_name), "picked")
        else:
            raise ValueError(
                f"Tried registering {panel}, only VisualizationPanel instances are accepted."
            )

    @pn.io.hold()
    def unregister_panel(self, panel_name: str):
        """Removes the extension buttons of a panel from the shared sidebar. The slave is not terminated.

        Parameters
        ----------
        panel_name : str
            Panel to unregister
        """
        self.gui.remove_buttons(self.button_columns.pop(panel_name))
        self.side_bars.pop(panel_name)

    @property
    def slaves(self) -> List[ComputeSlave]:
        """Slaves of the layout: the displayed ones and the ones added with :meth:`add_slave`.

        Returns
        -------
        List[ComputeSlave]
            Slaves, each one is listed once even if several panels share it
        """
        for panel in self.visualisation_panels.values():
            self.add_slave(panel.slave)
        return list(self._slaves)

    def add_slave(self, slave: Optional[ComputeSlave]):
        """Makes a slave available in the layout, the user can then display it in a frame.

        Parameters
        ----------
        slave : Optional[ComputeSlave]
            Slave to add, ignored if None or already known
        """
        if slave is not None and not any(slave is known for known in self._slaves):
            self._slaves.append(slave)

    def is_displayed(self, slave: ComputeSlave) -> bool:
        """Tells whether at least one panel displays a slave.

        Parameters
        ----------
        slave : ComputeSlave
            Slave to look for

        Returns
        -------
        bool
            The slave is displayed
        """
        return any(panel.slave is slave for panel in self.visualisation_panels.values())

    def remove_slave(self, slave: ComputeSlave):
        """Terminates a slave and removes it from the layout.

        Parameters
        ----------
        slave : ComputeSlave
            Slave to remove

        Raises
        ------
        ValueError
            A panel displays this slave
        """
        if self.is_displayed(slave):
            raise ValueError("This slave is displayed in a panel, it can not be removed.")
        self._slaves = [known for known in self._slaves if known is not slave]
        slave.terminate()
        self.refresh()

    def interface_names(self) -> Dict[str, Type[GenericInterface]]:
        """Returns the available interfaces and the name displayed to the user.

        Returns
        -------
        Dict[str, Type[GenericInterface]]
            Interface classes by name
        """
        names = {}
        for key, interface in self.available_interfaces.items():
            name = str(key.value if isinstance(key, GenericInterfaceEnum) else key)
            names[name.replace("Interface", "") or name] = interface
        return names

    def slave_names(self) -> Dict[str, ComputeSlave]:
        """Returns the slaves of the layout and the name displayed to the user: code and loaded files.

        Returns
        -------
        Dict[str, ComputeSlave]
            Slaves by name, a number is added to the identical names
        """
        codes = {interface: name for name, interface in self.interface_names().items()}
        names: Dict[str, ComputeSlave] = {}
        for slave in self.slaves:
            code = codes.get(slave.code_interface, slave.code_interface.__name__)
            files = ", ".join(Path(str(path)).name for path, _ in slave.file_read)
            base_name = name = f"{code} · {files}" if files else code
            index = 2
            while name in names:
                name = f"{base_name} ({index})"
                index += 1
            names[name] = slave
        return names

    @pn.io.hold()
    def change_current_frame(self, *args, **kwargs):
        """Shows the tools of the active panel. The open tool is kept if the panel has it.

        Parameters
        ----------
        event : Any
            Event to make the function linkable to the gridstack
        """
        logger.info("Changing to frame: %s", self.current_frame)

        for name, buttons in self.button_columns.items():
            for button in buttons:
                button.visible = name == self.current_frame

        available = [tool for tool in self.gui.buttons if tool[0].visible]
        if not any(tool[0] is self.gui.active_extension[0] for tool in available):
            name = self.gui.active_extension[0].description
            self.gui.active_extension = next(
                (tool for tool in available if tool[0].description == name), available[0]
            )
        self.gui.update_colors()
        self.refresh()

    @pn.io.hold()
    def set_to_frame(self, frame_name: str):
        """Makes a panel the active one

        Parameters
        ----------
        frame_name : str
            Name of the active panel

        Raises
        ------
        ValueError
            The provided name is not in the Select options
        """
        if frame_name in self.visualisation_panels:
            self.current_frame = frame_name
            self.change_current_frame()
        else:
            raise ValueError(
                f"Frame {frame_name} not in options, available keys : {list(self.visualisation_panels.keys())}"
            )

    def select_panel(self, panel_name: str):
        """Function called when the user selects a panel, from its name line or from the Layout tool.

        Parameters
        ----------
        panel_name : str
            Panel to select
        """
        if panel_name != self.current_frame and panel_name in self.visualisation_panels:
            self.set_to_frame(panel_name)

    @pn.io.hold()
    def rename_panel(self, old_name: str, new_name: str):
        """Renames a panel of the layout

        Parameters
        ----------
        old_name : str
            Current name
        new_name : str
            New name

        Raises
        ------
        ValueError
            The new name is empty or already used, or the panel is used by a coupling
        """
        if new_name == old_name:
            return
        self._check_not_fixed(old_name)
        if not new_name or new_name in self.visualisation_panels:
            raise ValueError(f"Panel name {new_name!r} is empty or already used.")

        self.get_panel(old_name).rename(new_name)
        for content in self._named_contents():
            items = [(new_name if k == old_name else k, v) for k, v in content.items()]
            content.clear()
            content.update(items)
        self.panels_to_recompute = [
            new_name if name == old_name else name for name in self.panels_to_recompute
        ]
        if self.current_frame == old_name:
            self.current_frame = new_name
        if self.enlarged_frame == old_name:
            self.enlarged_frame = new_name
        self.refresh()

    def _check_not_fixed(self, panel_name: str):
        """Raises a ValueError if a panel is used by a coupling"""
        if panel_name in self.fixed_panels:
            raise ValueError(f"Panel {panel_name} is used by the coupling, it can not be changed.")

    def _named_contents(self) -> List[Dict]:
        """Returns the dictionaries whose keys are the panel names"""
        return [self.visualisation_panels, self.button_columns, self.side_bars]

    @pn.io.hold()
    def refresh(self):
        """Updates the names, the outlines and the Layout tool after a change in the panels"""
        for panel in self.visualisation_panels.values():
            panel.update_title()
        self.gui.set_subject(self.current_frame)
        self.toggle_outlines()
        self.layout_extension.refresh()

    def outline_panels(self, *args, **kwargs):
        """Updates the figures outline colors: the selected panel is outlined when the names are displayed"""
        outlined = self.names_displayed() and len(self.visualisation_panels) > 1
        for name, panel in self.visualisation_panels.items():
            panel.outline_color(
                theme.colors["accent"] if outlined and name == self.current_frame else None
            )

    def names_displayed(self) -> bool:
        """Tells whether the name of the views are displayed above the plots

        Returns
        -------
        bool
            The settings are open, or the user asked to keep the names
        """
        return self.gui.open or self.keep_names

    def duplicate(self, horizontal: bool):
        """Split the panel, the new panel is a copy of the first, all panels are duplicated.

        Parameters
        ----------
        horizontal : bool
            Whether the cut should be horizontal or vertical
        """
        raise NotImplementedError()

    def get_panel(self, panel_name: str) -> VisualizationPanel:
        """Returns the VisualizationPanel associated to the given name

        Parameters
        ----------
        panel_name : str
            Name of the panel

        Returns
        -------
        VisualizationPanel
            Requested panel

        Raises
        ------
        ValueError
            No panel at the given name
        """
        if panel_name not in self.visualisation_panels:
            raise ValueError(
                f"Unknown panel requested: {panel_name}, available panels: {list(self.visualisation_panels.keys())}. Make sure the key requested by the exchanger is defined as panel_name@field_name"
            )

        return self.visualisation_panels[panel_name]

    def set_panel(self, panel_name: str, panel: VisualizationPanel):
        """Updates the VisualizationPanel associated to the given name

        Parameters
        ----------
        panel_name : str
            Name of the panel
        panel:VisualizationPanel
            New panel value
        """
        self.visualisation_panels[panel_name] = panel

    def stop_periodic_update(
        self,
    ):
        """Stops the periodic task that automatically updates the plots."""
        self.periodic_recompute_added = False

    def add_periodic_update(
        self,
    ):
        """Starts a periodic task (every 100 ms) to automatically update the plots."""
        self.periodic_recompute_added = True

    def recompute(
        self,
    ):
        """Schedules updates on marked panels via add_next_tick_callback."""
        if pn.state.curdoc is not None:
            pn.state.curdoc.add_next_tick_callback(self._apply_updates)
        elif scivianna.utils._testing:
            self._apply_updates()

    def recompute_all(
        self,
    ):
        """Marks all panels to recompute, and calls the recompute function."""
        for panel in self.visualisation_panels:
            self.panels_to_recompute.append(panel)

        for panel in self.panels_to_recompute:
            for extension in self.visualisation_panels[panel].extensions:
                extension.on_coupling_update()

        self.time_widget.on_coupling_update()
        self.layout_extension.on_coupling_update()
        self.recompute()

    def _apply_updates(self):
        """Apply pending updates on all marked panels.
        Called on the UI thread to ensure thread safety.
        """
        for panel in self.panels_to_recompute:
            if panel in self.visualisation_panels:
                self.visualisation_panels[panel].recompute()
        self.panels_to_recompute.clear()

        if self.periodic_recompute_added:
            self._process_notifications()
            self.add_periodic_update()

    def mark_to_recompute(self, panels_to_recompute):
        """Marks the given panels to be recomputed on the next update.

        Parameters
        ----------
        panels_to_recompute : List[str]
            Names of the panels to recompute
        """
        self.panels_to_recompute = panels_to_recompute

    def on_clic_callback(
        self,
        screen_location: Tuple[float, float],
        space_location: Tuple[float, float, float],
        cell_id: Union[str, int],
    ):
        """Function called when the user clicks on a plot.

        Panels whose update event is CLIC are recomputed at the clicked location.

        Parameters
        ----------
        screen_location : Tuple[float, float]
            Mouse location on screen
        space_location : Tuple[float, float, float]
            Mouse targeted location in space
        cell_id : Union[str, int]
            Currently hovered cell
        """
        for panel in self.visualisation_panels.values():
            if panel.update_event == UpdateEvent.CLIC or (
                isinstance(panel.update_event, list) and UpdateEvent.CLIC in panel.update_event
            ):
                panel.recompute_at(space_location, cell_id)

    def mouse_move_callback(
        self,
        screen_location: Tuple[float, float],
        space_location: Tuple[float, float, float],
        cell_id: Union[str, int],
    ):
        """Function called when the mouse moves on the plot

        Parameters
        ----------
        screen_location : Tuple[float, float]
            Mouse location on screen
        space_location : Tuple[float, float, float]
            Mouse targeted location in space
        cell_id : Union[str, int]
            Currently hovered cell
        """
        for panel in self.visualisation_panels.values():
            if panel.update_event == UpdateEvent.MOUSE_POSITION_CHANGE or (
                isinstance(panel.update_event, list)
                and UpdateEvent.MOUSE_POSITION_CHANGE in panel.update_event
            ):
                panel.recompute_at(space_location, cell_id)

            if cell_id != self.last_hover_id and (
                panel.update_event == UpdateEvent.MOUSE_CELL_CHANGE
                or (
                    isinstance(panel.update_event, list)
                    and UpdateEvent.MOUSE_CELL_CHANGE in panel.update_event
                )
            ):
                panel.recompute_at(space_location, cell_id)
        self.last_hover_id = cell_id

    def field_change_callback(self, new_field: str):
        """Function calling panels update a field change

        Parameters
        ----------
        new_field : str
            New field to set
        """
        for panel in self.visualisation_panels.values():
            if panel.sync_field:
                panel.set_field(new_field)

    def on_axes_change_callback(
        self,
        u: np.ndarray,
        v: np.ndarray,
        origin: Tuple[float, float, float] = None,
        size_u: float = None,
        size_v: float = None,
    ):
        """Function calling panels update when axes change.

        Parameters
        ----------
        u : np.ndarray
            u axis direction vector
        v : np.ndarray
            v axis direction vector
        origin : Tuple[float, float, float], optional
            Physical 3D position of the slice center
        size_u : float, optional
            Size of the slice along the u axis
        size_v : float, optional
            Size of the slice along the v axis
        """
        for panel in self.visualisation_panels.values():
            if panel.update_event == UpdateEvent.AXES_CHANGE or (
                isinstance(panel.update_event, list)
                and UpdateEvent.AXES_CHANGE in panel.update_event
            ):
                panel.set_coordinates(u=u, v=v, origin=origin, size_u=size_u, size_v=size_v)

    def add_time_widget(
        self,
    ):
        """Adds a time management widget to the layout"""
        self.time_widget = CouplingExtension(self, None, None, None)
        self.time_widget.show_play_button = True

        self.gui.add_extension(self.time_widget)

        # The coupling finds the panels by name, and sends its data to their slave
        self.fixed_panels = set(self.visualisation_panels)
        self.layout_extension.refresh()

    @pn.io.hold()
    def toggle_outlines(self, *args, **kwargs):
        """Shows the name lines when the sidebar is open, hides them when it is closed to leave the space to the plots."""
        for panel in self.visualisation_panels.values():
            if self.names_displayed():
                panel.figure.show_buttons()
            else:
                panel.figure.hide_buttons()
        self.outline_panels()

    def file_load_callback(self, panel: VisualizationPanel, file_path: str, file_label: str):
        """Function called when a file is loaded from a panel: updates the other panels sharing its slave.

        Parameters
        ----------
        panel : VisualizationPanel
            Panel from which the file was loaded
        file_path : str
            Path of the loaded file
        file_label : str
            Label of the loaded file
        """
        for other in self.visualisation_panels.values():
            if other is not panel and other.slave is panel.slave:
                other.trigger_on_file_load(file_path, file_label)
                other.recompute()
        self.refresh()

    def __panel__(
        self,
    ):
        """Returns the panel to display"""
        return self.main_frame

    def show(self, *args, **kwargs):
        """Shows the layout in a browser window."""
        return self.main_frame.show(*args, **kwargs)

    def servable(self, *args, **kwargs):
        """Serves the layout on a web server."""
        return self.main_frame.servable(*args, **kwargs)

    def _process_notifications(self):
        """
        Process pending notifications from the queue.

        This method runs on the UI thread (called periodically via pn.periodic_callback)
        and displays any queued notifications.
        """
        for notif_type, message, timeout in self.notifications:
            if notif_type == "success":
                pn.state.notifications.success(message, duration=timeout)
            elif notif_type == "error":
                pn.state.notifications.error(message, duration=timeout)
            elif notif_type == "info":
                pn.state.notifications.info(message, duration=timeout)

        self.notifications.clear()

    def open_time_panel(self):
        """Changes current GUI to the coupling extension"""
        self.gui.change_drawer(None, self.gui.registered_extensions[self.time_widget])
