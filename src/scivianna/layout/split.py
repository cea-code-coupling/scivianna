"""SplitLayout - layout arranging visualization panels in nested resizable splits."""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Type, Union

import panel as pn
import panel_material_ui as pmui

from scivianna import theme
from scivianna.component.splitjs_component import SplitJSHorizontal, SplitJSVertical
from scivianna.enums import UpdateEvent
from scivianna.interface import INTERFACES, register_interface
from scivianna.interface.generic_interface import GenericInterface
from scivianna.layout.generic_layout import GenericLayout
from scivianna.panel.empty_panel import EmptyPanel
from scivianna.panel.panel_1d import Panel1D
from scivianna.panel.panel_2d import Panel2D
from scivianna.panel.panel_kinds import get_panel_kind, get_panel_kinds, make_panel
from scivianna.panel.visualisation_panel import ComputeSlave, VisualizationPanel
from scivianna.utils.interface_tools import GenericInterfaceEnum
from scivianna.utils.serialization import (
    _deserialize_split_item,
    _serialize_split_item,
    load_layout_from_zip,
    restore_extensions_state,
    save_layout_to_zip,
)

card_style = {}


GUTTER_CSS = """
.gutter {background: transparent !important;}
.gutter > .divider {display: none;}
.gutter::after {opacity: 0;}
.gutter::before {content: ""; position: absolute; border-radius: 2px; background: %s;
    opacity: 0; transition: opacity .15s;}
.gutter-horizontal::before {top: 0; bottom: 0; left: calc(50%% - 1.5px); width: 3px;}
.gutter-vertical::before {left: 0; right: 0; top: calc(50%% - 1.5px); height: 3px;}
.gutter:hover::before, .gutter:active::before {opacity: 1;}
"""
"""Splits are a gap between the frames, a line appears when the mouse is on it"""


class SplitDirection(Enum):
    """
    Enum defining the direction of the split.
    """

    VERTICAL = 0
    """The split is done with a vertical line, the two panels will be side by side"""
    HORIZONTAL = 1
    """The split is done with a horizontal line, the two panels will be on top of each other"""


@dataclass
class SplitItem:
    """One node of the split tree: two panels (or sub-splits) and their divider."""

    panel_1: Union[VisualizationPanel, "SplitItem"]
    """First visualization panel or other SplitItem"""
    panel_2: Union[VisualizationPanel, "SplitItem"]
    """Second visualization panel or other SplitItem"""

    direction: SplitDirection
    """Direction of the split between the two panels"""
    factor: float = 0.5
    """Location of the split (.5 = 50%)"""


class SplitLayout(GenericLayout):
    """Layout arranging several VisualizationPanels in nested resizable splits."""

    split_item: SplitItem
    """ Intricated SplitItem defining the displayed panels
    """

    main_frame: pn.Column
    """ Main frame : split of different VisualizationPanel figures
    """

    available_interfaces: Dict[Union[str, GenericInterfaceEnum], Type[GenericInterface]]
    """ Available interface classes to switch from one to another
    """

    def __init__(
        self,
        split_item: SplitItem
    ):
        """SplitLayout constructor.

        Parameters
        ----------
        split_item : SplitItem
            Item defining the panels to display

        Raises
        ------
        TypeError
            One of the additional interfaces classes does not inherit from GenericInterface
        """

        self.split_item = split_item
        self.enlarged_frame: Optional[str] = None
        """Name of the only displayed panel, None if they are all displayed"""
        self._splits: List[Tuple[Union[SplitJSVertical, SplitJSHorizontal], SplitItem]] = []
        """Displayed splits and the item they come from"""

        super().__init__(self.get_panels_dict(split_item))

        """
            Building interface
        """
        self.main_frame = pn.Row(
            self.gui.make_panel(),
            self._build_frames(),
            height_policy="max",
            width_policy="max",
            margin=0,
            scroll=False,
            styles={"background": theme.colors["chrome"]},
        )

    def current_split_item(
        self, panel_name: str, item: Union[SplitItem, VisualizationPanel]
    ) -> Tuple[Union[SplitItem, VisualizationPanel], int]:
        """Recursively looks for a VisualizationPanel named panel_name in the given item

        Parameters
        ----------
        panel_name : str
            Panel name to find
        item : Union[SplitItem, VisualizationPanel]
            Intricated item in which find the panel

        Raises
        ------
        TypeError
            provided split_item is neither a SplitItem or a VisualizationPanel
        """
        if isinstance(item, SplitItem):
            item_1, index_1 = self.current_split_item(panel_name, item.panel_1)
            item_2, index_2 = self.current_split_item(panel_name, item.panel_2)

            if item_1 is not None:
                if isinstance(item_1, VisualizationPanel):
                    item_1 = item
                if index_1 is None:
                    index_1 = 1
                return item_1, index_1
            if item_2 is not None:
                if isinstance(item_2, VisualizationPanel):
                    item_2 = item
                if index_2 is None:
                    index_2 = 2
                return item_2, index_2

        elif isinstance(item, VisualizationPanel):
            if item.panel_name == panel_name:
                return item, None
        else:
            raise TypeError(f"SplitItem or VisualizationPanel expected, found {type(item)}")

        return None, None

    def build_split_item(
        self,
        split_item: Union[SplitItem, VisualizationPanel],
    ) -> Union[SplitJSVertical, SplitJSHorizontal]:
        """Converts a SplitItem object in its Viewable counterpart

        Parameters
        ----------
        split_item : SplitItem
            SplitItem to convert in its GUI version

        Returns
        -------
        Union[SplitJSVertical, SplitJSHorizontal]
            GUI element to display in self.main_frame

        Raises
        ------
        TypeError
            provided split_item is neither a SplitItem or a VisualizationPanel
        """
        if isinstance(split_item, SplitItem):
            split_class = (
                SplitJSVertical
                if split_item.direction == SplitDirection.VERTICAL
                else SplitJSHorizontal
            )
            size = round(split_item.factor * 100, 2)
            split = split_class(
                self.build_split_item(split_item.panel_1),
                self.build_split_item(split_item.panel_2),
                sizing_mode="stretch_both",
                sizes=(size, 100 - size),
                margin=0,
                stylesheets=[GUTTER_CSS % theme.colors["accent"]],
            )
            self._splits.append((split, split_item))
            return split

        elif isinstance(split_item, VisualizationPanel):
            return split_item.figure

        else:
            raise TypeError(f"SplitItem or VisualizationPanel expected, found {type(split_item)}")

    def _build_frames(self) -> pn.viewable.Viewable:
        """Returns the displayed frames: all of them, or the enlarged one"""
        self._splits = []
        if self.enlarged_frame is not None:
            frames = pn.Row(
                self.visualisation_panels[self.enlarged_frame].figure, sizing_mode="stretch_both"
            )
        elif isinstance(self.split_item, SplitItem):
            frames = self.build_split_item(self.split_item)
        else:
            frames = pn.Row(self.split_item.figure, sizing_mode="stretch_both")
        frames.margin = theme.GAP
        return frames

    def store_sizes(self):
        """Saves in the SplitItems the sizes the user gave to the frames"""
        for split, item in self._splits:
            if split.sizes and sum(split.sizes) > 0:
                item.factor = split.sizes[0] / sum(split.sizes)

    def replace_in_split_item(
        self,
        old_panel: VisualizationPanel,
        new_item: Union[SplitItem, VisualizationPanel],
        item: Union[SplitItem, VisualizationPanel],
    ) -> Union[SplitItem, VisualizationPanel]:
        """Replaces a panel in a split item

        Parameters
        ----------
        old_panel : VisualizationPanel
            Panel to replace
        new_item : Union[SplitItem, VisualizationPanel]
            Item to set in its place
        item : Union[SplitItem, VisualizationPanel]
            Item in which replace the panel

        Returns
        -------
        Union[SplitItem, VisualizationPanel]
            Updated item
        """
        if item is old_panel:
            return new_item
        if isinstance(item, SplitItem):
            item.panel_1 = self.replace_in_split_item(old_panel, new_item, item.panel_1)
            item.panel_2 = self.replace_in_split_item(old_panel, new_item, item.panel_2)
        return item

    def get_panels_dict(self, split_item: SplitItem) -> Dict[str, VisualizationPanel]:
        """Returns all provided VisualizationPanels in a dictionnary

        Parameters
        ----------
        split_item : SplitItem
            SplitItem recursively containing VisualizationPanels

        Returns
        -------
        Dict[str, VisualizationPanel]
            VisualizationPanels dictionnary
        """
        visualisation_panels: Dict[str, VisualizationPanel] = {}

        if isinstance(split_item, VisualizationPanel):
            visualisation_panels[split_item.panel_name] = split_item

        elif isinstance(split_item, SplitItem):
            if isinstance(split_item.panel_1, SplitItem):
                visualisation_panels = {
                    **visualisation_panels,
                    **self.get_panels_dict(split_item.panel_1),
                }
            else:
                visualisation_panels[split_item.panel_1.panel_name] = split_item.panel_1
            if isinstance(split_item.panel_2, SplitItem):
                visualisation_panels = {
                    **visualisation_panels,
                    **self.get_panels_dict(split_item.panel_2),
                }
            else:
                visualisation_panels[split_item.panel_2.panel_name] = split_item.panel_2

        return visualisation_panels

    @pn.io.hold()
    def reset_interface(
        self,
    ):
        """Rebuilds the interface based on up-to-date SplitItem"""

        #   We hide the history of objects in self.main_frame and adds a new one
        #   This practice prevents the garbage collector to delete objects that are still to be used
        self.main_frame.objects = [self.main_frame.objects[0], self._build_frames()]

        self.set_to_frame(self.current_frame)

    @pn.io.hold()
    def register_panel(self, panel: VisualizationPanel):
        """Registers a panel in the layout, see :meth:`GenericLayout.register_panel`. The buttons of its name line are linked.

        Parameters
        ----------
        panel : VisualizationPanel
            Panel to register
        """
        super().register_panel(panel)

        for name, action in (
            ("split_right", lambda name: self.split(name, SplitDirection.VERTICAL)),
            ("split_below", lambda name: self.split(name, SplitDirection.HORIZONTAL)),
            ("enlarge", self.enlarge),
            ("close", self.close_panel),
        ):
            panel.view_buttons[name].on_click(lambda _, action=action: action(panel.panel_name))

        if isinstance(panel, EmptyPanel):
            panel.provide_choice_callback(
                lambda panel, slave, kind: self.set_slave(panel.panel_name, slave, kind),
                lambda panel: self.layout_extension.refresh(),
            )

    @pn.io.hold()
    def refresh(self):
        """Updates the names, buttons and outlines, the Layout tool and the empty frames after a change in the panels"""
        several = len(self.visualisation_panels) > 1
        enlarged = self.enlarged_frame is not None
        slaves = self.slave_names()
        for name, panel in self.visualisation_panels.items():
            visible = [] if enlarged else ["split_right", "split_below"]
            if several:
                visible.append("enlarge")
                if not enlarged and name not in self.fixed_panels:
                    visible.append("close")
            panel.update_view_buttons(visible, name == self.current_frame, enlarged)
            if isinstance(panel, EmptyPanel):
                panel.set_slaves(slaves)
        super().refresh()

    @pn.io.hold()
    def split(self, panel_name: str, direction: SplitDirection = SplitDirection.VERTICAL) -> str:
        """Cuts a frame in two, the new frame is empty and selected.

        Parameters
        ----------
        panel_name : str
            Panel to split
        direction : SplitDirection
            VERTICAL to add the frame on the right, HORIZONTAL to add it below

        Returns
        -------
        str
            Name of the new frame
        """
        panel = self.get_panel(panel_name)
        self.store_sizes()

        index = len(self.visualisation_panels) + 1
        while f"View {index}" in self.visualisation_panels:
            index += 1
        new_panel = EmptyPanel(f"View {index}")

        self.visualisation_panels[new_panel.panel_name] = new_panel
        self.split_item = self.replace_in_split_item(
            panel, SplitItem(panel, new_panel, direction), self.split_item
        )
        self.register_panel(new_panel)
        self.current_frame = new_panel.panel_name
        self.enlarged_frame = None
        self.reset_interface()
        return new_panel.panel_name

    @pn.io.hold()
    def enlarge(self, panel_name: str):
        """Displays only one frame, or displays them all again if one is already enlarged.

        Parameters
        ----------
        panel_name : str
            Panel to enlarge
        """
        self.get_panel(panel_name)
        self.store_sizes()
        self.enlarged_frame = panel_name if self.enlarged_frame is None else None
        self.current_frame = panel_name
        self.reset_interface()

    @pn.io.hold()
    def close_panel(self, panel_name: str):
        """Removes a frame, its neighbour takes its place. The slave remains available in the layout.

        Parameters
        ----------
        panel_name : str
            Panel to close

        Raises
        ------
        ValueError
            The panel is the last one, or is used by a coupling
        """
        panel = self.get_panel(panel_name)
        if len(self.visualisation_panels) < 2:
            raise ValueError("The last panel of a layout can not be closed.")
        self._check_not_fixed(panel_name)
        self.store_sizes()
        self.add_slave(panel.slave)

        parent, index = self.current_split_item(panel_name, self.split_item)
        neighbour = parent.panel_2 if index == 1 else parent.panel_1
        self.split_item = self._replace_split(parent, neighbour, self.split_item)

        self.visualisation_panels.pop(panel_name)
        if self.current_frame == panel_name:
            self.current_frame = next(iter(self.get_panels_dict(neighbour)))
        self.enlarged_frame = None
        self.unregister_panel(panel_name)
        self.panels_to_recompute = [n for n in self.panels_to_recompute if n != panel_name]
        self.reset_interface()

    def _replace_split(self, old: SplitItem, new, item):
        """Returns ``item`` with its split ``old`` replaced by ``new``"""
        if item is old:
            return new
        if isinstance(item, SplitItem):
            item.panel_1 = self._replace_split(old, new, item.panel_1)
            item.panel_2 = self._replace_split(old, new, item.panel_2)
        return item

    def _check_not_fixed(self, panel_name: str):
        """Raises a ValueError if a panel is used by a coupling"""
        if panel_name in self.fixed_panels:
            raise ValueError(f"Panel {panel_name} is used by the coupling, it can not be changed.")

    @pn.io.hold()
    def set_slave(
        self, panel_name: str, slave: Optional[ComputeSlave], kind: Optional[str] = None
    ) -> VisualizationPanel:
        """Changes what a frame displays. The former slave remains available in the layout.

        Parameters
        ----------
        panel_name : str
            Frame to change
        slave : Optional[ComputeSlave]
            Slave to display, None to empty the frame
        kind : Optional[str]
            Panel type, key of :data:`scivianna.panel.panel_kinds.PANEL_KINDS`. By default, the
            current type if the slave supports it, otherwise the first type it supports.

        Returns
        -------
        VisualizationPanel
            New panel

        Raises
        ------
        ValueError
            The slave does not support this type of panel, or the slave is fed by a coupling and
            can not be replaced
        """
        old_panel = self.get_panel(panel_name)
        # The coupling needs the name and the slave, the panel type can change
        if slave is None or slave is not old_panel.slave:
            self._check_not_fixed(panel_name)

        if slave is None:
            new_panel = EmptyPanel(panel_name)
        else:
            old_kind = get_panel_kind(old_panel)
            available = get_panel_kinds(slave)
            if not available:
                raise ValueError(f"{slave.code_interface.__name__} has no panel type.")
            if kind is None:
                kind = old_kind if old_kind in available else available[0]

            new_panel = make_panel(
                slave, kind, panel_name, getattr(old_panel, "displayed_field", None)
            )
            if {kind, old_kind} <= {"2D", "3D"}:
                new_panel.set_coordinates(u=old_panel.u, v=old_panel.v, origin=old_panel.origin)

        # A new view follows the others, a filled one keeps its links
        new_panel.update_event = (
            UpdateEvent.CLIC if isinstance(old_panel, EmptyPanel) else old_panel.update_event
        )
        new_panel.sync_field = old_panel.sync_field
        new_panel.panel_coupling_extension = getattr(self, "time_widget", None)

        self.store_sizes()
        self.add_slave(old_panel.slave)
        self.add_slave(slave)

        active_tool = self.gui.active_extension
        self.unregister_panel(panel_name)
        self.visualisation_panels[panel_name] = new_panel
        self.split_item = self.replace_in_split_item(old_panel, new_panel, self.split_item)
        self.register_panel(new_panel)
        # The same tool of the new panel replaces the removed one, see change_current_frame
        self.gui.active_extension = active_tool
        self.reset_interface()

        if new_panel.panel_coupling_extension is not None and slave is not None:
            # It was computed before knowing the displayed time
            new_panel.recompute()
        return new_panel

    @pn.io.hold()
    def duplicate(self, horizontal: bool):
        """Split the panel, the new panel is a copy of the first, all panels are duplicated.

        Parameters
        ----------
        horizontal : bool
            Whether the cut should be horizontal or vertical
        """
        current_frame = self.current_frame

        new_frame = self.visualisation_panels[current_frame].duplicate()
        while new_frame.panel_name in self.visualisation_panels:
            new_frame.rename(new_frame.get_new_name())

        self.visualisation_panels[new_frame.panel_name] = new_frame
        self.register_panel(new_frame)

        self.store_sizes()
        parent_split, split_index = self.current_split_item(current_frame, self.split_item)

        if horizontal:
            split_item = SplitItem(
                self.visualisation_panels[current_frame],
                self.visualisation_panels[new_frame.panel_name],
                SplitDirection.HORIZONTAL,
            )

        else:
            split_item = SplitItem(
                self.visualisation_panels[current_frame],
                self.visualisation_panels[new_frame.panel_name],
                SplitDirection.VERTICAL,
            )

        if split_index is None:
            # Index is None if there is only one visualizationpanel in self.main_frame
            self.split_item = split_item
        elif split_index == 1:
            parent_split.panel_1 = split_item
        elif split_index == 2:
            parent_split.panel_2 = split_item
        else:
            raise ValueError(f"Unexpected split index {split_index}")

        self.reset_interface()

    #
    #   Save/Restore functionality
    #   These methods now delegate to scivianna.utils.serialization module
    #
    def save_to_zip(self, file_path: Union[str, Path], include_files: bool = True):
        """Saves the layout configuration and slave data to a zip file.

        The zip file contains:
        - layout.json: JSON file describing the layout structure, current frame,
          and for each slave: panel name, slave info, and associated interface name
        - data/: Folder containing serialized data for each slave

        Parameters
        ----------
        file_path : Union[str, Path]
            Path to the zip file to create
        include_files : bool = True
            If True, includes loaded files in the slave serialization

        Returns
        -------
        Path
            Path to the created zip file
        """
        return save_layout_to_zip(self, file_path, include_files)

    @classmethod
    def restore_from_zip(
        cls,
        file_path: Union[str, Path],
        include_files: bool = True
    ) -> "SplitLayout":
        """Restores a SplitLayout from a zip file.

        Parameters
        ----------
        file_path : Union[str, Path]
            Path to the zip file to restore from
        include_files : bool = True
            If True, includes loaded files in the slave deserialization

        Returns
        -------
        SplitLayout
            Restored SplitLayout instance
        """
        return load_layout_from_zip(file_path, include_files)
