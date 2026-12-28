"""Empty frame of a layout, in which the user chooses the slave and the type of panel to display."""

from typing import Callable, Dict, List, Optional, Tuple

import panel as pn

from scivianna.component.tool_widgets import choice_button, text, wrapped_row
from scivianna.enums import UpdateEvent
from scivianna.panel.gui import GUI
from scivianna.panel.panel_kinds import get_panel_kinds
from scivianna.panel.visualisation_panel import VisualizationPanel
from scivianna.slave import ComputeSlave


class EmptyPanel(VisualizationPanel):
    """Frame without any plot. It lists the available slaves, then the panel types supported by
    the selected one."""

    chosen_slave: Optional[ComputeSlave]
    """Slave selected in the frame, displayed once the panel type is chosen"""

    def __init__(self, name: str = ""):
        """Empty frame constructor

        Parameters
        ----------
        name : str
            Name of the panel.
        """
        pn.viewable.Viewer.__init__(self)

        self.panel_name = name
        self.copy_index = 1
        self.slave = None
        self.plotter = None
        self.current_data = None
        self.panel_coupling_extension = None
        self.extensions = []
        self.extension_classes = []
        self.update_event = UpdateEvent.RECOMPUTE
        self.sync_field = False
        self.marked_to_recompute = False

        self.chosen_slave = None
        self._slaves: Dict[str, ComputeSlave] = {}
        self._choice_callback: Callable = None
        self._slave_callback: Callable = None

        self.gui = GUI([])
        self.gui_panel = self.gui.make_panel()

        self._body = pn.Column(
            margin=0,
            sizing_mode="stretch_width",
            max_width=300,
            styles={"gap": "6px", "align-self": "center"},
        )
        self._make_frame(
            pn.Column(
                self._body,
                sizing_mode="stretch_both",
                scroll="y",
                margin=0,
                styles={"padding": "24px 12px"},
            )
        )
        self._fill()

    def provide_choice_callback(
        self,
        choice_callback: Callable[["EmptyPanel", ComputeSlave, str], None],
        slave_callback: Callable[["EmptyPanel"], None],
    ):
        """Stores the functions called when the user makes a choice in the frame.

        Parameters
        ----------
        choice_callback : Callable
            Called with this panel, the slave and the panel type once both are chosen
        slave_callback : Callable
            Called with this panel when a slave is selected
        """
        self._choice_callback = choice_callback
        self._slave_callback = slave_callback

    def set_slaves(self, slaves: Dict[str, ComputeSlave]):
        """Updates the list of available slaves.

        Parameters
        ----------
        slaves : Dict[str, ComputeSlave]
            Slaves and their displayed name
        """
        if not any(self.chosen_slave is slave for slave in slaves.values()):
            self.chosen_slave = None
        self._slaves = dict(slaves)
        self._fill()

    def choose_slave(self, slave: Optional[ComputeSlave]):
        """Selects a slave, the panel type remains to be chosen.

        Parameters
        ----------
        slave : Optional[ComputeSlave]
            Slave to select, None to unselect
        """
        self.chosen_slave = slave
        self._fill()
        if self._slave_callback is not None:
            self._slave_callback(self)

    def _fill(self):
        """Displays the choices"""
        content = [
            text(
                "1. Slave" if self._slaves else "No slave yet. Create one in the Layout tool.",
                size=13,
                weight=550,
                margin=(0, 0, 2, 0),
            )
        ]
        for name, slave in self._slaves.items():
            button = choice_button(
                name, slave is self.chosen_slave, sizing_mode="stretch_width"
            )
            button.on_click(lambda _, slave=slave: self.choose_slave(slave))
            content.append(button)

        if self.chosen_slave is not None:
            kinds = []
            for kind in get_panel_kinds(self.chosen_slave):
                button = choice_button(kind)
                button.on_click(
                    lambda _, kind=kind: self._choice_callback(self, self.chosen_slave, kind)
                )
                kinds.append(button)
            content.append(text("2. Panel type", size=13, weight=550, margin=(14, 0, 2, 0)))
            content.append(wrapped_row(*kinds))

        self._body.objects = content

    def field_label(self) -> str:
        """Returns the text displayed next to the panel name"""
        return "empty"

    #
    #   An empty frame has nothing to compute
    #
    def recompute(self, *args, **kwargs):
        """Nothing to recompute."""

    def recompute_at(self, position: Tuple[float, float, float], cell_id):
        """Nothing to recompute."""

    def set_field(self, field_name: str):
        """No field to display."""

    def set_colormap(self, colormap: str):
        """No color map to change."""

    def set_coordinates(self, *args, **kwargs):
        """No coordinates to change."""

    def provide_on_mouse_move_callback(self, callback: Callable):
        """No plot to follow."""

    def provide_on_clic_callback(self, callback: Callable):
        """No plot to follow."""

    def duplicate(self, keep_name: bool = False) -> "EmptyPanel":
        """Returns another empty frame."""
        panel = EmptyPanel(self.panel_name if keep_name else self.get_new_name())
        panel.chosen_slave = self.chosen_slave
        return panel

    def to_json(self) -> Dict:
        """Returns the information required to rebuild the frame."""
        return {"name": self.panel_name}
