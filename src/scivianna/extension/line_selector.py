"""Extension to select the displayed line and axis scales in a Panel1D."""

from typing import TYPE_CHECKING

import panel as pn
import panel_material_ui as pmui

from scivianna.extension.extension import Extension
from scivianna.icon import get_icon
from scivianna.plotter_1d.generic_plotter import Plotter1D

if TYPE_CHECKING:
    from scivianna.panel.visualisation_panel import VisualizationPanel
    from scivianna.slave import ComputeSlave

profile_time = False


class LineSelector(Extension):
    """Extension used to select the displayed line in a Panel1D."""

    short_title = "Curves"

    def __init__(self, slave: "ComputeSlave", plotter: Plotter1D, panel: "VisualizationPanel"):
        """Constructor of the extension, saves the slave and the panel

        Parameters
        ----------
        slave : ComputeSlave
            Slave computing the displayed data
        plotter : Plotter1D
            Figure plotter
        panel : VisualizationPanel
            Panel to which the extension is attached
        """
        assert isinstance(
            plotter, Plotter1D
        ), "LineSelector extension is only compatible with Plotter1D"
        super().__init__(
            "Line selection",
            get_icon("line_axis"),
            slave,
            plotter,
            panel,
        )

        self.description = """
The color map extension lets you decide which field is being displayed on the cells, and what colorbar is used.

If a color bar is used, you can decide to center it on zero.
"""

        fields_list = self.slave.get_labels(self.panel.panel_type)
        self.field_color_selector = pmui.MultiChoice(
            label="Displayed plot", options=fields_list, value=[fields_list[0]], width=280
        )

        self.x_scale = pmui.Select(label="X scale", options=["lin", "log"], value="lin", width=280)
        self.y_scale = pmui.Select(label="Y scale", options=["lin", "log"], value="lin", width=280)

        self.field_color_selector.param.watch(self.trigger_field_change, "value")

        self.x_scale.param.watch(self.set_x_scale, "value")
        self.y_scale.param.watch(self.set_y_scale, "value")

    def set_x_scale(self, *args, **kwargs):
        """Apply the selected x-axis scale to the plotter."""
        if self._restoring:
            return
        self.plotter.set_x_scale(self.x_scale.value)

    def set_y_scale(self, *args, **kwargs):
        """Apply the selected y-axis scale to the plotter."""
        if self._restoring:
            return
        self.plotter.set_y_scale(self.y_scale.value)

    def trigger_field_change(self, *args, **kwargs):
        """Trigger a field change in the visualization panel"""
        if self._restoring:
            return
        self.panel.set_field(self.field_color_selector.value)

    def on_file_load(self, file_path: str, file_key: str):
        """Function called when the user requests a change of field on the GUI

        Parameters
        ----------
        file_path : str
            Path of the loaded file
        file_key : str
            Key associated to the loaded file
        """
        self.field_color_selector.options = list(
            set(self.field_color_selector.options + self.slave.get_labels(self.panel.panel_type))
        )

    def make_gui(
        self,
    ) -> pn.viewable.Viewable:
        """Returns a panel viewable to display in the extension tab.

        Returns
        -------
        pn.viewable.Viewable
            Viewable to display in the extension tab
        """
        return pn.Column(self.field_color_selector, self.x_scale, self.y_scale)

    def to_json(self) -> dict:
        """Returns a dictionary with the information required to rebuild the extension.

        Returns
        -------
        dict
            Information dictionary
        """
        return {
            "field": self.field_color_selector.value,
            "x_scale": self.x_scale.value,
            "y_scale": self.y_scale.value,
        }

    @classmethod
    def from_json(cls, extension: "LineSelector", info_dict: dict) -> "LineSelector":
        """Restores the extension from its information dict.

        Parameters
        ----------
        extension : LineSelector
            Extension instance to restore
        info_dict : dict
            Dictionary containing extension state information

        Returns
        -------
        LineSelector
            Restored extension
        """
        extension._restoring = True

        if info_dict.get("field") is not None:
            extension.field_color_selector.value = info_dict["field"]
        if info_dict.get("x_scale") is not None:
            extension.x_scale.value = info_dict["x_scale"]
        if info_dict.get("y_scale") is not None:
            extension.y_scale.value = info_dict["y_scale"]

        extension._restoring = False
        extension.set_x_scale()
        extension.set_y_scale()
        return extension

    def on_coupling_update(self):
        """Function called at the end of a coupling time step"""
        labels = self.slave.get_labels(self.panel.panel_type)
        if set(labels) != set(self.field_color_selector.options):
            self.field_color_selector.options = list(self.slave.get_labels(self.panel.panel_type))

    def on_field_change(self, field_name: str):
        """Function called when the user requests a displayed field change

        Parameters
        ----------
        field_name : str
            Name of the new displayed field
        """
        if isinstance(field_name, list):
            self.field_color_selector.value = field_name

    def on_scale_change(self, axis_name: str, value: str):
        """Function called When the scale is changed

        Parameters
        ----------
        axis_name : str
            Name of the axis changing its scale
        value : str
            New scale value
        """
        self._restoring = True
        if axis_name == "x":
            self.x_scale.value = value
        elif axis_name == "y":
            self.x_scale.value = value

        self._restoring = False
