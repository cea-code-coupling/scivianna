"""Extension to manage the layout: select a view, change its slave and its panel type, link the views."""

from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Optional

import panel as pn
import panel_material_ui as pmui

from scivianna import theme
from scivianna.component.server_file_browser import ServerFileBrowser
from scivianna.component.tool_widgets import (
    caption,
    choice_button,
    note,
    settings_column,
    switch,
    text_html,
    wrapped_row,
)
from scivianna.enums import UpdateEvent
from scivianna.extension.extension import Extension
from scivianna.icon import get_icon
from scivianna.logging_config import get_logger
from scivianna.plotter_2d.generic_plotter import Plotter2D
from scivianna.slave import ComputeSlave
from scivianna.theme import colors, margins

if TYPE_CHECKING:
    from scivianna.layout.generic_layout import GenericLayout
    from scivianna.panel.visualisation_panel import VisualizationPanel

logger = get_logger(__name__)

MAP_HEIGHT = 190
"""Height of the map of the window (px)"""


class NewSlaveForm:
    """Form creating a slave: the code is chosen first, then the files this code reads."""

    def __init__(
        self,
        layout: "GenericLayout",
        on_create: Callable[[ComputeSlave], None],
        on_close: Callable[[], None],
    ):
        """Form constructor.

        Parameters
        ----------
        layout : GenericLayout
            Layout receiving the slave
        on_create : Callable[[ComputeSlave], None]
            Function called with the new slave
        on_close : Callable[[], None]
            Function called when the form is cancelled
        """
        self.layout = layout
        self.on_create = on_create
        self.on_close = on_close
        self.slave: ComputeSlave = None
        self.files: Dict[str, str] = {}
        self.required_file: str = None

        self.code_select = pmui.Select(
            label="Code",
            options={"Choose a code": None, **layout.interface_names()},
            value=None,
            sizing_mode="stretch_width",
            margin=(6, 0),
        )
        self.file_column = pn.Column(margin=0, sizing_mode="stretch_width")
        self.message = pn.pane.HTML("", margin=(2, 0), sizing_mode="stretch_width")
        self.create_button = choice_button("Create", disabled=True)
        self.cancel_button = choice_button("Cancel")

        self.code_select.param.watch(self.change_code, "value")
        self.create_button.on_click(self.create)
        self.cancel_button.on_click(self.cancel)

        self.view = theme.dress(
            pn.Column(
                self.code_select,
                self.file_column,
                self.message,
                pn.Row(self.create_button, self.cancel_button, margin=(8, 0), styles={"gap": "6px"}),
                margin=margins(2, 2),
                sizing_mode="stretch_width",
            )
        )

    def _show_error(self, message: str):
        """Displays an error under the files, or hides it if empty"""
        self.message.object = text_html(message, color="error") if message else ""

    def _terminate(self):
        """Stops the slave of a form which was not completed"""
        if self.slave is not None:
            self.slave.terminate()
            self.slave = None

    def cancel(self, *args):
        """Closes the form without creating the slave"""
        self._terminate()
        self.on_close()

    @pn.io.hold()
    def change_code(self, event):
        """Displays the files read by the selected code

        Parameters
        ----------
        event : Any
            Change event of the code selector
        """
        self._terminate()
        self.files = {}
        self.required_file = None
        self.file_column.objects = []
        self.create_button.disabled = True
        self._show_error("")
        if event.new is None:
            return

        try:
            self.slave = ComputeSlave(event.new)
            file_inputs = self.slave.get_file_input_list() or []
        except Exception as error:
            logger.error("Slave creation failed: %s", error)
            self._terminate()
            self._show_error(f"This code can't be started. {error}")
            return

        folder = next(
            (
                Path(str(path)).parent
                for slave in self.layout.slaves
                for path, _ in slave.file_read
                if Path(str(path)).is_file()
            ),
            Path.home(),
        )
        for label, description in file_inputs:
            browser = ServerFileBrowser(folder_path=folder, name=str(label))
            theme.stretch(browser.select)
            browser.select.param.update(label=description.rstrip("."), margin=(8, 0, 2, 0))
            browser.param.watch(
                lambda change, label=label: self.set_file(label, change.new), "selected_file"
            )
            theme.dress(browser.select)
            self.file_column.append(browser)

        if file_inputs:
            self.required_file = file_inputs[0][0]
        else:
            self.file_column.append(note("This code reads no file."))
            self.create_button.disabled = False

    def set_file(self, label: str, path: str):
        """Stores a file to read, the slave can be created once the first file of the code is given

        Parameters
        ----------
        label : str
            File label, among the ones requested by the code
        path : str
            File path
        """
        self.files[label] = path
        self._show_error("")
        self.create_button.disabled = not self.files.get(self.required_file)

    def create(self, *args):
        """Reads the files and gives the slave to the layout"""
        try:
            for label, path in self.files.items():
                if path:
                    self.slave.read_file(path, label)
        except Exception as error:
            logger.error("File reading failed: %s", error)
            # The slave may be in any state after the error, another one is started
            code_interface = self.slave.code_interface
            self._terminate()
            self.slave = ComputeSlave(code_interface)
            self._show_error(f"This file can't be read. {error}")
            return

        slave, self.slave = self.slave, None
        self.on_create(slave)


class LayoutExtension(Extension):
    """Extension to manage the layout: select a view, change its slave and its panel type, link the views."""

    short_title = "Layout"

    def __init__(
        self,
        layout: "GenericLayout",
        slave: ComputeSlave,
        plotter: Plotter2D,
        panel: "VisualizationPanel",
    ):
        """Constructor of the extension, saves the slave and the panel

        Parameters
        ----------
        layout : GenericLayout
            Extension associated layout
        slave : ComputeSlave
            Slave computing the displayed data
        plotter : Plotter2D
            Figure plotter
        panel : VisualizationPanel
            Panel to which the extension is attached
        """
        super().__init__(
            "Interface layout",
            get_icon("dashboard"),
            slave,
            plotter,
            panel,
        )

        self.layout = layout
        self._refreshing = False
        """The widgets are being updated from the layout, their callbacks are ignored"""

        # The slave of a frame can only be changed in a layout having split frames
        self.can_edit_frames = hasattr(layout, "split_item")

        self.description = """
Click on a view, here or on its name above the plot, to select it: the tools apply to the selected view.
"""
        if self.can_edit_frames:
            self.description += """
The buttons next to the name of a view split it, enlarge it or close it.
A slave is a running code with its files, several views can display the same one.
"""

        self.map = pn.Column(margin=margins(2, 2), sizing_mode="stretch_width")
        """Map of the window, or list of the views"""
        self.keep_names_switch = switch("Keep names when settings close")
        self.name_input = pmui.TextInput(
            label="Name", sizing_mode="stretch_width", margin=margins(12, 4)
        )

        self.fixed_note = note("This view is fed by the coupling: its name and slave are fixed.")

        self.slave_select = pmui.Select(
            label="Slave", options=[], sizing_mode="stretch_width", margin=margins(8, 4)
        )
        self.new_slave_button = choice_button("+ New slave")
        self.remove_slave_button = choice_button("Remove slave", visible=False)
        self.new_slave_column = pn.Column(margin=0, visible=False)
        self.new_slave_form: Optional[NewSlaveForm] = None
        """Opened form creating a slave"""
        self.kind_caption = caption("Panel type", 4)
        self.kind_row = wrapped_row(margin=margins(2, 2), sizing_mode="stretch_width")

        self.click_switch = switch("Move to the point clicked")
        self.axes_switch = switch("Turn with the other views")
        self.field_switch = switch("Show the same field")

        self.keep_names_switch.param.watch(self.change_keep_names, "value")
        self.name_input.param.watch(self.change_name, "value")
        self.slave_select.param.watch(self.change_slave, "value")
        self.new_slave_button.on_click(self.open_new_slave)
        self.remove_slave_button.on_click(self.remove_slave)
        for widget in (self.click_switch, self.axes_switch, self.field_switch):
            widget.param.watch(self.change_links, "value")

        self.layout_param_card = pn.Column(sizing_mode="stretch_width", margin=0)
        """Widgets added by the layout"""

    def add_widget(self, widget: pn.widgets.Widget):
        """Append a widget to the layout parameter card in the sidebar."""
        self.layout_param_card.append(theme.dress(widget))

    def make_gui(
        self,
    ) -> pn.viewable.Viewable:
        """Returns a panel viewable to display in the extension tab.

        Returns
        -------
        pn.viewable.Viewable
            Viewable to display in the extension tab
        """
        slave_widgets = []
        if self.can_edit_frames:
            slave_widgets = [
                self.slave_select,
                pn.Row(
                    self.new_slave_button,
                    self.remove_slave_button,
                    margin=margins(2, 6),
                    styles={"gap": "6px"},
                ),
                self.new_slave_column,
                self.kind_caption,
                self.kind_row,
            ]
        return settings_column(
            caption("Views", 4),
            self.map,
            self.keep_names_switch,
            self.layout_param_card,
            caption("Selected view", 12),
            self.name_input,
            self.fixed_note,
            *slave_widgets,
            caption("Linked to the other views", 10),
            self.click_switch,
            self.axes_switch,
            self.field_switch,
        )

    @property
    def current_panel(self) -> "VisualizationPanel":
        """Selected view"""
        return self.layout.visualisation_panels[self.layout.current_frame]

    #
    #   Update from the layout
    #
    @pn.io.hold()
    def refresh(self):
        """Updates the widgets after a change in the layout"""
        panel = self.current_panel
        fixed = panel.panel_name in self.layout.fixed_panels
        events = self._update_events(panel)

        self._refreshing = True
        try:
            self.map.objects = [self._make_map()]
            self.keep_names_switch.value = self.layout.keep_names
            self.name_input.param.update(value=panel.panel_name, disabled=fixed)
            self.fixed_note.visible = fixed
            self.click_switch.value = UpdateEvent.CLIC in events
            self.axes_switch.value = UpdateEvent.AXES_CHANGE in events
            self.field_switch.value = panel.sync_field
            # The links of an empty frame are set once it is filled
            for widget in (self.click_switch, self.axes_switch, self.field_switch):
                widget.disabled = panel.slave is None

            if self.can_edit_frames:
                slave = self._displayed_slave()
                self.slave_select.param.update(
                    options={"None": None, **self.layout.slave_names()},
                    value=slave,
                    disabled=fixed,
                )
                self.remove_slave_button.visible = slave is not None and not (
                    self.layout.is_displayed(slave)
                )
                self._refresh_kinds(slave)
        finally:
            self._refreshing = False

    def _displayed_slave(self) -> ComputeSlave:
        """Returns the slave of the selected view, or the one chosen in an empty frame"""
        panel = self.current_panel
        return panel.slave if panel.slave is not None else getattr(panel, "chosen_slave", None)

    def _refresh_kinds(self, slave: ComputeSlave):
        """Displays the panel types supported by a slave"""
        from scivianna.panel.panel_kinds import get_panel_kind, get_panel_kinds

        self.kind_caption.visible = self.kind_row.visible = slave is not None
        if slave is None:
            return
        current = get_panel_kind(self.current_panel)
        buttons = []
        for kind in get_panel_kinds(slave):
            button = choice_button(kind, kind == current)
            if kind != current:
                button.on_click(lambda _, kind=kind: self._set_slave(slave, kind))
            buttons.append(button)
        self.kind_row.objects = buttons

    @staticmethod
    def _update_events(panel: "VisualizationPanel") -> List[UpdateEvent]:
        """Returns the update events of a panel as a list"""
        events = panel.update_event
        return list(events) if isinstance(events, list) else [events]

    def _make_map(self) -> pn.viewable.Viewable:
        """Draws the views as they are arranged in the window, or lists them"""
        if self.can_edit_frames:
            return self._map_item(self.layout.split_item, MAP_HEIGHT)
        return pn.Column(
            *[
                self._tile(panel, 34)
                for panel in self.layout.visualisation_panels.values()
            ],
            margin=0,
            styles={"gap": "5px"},
        )

    def _map_item(self, item, height: float) -> pn.viewable.Viewable:
        """Draws a split or a view in the given height"""
        from scivianna.layout.split import SplitDirection, SplitItem

        if not isinstance(item, SplitItem):
            return self._tile(item, height)

        gap = 5
        factor = min(max(item.factor, 0.25), 0.75)
        if item.direction == SplitDirection.VERTICAL:
            views = [self._map_item(view, height) for view in (item.panel_1, item.panel_2)]
            for view, part in zip(views, (factor, 1 - factor)):
                view.styles = {**view.styles, "flex": f"{part} 1 0", "min-width": "0"}
            box = pn.Row
        else:
            size = height - gap
            views = [
                self._map_item(item.panel_1, size * factor),
                self._map_item(item.panel_2, size * (1 - factor)),
            ]
            box = pn.Column
        return box(*views, margin=0, sizing_mode="stretch_width", styles={"gap": f"{gap}px"})

    def _tile(self, panel: "VisualizationPanel", height: float) -> pmui.Button:
        """Returns the button representing a view"""
        selected = panel.panel_name == self.layout.current_frame
        button = choice_button(
            panel.panel_name, selected, sizing_mode="stretch_width", height=int(height)
        )
        button.sx = {
            **button.sx,
            "width": "100%",
            "height": "100%",
            "minHeight": 0,
            "padding": "4px",
            "fontSize": 12,
            "lineHeight": 1.25,
            "justifyContent": "center",
            "textAlign": "center",
            "overflow": "hidden",
            "color": colors["text" if selected else "muted"],
        }
        button.on_click(lambda _: self.layout.select_panel(panel.panel_name))
        return button

    #
    #   Actions of the user
    #
    def change_keep_names(self, event):
        """Keeps or hides the names of the views when the settings are closed"""
        if not self._refreshing:
            self.layout.keep_names = event.new
            self.layout.toggle_outlines()

    def change_name(self, event):
        """Renames the selected view. A name already used is refused."""
        if self._refreshing or event.new == self.layout.current_frame:
            return
        try:
            self.layout.rename_panel(self.layout.current_frame, event.new)
        except ValueError as error:
            self._notify(str(error))
            self.refresh()

    def change_links(self, *args):
        """Links the selected view to the others, the events without a switch are kept"""
        if self._refreshing:
            return
        panel = self.current_panel
        edited = (UpdateEvent.CLIC, UpdateEvent.AXES_CHANGE, UpdateEvent.RECOMPUTE)
        events = [e for e in self._update_events(panel) if e not in edited]
        if self.click_switch.value:
            events.append(UpdateEvent.CLIC)
        if self.axes_switch.value:
            events.append(UpdateEvent.AXES_CHANGE)
        panel.update_event = events or UpdateEvent.RECOMPUTE
        panel.sync_field = self.field_switch.value

    def change_slave(self, event):
        """Displays another slave in the selected view. In an empty frame, the panel type remains to be chosen."""
        if self._refreshing or event.new is self._displayed_slave():
            return
        panel = self.current_panel
        if panel.slave is None:
            panel.choose_slave(event.new)
        else:
            self._set_slave(event.new)

    def _set_slave(self, slave: ComputeSlave, kind: str = None):
        """Changes the slave and the panel type of the selected view, the view is unchanged if it fails"""
        try:
            self.layout.set_slave(self.layout.current_frame, slave, kind)
        except Exception as error:
            logger.exception("Slave change failed")
            self._notify(f"This slave can't be displayed. {error}")
            self.refresh()

    def _notify(self, message: str):
        """Displays an error message in the page"""
        logger.warning(message)
        if pn.state.notifications is not None:
            pn.state.notifications.error(message, duration=5000)

    def remove_slave(self, *args):
        """Stops the slave chosen in an empty frame, if no view displays it"""
        slave = self._displayed_slave()
        if slave is not None and not self.layout.is_displayed(slave):
            self.layout.remove_slave(slave)

    def open_new_slave(self, *args):
        """Displays the form creating a slave"""
        if self.new_slave_form is not None:
            self.new_slave_form.cancel()
        self.new_slave_form = NewSlaveForm(self.layout, self.use_new_slave, self.close_new_slave)
        self.new_slave_column.param.update(objects=[self.new_slave_form.view], visible=True)
        self.new_slave_button.visible = False

    def close_new_slave(self):
        """Hides the form creating a slave"""
        self.new_slave_form = None
        self.new_slave_column.param.update(objects=[], visible=False)
        self.new_slave_button.visible = True

    @pn.io.hold()
    def use_new_slave(self, slave: ComputeSlave):
        """Displays a new slave in the selected view

        Parameters
        ----------
        slave : ComputeSlave
            Slave created by the form
        """
        self.close_new_slave()
        self.layout.add_slave(slave)
        panel = self.current_panel
        if panel.slave is None:
            panel.set_slaves(self.layout.slave_names())
            panel.choose_slave(slave)
        elif panel.panel_name not in self.layout.fixed_panels:
            self._set_slave(slave)
        self.layout.refresh()
