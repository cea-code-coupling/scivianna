"""GUI sidebar: the rail of tool buttons shared by visualization panels and layouts."""

import html
from functools import partial
from typing import Dict, List, Optional, Tuple

import panel as pn
import panel_material_ui as pmui
import param

from scivianna import theme
from scivianna.component.sidebar_edge import SidebarEdge
from scivianna.extension.extension import Extension
from scivianna.icon import get_icon
from scivianna.theme import FONT, SETTINGS_WIDTH, colors

Tool = Tuple[pmui.IconButton, pn.Column]
"""Button of the rail and its settings"""


class GUI(param.Parameterized):
    """Sidebar of a panel or layout: a rail with one button per extension, and the settings of the active one."""

    open = param.Boolean(default=False, doc="The settings are displayed next to the rail")

    def __init__(self, extensions: List[Extension], subject: str = ""):
        """Constructor of the sidebar.

        Parameters
        ----------
        extensions : List[Extension]
            Extensions to display in the sidebar (a button and a settings column per extension)
        subject : str
            Name of the view edited by the settings
        """
        super().__init__()
        self.registered_extensions: Dict[Extension, Tool] = {}
        self.extensions = extensions
        self.buttons: List[Tool] = []
        self.active_extension: Optional[Tool] = None

        self.rail = pn.Column(
            pn.pane.HTML(get_icon("scivianna"), margin=(10, 14, 12, 14)),
            width=52,
            sizing_mode="stretch_height",
            styles={"background": colors["chrome"]},
            margin=0,
        )
        self.subject_pane = pn.pane.HTML("", margin=(12, 12, 0, 12), sizing_mode="stretch_width")
        self.settings = pn.Column(
            self.subject_pane,
            visible=False,
            width=SETTINGS_WIDTH,
            scroll="y",
            sizing_mode="stretch_height",
            margin=(theme.GAP, 0),
            styles={
                "background": colors["surface"],
                "border": f"1px solid {colors['line']}",
                "border-radius": theme.FRAME_RADIUS,
            },
        )

        self.edge = SidebarEdge(
            size=SETTINGS_WIDTH,
            default_size=SETTINGS_WIDTH,
            color=colors["accent"],
            visible=False,
            margin=0,
            sizing_mode="stretch_height",
        )
        """Right side of the settings, the user drags it to resize them"""
        self.edge.param.watch(lambda event: self.settings.param.update(width=event.new), "size")

        self.param.watch(self.update_colors, "open")

        for extension in extensions:
            self.add_extension(extension)

        self.set_subject(subject)
        if self.buttons:
            self.change_drawer(None, self.buttons[0])

    def set_subject(self, name: str):
        """Displays the name of the view edited by the settings.

        Parameters
        ----------
        name : str
            View name
        """
        self.subject_pane.visible = name != ""
        self.subject_pane.object = (
            f"<div style=\"font:500 12px {FONT};color:{colors['muted']};padding-bottom:10px;"
            f"border-bottom:1px solid {colors['line']};white-space:nowrap;overflow:hidden;"
            f"text-overflow:ellipsis\">Settings for <b style=\"color:{colors['text']};"
            f"font-weight:600\">{html.escape(name)}</b></div>"
        )

    @pn.io.hold()
    def update_colors(self, *args):
        """Updates the sidebar: when it is open, the active button is highlighted and its settings displayed."""
        self.settings.visible = self.open
        self.edge.visible = self.open
        for button, column in self.buttons:
            active = self.open and button is self.active_extension[0]
            button.sx = theme.rail_button_sx(active)
            column.visible = active

    @pn.io.hold()
    def change_drawer(self, _, extension: Tool):
        """Opens the settings and sets the active extension.

        Parameters
        ----------
        _ : Any
            Bokeh event
        extension : Tuple[pmui.IconButton, pn.Column]
            Extension to set active
        """
        self.active_extension = extension
        self.open = True
        self.update_colors()

    def press_tool(self, event, extension: Tool):
        """Function called when a button of the rail is pressed: opens its settings, or closes them if already open.

        Parameters
        ----------
        event : Any
            Bokeh event
        extension : Tuple[pmui.IconButton, pn.Column]
            Pressed extension
        """
        if self.open and extension[0] is self.active_extension[0]:
            self.open = False
        else:
            self.change_drawer(event, extension)

    def open_close_drawer(self, _):
        """Toggles the settings open or closed.

        Parameters
        ----------
        _ : Any
            Bokeh event
        """
        self.open = not self.open

    def make_panel(
        self,
    ) -> pn.Row:
        """Builds the panel viewable of the GUI

        Returns
        -------
        pn.Row
            GUI panel object
        """
        return pn.Row(
            self.rail,
            self.settings,
            self.edge,
            margin=0,
            sizing_mode="stretch_height",
            styles={"z-index": "1"},
        )

    def add_extension(self, extension: Extension):
        """Adds an Extension instance to the GUI

        Parameters
        ----------
        extension : Extension
            Extension to add to the GUI
        """
        name = extension.short_title or extension.title
        button = pmui.IconButton(
            icon=extension.icon,
            size="18px",
            description=name,
            width=36,
            height=36,
            margin=(3, 8),
        )

        header = pn.Row(
            pmui.Typography("## " + name, margin=(0, 0, 0, 10)),
            pn.layout.HSpacer(),
            sizing_mode="stretch_width",
            margin=(12, 0, 4, 0),
        )
        description = extension.description.strip().replace("**", "")
        if description:
            header.append(pn.widgets.TooltipIcon(value=description, margin=(0, 12, 0, 0)))

        column = pn.Column(header, extension.make_gui(), sizing_mode="stretch_width", margin=0)
        theme.dress(button)
        theme.dress(column)
        theme.stretch(column)

        self.registered_extensions[extension] = (button, column)
        self.register_new_extension(button, column)

    def register_new_extension(self, button: pmui.IconButton, col: pn.Column):
        """Register a button and its associated column to the GUI

        Parameters
        ----------
        button : pmui.IconButton
            Extension button
        col : pn.Column
            Extension toolbar column
        """
        tool = (button, col)

        self.buttons.append(tool)
        col.visible = False
        button.sx = theme.rail_button_sx(False)
        self.rail.append(button)
        self.settings.append(col)

        button.on_click(partial(self.press_tool, extension=tool))

    def remove_buttons(self, buttons: List[pmui.IconButton]):
        """Removes extensions from the GUI, the first remaining one becomes active if needed.

        Parameters
        ----------
        buttons : List[pmui.IconButton]
            Buttons of the extensions to remove
        """
        removed = [tool for tool in self.buttons if any(tool[0] is b for b in buttons)]
        if not removed:
            return
        self.buttons = [t for t in self.buttons if not any(t[0] is r[0] for r in removed)]
        self.rail.objects = [o for o in self.rail if not any(o is r[0] for r in removed)]
        self.settings.objects = [o for o in self.settings if not any(o is r[1] for r in removed)]

        if any(self.active_extension[0] is r[0] for r in removed):
            self.active_extension = self.buttons[0]
            self.update_colors()
