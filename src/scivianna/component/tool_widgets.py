"""Building blocks of the tool settings: captions, notes, segmented choices, rows of fields."""

import html
from typing import Any, List

import panel as pn
import panel_material_ui as pmui

from scivianna import theme
from scivianna.theme import FONT, TOOL_WIDTH, colors, margins

BARE_INPUT = {
    "& .MuiInputAdornment-root": {"display": "none"},
    "& .MuiInputBase-root": {"padding": "0!important"},
    "& input": {"paddingLeft": "11px!important", "paddingRight": "6px!important"},
}
"""Style of a narrow number field: without the - and + buttons, which would hide the number"""


def text(
    content: str, color: str = "muted", size: int = 12, weight: int = 400, **params
) -> pn.pane.HTML:
    """Returns a line of text. The content is escaped.

    Parameters
    ----------
    content : str
        Text to display
    color : str
        Name of a color of the theme
    size : int
        Font size (px)
    weight : int
        Font weight
    **params
        Parameters of the pn.pane.HTML

    Returns
    -------
    pn.pane.HTML
        Text pane
    """
    return pn.pane.HTML(text_html(content, color, size, weight), **params)


def text_html(content: str, color: str = "muted", size: int = 12, weight: int = 400) -> str:
    """Returns the HTML code of a line of text, see :func:`text`."""
    return (
        f"<div style=\"font:{weight} {size}px/1.45 {FONT};color:{colors[color]};"
        f"overflow-wrap:anywhere\">{html.escape(content)}</div>"
    )


def caption(content: str, top: int = 10) -> pn.pane.HTML:
    """Returns the title of a group of widgets.

    Parameters
    ----------
    content : str
        Title
    top : int
        Space above the title (px)

    Returns
    -------
    pn.pane.HTML
        Title pane
    """
    return text(content, weight=550, margin=margins(top, 2))


def note(content: str) -> pn.pane.HTML:
    """Returns a short explanation, displayed under a widget.

    Parameters
    ----------
    content : str
        Text to display

    Returns
    -------
    pn.pane.HTML
        Text pane
    """
    return text(content, margin=margins(2, 4), width=TOOL_WIDTH)


def segmented(options: List[str], value: str) -> pmui.RadioButtonGroup:
    """Returns a choice between a few options, displayed side by side.

    Parameters
    ----------
    options : List[str]
        Available options
    value : str
        Selected option

    Returns
    -------
    pmui.RadioButtonGroup
        Choice widget
    """
    widget = pmui.RadioButtonGroup(
        options=options, value=value, width=TOOL_WIDTH, margin=margins(2, 2), color="default"
    )
    widget.sx = {
        "width": "100%",
        "backgroundColor": colors["track"],
        "borderRadius": "8px",
        "padding": "2px",
        "gap": "2px",
        "border": 0,
        "& .MuiToggleButton-root": {
            "flex": 1,
            "border": "0!important",
            "borderRadius": "6px!important",
            "margin": "0!important",
            "padding": "5px 6px",
            "textTransform": "none",
            "fontSize": 13,
            "fontWeight": 500,
            "letterSpacing": 0,
            "color": colors["muted"],
            "backgroundColor": "transparent",
        },
    }
    widget.stylesheets = [
        f"""
button.MuiToggleButton-root {{white-space: nowrap}}
button.MuiToggleButton-root.Mui-selected[aria-pressed='true'] {{
    background: {colors['selected']} !important;
    color: {colors['text']} !important;
    box-shadow: 0 1px 2px rgba(0,0,0,.18) !important;
}}
"""
    ]
    return widget


def choice_button(label: str, selected: bool = False, **params) -> pmui.Button:
    """Returns a button proposing one option of a list.

    Parameters
    ----------
    label : str
        Option name
    selected : bool
        The option is the current one
    **params
        Parameters of the pmui.Button

    Returns
    -------
    pmui.Button
        Option button
    """
    return pmui.Button(
        label=label,
        variant="text",
        theme_config=theme.material_theme(),
        sx={
            "minWidth": 0,
            "padding": "6px 11px",
            "fontSize": 13,
            "lineHeight": 1.3,
            "textTransform": "none",
            "justifyContent": "flex-start",
            "textAlign": "left",
            "overflowWrap": "anywhere",
            "fontWeight": 550 if selected else 450,
            "color": colors["text"],
            "backgroundColor": colors["field"],
            "borderRadius": theme.RADIUS,
            "border": f"1.5px solid {colors['accent'] if selected else colors['line']}",
            "&:hover": {"backgroundColor": colors["line"]},
            "&.Mui-disabled": {"color": colors["muted"], "opacity": 0.6},
        },
        **{"margin": 0, **params},
    )


def action_button(label: str, **params) -> pmui.Button:
    """Returns an outlined button starting an action.

    Parameters
    ----------
    label : str
        Button text
    **params
        Parameters of the pmui.Button

    Returns
    -------
    pmui.Button
        Action button
    """
    return pmui.Button(label=label, variant="outlined", **{"margin": margins(), **params})


def compact(widget: Any, label: str, columns: int = 2) -> Any:
    """Resizes a number field so several fit side by side in a :func:`fields_row`.

    Parameters
    ----------
    widget : Any
        Number field to edit
    label : str
        New label of the field
    columns : int
        Number of fields in the row

    Returns
    -------
    Any
        The given widget
    """
    width = (TOOL_WIDTH - 10 * (columns - 1)) // columns
    widget.param.update(label=label, width=width, margin=0, sx=BARE_INPUT)
    return widget


def fields_row(*widgets) -> pn.Row:
    """Displays widgets side by side.

    Returns
    -------
    pn.Row
        Row of widgets
    """
    return pn.Row(*widgets, margin=margins(), styles={"gap": "10px"})


def wrapped_row(*widgets, **params) -> pn.Row:
    """Displays buttons side by side, on several lines if needed.

    Returns
    -------
    pn.Row
        Row of widgets
    """
    return pn.Row(*widgets, styles={"gap": "6px", "flex-wrap": "wrap"}, **{"margin": 0, **params})


def switch(label: str, value: bool = False) -> pmui.Switch:
    """Returns an on/off option.

    Parameters
    ----------
    label : str
        Option name
    value : bool
        Initial value

    Returns
    -------
    pmui.Switch
        Switch widget
    """
    return pmui.Switch(label=label, value=value, margin=margins(2, 2), width=TOOL_WIDTH)


def settings_column(*widgets) -> pn.Column:
    """Displays the widgets of a tool on top of each other.

    Returns
    -------
    pn.Column
        Column of widgets
    """
    return pn.Column(*widgets, width=300, margin=(0, 0, 12, 0))
