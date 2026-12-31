"""Colors and widget styles shared by the whole scivianna interface.

The interface is light by default. The dark version is selected before building the panels,
either with the environment variable ``SCIVIANNA_THEME=dark`` or in python:

>>> from scivianna import theme
>>> theme.set_theme("dark")
"""

import os
import sys
from typing import Any, Dict, Tuple

import panel as pn
import panel_material_ui as pmui
from bokeh.models import ColorBar
from bokeh.plotting import figure as Figure
from panel_material_ui.base import MaterialComponent

from scivianna.logging_config import get_logger

logger = get_logger(__name__)

FONT = "Inter, 'Segoe UI', system-ui, sans-serif"
"""Fonts of the interface, the first one available on the computer is used"""
SETTINGS_WIDTH = 300
"""Width of the settings of a tool until the user resizes them (px)"""
RADIUS = "6px"
"""Corner radius of the widgets"""
FRAME_RADIUS = "8px"
"""Corner radius of the frames"""
FIGURE_FONT_SIZE = "12px"
"""Font size in the plots. Not 11px: Panel replaces the values equal to the Bokeh default when a
plot is rebuilt"""
GAP = 8
"""Space between the frames (px)"""

THEMES: Dict[str, Dict[str, str]] = {
    "light": {
        "chrome": "#efefef",
        "surface": "#ffffff",
        "line": "#e2e2e2",
        "border": "#cfcfcf",
        "text": "#1c1c1c",
        "muted": "#666666",
        "accent": "#2f5bd0",
        "on_accent": "#ffffff",
        "hover": "rgba(0,0,0,.05)",
        "active_tool": "#ffffff",
        "field": "#f6f6f6",
        "track": "#ececec",
        "selected": "#ffffff",
        "error": "#c62a2f",
    },
    "dark": {
        "chrome": "#080808",
        "surface": "#161616",
        "line": "#2b2b2b",
        "border": "#3a3a3a",
        "text": "#f1f1f1",
        "muted": "#a3a3a3",
        "accent": "#8fb0ff",
        "on_accent": "#0b1020",
        "hover": "rgba(255,255,255,.07)",
        "active_tool": "#262626",
        "field": "#212121",
        "track": "#212121",
        "selected": "#3a3a3a",
        "error": "#ff6369",
    },
}
"""Colors of each version of the interface"""

colors: Dict[str, str] = {}
"""Colors of the current theme. Edited in place by :func:`set_theme`, read it when building
a widget."""

_state: Dict[str, Any] = {"name": None, "css": None}


def set_theme(name: str):
    """Selects the colors of the interface. To call before building the panels and layouts.

    Parameters
    ----------
    name : str
        "light" or "dark"

    Raises
    ------
    ValueError
        Unknown theme name
    """
    if name not in THEMES:
        raise ValueError(f"Unknown theme {name!r}, available themes: {list(THEMES)}")

    if name != _state["name"]:
        previous = _state["name"]
        _state["name"] = name
        colors.clear()
        colors.update(THEMES[name])
        if name == "dark" or previous is not None:
            pn.config.theme = "dark" if name == "dark" else "default"

    # In a notebook, the page belongs to the user: only the scivianna components are styled.
    if not _in_notebook():
        if _state["css"] in pn.config.raw_css:
            pn.config.raw_css.remove(_state["css"])
        _state["css"] = _page_css()
        pn.config.raw_css.append(_state["css"])


def _in_notebook() -> bool:
    """Tells whether the code runs in a notebook. Having ipykernel imported is not enough."""
    ipython = sys.modules.get("IPython")
    shell = ipython.get_ipython() if ipython is not None else None
    return getattr(shell, "kernel", None) is not None


def get_theme() -> str:
    """Returns the name of the current theme.

    Returns
    -------
    str
        "light" or "dark"
    """
    return _state["name"]


def _page_css() -> str:
    """Returns the style of the web page around the layout."""
    return f"""
html, body {{background: {colors['chrome']} !important; margin: 0;}}
:root, body {{
    --panel-background-color: {colors['chrome']} !important;
    --panel-surface-color: {colors['line']} !important;
    --panel-on-background-color: {colors['text']} !important;
    --panel-on-surface-color: {colors['text']} !important;
}}
"""


def material_theme() -> Dict[str, Any]:
    """Returns the theme configuration of the panel_material_ui widgets.

    Returns
    -------
    Dict[str, Any]
        Value for the ``theme_config`` parameter
    """
    return {
        "palette": {
            "mode": get_theme(),
            "primary": {"main": colors["accent"], "contrastText": colors["on_accent"]},
            "background": {"default": colors["surface"], "paper": colors["surface"]},
            "text": {"primary": colors["text"], "secondary": colors["muted"]},
            "divider": colors["line"],
        },
        "typography": {
            "fontFamily": FONT,
            "fontSize": 13,
            "body1": {"fontSize": 13},
            "body2": {"fontSize": 12.5},
            "h1": {"fontSize": 15, "fontWeight": 600},
            "h2": {"fontSize": 15, "fontWeight": 600},
            "h3": {"fontSize": 13, "fontWeight": 600},
        },
        "components": {
            "MuiOutlinedInput": {
                "styleOverrides": {
                    "root": {
                        "backgroundColor": colors["field"],
                        "borderRadius": RADIUS,
                        "fontSize": 13,
                        "minHeight": 36,
                    },
                    "input": {"paddingTop": 9, "paddingBottom": 9},
                    "notchedOutline": {"borderColor": colors["border"]},
                }
            },
            "MuiButton": {
                "styleOverrides": {
                    "root": {
                        "textTransform": "none",
                        "letterSpacing": 0,
                        "boxShadow": "none!important",
                        "borderRadius": RADIUS,
                        "fontWeight": 550,
                        "fontSize": 13,
                    }
                }
            },
        },
    }


def _default_sx(widget: MaterialComponent) -> Dict[str, Any]:
    """Returns the style of a panel_material_ui widget, given its type."""
    if isinstance(widget, pmui.Typography):
        return {
            "color": colors["text"],
            "fontSize": "13px",
            "&, & *": {"fontFamily": FONT + "!important", "letterSpacing": "0!important"},
            "& p": {"fontSize": 13},
            "& h2": {"fontSize": "15px!important", "fontWeight": "600!important", "margin": 0},
            "& h3": {
                "fontSize": "13px!important",
                "fontWeight": "600!important",
                "margin": "4px 0",
            },
            "& strong": {"fontWeight": 600},
        }
    if isinstance(widget, (pmui.Checkbox, pmui.Switch)):
        return {
            "color": colors["text"],
            "& .MuiFormControlLabel-label, & .MuiTypography-root": {
                "color": colors["text"],
                "fontSize": 13,
            },
        }
    if isinstance(widget, (pmui.FloatSlider, pmui.IntSlider, pmui.EditableFloatSlider)):
        return {
            "color": colors["text"],
            "& .MuiTypography-root, & .MuiFormLabel-root": {
                "color": colors["muted"],
                "fontSize": 12,
            },
        }
    return {}


def dress(viewable: pn.viewable.Viewable) -> pn.viewable.Viewable:
    """Gives the scivianna style to every widget of a viewable. The style already set on a widget
    is kept: a selector already in its ``sx`` replaces the whole default one.

    Parameters
    ----------
    viewable : pn.viewable.Viewable
        Widget, or layout of widgets

    Returns
    -------
    pn.viewable.Viewable
        The given viewable
    """
    material = material_theme()
    for widget in viewable.select(MaterialComponent):
        if not widget.theme_config:
            widget.theme_config = material
        default_sx = _default_sx(widget)
        if default_sx:
            widget.sx = {**default_sx, **(widget.sx or {})}

    css = f"""
select, .bk-input {{
    background-color: {colors['field']} !important;
    color: {colors['text']} !important;
    border: 1px solid {colors['border']} !important;
    border-radius: {RADIUS} !important;
    font: 13px {FONT} !important;
}}
label {{
    color: {colors['muted']} !important;
    font: 12px {FONT} !important;
    background: transparent !important;
}}
"""
    for widget in viewable.select((pn.widgets.Select, pn.widgets.ColorMap)):
        if not isinstance(widget, MaterialComponent) and css not in widget.stylesheets:
            widget.stylesheets = [*widget.stylesheets, css]

    return viewable


def stretch(viewable: pn.viewable.Viewable) -> pn.viewable.Viewable:
    """Makes the widgets of a tool follow the width of the settings, which the user can resize.
    The ones narrower than the settings keep their width.

    Parameters
    ----------
    viewable : pn.viewable.Viewable
        Widget, or layout of widgets

    Returns
    -------
    pn.viewable.Viewable
        The given viewable
    """
    for item in viewable.select(lambda v: (getattr(v, "width", None) or 0) >= 250):
        item.param.update(width=None, sizing_mode="stretch_width")
    return viewable


def style_figure(figure: Figure, color_bar: ColorBar = None):
    """Applies the colors of the theme to a Bokeh figure.

    Parameters
    ----------
    figure : Figure
        Figure to style
    color_bar : ColorBar
        Color bar of the figure, if any
    """
    figure.background_fill_color = colors["surface"]
    figure.border_fill_color = colors["surface"]
    figure.outline_line_color = None

    for axis in (*figure.xaxis, *figure.yaxis):
        axis.major_label_text_color = colors["muted"]
        axis.major_label_text_font_size = FIGURE_FONT_SIZE
        axis.axis_label_text_color = colors["muted"]
        axis.axis_line_color = colors["border"]
        axis.major_tick_line_color = colors["border"]
        axis.minor_tick_line_color = None

    for legend in figure.legend:
        legend.background_fill_color = colors["surface"]
        legend.background_fill_alpha = 0.85
        legend.border_line_color = colors["line"]
        legend.label_text_color = colors["text"]
        legend.label_text_font_size = FIGURE_FONT_SIZE

    if color_bar is not None:
        color_bar.background_fill_color = colors["surface"]
        color_bar.major_label_text_color = colors["muted"]
        color_bar.major_label_text_font_size = FIGURE_FONT_SIZE
        color_bar.major_tick_line_color = None
        color_bar.width = 10
        color_bar.label_standoff = 8
        color_bar.margin = 0
        color_bar.padding = 14


def rail_button_sx(active: bool) -> Dict[str, Any]:
    """Returns the style of a button of the rail.

    Parameters
    ----------
    active : bool
        The settings of this tool are open

    Returns
    -------
    Dict[str, Any]
        Value for the ``sx`` parameter
    """
    background = colors["active_tool"] if active else "transparent"
    return {
        "color": colors["text"] if active else colors["muted"],
        "backgroundColor": background,
        "borderRadius": RADIUS,
        "boxShadow": f"0 0 0 .5px {colors['border']}, 0 1px 2px rgba(0,0,0,.2)"
        if active
        else "none",
        "& svg, & svg *": {"fill": "currentColor"},
        "&:hover": {"backgroundColor": background if active else colors["hover"]},
    }


def frame_styles(selected: bool) -> Dict[str, str]:
    """Returns the CSS style of a frame.

    Parameters
    ----------
    selected : bool
        The frame is outlined as the selected one

    Returns
    -------
    Dict[str, str]
        Value for the ``styles`` parameter
    """
    return {
        "background": colors["surface"],
        "box-sizing": "border-box",
        "border": f"1px solid {colors['accent'] if selected else colors['line']}",
        "border-radius": FRAME_RADIUS,
    }


def margins(top: int = 4, bottom: int = 4) -> Tuple[int, int, int, int]:
    """Returns the margin of a widget in the settings of a tool.

    Parameters
    ----------
    top : int
        Top margin (px)
    bottom : int
        Bottom margin (px)

    Returns
    -------
    Tuple[int, int, int, int]
        Value for the ``margin`` parameter
    """
    return (top, 12, bottom, 12)


_requested = os.environ.get("SCIVIANNA_THEME", "light")
if _requested not in THEMES:
    logger.warning("Unknown SCIVIANNA_THEME %r, the light theme is used.", _requested)
    _requested = "light"
set_theme(_requested)
