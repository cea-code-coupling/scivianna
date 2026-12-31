"""Demonstrator: a front page presenting several apps, and a dial to switch between them."""

import base64
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Callable, Dict, List

import panel as pn
import panel_material_ui as pmui
import param
from panel.custom import Child, JSComponent
from panel.reactive import ReactiveHTML

from scivianna import theme
from scivianna.icon import get_icon
from scivianna.logging_config import get_logger

logger = get_logger(__name__)

HOME = "Front page"
"""Name of the front page in the dial"""


@dataclass
class DemoApp:
    """App presented in a :class:`Demonstrator`."""

    name: str
    """Displayed name"""
    summary: str
    """Short description, displayed on the front page"""
    icon: str
    """Content of the SVG icon displayed in the dial"""
    picture: Path
    """Picture displayed on the front page"""
    build: Callable[[], pn.viewable.Viewable]
    """Function creating the app, called the first time it is opened"""
    install: str = ""
    """Command installing the missing packages. If any, the app can not be opened"""


class DemoOverlay(ReactiveHTML):
    """Component that displays a menu overlaid on top of a background app."""

    app = Child()
    """App to show as background"""
    menu = Child()
    """Menu to display"""

    distance_from_right: param.String = param.String("10px")
    """Distance between the menu and the right of the background"""
    distance_from_bottom: param.String = param.String("10px")
    """Distance between the menu and the bottom of the background"""

    _template = """
        
                    <div id="app-container" style="position: relative; width: 100%; height: 100%;">
                        <div id="app" style="width: 100%; height: 100%;">
                            ${app}
                        </div>
                        <div id="menu-container" style="position: absolute; bottom: ${distance_from_bottom}; right: ${distance_from_right};">
                            ${menu}
                        </div>
                    </div>
                """
    """HTML template of the displayed element"""


class FrontPage(JSComponent):
    """Title and one card per app. The name of the clicked card is stored in ``chosen``."""

    content = param.String("")
    """HTML content, each card is a button with the app name in its ``data-app`` attribute"""
    chosen = param.String("")
    """Last clicked app"""

    _esm = """
    export function render({ model }) {
        const page = document.createElement("div");
        page.className = "page";
        page.innerHTML = model.content;
        page.addEventListener("click", (event) => {
            const card = event.target.closest("button[data-app]");
            if (card && !card.disabled) model.chosen = card.dataset.app;
        });
        return page;
    }
    """


def _front_page_css() -> str:
    """Returns the style of the front page, with the colors of the current theme."""
    colors = theme.colors
    return f"""
:host {{overflow-y: auto;}}
.page {{padding: clamp(16px, 2.4vw, 32px) max(16px, 3vw) 80px; max-width: 1640px; margin: 0 auto;
    box-sizing: border-box; color: {colors['text']}; font: 15px/1.45 {theme.FONT};}}
header {{display: flex; align-items: center; gap: 14px; margin-bottom: 22px;}}
header svg {{width: 44px; height: 44px; flex: none;}}
h1 {{font-size: clamp(26px, 2.4vw, 34px); line-height: 1.1; margin: 0; font-weight: 600;}}
header p {{margin: 3px 0 0; color: {colors['muted']}; font-size: 16px;}}
.cards {{display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px;}}
@media (max-width: 1050px) {{.cards {{grid-template-columns: repeat(2, minmax(0, 1fr));}}}}
@media (max-width: 480px) {{.cards {{grid-template-columns: minmax(0, 1fr);}}}}
button {{display: flex; flex-direction: column; text-align: start; padding: 0; font: inherit;
    color: inherit; background: {colors['surface']}; border: 1px solid {colors['line']};
    border-radius: 10px; overflow: hidden; cursor: pointer;}}
button:hover {{border-color: {colors['accent']};}}
button:focus-visible {{outline: 2px solid {colors['accent']}; outline-offset: 2px;}}
img {{display: block; width: 100%; aspect-ratio: 3/2; object-fit: cover;
    border-bottom: 1px solid {colors['line']}; box-sizing: border-box;}}
b {{font-weight: 600; font-size: 16px; padding: 12px 14px 0;}}
span {{color: {colors['muted']}; padding: 2px 14px 14px;}}
code {{font-size: 13px; color: {colors['text']}; user-select: text;}}
button:disabled {{cursor: default; border-color: {colors['line']};}}
button:disabled img {{filter: grayscale(1); opacity: .35;}}
button:disabled b {{color: {colors['muted']};}}
"""


class Demonstrator:
    """Demonstrator that hosts several apps in one window: a front page, and a dial to switch
    between the apps. An app is created the first time it is opened."""

    menu: pmui.SpeedDial
    """Dial to switch between apps"""

    guis: Dict[str, pn.viewable.Viewable]
    """Front page and apps already opened, by name"""

    main_frame: DemoOverlay
    """Object to display"""

    def __init__(self, apps: List[DemoApp], title: str, subtitle: str = ""):
        """Constructor of a scivianna app demonstrator.

        Parameters
        ----------
        apps : List[DemoApp]
            Apps to present, in the order of the front page
        title : str
            Title of the front page
        subtitle : str
            Text displayed under the title
        """
        self.available = {app.name: app for app in apps}

        self.home = FrontPage(
            content=self._front_page(apps, title, subtitle),
            stylesheets=[_front_page_css()],
            sizing_mode="stretch_both",
        )
        self.home.param.watch(self._on_card, "chosen")
        self.guis = {HOME: self.home}

        entries = [(app.name, app.icon) for app in apps if not app.install]
        # The first app explains the interface, the way back to the front page comes next
        entries.insert(1, (HOME, get_icon("home")))
        self.menu = pmui.SpeedDial(
            direction="left",
            # The dial opens to the left: its last item is the first one read
            items=[{"label": name, "icon": icon} for name, icon in reversed(entries)],
            label="Examples",
            icon=get_icon("apps").strip(),
        )
        self.menu.param.watch(self.switch_app, "value")

        # The hidden apps would count in the minimum width computed by Panel, wider than the window
        self.apps = pmui.Row(self.home, sizing_mode="stretch_both", min_width=1)

        self.main_frame = DemoOverlay(
            app=self.apps, menu=self.menu, sizing_mode="stretch_both", margin=0
        )
        self._show(HOME)

    @staticmethod
    def _front_page(apps: List[DemoApp], title: str, subtitle: str) -> str:
        """Returns the HTML content of the front page"""
        cards = []
        for app in apps:
            picture = base64.b64encode(Path(app.picture).read_bytes()).decode()
            text = escape(app.summary)
            if app.install:
                text = f"To install it: <code>{escape(app.install)}</code>"
            cards.append(
                f'<button data-app="{escape(app.name)}" {"disabled" if app.install else ""}>'
                f'<img alt="" src="data:image/jpeg;base64,{picture}">'
                f"<b>{escape(app.name)}</b><span>{text}</span></button>"
            )
        return (
            f"<header>{get_icon('scivianna')}<div><h1>{escape(title)}</h1>"
            f"<p>{escape(subtitle)}</p></div></header><div class='cards'>{''.join(cards)}</div>"
        )

    def _on_card(self, event):
        """Opens the clicked app"""
        if event.new:
            self.home.chosen = ""
            self.open(event.new)

    def switch_app(self, *args, **kwargs):
        """Function triggered to display the app selected in the dial"""
        if self.menu.value:
            self.open(self.menu.value["label"])

    def open(self, name: str):
        """Displays an app, and creates it if it was never opened

        Parameters
        ----------
        name : str
            App name, or ``HOME``

        Raises
        ------
        ValueError
            The app does not exist, or its packages are not installed
        """
        if name not in self.guis:
            if name not in self.available or self.available[name].install:
                raise ValueError(f"{name!r} can not be opened.")

            if pn.state.curdoc is not None:
                # The page displays that it is loading before the app is created
                self.apps.loading = True
                pn.state.curdoc.add_next_tick_callback(lambda: self._build(name))
                return
            self._create(name)
        self._show(name)

    def _build(self, name: str):
        """Creates an app then displays it"""
        try:
            self._create(name)
            self._show(name)
        except Exception:
            logger.exception("%s can not be opened", name)
            if pn.state.notifications is not None:
                pn.state.notifications.error(f"{name} can not be opened, see the log.")
        finally:
            self.apps.loading = False

    def _create(self, name: str):
        """Creates an app, if a second click did not already create it"""
        if name not in self.guis:
            gui = self.available[name].build()
            gui.visible = False
            self.guis[name] = gui
            self.apps.append(gui)

    @pn.io.hold()
    def _show(self, name: str):
        """Displays an existing app only, and outlines it in the dial"""
        for key, gui in self.guis.items():
            gui.visible = key == name

        position = [item["label"] for item in self.menu.items].index(name)
        # The next click on any other item, or on this one after a card, must be an event
        with param.discard_events(self.menu):
            self.menu.value = self.menu.items[position]
        self.menu.sx = self._dial_style(position + 1)

    @staticmethod
    def _dial_style(position: int) -> Dict:
        """Returns the style of the dial, with an outline around the displayed app"""
        colors = theme.colors
        return {
            "& .MuiSpeedDial-fab": {
                "backgroundColor": colors["accent"],
                "color": colors["on_accent"],
                "&:hover": {"backgroundColor": colors["accent"]},
            },
            "& .MuiSpeedDialAction-fab": {
                "backgroundColor": colors["surface"] + "!important",
                "color": colors["text"],
                "border": f"1px solid {colors['line']}",
            },
            "& svg, & svg path:not([fill='none'])": {"fill": "currentColor"},
            f"& .MuiSpeedDial-actions > :nth-of-type({position})": {
                "color": colors["accent"] + "!important",
                "boxShadow": f"0 0 0 2px {colors['accent']}",
            },
        }

    def __panel__(
        self,
    ):
        """Returns the displayed object when calling show or serve on the demonstrator."""
        return self.main_frame

    def show(self, *args, **kwargs):
        """Opens the demonstrator in a browser, with the arguments of ``Viewable.show``"""
        return self.main_frame.show(*args, **kwargs)
