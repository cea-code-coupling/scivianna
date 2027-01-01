"""
Native window displaying a server, run in its own process by :func:`scivianna.display.open_window`.

On Windows and Linux the window has no title bar, as the ocbox manager's: the page fills it. Moving the
mouse to the top edge shows a strip that moves the window, with its buttons. The sidebar's empty part
moves it as well, and its edges resize it. The moves are made by the system itself (Windows, or the
Linux window manager) for the snapping, the screens of different scaling and Wayland to work.
"""

import socket
import sys
import threading
from typing import Any, Callable
from urllib.parse import urlsplit

EDGES = ("left", "right", "top", "bottom", "topleft", "topright", "bottomleft", "bottomright")
""" Edges and corners by which the window is resized
"""
CAPTION = "caption"
""" Window moved, as by its title bar
"""
CALL_TIMEOUT = 5.0
""" Time given to the window thread to answer (s)
"""

# Runs in the displayed page at each load. It only uses the functions of WindowApi.
CONTROLS_JS = r"""
(() => {
  if (document.getElementById("scivianna-window")) return;
  const api = (name, ...args) => window.pywebview.api[name](...args).catch(() => {});
  const host = document.createElement("div");
  host.id = "scivianna-window";
  // A shadow root: the page style does not change the controls, nor the opposite
  const root = host.attachShadow({ mode: "open" });
  root.innerHTML = `
    <style>
      .strip { position: fixed; top: 0; left: 0; right: 0; height: 34px; z-index: 2147483646; display: flex;
        justify-content: flex-end; background: #f5f5f5; border-bottom: 1px solid #9f9f9f; box-sizing: border-box;
        transform: translateY(-100%); transition: transform .12s; }
      .strip.shown { transform: none; }
      button { width: 44px; border: 0; padding: 0; background: transparent; color: #333; display: grid;
        place-items: center; }
      button:hover { background: #dcdcdc; }
      button.close:hover { background: #c42b1c; color: white; }
      svg { width: 18px; height: 18px; fill: none; stroke: currentColor; stroke-width: 1.2; }
      .grip { position: fixed; z-index: 2147483647; }
      :host(.maximized) .grip { display: none; }
      [data-edge=left] { left: 0; top: 6px; bottom: 6px; width: 4px; cursor: ew-resize; }
      [data-edge=right] { right: 0; top: 6px; bottom: 6px; width: 4px; cursor: ew-resize; }
      [data-edge=top] { top: 0; left: 6px; right: 6px; height: 3px; cursor: ns-resize; }
      [data-edge=bottom] { bottom: 0; left: 6px; right: 6px; height: 4px; cursor: ns-resize; }
      [data-edge=topleft] { top: 0; left: 0; width: 6px; height: 6px; cursor: nwse-resize; }
      [data-edge=topright] { top: 0; right: 0; width: 6px; height: 6px; cursor: nesw-resize; }
      [data-edge=bottomleft] { bottom: 0; left: 0; width: 6px; height: 6px; cursor: nesw-resize; }
      [data-edge=bottomright] { bottom: 0; right: 0; width: 6px; height: 6px; cursor: nwse-resize; }
    </style>
    <div class="strip">
      <button title="Minimize" data-do="minimize"><svg viewBox="0 0 20 20"><path d="M5 10h10"/></svg></button>
      <button title="Maximize" data-do="toggle_maximize"><svg viewBox="0 0 20 20"><rect x="5.5" y="5.5" width="9"
        height="9" rx="1"/></svg></button>
      <button title="Close" data-do="close" class="close"><svg viewBox="0 0 20 20"><path
        d="M5.5 5.5l9 9M14.5 5.5l-9 9"/></svg></button>
    </div>` + EDGES.map((edge) => `<div class="grip" data-edge="${edge}"></div>`).join("");
  document.body.appendChild(host);

  const strip = root.querySelector(".strip");
  const show = (shown) => strip.classList.toggle("shown", shown);
  // Shown a moment when the page opens, for the user to know it is there
  show(true);
  let hiding = setTimeout(() => show(false), 2500);
  const keep = () => { clearTimeout(hiding); hiding = null; };
  const hide = () => { if (!hiding) hiding = setTimeout(() => { hiding = null; show(false); }, 400); };

  root.addEventListener("click", (ev) => {
    const button = ev.target.closest("button");
    if (button) api(button.dataset.do);
  });

  // The empty part of scivianna's sidebar moves the window too, its buttons keep their clicks
  const onSidebar = (path) => {
    const end = path.findIndex((e) => e.classList && e.classList.contains("scivianna-sidebar"));
    const taken = "button, a, input, [role], .MuiDrawer-root";
    return end >= 0 && !path.slice(0, end).some((e) => e.matches && e.matches(taken));
  };
  // The move starts once the mouse moves: the system then takes the mouse until its release, and
  // a double click would never be seen
  let pressed = null;
  addEventListener("mousedown", (ev) => {
    if (ev.button !== 0) return;
    const path = ev.composedPath();
    if (path[0].dataset && path[0].dataset.edge && path.includes(host)) {
      ev.preventDefault();
      api("start_drag", path[0].dataset.edge);
    } else if (path[0] === strip || onSidebar(path)) {
      ev.preventDefault();
      pressed = ev.detail === 1 ? { x: ev.screenX, y: ev.screenY } : null;
      if (ev.detail === 2) api("toggle_maximize");
    }
  }, true);
  addEventListener("mousemove", (ev) => {
    if (ev.clientY < 8 && !ev.buttons || ev.composedPath().includes(strip)) { keep(); show(true); }
    else if (strip.classList.contains("shown")) hide();
    if (!pressed) return;
    if (!(ev.buttons & 1)) { pressed = null; return; }
    if (Math.abs(ev.screenX - pressed.x) + Math.abs(ev.screenY - pressed.y) < 4) return;
    pressed = null;
    api("start_drag", "caption");
  }, true);
  addEventListener("mouseup", () => { pressed = null; }, true);
  document.documentElement.addEventListener("mouseleave", hide);
})();
"""


def _run_on(schedule: Callable[[Callable], Any], function: Callable) -> Any:
    """Runs a function in the window thread and returns its answer, None if it failed.

    Parameters
    ----------
    schedule : Callable[[Callable], Any]
        Function of the GUI toolkit running a function in the window thread
    function : Callable
        Function to run
    """
    done, answer = threading.Event(), []

    def job():
        """Runs the function and releases the caller."""
        try:
            answer.append(function())
        finally:
            done.set()

    schedule(job)
    done.wait(CALL_TIMEOUT)
    return answer[0] if answer else None


def _drag_qt(native: Any, where: str) -> bool:
    """Has the window manager move or resize a Qt window."""
    from qtpy import QtCore

    handle = native.windowHandle()
    if where == CAPTION:
        return bool(handle.startSystemMove())

    edges = QtCore.Qt.Edge(0) if hasattr(QtCore.Qt, "Edge") else 0
    for name in ("top", "bottom", "left", "right"):
        if name in where:
            edges = edges | getattr(QtCore.Qt.Edge, f"{name.capitalize()}Edge")
    return bool(handle.startSystemResize(edges))


def _drag_gtk(native: Any, where: str) -> bool:
    """Has the window manager move or resize a GTK window."""
    from gi.repository import Gdk

    _, x, y = Gdk.Display.get_default().get_default_seat().get_pointer().get_position()
    if where == CAPTION:
        native.begin_move_drag(1, x, y, Gdk.CURRENT_TIME)
    else:
        vertical = "NORTH" if "top" in where else "SOUTH" if "bottom" in where else ""
        horizontal = "WEST" if "left" in where else "EAST" if "right" in where else ""
        edge = getattr(Gdk.WindowEdge, "_".join(filter(None, (vertical, horizontal))))
        native.begin_resize_drag(edge, 1, x, y, Gdk.CURRENT_TIME)
    return True


class WindowApi:
    """Functions given to the page: only those of the buttons of a title bar."""

    def __init__(self):
        """Window functions constructor, the window is set once created."""
        # pywebview exposes the public attributes to the page, these ones are private.
        self._window = None
        self._maximized = False
        self._qt_runner = None

    def minimize(self):
        """Minimizes the window."""
        self._window.minimize()

    def toggle_maximize(self):
        """Maximizes the window, or restores it."""
        if self._maximized:
            self._window.restore()
        else:
            self._window.maximize()

    def close(self):
        """Closes the window."""
        self._window.destroy()

    def start_drag(self, where: str) -> bool:
        """Has the system move or resize the window with the mouse, until its button is released.

        Parameters
        ----------
        where : str
            "caption" to move the window, or the edge or corner resizing it

        Returns
        -------
        bool
            The system took it
        """
        if where != CAPTION and (where not in EDGES or self._maximized):
            return False
        native = self._window.native
        if sys.platform == "win32":
            from scivianna import window_win32

            return bool(
                self._on_window_thread(lambda: window_win32.start_drag(_win32_handle(native), where))
            )
        drag = _drag_qt if hasattr(native, "windowHandle") else _drag_gtk
        return bool(self._on_window_thread(lambda: drag(native, where)))

    def _on_window_thread(self, function: Callable) -> Any:
        """Runs a function in the window thread: pywebview calls the API from other ones."""
        native = self._window.native
        if sys.platform == "win32":
            from System import Action

            return _run_on(lambda job: native.BeginInvoke(Action(job)), function)
        if hasattr(native, "windowHandle"):
            return _run_on(self._qt_scheduler(native), function)
        from gi.repository import GLib

        return _run_on(GLib.idle_add, function)

    def _qt_scheduler(self, native: Any) -> Callable[[Callable], Any]:
        """Returns a function running another one in the thread of a Qt window."""
        from qtpy import QtCore

        if self._qt_runner is None:

            class Runner(QtCore.QObject):
                """Object living in the window thread, running there the functions it receives."""

                received = QtCore.Signal(object)

                @QtCore.Slot(object)
                def run(self, job):
                    """Runs the function."""
                    job()

            runner = Runner()
            runner.moveToThread(native.thread())
            runner.received.connect(runner.run, QtCore.Qt.ConnectionType.QueuedConnection)
            self._qt_runner = runner
        return self._qt_runner.received.emit

    def _set_maximized(self, maximized: bool):
        """Stores the window state, whatever changed it, and hides the edges of a maximized one."""
        self._maximized = maximized
        self._window.run_js(
            "document.getElementById('scivianna-window')?.classList"
            f".toggle('maximized', {str(maximized).lower()})"
        )

    def _on_shown(self):
        """Lets Windows snap and maximize the window as one with a title bar."""
        if sys.platform == "win32":
            from scivianna import window_win32

            native = self._window.native
            self._on_window_thread(lambda: window_win32.enable_snap(_win32_handle(native)))

    def _on_loaded(self):
        """Adds the controls to the page, at each load."""
        edges = "[" + ", ".join(f'"{edge}"' for edge in EDGES) + "]"
        self._window.run_js(CONTROLS_JS.replace("EDGES.map", f"{edges}.map"))
        if self._maximized:
            self._set_maximized(True)


def _win32_handle(native: Any) -> int:
    """Returns the handle of a WinForms window."""
    return int(native.Handle.ToInt64())


def _reachable(url: str) -> bool:
    """Whether something listens at the URL."""
    parts = urlsplit(url)
    try:
        port = parts.port or (443 if parts.scheme.lower() == "https" else 80)
        socket.create_connection((parts.hostname, port), timeout=3.0).close()
        return True
    except (OSError, ValueError):
        return False


def run_window(url: str, title: str, width: int, height: int, title_bar: bool = False):
    """Displays a URL in a window, blocks until it is closed.

    Parameters
    ----------
    url : str
        URL to display
    title : str
        Window title
    width : int
        Window width
    height : int
        Window height
    title_bar : bool, optional
        Keeps the title bar of the system. It is always kept on macOS, and if the server can't be
        reached: an error page may not get the buttons.
    """
    import webview

    # Disabled by default in pywebview, required to export data and save layouts.
    webview.settings["ALLOW_DOWNLOADS"] = True

    frameless = not title_bar and sys.platform != "darwin" and _reachable(url)
    options = {}
    if frameless:
        api = WindowApi()
        options = {"js_api": api, "frameless": True, "easy_drag": False}

    window = webview.create_window(title, url, width=width, height=height, **options)

    if frameless:
        api._window = window
        window.events.shown += lambda *_: api._on_shown()
        window.events.loaded += lambda *_: api._on_loaded()
        window.events.maximized += lambda *_: api._set_maximized(True)
        window.events.restored += lambda *_: api._set_maximized(False)

    webview.start()
