"""
Native window displaying a server, run in its own process by :func:`scivianna.display.open_window`.

On Windows and Linux the window has its own top bar (window_ui/index.html) in place of the system one,
as the ocbox manager. The page of the server is displayed below it, in a frame. The window is moved and
resized by the system itself (Windows, or the Linux window manager), for the snapping, the screens of
different scaling and Wayland to work.
"""

import base64
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict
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
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")
""" Names of this machine, whose servers are not named in the bar
"""
BAR_PAGE = Path(__file__).parent / "window_ui" / "index.html"
""" Page holding the top bar, and the displayed page in a frame
"""
ICON = Path(__file__).parent / "icon" / "logo.ico"
""" Icon of the window, displayed in the task bar
"""
LOGO = Path(__file__).parent / "icon" / "logo.svg"
""" Logo displayed in the top bar
"""
APP_ID = "CEA.Scivianna"
""" Name given to Windows, for the task bar not to display the window as a Python one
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
    """Functions given to the bar, the displayed page has no access to them."""

    def __init__(self, url: str, title: str):
        """Window functions constructor, the window is set once created.

        Parameters
        ----------
        url : str
            URL to display
        title : str
            Window title
        """
        self._url = url
        self._title = title
        # pywebview exposes the public attributes to the page, these ones are private.
        self._window = None
        self._maximized = False
        self._qt_runner = None

    def get_page(self) -> Dict[str, str]:
        """Returns what to display: the page, the title, the server if it is a distant one, the logo."""
        parts = urlsplit(self._url)
        server = "" if parts.hostname in LOCAL_HOSTS else parts.netloc.rsplit("@", 1)[-1]
        # The page is served from its own folder, it has no access to the one of the icons.
        logo = "data:image/svg+xml;base64," + base64.b64encode(LOGO.read_bytes()).decode("ascii")
        return {"url": self._url, "title": self._title, "server": server, "logo": logo}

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
        """Stores the window state, whatever changed it, and gives it to the bar."""
        self._maximized = maximized
        self._window.run_js(
            f"document.body.classList.toggle('maximized', {str(maximized).lower()})"
        )

    def _on_shown(self):
        """Lets Windows snap and maximize the window as one with a title bar."""
        if sys.platform == "win32":
            from scivianna import window_win32

            native = self._window.native
            self._on_window_thread(lambda: window_win32.enable_snap(_win32_handle(native)))


def _win32_handle(native: Any) -> int:
    """Returns the handle of a WinForms window."""
    return int(native.Handle.ToInt64())


def _can_be_framed(url: str) -> bool:
    """Whether the server answers, and allows its page to be displayed in a frame."""
    handlers = []
    if urlsplit(url).hostname in LOCAL_HOSTS:
        handlers.append(urllib.request.ProxyHandler({}))
    # HEAD, as a GET would make the server build a panel for nothing.
    try:
        request = urllib.request.Request(url, method="HEAD")
        headers = urllib.request.build_opener(*handlers).open(request, timeout=5.0).headers
    except urllib.error.HTTPError as e:
        # Panel does not implement HEAD, the headers are still provided.
        headers = e.headers
    except (OSError, ValueError):
        return False
    policies = " ".join(headers.get_all("Content-Security-Policy") or [])
    return "X-Frame-Options" not in headers and "frame-ancestors" not in policies.lower()


def run_window(url: str, title: str, width: int, height: int, system_bar: bool = False):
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
    system_bar : bool, optional
        Uses the title bar of the system. It is always the case on macOS, and if the server can't be
        reached or refuses to be displayed in a frame.
    """
    import webview

    if sys.platform == "win32":
        from scivianna import window_win32

        window_win32.set_app_id(APP_ID)

    # Disabled by default in pywebview, required to export data and save layouts.
    webview.settings["ALLOW_DOWNLOADS"] = True

    if system_bar or sys.platform == "darwin" or not _can_be_framed(url):
        webview.create_window(title, url, width=width, height=height)
    else:
        api = WindowApi(url, title)
        window = webview.create_window(
            title,
            str(BAR_PAGE),
            js_api=api,
            width=width,
            height=height,
            min_size=(480, 320),
            frameless=True,
            easy_drag=False,
        )
        api._window = window
        window.events.shown += lambda *_: api._on_shown()
        window.events.maximized += lambda *_: api._set_maximized(True)
        window.events.restored += lambda *_: api._set_maximized(False)

    webview.start(icon=str(ICON))
