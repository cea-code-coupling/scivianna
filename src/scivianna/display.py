"""
Display a panel or a layout, on this machine or from a distant one.

- :func:`show` opens it in the web browser of this machine.
- :func:`serve` starts a server, to be opened from here or from another machine.
- :func:`open_window` opens it, or the URL of a running server, in a native window
  (requires pywebview: ``pip install scivianna[window]``).

A machine used only to look at a distant server can run::

    python -m scivianna.display http://host:port
"""

# Panel is only imported when serving: this module is also the program run in the window process,
# which displays a URL and does not need it.
import argparse
import asyncio
import importlib.util
import os
import socket
import subprocess
import sys
import threading
import time
from typing import Any, List, Optional, Sequence, Union

from scivianna.logging_config import get_logger

logger = get_logger(__name__)

LOOPBACK = "127.0.0.1"
""" Address reachable only from this machine (or through an SSH/VS Code port forwarding)
"""
ALL_INTERFACES = "0.0.0.0"
""" Address listening on every network interface of the machine
"""
START_TIMEOUT = 30.0
""" Time given to the server to accept connections (s)
"""
STOP_TIMEOUT = 10.0
""" Time given to the server to stop (s)
"""


class PanelServer:
    """Running server, returned by :func:`serve`."""

    url: str
    """ URL at which the server can be opened
    """

    def __init__(self, thread: Any, url: str):
        """Running server constructor

        Parameters
        ----------
        thread : panel.io.threads.StoppableThread
            Thread running the server
        url : str
            URL at which the server can be opened
        """
        self._thread = thread
        self.url = url

    def __repr__(self) -> str:
        """Returns the server state and URL."""
        return f"PanelServer({self.url!r}, {'running' if self.running else 'stopped'})"

    @property
    def running(self) -> bool:
        """Whether the server is running."""
        return self._thread.is_alive()

    def wait(self):
        """Blocks until the server stops, or stops it on a keyboard interruption."""
        try:
            while self.running:
                self._thread.join(timeout=0.5)
        except KeyboardInterrupt:
            self.stop()

    def stop(self):
        """Stops the server and waits for its end. The slaves of the panels are left running."""
        self._thread.stop()
        # Some Panel versions do not wait. A thread, as a callback of the server, can't join itself.
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=STOP_TIMEOUT)


def _in_event_loop() -> bool:
    """Whether the caller runs in an event loop, as in a notebook, which must not be blocked."""
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


def _get_port(address: str, port: int) -> int:
    """Checks that a port can be used, or finds a free one if port is 0.

    The server starts in a thread, checking the port here raises the error to the caller.
    """
    with socket.socket() as sock:
        if os.name == "posix":
            # Same option as the server, allows restarting on a port that was just closed.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((address, port))
        except OSError as e:
            raise OSError(e.errno, f"Can't serve on {address}:{port}: {e.strerror}") from e
        return sock.getsockname()[1]


def _as_servable(target: Any) -> Any:
    """Wraps the factories in a function, as Panel only calls plain functions and methods."""
    import panel as pn

    if (
        callable(target)
        and not hasattr(target, "__panel__")
        and not isinstance(target, (pn.viewable.Viewable, pn.template.base.BaseTemplate))
    ):
        return lambda: target()
    return target


def serve(
    target: Any,
    address: str = ALL_INTERFACES,
    port: int = 0,
    allowed_origins: Sequence[str] = (),
    title: Optional[str] = None,
    open_browser: bool = False,
) -> PanelServer:
    """Starts a server displaying a panel or a layout, and returns without waiting.

    By default, the server can be reached at the address of this machine by anyone on its network,
    **without any authentication**, while the interface allows browsing and loading the files of
    this machine. Use ``address="127.0.0.1"`` to restrict it to this machine, which includes the
    ports forwarded by SSH or VS Code.

    Parameters
    ----------
    target : Union[VisualizationPanel, GenericLayout, pn.viewable.Viewable, Callable]
        Object to display, shared by all the sessions, or a function without argument building it,
        called for each session to separate them.
    address : str, optional
        Address to listen on, by default "0.0.0.0" for all the networks of the machine
    port : int, optional
        Port to listen on, by default 0 to select a free one
    allowed_origins : Sequence[str], optional
        Additional "host:port" from which the page can be opened. Required if the browser URL is
        neither the machine name nor its address, or if the port was changed by a forwarding.
    title : str, optional
        Page title
    open_browser : bool, optional
        Opens the page in the browser of this machine, by default False

    Returns
    -------
    PanelServer
        Running server, providing its url and a stop function
    """
    import panel as pn

    port = _get_port(address, port)

    if address in (LOOPBACK, "localhost"):
        url_host = LOOPBACK
        hosts = [LOOPBACK, "localhost"]
    else:
        url_host = address
        hosts = [address, socket.gethostname(), socket.getfqdn()]
        if address == ALL_INTERFACES:
            try:
                ips = socket.gethostbyname_ex(socket.gethostname())[2]
            except OSError:
                logger.warning("Could not get the addresses of %s", socket.gethostname())
                ips = []
            hosts += [LOOPBACK, "localhost"] + ips
            # Some systems only link the machine name to a loopback address (127.0.1.1).
            network_ips = [ip for ip in ips if not ip.startswith("127.")]
            url_host = network_ips[0] if network_ips else socket.gethostname()

    # The browsers send the host names in lower case. dict.fromkeys removes the duplicates.
    origins = list(dict.fromkeys([f"{host.lower()}:{port}" for host in hosts] + list(allowed_origins)))
    url = f"http://{url_host}:{port}"

    thread = pn.serve(
        _as_servable(target),
        address=address,
        port=port,
        websocket_origin=origins,
        title=title,
        show=False,
        verbose=False,
        threaded=True,
    )
    server = PanelServer(thread, url)

    # Waiting for the server to be reachable, for the url to be usable on return.
    connect_to = LOOPBACK if address == ALL_INTERFACES else address
    deadline = time.monotonic() + START_TIMEOUT
    while True:
        try:
            socket.create_connection((connect_to, port), timeout=1.0).close()
            break
        except OSError:
            if not server.running:
                raise RuntimeError(f"The server failed to start on {address}:{port}.") from None
            if time.monotonic() > deadline:
                server.stop()
                raise TimeoutError(f"The server did not start on {address}:{port}.") from None
            time.sleep(0.05)

    print(f"Scivianna server running at {url}", flush=True)

    if open_browser:
        import webbrowser

        webbrowser.open(url)

    return server


def show(
    target: Any, title: Optional[str] = None, port: int = 0, block: Optional[bool] = None
) -> PanelServer:
    """Displays a panel or a layout in the web browser of this machine.

    Parameters
    ----------
    target : Union[VisualizationPanel, GenericLayout, pn.viewable.Viewable, Callable]
        Object to display, or a function without argument building it
    title : str, optional
        Page title
    port : int, optional
        Port to listen on, by default 0 to select a free one
    block : bool, optional
        Waits for the server to be stopped, by default True except in a notebook

    Returns
    -------
    PanelServer
        Server displaying the object
    """
    server = serve(target, address=LOOPBACK, port=port, title=title, open_browser=True)
    if block or (block is None and not _in_event_loop()):
        server.wait()
    return server


def open_window(
    target: Union[str, Any],
    title: str = "Scivianna",
    width: int = 1280,
    height: int = 800,
    block: Optional[bool] = None,
    title_bar: bool = False,
) -> subprocess.Popen:
    """Opens a panel, a layout, or the URL of a running server in a native window.

    The window opens on the machine calling this function. To display a panel running on a distant
    machine, call :func:`serve` there and provide its URL to this function here.

    The window has no title bar on Windows and Linux: move the mouse to its top edge to show its
    buttons and the strip moving it. The empty part of the sidebar moves it as well.

    If an object is provided, it is served to this machine only until the window is closed.

    Parameters
    ----------
    target : Union[str, VisualizationPanel, GenericLayout, pn.viewable.Viewable, Callable]
        URL (http or https), object to display, or function without argument building it
    title : str, optional
        Window title
    width : int, optional
        Window width
    height : int, optional
        Window height
    block : bool, optional
        Waits for the window to be closed, by default True except in a notebook
    title_bar : bool, optional
        Keeps the title bar of the system, by default False

    Returns
    -------
    subprocess.Popen
        Process of the window, its terminate function closes it

    Raises
    ------
    ImportError
        pywebview is not installed
    ValueError
        The provided URL is not an http or https one
    RuntimeError
        The window could not be opened (only if block)
    """
    if importlib.util.find_spec("webview") is None:
        raise ImportError(
            "open_window requires pywebview, install it with: pip install scivianna[window]"
        )

    server = None
    if isinstance(target, str):
        url = _check_url(target)
    else:
        server = serve(target, address=LOOPBACK, title=title)
        url = server.url

    # A GUI toolkit must own the main thread, and blocks it: the window gets its own process.
    command = [sys.executable, "-m", "scivianna.display", url]
    command += [f"--title={title}", f"--width={width}", f"--height={height}"]
    if title_bar:
        command.append("--title-bar")
    try:
        process = subprocess.Popen(command)
    except OSError:
        if server is not None:
            server.stop()
        raise

    if block or (block is None and not _in_event_loop()):
        try:
            return_code = process.wait()
        except KeyboardInterrupt:
            return_code = 0
        finally:
            process.terminate()
            if server is not None:
                server.stop()
        if return_code != 0:
            raise RuntimeError(
                f"The window process failed with code {return_code}, see its error above. On Linux, "
                "pywebview needs a display and GTK or Qt (pip install pywebview[qt])."
            )
    elif server is not None:

        def stop_with_window():
            """Stops the server once the window is closed."""
            process.wait()
            server.stop()

        threading.Thread(target=stop_with_window, daemon=True).start()

    return process


def _check_url(url: str) -> str:
    """Returns the URL if it is an http(s) one, raises a ValueError otherwise."""
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError(f"Expected a URL starting with http:// or https://, found {url!r}.")
    return url


def main(arguments: Optional[List[str]] = None):
    """Opens a URL in a window from the command line."""
    parser = argparse.ArgumentParser(
        prog="python -m scivianna.display",
        description="Open the URL of a running scivianna server in a native window.",
    )
    parser.add_argument("url", help="server URL, for example http://localhost:5006")
    parser.add_argument("--title", default="Scivianna", help="window title")
    parser.add_argument("--width", type=int, default=1280, help="window width")
    parser.add_argument("--height", type=int, default=800, help="window height")
    parser.add_argument("--title-bar", action="store_true", help="keep the system title bar")
    args = parser.parse_args(arguments)

    try:
        _check_url(args.url)
    except ValueError as e:
        parser.error(str(e))
    if importlib.util.find_spec("webview") is None:
        parser.error("pywebview is not installed, run: pip install scivianna[window]")

    from scivianna.window import run_window

    run_window(args.url, args.title, args.width, args.height, title_bar=args.title_bar)


if __name__ == "__main__":
    main()
