"""Unit tests of the functions displaying a panel: show, serve and open_window."""

import asyncio
import functools
import socket
import sys

import panel as pn
import pytest
from tornado.httpclient import AsyncHTTPClient, HTTPClientError, HTTPRequest
from tornado.websocket import websocket_connect

from scivianna import display
from scivianna.panel.visualisation_panel import VisualizationPanel


@pytest.fixture
def pywebview_installed(monkeypatch):
    """Makes open_window believe pywebview is installed."""
    monkeypatch.setattr(display.importlib.util, "find_spec", lambda name: object())


@pytest.fixture
def window_command(monkeypatch, pywebview_installed):
    """Replaces the window program, and gives the function setting its code."""
    popen = display.subprocess.Popen
    calls = []

    def set_code(code):
        """Sets the python code run in place of the window."""

        def fake_popen(command):
            """Stores the command and runs the code."""
            calls.append(command)
            return popen([sys.executable, "-c", code])

        monkeypatch.setattr(display.subprocess, "Popen", fake_popen)
        return calls

    return set_code


def fetch(url: str) -> str:
    """Returns the content of a page."""

    async def get():
        """Requests the page."""
        return (await AsyncHTTPClient().fetch(url)).body.decode()

    return asyncio.run(get())


def websocket_accepted(server: display.PanelServer, origin: str) -> bool:
    """Whether the server accepts the websocket of a page opened from the given origin."""

    async def connect():
        """Opens the websocket as a browser would."""
        request = HTTPRequest(
            server.url.replace("http", "ws") + "/ws", headers={"Origin": f"http://{origin}"}
        )
        try:
            (await websocket_connect(request, subprotocols=["bokeh", "token"])).close()
            return True
        except HTTPClientError as e:
            assert e.code == 403
            return False

    return asyncio.run(connect())


@pytest.mark.default
def test_serve_is_local_and_accepts_forwarded_ports():
    """A server restricted to this machine accepts its two names and the given origins."""
    server = display.serve(
        pn.pane.HTML("content"), address="127.0.0.1", allowed_origins=["localhost:1234"]
    )
    port = server.url.split(":")[-1]
    try:
        assert server.url == f"http://127.0.0.1:{port}"
        assert websocket_accepted(server, f"127.0.0.1:{port}")
        assert websocket_accepted(server, f"localhost:{port}")
        assert websocket_accepted(server, "localhost:1234")
        assert not websocket_accepted(server, f"example.com:{port}")
        assert not websocket_accepted(server, "localhost:1235")
    finally:
        server.stop()
    assert not server.running


@pytest.mark.default
def test_serve_all_interfaces():
    """By default the server url is the machine one, and its local names are accepted too."""
    server = display.serve(pn.pane.HTML("content"))
    port = server.url.split(":")[-1]
    assert "127.0.0.1" not in server.url and "0.0.0.0" not in server.url
    server.url = f"http://127.0.0.1:{port}"
    try:
        assert websocket_accepted(server, f"{socket.gethostname().lower()}:{port}")
        assert websocket_accepted(server, f"localhost:{port}")
    finally:
        server.stop()


@pytest.mark.default
def test_serve_factory_called_per_session():
    """A factory, even if not a plain function, is called for each session."""
    calls = []

    def build(name):
        """Builds a pane."""
        calls.append(name)
        return pn.pane.HTML(name)

    server = display.serve(functools.partial(build, "a"), title="My title")
    try:
        assert "My title" in fetch(server.url)
        fetch(server.url)
        assert calls == ["a", "a"]
    finally:
        server.stop()


@pytest.mark.default
def test_serve_used_port():
    """A port already used is reported to the caller, and can be used again once released."""
    server = display.serve(pn.pane.HTML("content"))
    port = int(server.url.split(":")[-1])
    try:
        with pytest.raises(OSError, match=str(port)):
            display.serve(pn.pane.HTML("content"), port=port)
    finally:
        server.stop()

    server = display.serve(pn.pane.HTML("content"), port=port)
    server.stop()


@pytest.mark.default
def test_show_opens_browser(monkeypatch):
    """Show opens the server url in the browser."""
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    server = display.show(pn.pane.HTML("content"), block=False)
    try:
        assert opened == [server.url]
        assert server.url.startswith("http://127.0.0.1:")
    finally:
        server.stop()


@pytest.mark.default
def test_open_window_url(window_command, monkeypatch):
    """A URL is given to the window without starting a server."""
    monkeypatch.setattr(display, "serve", lambda *a, **k: pytest.fail("No server expected"))
    calls = window_command("")
    display.open_window("http://distant:5006", title="--title", block=True)
    assert calls[0][1:4] == ["-m", "scivianna.display", "http://distant:5006"]
    assert "--title=--title" in calls[0]
    assert "--system-bar" not in calls[0]
    display.open_window("http://distant:5006", system_bar=True, block=True)
    assert "--system-bar" in calls[1]


@pytest.mark.default
@pytest.mark.parametrize("block", [True, False])
def test_open_window_stops_its_server(window_command, monkeypatch, block):
    """The server started for a window is stopped when it closes."""
    servers = []
    serve = display.serve
    monkeypatch.setattr(
        display, "serve", lambda *a, **k: servers.append(serve(*a, **k)) or servers[-1]
    )
    window_command("")
    display.open_window(pn.pane.HTML("content"), block=block, remote=False)
    assert servers[0].url.startswith("http://127.0.0.1:")
    servers[0]._thread.join(timeout=20)
    assert not servers[0].running


@pytest.mark.default
def test_open_window_errors(window_command, monkeypatch):
    """A failing window, a wrong URL and a missing pywebview raise an error."""
    window_command("raise SystemExit(3)")
    with pytest.raises(RuntimeError, match="code 3"):
        display.open_window("http://distant:5006", block=True)
    for url in ("distant:5006", "file:///etc/hosts", "--help"):
        with pytest.raises(ValueError):
            display.open_window(url)
    monkeypatch.setattr(display.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match=r"scivianna\[window\]"):
        display.open_window("http://distant:5006")


@pytest.mark.default
@pytest.mark.parametrize("method", ["show", "serve", "open_window"])
def test_panel_methods(monkeypatch, method):
    """The panel methods call the display functions, with the panel name as default title."""
    calls = []
    monkeypatch.setattr(display, method, lambda *args, **kwargs: calls.append((args, kwargs)))
    panel = VisualizationPanel.__new__(VisualizationPanel)
    panel.panel_name = "My panel"

    getattr(panel, method)()
    getattr(panel, method)(title="Other")

    assert [args for args, _ in calls] == [(panel,), (panel,)]
    assert [kwargs["title"] for _, kwargs in calls] == ["My panel", "Other"]


@pytest.mark.default
@pytest.mark.parametrize(
    "platform, environment, expected",
    [
        ("linux", {"DISPLAY": ":0"}, False),
        ("linux", {"WAYLAND_DISPLAY": "wayland-0"}, False),
        ("linux", {}, True),
        ("linux", {"DISPLAY": "localhost:10.0", "SSH_CONNECTION": "a 1 b 22"}, True),
        ("win32", {}, False),
        ("win32", {"SSH_CONNECTION": "a 1 b 22"}, True),
    ],
)
def test_is_remote(monkeypatch, platform, environment, expected):
    """The user is on another computer in an SSH session, or if there is no display."""
    for name in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY", "DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(display.sys, "platform", platform)
    assert display._is_remote() == expected


@pytest.mark.default
@pytest.mark.parametrize("vscode", [True, False])
def test_open_window_remote(monkeypatch, capsys, vscode):
    """On a distant machine, the page opening the window is served, printed, and opened by VS Code."""
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    monkeypatch.setattr(display.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setenv("BROWSER", "browser.sh")
    monkeypatch.setenv("TERM_PROGRAM", "vscode" if vscode else "other")
    server = display.open_window(
        pn.pane.HTML("content"), title="<b>", width=900, block=False, remote=True
    )
    try:
        link = f"{server.url}/window?width=900&height=800"
        assert link in capsys.readouterr().out
        assert opened == ([link] if vscode else [])
        port = server.url.split(":")[-1]
        assert "<title>&lt;b&gt;</title>" in fetch(f"http://127.0.0.1:{port}/window")
    finally:
        server.stop()
