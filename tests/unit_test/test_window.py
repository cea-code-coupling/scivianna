"""Unit tests of the window with its own top bar."""

import http.server
import re
import sys
import threading

import pytest

from scivianna import window


class FakeWindow:
    """Records the calls made to a pywebview window."""

    native = object()

    def __init__(self):
        """Fake window constructor."""
        self.calls = []

    def __getattr__(self, name):
        """Returns a function recording its call."""
        return lambda *args: self.calls.append((name, *args))


@pytest.fixture
def api():
    """Window functions linked to a fake window."""
    window_api = window.WindowApi("http://distant:5006", "Title")
    window_api._window = FakeWindow()
    return window_api


@pytest.mark.default
def test_only_bar_functions_exposed(api):
    """The bar only gets the functions it needs."""
    public = {name for name in dir(api) if not name.startswith("_")}
    assert public == {"get_page", "minimize", "toggle_maximize", "close", "start_drag"}


@pytest.mark.default
def test_maximize_follows_the_window_state(api):
    """The maximize button restores a window maximized by any means."""
    api.toggle_maximize()
    api._set_maximized(True)
    api.toggle_maximize()
    assert [call[0] for call in api._window.calls] == ["maximize", "run_js", "restore"]


@pytest.mark.default
def test_start_drag_refused(api):
    """An unknown edge, or the edge of a maximized window, is not sent to the system."""
    assert not api.start_drag("unknown")
    api._set_maximized(True)
    assert not api.start_drag("left")


@pytest.mark.default
@pytest.mark.parametrize(
    "url, server",
    [
        ("http://distant:5006/app", "distant:5006"),
        ("https://user:secret@distant", "distant"),
        ("http://127.0.0.1:5006", ""),
        ("http://localhost:5006", ""),
    ],
)
def test_server_named_if_distant(url, server):
    """The bar names a distant server, without the credentials of its url."""
    page = window.WindowApi(url, "Title").get_page()
    logo = page.pop("logo")
    assert page == {"url": url, "title": "Title", "server": server}
    assert logo.startswith("data:image/svg+xml;base64,")


@pytest.mark.default
def test_bar_page_uses_the_exposed_functions(api):
    """The page of the bar is found, and only calls existing functions and edges."""
    page = window.BAR_PAGE.read_text(encoding="utf-8")
    assert set(re.findall(r'data-do="(\w+)"', page)) == {"minimize", "toggle_maximize", "close"}
    assert set(re.findall(r'<div class="grip" data-edge="(\w+)"', page)) == set(window.EDGES)


@pytest.mark.default
@pytest.mark.parametrize("system_bar", [True, False])
def test_window_icon(monkeypatch, system_bar):
    """The window has the scivianna icon, with both bars. It includes the sizes of the task bar."""
    from unittest.mock import MagicMock

    from PIL import Image

    webview = MagicMock()
    monkeypatch.setitem(sys.modules, "webview", webview)
    monkeypatch.setattr(window, "_can_be_framed", lambda url: True)
    window.run_window("http://127.0.0.1:5006", "Title", 800, 600, system_bar=system_bar)

    icon = webview.start.call_args.kwargs["icon"]
    with Image.open(icon) as image:
        assert image.format == "ICO"
        assert {(16, 16), (24, 24), (32, 32), (48, 48)} <= image.info["sizes"]


@pytest.mark.default
@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_win32_app_id():
    """Windows accepts the application name."""
    from scivianna import window_win32

    assert window_win32.set_app_id(window.APP_ID)


@pytest.mark.default
@pytest.mark.parametrize(
    "status, headers, expected",
    [
        (200, {}, True),
        (405, {}, True),
        (200, {"X-Frame-Options": "SAMEORIGIN"}, False),
        (403, {"Content-Security-Policy": "default-src *; frame-ancestors 'self'"}, False),
    ],
)
def test_can_be_framed(status, headers, expected):
    """A server refusing to be in a frame, or not answering, is displayed with the system bar."""

    class Handler(http.server.BaseHTTPRequestHandler):
        """Answers with the given status and headers."""

        def do_HEAD(self):
            """Answers a HEAD request."""
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()

        def log_message(self, *args):
            """Logs nothing."""

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert window._can_be_framed(url) == expected
    finally:
        server.shutdown()
        server.server_close()
    assert not window._can_be_framed(url)


@pytest.mark.default
@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_win32_snap():
    """A borderless Windows window gets the styles to be snapped, without a visible frame."""
    import ctypes
    from ctypes import wintypes

    from scivianna import window_win32

    user32 = window_win32.user32
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.CreateWindowExW.argtypes = (
        [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD]
        + [ctypes.c_int] * 4
        + [wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
    )
    user32.DestroyWindow.argtypes = [wintypes.HWND]
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    popup = 0x80000000
    hwnd = user32.CreateWindowExW(0, "STATIC", "test", popup, 10, 10, 400, 300, None, None, None, None)
    assert hwnd

    def client_size():
        """Size of the area given to the page."""
        area = wintypes.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(area))
        return area.right, area.bottom

    try:
        assert window_win32.enable_snap(hwnd)
        assert not window_win32.enable_snap(hwnd)
        style = window_win32._get_long(hwnd, window_win32.GWL_STYLE)
        assert style & window_win32.SNAP_STYLE == window_win32.SNAP_STYLE
        assert client_size() == (400, 300)

        user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
        assert user32.IsZoomed(hwnd)
        assert client_size() > (400, 300)

        assert not window_win32.start_drag(hwnd, "caption")
    finally:
        user32.DestroyWindow(hwnd)
    assert hwnd not in window_win32._procedures
