"""Unit tests of the window without title bar."""

import socket
import sys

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
    window_api = window.WindowApi()
    window_api._window = FakeWindow()
    return window_api


@pytest.mark.default
def test_only_window_functions_given_to_the_page(api):
    """The displayed page, maybe from a distant server, only gets the title bar functions."""
    public = {name for name in dir(api) if not name.startswith("_")}
    assert public == {"minimize", "toggle_maximize", "close", "start_drag"}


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
def test_controls_added_at_each_load(api):
    """The controls are complete scripts, and a reloaded page knows the window is maximized."""
    api._on_loaded()
    api._set_maximized(True)
    api._on_loaded()
    scripts = [call[1] for call in api._window.calls]
    assert "EDGES" not in scripts[0] and '"bottomright"].map' in scripts[0]
    assert scripts[2] == scripts[0]
    assert "true" in scripts[3]


@pytest.mark.default
def test_reachable():
    """A server that can't be reached is detected, the window then keeps its title bar."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        assert window._reachable(url)
    assert not window._reachable(url)
    assert not window._reachable("http://127.0.0.1:not_a_port")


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
