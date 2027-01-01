"""
Moves, resizes and snapping of a window without system title bar on Windows, adapted from the ocbox manager.

Windows only snaps and maximizes properly (next to the taskbar) a window having a caption and a sizing
frame. Both are given to the window, and its whole area to the page for them to stay out of sight.
"""

import ctypes
from ctypes import wintypes

# Own handles, as the types set below would otherwise apply to every user of ctypes.windll.
user32 = ctypes.WinDLL("user32")
shell32 = ctypes.WinDLL("shell32")

LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(
    LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
)

WM_STYLECHANGING, WM_NCDESTROY, WM_NCCALCSIZE, WM_NCLBUTTONDOWN = 0x007C, 0x0082, 0x0083, 0x00A1
GWL_STYLE, GWLP_WNDPROC = -16, -4
VK_LBUTTON = 0x01
SNAP_STYLE = 0x00C00000 | 0x00040000 | 0x00020000 | 0x00010000
""" WS_CAPTION, WS_THICKFRAME, WS_MINIMIZEBOX, WS_MAXIMIZEBOX
"""
FRAME_CHANGED = 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020
""" SWP_NOSIZE, SWP_NOMOVE, SWP_NOZORDER, SWP_NOACTIVATE, SWP_FRAMECHANGED
"""
SM_CXSIZEFRAME, SM_CYSIZEFRAME, SM_CXPADDEDBORDER = 32, 33, 92
MONITOR_DEFAULTTONEAREST = 2
ABM_GETAUTOHIDEBAREX = 11
AUTOHIDE_GAP = 2
""" Pixels left on the edge of an auto-hidden taskbar, for it to come up
"""
HIT = {
    "caption": 2,
    "left": 10,
    "right": 11,
    "top": 12,
    "topleft": 13,
    "topright": 14,
    "bottom": 15,
    "bottomleft": 16,
    "bottomright": 17,
}
""" Parts of a window, as answered by WM_NCHITTEST
"""


class MonitorInfo(ctypes.Structure):
    """MONITORINFO structure."""

    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


class AppBarData(ctypes.Structure):
    """APPBARDATA structure."""

    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("hWnd", wintypes.HWND),
        ("uCallbackMessage", wintypes.UINT),
        ("uEdge", wintypes.UINT),
        ("rc", wintypes.RECT),
        ("lParam", wintypes.LPARAM),
    ]


class StyleStruct(ctypes.Structure):
    """STYLESTRUCT structure."""

    _fields_ = [("styleOld", wintypes.DWORD), ("styleNew", wintypes.DWORD)]


# The 32 bits Windows does not have the Ptr functions.
_set_long = getattr(user32, "SetWindowLongPtrW", None) or user32.SetWindowLongW
_get_long = getattr(user32, "GetWindowLongPtrW", None) or user32.GetWindowLongW
_set_long.restype = _get_long.restype = ctypes.c_ssize_t
_set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
_get_long.argtypes = [wintypes.HWND, ctypes.c_int]

user32.CallWindowProcW.restype = LRESULT
user32.CallWindowProcW.argtypes = [
    ctypes.c_void_p,
    wintypes.HWND,
    wintypes.UINT,
    wintypes.WPARAM,
    wintypes.LPARAM,
]
user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND] + [ctypes.c_int] * 4 + [wintypes.UINT]
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
user32.GetAsyncKeyState.restype = ctypes.c_short
user32.IsZoomed.argtypes = [wintypes.HWND]
user32.MonitorFromWindow.restype = wintypes.HMONITOR
user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(MonitorInfo)]
user32.GetDpiForWindow.argtypes = [wintypes.HWND]
user32.GetSystemMetricsForDpi.argtypes = [ctypes.c_int, wintypes.UINT]
shell32.SHAppBarMessage.restype = ctypes.c_size_t
shell32.SHAppBarMessage.argtypes = [wintypes.DWORD, ctypes.POINTER(AppBarData)]
shell32.SetCurrentProcessExplicitAppUserModelID.restype = ctypes.c_long
shell32.SetCurrentProcessExplicitAppUserModelID.argtypes = [wintypes.LPCWSTR]

_procedures = {}
""" Window handle: (our window procedure, the previous one). Also keeps ours alive.
"""


def set_app_id(name: str) -> bool:
    """Separates the windows of this process from the Python ones in the taskbar.

    Otherwise, the taskbar displays the Python icon. To be called before creating a window.

    Parameters
    ----------
    name : str
        Application name, shared by all its processes

    Returns
    -------
    bool
        False if refused by Windows
    """
    return shell32.SetCurrentProcessExplicitAppUserModelID(name) >= 0


def start_drag(hwnd: int, where: str) -> bool:
    """Has Windows move or resize the window, as if its frame was pressed.

    To be called in the window thread, which holds the mouse capture to release.

    Parameters
    ----------
    hwnd : int
        Window handle
    where : str
        Key of HIT: "caption" to move the window, or an edge or a corner

    Returns
    -------
    bool
        False if the mouse button is already released
    """
    if not user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000:
        return False
    cursor = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(cursor))
    user32.ReleaseCapture()
    position = (cursor.x & 0xFFFF) | ((cursor.y & 0xFFFF) << 16)
    return bool(user32.PostMessageW(hwnd, WM_NCLBUTTONDOWN, HIT[where], position))


def _fit_maximized(hwnd: int, area: wintypes.RECT):
    """Removes from a maximized window what Windows puts beyond the screen, and the taskbar gap."""
    dpi = user32.GetDpiForWindow(hwnd) or 96
    padding = user32.GetSystemMetricsForDpi(SM_CXPADDEDBORDER, dpi)
    dx = user32.GetSystemMetricsForDpi(SM_CXSIZEFRAME, dpi) + padding
    dy = user32.GetSystemMetricsForDpi(SM_CYSIZEFRAME, dpi) + padding

    monitor = MonitorInfo(cbSize=ctypes.sizeof(MonitorInfo))
    user32.GetMonitorInfoW(
        user32.MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), ctypes.byref(monitor)
    )
    gaps = []
    for edge in range(4):  # left, top, right, bottom
        bar = AppBarData(cbSize=ctypes.sizeof(AppBarData), uEdge=edge, rc=monitor.rcMonitor)
        hidden_bar = shell32.SHAppBarMessage(ABM_GETAUTOHIDEBAREX, ctypes.byref(bar))
        gaps.append(AUTOHIDE_GAP if hidden_bar else 0)

    area.left += dx + gaps[0]
    area.top += dy + gaps[1]
    area.right -= dx + gaps[2]
    area.bottom -= dy + gaps[3]


def _window_procedure(hwnd, message, wparam, lparam):
    """Handles the messages keeping the frame out of sight, and forwards the others."""
    previous = _procedures[hwnd][1]
    if message == WM_NCCALCSIZE:
        if wparam and user32.IsZoomed(hwnd):
            _fit_maximized(hwnd, wintypes.RECT.from_address(lparam))
        return 0
    if message == WM_STYLECHANGING and ctypes.c_int(wparam & 0xFFFFFFFF).value == GWL_STYLE:
        # WinForms sets the borderless style again on some changes.
        StyleStruct.from_address(lparam).styleNew |= SNAP_STYLE
    elif message == WM_NCDESTROY:
        _set_long(hwnd, GWLP_WNDPROC, previous)
        result = user32.CallWindowProcW(previous, hwnd, message, wparam, lparam)
        del _procedures[hwnd]
        return result
    return user32.CallWindowProcW(previous, hwnd, message, wparam, lparam)


def enable_snap(hwnd: int) -> bool:
    """Lets Windows snap, maximize and resize the window. To be called in the window thread.

    Parameters
    ----------
    hwnd : int
        Window handle

    Returns
    -------
    bool
        False if already done or refused by Windows
    """
    if hwnd in _procedures:
        return False
    previous = _get_long(hwnd, GWLP_WNDPROC)
    if not previous:
        return False

    procedure = WNDPROC(_window_procedure)
    _procedures[hwnd] = (procedure, previous)
    if not _set_long(hwnd, GWLP_WNDPROC, ctypes.cast(procedure, ctypes.c_void_p).value):
        del _procedures[hwnd]
        return False
    _set_long(hwnd, GWL_STYLE, _get_long(hwnd, GWL_STYLE) | SNAP_STYLE)
    user32.SetWindowPos(hwnd, None, 0, 0, 0, 0, FRAME_CHANGED)
    return True
