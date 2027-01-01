"""
scivianna:// links, opening a window on the computer of the user from the web page of a distant server.

Each server of :func:`scivianna.display.serve` has a /window page, which follows such a link. The
computer opening it must have registered the links once (Windows only)::

    python -m scivianna.display --register
"""

import html
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

SCHEME = "scivianna"
""" Scheme of the links
"""
LINK_PAGE = Path(__file__).parent / "window_ui" / "link.html"
""" Page following a link to the server providing it
"""
MIN_SIZE, MAX_SIZE = 200, 10000
""" Accepted window sizes, as any web site can provide a link
"""


def link_route(title: str) -> Tuple[str, Any]:
    """Returns the tornado route of the page opening the window.

    Parameters
    ----------
    title : str
        Window title

    Returns
    -------
    Tuple[str, Any]
        Path and request handler
    """
    from tornado.web import RequestHandler

    page = LINK_PAGE.read_text(encoding="utf-8").replace("{{title}}", html.escape(title))

    class LinkHandler(RequestHandler):
        """Provides the page."""

        def get(self):
            """Answers a GET request."""
            self.write(page)

    return "/window", LinkHandler


def parse_link(link: str) -> Dict[str, Any]:
    """Reads a link. It can come from any web site: only what is expected is accepted.

    Parameters
    ----------
    link : str
        Link, as scivianna://open?url=http://host:port&title=Title&width=1280&height=800

    Returns
    -------
    Dict[str, Any]
        The url, and the title, width, height and system_bar if provided

    Raises
    ------
    ValueError
        The link is not a valid one
    """
    parts = urlsplit(link)
    query = {key: values[-1] for key, values in parse_qs(parts.query).items()}
    if parts.scheme != SCHEME or parts.netloc != "open" or "url" not in query:
        raise ValueError(f"Expected {SCHEME}://open?url=http://host:port, found {link!r}.")

    values: Dict[str, Any] = {"url": query["url"]}
    if "title" in query:
        values["title"] = query["title"]
    for key in ("width", "height"):
        if key in query:
            values[key] = int(query[key])
            if not MIN_SIZE <= values[key] <= MAX_SIZE:
                raise ValueError(f"Invalid window {key}: {values[key]}.")
    if "system_bar" in query:
        values["system_bar"] = query["system_bar"] == "1"
    return values


def _registry_key(scheme: str) -> str:
    """Returns the registry key of a scheme, for the current user only: no admin right is needed."""
    if sys.platform != "win32":
        raise OSError("The scivianna:// links can only be registered on Windows.")
    return rf"Software\Classes\{scheme}"


def register(scheme: str = SCHEME) -> str:
    """Makes Windows open the links with this Python environment, for the current user.

    Parameters
    ----------
    scheme : str, optional
        Scheme of the links

    Returns
    -------
    str
        Registered command
    """
    key = _registry_key(scheme)
    import winreg

    # pythonw does not open a console.
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    python = pythonw if pythonw.exists() else sys.executable
    # Nothing following -- is read as an option.
    command = f'"{python}" -m scivianna.display -- "%1"'

    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key) as handle:
        winreg.SetValueEx(handle, "", 0, winreg.REG_SZ, "URL:Scivianna")
        winreg.SetValueEx(handle, "URL Protocol", 0, winreg.REG_SZ, "")
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf"{key}\shell\open\command") as handle:
        winreg.SetValueEx(handle, "", 0, winreg.REG_SZ, command)
    return command


def registered_command(scheme: str = SCHEME) -> Optional[str]:
    """Returns the command opening the links, None if they are not registered."""
    key = _registry_key(scheme)
    import winreg

    try:
        return winreg.QueryValue(winreg.HKEY_CURRENT_USER, rf"{key}\shell\open\command")
    except FileNotFoundError:
        return None


def unregister(scheme: str = SCHEME):
    """Removes what :func:`register` added, does nothing if the links are not registered."""
    key = _registry_key(scheme)
    import winreg

    for child in (r"\shell\open\command", r"\shell\open", r"\shell", ""):
        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, key + child)
        except FileNotFoundError:
            pass
