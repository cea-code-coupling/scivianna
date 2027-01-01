"""Unit tests of the scivianna:// links."""

import sys

import pytest

from scivianna import display, window, window_link


@pytest.fixture
def opened(monkeypatch):
    """Windows opened by the program."""
    calls = []
    monkeypatch.setattr(display.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(window, "run_window", lambda *args, **kwargs: calls.append((args, kwargs)))
    return calls


@pytest.mark.default
def test_link_opens_window(opened):
    """The program opens the server of a link, with or without the / added by some browsers."""
    display.main(
        ["--", "scivianna://open?width=900&system_bar=1&url=http%3A%2F%2Fhost%3A5006%2F&title=My+title"]
    )
    display.main(["--", "SciVianna://open/?url=http%3A%2F%2Fhost%3A5006%2F"])
    assert opened == [
        (("http://host:5006/", "My title", 900, 800), {"system_bar": True}),
        (("http://host:5006/", "Scivianna", 1280, 800), {"system_bar": False}),
    ]


@pytest.mark.default
@pytest.mark.parametrize(
    "link",
    [
        "scivianna://open",
        "scivianna://other?url=http://host",
        "scivianna://open?url=file:///etc/hosts",
        "scivianna://open?url=javascript:alert(1)",
        "scivianna://open?url=http://host&width=5",
        "scivianna://open?url=http://host&height=a",
        "--register",
    ],
)
def test_wrong_links_refused(opened, link):
    """A link, which any web site can provide, only opens a web page, and is never an option."""
    with pytest.raises(SystemExit):
        display.main(["--", link])
    assert not opened


@pytest.mark.default
def test_errors_shown_without_console(opened, monkeypatch):
    """The errors are shown in a message box by pythonw, which has no console."""
    messages = []
    monkeypatch.setattr(display, "_message_box", messages.append)
    monkeypatch.setattr(sys, "stderr", None)

    def fail(*args, **kwargs):
        """Fails to open a window."""
        raise RuntimeError("no toolkit")

    with pytest.raises(SystemExit):
        display.main(["--", "scivianna://other"])
    monkeypatch.setattr(window, "run_window", fail)
    with pytest.raises(SystemExit):
        display.main(["--", "scivianna://open?url=http://host"])
    assert "scivianna://other" in messages[0]
    assert "no toolkit" in messages[1]


@pytest.mark.default
@pytest.mark.skipif(sys.platform == "win32", reason="Registers the links")
def test_register_refused_out_of_windows(opened, capsys):
    """The links can only be registered on Windows."""
    with pytest.raises(SystemExit):
        display.main(["--register"])
    assert "only be registered on Windows" in capsys.readouterr().err


@pytest.mark.default
@pytest.mark.skipif(sys.platform != "win32", reason="Windows registry")
def test_register():
    """The links are registered and removed, with another scheme to keep the one of the user."""
    scheme = "scivianna-test"
    try:
        command = window_link.register(scheme)
        assert command.endswith('-m scivianna.display -- "%1"')
        assert window_link.registered_command(scheme) == command
    finally:
        window_link.unregister(scheme)
    assert window_link.registered_command(scheme) is None
    window_link.unregister(scheme)
