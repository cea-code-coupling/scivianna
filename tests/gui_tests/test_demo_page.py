"""Tests of the front page of the demonstrator."""

import panel as pn
import pytest

from scivianna.icon import get_icon
from scivianna.panel.demo import HOME, DemoApp, Demonstrator
from scivianna_example import demo as demo_module

pytestmark = pytest.mark.default


@pytest.fixture
def built():
    """Names of the created apps"""
    return []


@pytest.fixture
def demonstrator(built):
    """Demonstrator with three apps, the last one is not installed"""

    def build(name):
        built.append(name)
        return pn.Row(name)

    picture = demo_module.FOLDER / "image/demo/interface.jpg"
    return Demonstrator(
        [
            DemoApp(name, "Text", get_icon("home"), picture, lambda name=name: build(name), install)
            for name, install in (("Help", ""), ("A", ""), ("B", "pip install <b>"))
        ],
        "Title",
    )


def displayed(demonstrator):
    """Returns the names of the visible pages"""
    return [name for name, gui in demonstrator.guis.items() if gui.visible]


def test_apps_created_when_opened(demonstrator, built):
    """An app is created once, the first time it is opened from a card or from the dial"""
    assert built == [] and displayed(demonstrator) == [HOME]

    demonstrator.home.chosen = "A"
    assert built == ["A"] and displayed(demonstrator) == ["A"]
    assert demonstrator.menu.value["label"] == "A"

    items = {item["label"]: item for item in demonstrator.menu.items}
    demonstrator.menu.value = items[HOME]
    assert displayed(demonstrator) == [HOME]
    demonstrator.home.chosen = "A"
    assert built == ["A"] and displayed(demonstrator) == ["A"]


def test_missing_packages(demonstrator, built):
    """An app whose packages are missing is presented, but can not be opened"""
    assert [item["label"] for item in demonstrator.menu.items] == ["A", HOME, "Help"]
    assert "pip install &lt;b&gt;" in demonstrator.home.content
    with pytest.raises(ValueError):
        demonstrator.open("B")
    assert built == []


def test_example_files():
    """Each example has its icon, its description and a picture for each theme"""
    for example in demo_module.EXAMPLES:
        assert get_icon(example.icon)
        assert (demo_module.FOLDER / example.description).is_file()
        for theme in ("light", "dark"):
            assert (demo_module.FOLDER / f"image/demo/{example.picture}_{theme}.jpg").is_file()
