"""Integration test for the scivianna logo example."""

import numpy as np
import pytest

import scivianna.utils
from scivianna.constants import GEOMETRY, MESH
from scivianna_example.logo import logo

scivianna.utils._testing = True


def get_data(interface: logo.LogoInterface, caller: str = "API"):
    """Compute the interface data, the frame is not used by the interface."""
    return interface.compute_2D_data((1, 0, 0), (0, 1, 0), (0, 0, 0), 1.0, 1.0, None, {}, caller)


@pytest.fixture
def interface() -> logo.LogoInterface:
    """Interface in which the logo is loaded."""
    interface = logo.LogoInterface()
    interface.read_file(str(logo.LOGO_FILE), GEOMETRY)
    return interface


@pytest.mark.default
def test_logo_cells(interface):
    """Every part of the logo is found, and the data is only updated at the first call."""
    data, updated = get_data(interface)
    assert updated
    assert not get_data(interface)[1]
    data.check_valid()

    components = list(interface.get_value_dict(logo.COMPONENT, data.cell_ids, {}).values())
    assert components.count("eye") == 1
    assert components.count("tongue") == 1
    assert components.count("node") == len(logo.NODES)
    # 9 letters and the 2 dots of the i
    assert components.count("wordmark") == 11
    assert {"body", "head", "link"} <= set(components)


@pytest.mark.default
def test_logo_fields(interface):
    """The fields are defined on every cell, the values go from the blue tail to the red head."""
    cells = get_data(interface)[0].cell_ids

    for label in interface.get_labels():
        assert len(interface.get_value_dict(label, cells, {})) == len(cells)

    components = interface.get_value_dict(logo.COMPONENT, cells, {})
    values = interface.get_value_dict(logo.COLORMAP_VALUE, cells, {})
    assert all(0.0 <= value <= 1.0 for value in values.values())
    assert min(values[c] for c in cells if components[c] == "head") > 0.9
    assert min(values[c] for c in cells if components[c] == "body") < 0.1

    with pytest.raises(NotImplementedError):
        interface.get_value_dict("Unknown", cells, {})


@pytest.mark.default
def test_logo_without_text(interface):
    """The text is hidden by an option, and changing it updates the polygons."""
    frame = (1, 0, 0), (0, 1, 0), (0, 0, 0), 1.0, 1.0, None
    assert len(interface.compute_2D_data(*frame, {})[0].cell_ids) == len(interface.polygons)

    data, updated = interface.compute_2D_data(*frame, {logo.DISPLAY_TEXT: False})
    assert updated
    assert not interface.compute_2D_data(*frame, {logo.DISPLAY_TEXT: False})[1]
    assert len(data.cell_ids) == len(interface.polygons) - 11
    assert "wordmark" not in interface.get_value_dict(logo.COMPONENT, data.cell_ids, {}).values()
    assert interface.compute_2D_data(*frame, {})[1]


@pytest.mark.default
def test_logo_icons(tmp_path):
    """The icons are made with the matplotlib API."""
    from scivianna_example.logo.plot_api import ICON_FOLDER, ICON_SIZES, save_icons

    save_icons(tmp_path)
    for name in ["logo.svg", "logo_tile.svg", "logo.ico"]:
        assert (tmp_path / name).stat().st_size > 0
        assert (ICON_FOLDER / name).is_file()

    with logo.Image.open(tmp_path / "logo.ico") as image:
        assert image.info["sizes"] == {(size, size) for size in ICON_SIZES}


@pytest.mark.default
def test_logo_save_load(interface, tmp_path):
    """The mesh and the fields are restored from a saved file."""
    interface.save(tmp_path / "logo.pkl", True)
    restored = logo.LogoInterface()
    restored.load(tmp_path / "logo.pkl", True)

    data, restored_data = get_data(interface)[0], get_data(restored)[0]
    np.testing.assert_array_equal(data.cell_ids, restored_data.cell_ids)
    np.testing.assert_array_equal(data.cell_colors, restored_data.cell_colors)
    assert interface.fields == restored.fields


@pytest.mark.default
def test_logo_wrong_file(interface, tmp_path):
    """Files which are not the logo are refused."""
    logo.Image.new("RGB", (10, 10)).save(tmp_path / "other.png")

    with pytest.raises(ValueError):
        interface.read_file(str(tmp_path / "other.png"), GEOMETRY)
    with pytest.raises(ValueError):
        interface.read_file(str(logo.LOGO_FILE), "Unknown")


@pytest.mark.default
def test_logo_panel():
    """The panel displays every field."""
    layout, slaves = logo.make_panel(None, return_slaves=True)
    panel = layout.visualisation_panels["Scivianna logo"]

    try:
        assert panel.displayed_field == logo.COLORMAP_VALUE
        for label in [logo.IMAGE_COLORS, logo.COMPONENT, logo.AREA, MESH]:
            panel.set_field(label)
            assert panel.displayed_field == label

        panel.set_field(logo.IMAGE_COLORS)
        interface = logo.LogoInterface()
        interface.read_file(str(logo.LOGO_FILE), GEOMETRY)
        expected = interface.colors[np.asarray(panel.current_data.cell_ids, dtype=int)]
        np.testing.assert_allclose(np.asarray(panel.current_data.cell_colors), expected, atol=1)
    finally:
        for slave in slaves:
            slave.terminate()
