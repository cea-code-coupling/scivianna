"""Tests for the frames of the layouts: split, close, slaves, links, save and restore."""

import html

import panel as pn
import pytest

import scivianna.utils
from scivianna.component.overlay_component import Overlay
from scivianna.enums import UpdateEvent
from scivianna.extension.field_selector import FieldSelector
from scivianna.extension.file_loader import FileLoader
from scivianna.extension.layout import NewSlaveForm
from scivianna.layout.split import SplitDirection, SplitItem, SplitLayout
from scivianna.panel.empty_panel import EmptyPanel
from scivianna.panel.panel_2d import Panel2D
from scivianna.panel.panel_kinds import get_panel_kinds, make_panel
from scivianna.slave import ComputeSlave

pytest.importorskip("medcoupling")
pytestmark = pytest.mark.medcoupling

from pathlib import Path

from scivianna.constants import GEOMETRY, X, Y, Z
from scivianna.interface.med_interface import MEDInterface

import scivianna.input_file

MED_FILE = Path(scivianna.input_file.__file__).parent / "power.med"
FIELD = "INTEGRATED_POWER"


@pytest.fixture(autouse=True)
def testing_mode(monkeypatch):
    """The callbacks are run directly, as there is no page.

    The time widget sets the current document, it is restored for the next tests."""
    monkeypatch.setattr(scivianna.utils, "_testing", True)
    curdoc = pn.state.curdoc
    pn.state.curdoc = None
    yield
    pn.state.curdoc = curdoc


@pytest.fixture
def layout():
    """Two views, A and B, sharing a slave"""
    slave = ComputeSlave(MEDInterface)
    slave.read_file(str(MED_FILE), GEOMETRY)
    panel_a, panel_b = Panel2D(slave, name="A"), Panel2D(slave, name="B")
    for panel in (panel_a, panel_b):
        panel.set_field(FIELD)
    panel_b.set_coordinates(u=X, v=Z)
    layout = SplitLayout(SplitItem(panel_a, panel_b, SplitDirection.VERTICAL))
    yield layout
    for slave in layout.slaves:
        slave.terminate()


def visible_buttons(panel):
    """Names of the displayed buttons of a frame"""
    return [name for name, button in panel.view_buttons.items() if button.visible]


def tool_names(layout):
    """Names of the tools displayed in the rail"""
    return [button.description for button, _ in layout.gui.buttons if button.visible]


def test_select_keeps_tool(layout):
    """A click on a name line selects the view, the same tool stays open for the new view"""
    colors_a = next(t for t in layout.gui.buttons if t[0].description == "Colors" and t[0].visible)
    layout.gui.press_tool(None, colors_a)

    layout.visualisation_panels["B"].figure.picked += 1

    assert layout.current_frame == "B"
    assert layout.gui.open
    assert layout.gui.active_extension[0].description == "Colors"
    assert layout.gui.active_extension[0] in layout.button_columns["B"]
    assert not colors_a[1].visible and layout.gui.active_extension[1].visible
    assert "<b" in layout.gui.subject_pane.object and ">B</b>" in layout.gui.subject_pane.object


def test_select_keeps_settings_closed(layout):
    """Selecting a view does not open the settings"""
    layout.gui.open = False
    layout.set_to_frame("B")
    assert not layout.gui.open


def test_names_hidden_with_settings(layout):
    """The names and the outline are hidden with the settings, unless the user keeps them"""
    figure = layout.visualisation_panels["A"].figure
    assert figure.header_display != "none"

    layout.gui.press_tool(None, layout.gui.active_extension)
    assert not layout.gui.open and not layout.gui.settings.visible
    assert figure.header_display == "none" and figure.figure_height == "100%"
    assert figure.styles == layout.visualisation_panels["B"].figure.styles

    layout.layout_extension.keep_names_switch.value = True
    assert figure.header_display != "none"
    assert figure.styles != layout.visualisation_panels["B"].figure.styles


def test_split_then_choose(layout):
    """A split adds an empty frame, filled by choosing a slave then a panel type"""
    name = layout.split("A", SplitDirection.HORIZONTAL)
    empty = layout.visualisation_panels[name]
    assert isinstance(empty, EmptyPanel)
    assert layout.current_frame == name
    assert tool_names(layout) == ["Layout"]
    assert layout.split_item.panel_1.panel_1.panel_name == "A"
    assert layout.split_item.panel_1.panel_2 is empty
    assert layout.split_item.panel_1.direction == SplitDirection.HORIZONTAL

    slave = layout.slaves[0]
    empty.choose_slave(slave)
    assert [b.label for b in layout.layout_extension.kind_row] == get_panel_kinds(slave)

    empty._choice_callback(empty, slave, "2D")
    panel = layout.visualisation_panels[name]
    assert isinstance(panel, Panel2D) and panel.slave is slave
    assert panel.displayed_field == FIELD
    assert panel.current_data is not None
    assert panel.update_event == UpdateEvent.CLIC
    assert "Colors" in tool_names(layout)
    assert layout.split_item.panel_1.panel_2 is panel


def test_close(layout):
    """The neighbour of a closed frame takes its place, the shared slave keeps running"""
    with pytest.raises(ValueError):
        layout.close_panel("unknown")
    n_buttons = len(layout.gui.buttons) - len(layout.button_columns["A"])

    layout.close_panel("A")

    assert list(layout.visualisation_panels) == ["B"]
    assert layout.current_frame == "B"
    assert layout.split_item is layout.visualisation_panels["B"]
    assert len(layout.gui.buttons) == n_buttons
    assert FIELD in layout.slaves[0].get_labels()
    assert visible_buttons(layout.visualisation_panels["B"]) == ["split_right", "split_below"]
    with pytest.raises(ValueError):
        layout.close_panel("B")


def test_close_nested(layout):
    """Closing a frame of a nested split keeps the others in place"""
    name = layout.split("B", SplitDirection.HORIZONTAL)
    layout.close_panel("B")
    assert layout.split_item.panel_1.panel_name == "A"
    assert layout.split_item.panel_2.panel_name == name


def test_enlarge(layout):
    """An enlarged frame is the only one displayed, then they are all displayed again"""
    layout.enlarge("B")
    assert layout.current_frame == "B"
    assert layout.main_frame[1].objects == [layout.visualisation_panels["B"].figure]
    assert visible_buttons(layout.visualisation_panels["B"]) == ["enlarge"]
    assert layout.visualisation_panels["B"].view_buttons["enlarge"].description == "Show all views"

    layout.enlarge("B")
    assert len(layout.main_frame[1].objects) == 2
    assert "close" in visible_buttons(layout.visualisation_panels["B"])


def test_sizes_kept(layout):
    """The size given to the frames is kept when they are rebuilt"""
    layout.main_frame[1].sizes = (20, 80)
    layout.split("B")
    assert layout.split_item.factor == pytest.approx(0.2)
    assert layout.main_frame[1].sizes == (20, 80)


def test_set_slave(layout):
    """A frame keeps its slice when its slave changes, and can be emptied"""
    slave = ComputeSlave(MEDInterface)
    slave.read_file(str(MED_FILE), GEOMETRY)
    layout.add_slave(slave)
    assert list(layout.slave_names()) == ["MED · power.med", "MED · power.med (2)"]

    layout.set_to_frame("B")
    layout.layout_extension.slave_select.value = slave
    panel = layout.visualisation_panels["B"]
    assert panel.slave is slave
    assert tuple(panel.v) == tuple(Z)
    assert layout.visualisation_panels["A"].slave is not slave

    with pytest.raises(ValueError):
        layout.remove_slave(slave)
    with pytest.raises(ValueError):
        layout.set_slave("B", slave, "Table")

    layout.layout_extension.slave_select.value = None
    assert isinstance(layout.visualisation_panels["B"], EmptyPanel)
    layout.visualisation_panels["B"].choose_slave(slave)
    assert layout.layout_extension.remove_slave_button.visible
    layout.layout_extension.remove_slave()
    assert len(layout.slaves) == 1
    assert layout.visualisation_panels["B"].chosen_slave is None


def test_make_panel_unknown_kind(layout):
    """A slave can not be displayed in a panel type it does not support"""
    with pytest.raises(ValueError):
        make_panel(layout.slaves[0], "Graph", "C")


def test_new_slave_form(layout, tmp_path):
    """The form asks the files of the code, reports the unreadable ones, then gives the slave"""
    created = []
    form = NewSlaveForm(layout, created.append, lambda: None)
    form.code_select.value = MEDInterface
    assert len(form.file_column) == 2 and form.create_button.disabled

    wrong_file = tmp_path / "wrong.med"
    wrong_file.write_text("not a med file")
    form.set_file(GEOMETRY, str(wrong_file))
    assert not form.create_button.disabled
    form.create()
    assert created == [] and "can&#x27;t be read" in form.message.object

    form.set_file(GEOMETRY, str(MED_FILE))
    form.create()
    assert len(created) == 1 and FIELD in created[0].get_labels()
    created[0].terminate()


def test_new_slave_in_views(layout):
    """A new slave is displayed in a filled frame, or only selected in an empty one"""
    for name in ("A", layout.split("B")):
        layout.set_to_frame(name)
        layout.layout_extension.open_new_slave()
        slave = ComputeSlave(MEDInterface)
        slave.read_file(str(MED_FILE), GEOMETRY)
        layout.layout_extension.use_new_slave(slave)
        assert layout.layout_extension.new_slave_button.visible
        assert any(known is slave for known in layout.slaves)
        panel = layout.visualisation_panels[name]
        assert (panel.slave if name == "A" else panel.chosen_slave) is slave


def test_rename(layout):
    """The name of a view changes everywhere, a used name is refused"""
    layout.layout_extension.name_input.value = "<C>"
    assert list(layout.visualisation_panels) == ["<C>", "B"]
    assert layout.current_frame == "<C>"
    title = layout.visualisation_panels["<C>"].title_typo.object
    assert "<" not in title and html.unescape(title) == "**<C>**"
    layout.layout_extension.name_input.value = "B"
    assert layout.layout_extension.name_input.value == "<C>"
    layout.split("<C>")


def test_links(layout):
    """The switches edit the events of the selected view, and keep the ones they do not display"""
    panel = layout.visualisation_panels["A"]
    panel.update_event = [UpdateEvent.PERIODIC, UpdateEvent.CLIC]
    layout.refresh()
    extension = layout.layout_extension
    assert extension.click_switch.value and not extension.axes_switch.value
    extension.click_switch.value = False
    extension.axes_switch.value = True
    extension.field_switch.value = True
    assert panel.update_event == [UpdateEvent.PERIODIC, UpdateEvent.AXES_CHANGE]
    assert panel.sync_field
    assert layout.visualisation_panels["B"].update_event == UpdateEvent.RECOMPUTE


def test_file_load_updates_shared_views(layout):
    """Loading a file updates the other views of the same slave"""
    calls = []
    panel_b = layout.visualisation_panels["B"]
    panel_b.trigger_on_file_load = lambda path, label: calls.append((path, label))
    loader = next(
        e for e in layout.visualisation_panels["A"].extensions if isinstance(e, FileLoader)
    )
    loader.file_browsers[GEOMETRY].selected_file = str(MED_FILE)
    assert calls == [(str(MED_FILE), GEOMETRY)]
    assert "power.med" in loader.loaded_names[GEOMETRY].object


def test_fixed_panels(layout):
    """The panels fed by a coupling can not be closed, renamed or given another slave"""
    layout.add_time_widget()
    with pytest.raises(ValueError):
        layout.close_panel("A")
    with pytest.raises(ValueError):
        layout.set_slave("A", None)
    with pytest.raises(ValueError):
        layout.rename_panel("A", "C")
    assert layout.layout_extension.name_input.disabled
    assert layout.layout_extension.fixed_note.visible
    name = layout.split("A")
    assert not layout.layout_extension.fixed_note.visible
    assert not layout.layout_extension.name_input.disabled
    layout.recompute_all()
    layout.close_panel(name)


def test_duplicate_keeps_slice(layout):
    """The copy of a view displays the same slice"""
    layout.set_to_frame("B")
    layout.duplicate(True)
    copy = layout.visualisation_panels["B - 2"]
    assert tuple(copy.v) == tuple(Z) and tuple(copy.origin) == tuple(
        layout.visualisation_panels["B"].origin
    )


def test_log_scale_refused(layout, monkeypatch):
    """The scale is set back to linear if the field has null values"""

    class Notifications:
        """Stores the messages"""

        messages = []

        def error(self, message, duration=0):
            """Store an error"""
            self.messages.append(message)

    notifications = Notifications()
    monkeypatch.setattr(type(pn.state), "notifications", property(lambda _: notifications))
    selector = next(
        e for e in layout.visualisation_panels["A"].extensions if isinstance(e, FieldSelector)
    )
    selector.log_scale.value = True
    assert not selector.log_scale.value
    assert len(notifications.messages) == 1


def test_save_restore(layout, tmp_path):
    """Sizes, empty frames, unused and shared slaves are restored"""
    extra = ComputeSlave(MEDInterface)
    extra.read_file(str(MED_FILE), GEOMETRY)
    layout.add_slave(extra)
    empty = layout.split("B", SplitDirection.HORIZONTAL)
    layout.main_frame[1].sizes = (30, 70)
    layout.keep_names = True

    restored = SplitLayout.restore_from_zip(layout.save_to_zip(tmp_path / "layout.zip"))
    try:
        assert list(restored.visualisation_panels) == ["A", "B", empty]
        assert restored.current_frame == empty
        assert isinstance(restored.visualisation_panels[empty], EmptyPanel)
        assert restored.split_item.factor == pytest.approx(0.3)
        assert restored.keep_names
        assert len(restored.slaves) == 2
        assert len(restored.visualisation_panels[empty]._slaves) == 2
        panels = restored.visualisation_panels
        assert panels["A"].slave is panels["B"].slave
        assert panels["A"].displayed_field == FIELD
        assert tuple(panels["B"].v) == tuple(Z)
    finally:
        for slave in restored.slaves:
            slave.terminate()


def test_theme():
    """Only known themes are accepted"""
    from scivianna import theme

    with pytest.raises(ValueError):
        theme.set_theme("blue")
    config_theme = pn.config.theme
    try:
        theme.set_theme("dark")
        assert theme.get_theme() == "dark"
        assert theme.colors["surface"] == theme.THEMES["dark"]["surface"]
    finally:
        theme.set_theme("light")
        pn.config.theme = config_theme


def test_overlay_buttons():
    """The name line is hidden until a layout shows it"""
    overlay = Overlay(figure=pn.Row(), title=pn.Row(), subtitle=pn.Row(), tools=pn.Row())
    overlay.show_buttons()
    assert overlay.figure_height == "calc(100% - 36px)"
    overlay.hide_buttons()
    assert overlay.header_display == "none"


def test_range_events(layout, monkeypatch):
    """The page knows which panels follow the range, a range already displayed is not recomputed"""
    panel = layout.visualisation_panels["A"]
    assert not panel.figure.range_events
    panel.update_event = [UpdateEvent.CLIC, UpdateEvent.RANGE_CHANGE]
    assert panel.figure.range_events

    calls = []
    monkeypatch.setattr(panel, "_schedule_recompute", lambda: calls.append(panel.size_u))
    panel.ranges_callback(0.0, 2.0, 0.0, 1.0)
    panel.ranges_callback(0.0, 2.0, 0.0, 1.0)
    assert calls == [2.0]
    panel.ranges_callback(0.5, 2.5, 0.0, 1.0)
    assert calls == [2.0, 2.0]

    panel.update_event = UpdateEvent.CLIC
    assert not panel.figure.range_events


def test_grid_range_while_hidden():
    """A hidden plot has a null size, its range can still be set"""
    from scivianna.plotter_2d.grid.bokeh import Bokeh2DGridPlotter

    plotter = Bokeh2DGridPlotter()
    plotter.get_resolution = lambda: (0, 0)
    plotter.set_range((0.0, 2.0), (0.0, 1.0))
    assert (plotter.figure.x_range.start, plotter.figure.x_range.end) == (0.0, 2.0)
    assert (plotter.figure.y_range.start, plotter.figure.y_range.end) == (0.0, 1.0)


def test_resize_settings(layout):
    """The settings take the width chosen by the user, and their widgets follow it"""
    gui = layout.gui
    gui.open = False
    assert not gui.edge.visible
    gui.open = True
    assert gui.edge.visible

    gui.edge.size = 420
    assert gui.settings.width == 420
    gui.open = False
    gui.open = True
    assert gui.settings.width == 420

    for _, column in gui.buttons:
        assert not [w for w in column.select() if (w.width or 0) >= gui.edge.smallest]


@pytest.mark.pyvista
def test_fixed_panel_type(layout):
    """The type of a panel fed by a coupling can change: its name, slave and slice are kept"""
    pytest.importorskip("scivianna_vtk")
    layout.set_to_frame("B")
    layout.add_time_widget()
    slave = layout.visualisation_panels["B"].slave
    axes = [tuple(layout.visualisation_panels["B"].u), tuple(layout.visualisation_panels["B"].v)]
    buttons = {b.label: b for b in layout.layout_extension.kind_row}
    assert not buttons["3D"].disabled

    for kind in ("3D", "2D"):
        layout.set_slave("B", slave, kind)
        panel = layout.get_panel("B")
        assert type(panel).__name__ == f"Panel{kind}" and panel.slave is slave
        assert [tuple(panel.u), tuple(panel.v)] == axes
        assert panel.panel_coupling_extension is layout.time_widget
        # Computed again with the displayed time
        assert panel.marked_to_recompute


@pytest.mark.pyvista
def test_med_slider_3d(layout):
    """The position slider moves the slice of a 3D view, and follows it"""
    pytest.importorskip("scivianna_vtk")
    from scivianna.interface.med_interface import MEDCouplingExtension

    panel = layout.set_slave("A", layout.visualisation_panels["A"].slave, "3D")
    tool = next(e for e in panel.extensions if isinstance(e, MEDCouplingExtension))

    for update_event in (UpdateEvent.CLIC, UpdateEvent.AXES_CHANGE):
        panel.update_event = update_event
        for position in (0.5, -0.4):
            tool.position_slider.value = position
            tool.slider_w.value = position
            assert panel.plotter.get_slice_origin()[2] == pytest.approx(position)
            assert tool.slider_w.value == pytest.approx(position)

        # Moved with the mouse in the page
        panel.plotter.plotter.clip_origin = [0.0, 0.0, 0.7]
        assert tool.slider_w.value == pytest.approx(0.7)

    # Another plane: the slider gives the position along its normal
    panel.set_coordinates(u=(1, 0, 0), v=(0, 0, 1), origin=(0.0, 0.3, 0.0))
    normal = [float(x) for x in panel.plotter.get_slice_normal()]
    assert normal == pytest.approx([0.0, -1.0, 0.0])
    tool.slider_w.value = 0.2
    assert list(panel.plotter.get_slice_origin()) == pytest.approx([0.0, -0.2, 0.0])


def test_no_grid_lines():
    """The 2D plots have no grid lines behind the cells"""
    from scivianna.plotter_2d.grid.bokeh import Bokeh2DGridPlotter
    from scivianna.plotter_2d.polygon.bokeh import Bokeh2DPolygonPlotter

    for plotter in (Bokeh2DGridPlotter(), Bokeh2DPolygonPlotter()):
        for grid in (*plotter.figure.xgrid, *plotter.figure.ygrid):
            assert grid.grid_line_color is None


def test_log_scale_refused_without_notifications(layout, monkeypatch):
    """The scale is also set back to linear when the page has no notifications"""
    monkeypatch.setattr(type(pn.state), "notifications", property(lambda _: None))
    selector = next(
        e for e in layout.visualisation_panels["A"].extensions if isinstance(e, FieldSelector)
    )
    selector.log_scale.value = True
    assert not selector.log_scale.value and not selector._restoring


def test_scale_choice_does_not_bounce(layout):
    """Going from one scale to another does not go through a third one"""
    selector = next(
        e for e in layout.visualisation_panels["A"].extensions if isinstance(e, FieldSelector)
    )
    # The field has null values, which would refuse the log scale
    selector.is_log_possible = lambda data: True
    scale = selector._make_scale_choice()
    scale.value = "Around 0"
    values = []
    scale.param.watch(lambda event: values.append(event.new), "value")
    scale.value = "Log"
    assert values == ["Log"]
    assert selector.log_scale.value and not selector.center_colormap_on_zero_tick.value


def test_rename_enlarged(layout):
    """A view renamed while it is enlarged stays enlarged"""
    layout.enlarge("A")
    layout.rename_panel("A", "C")
    layout.reset_interface()
    assert layout.enlarged_frame == "C"


def test_new_slave_form_replaced(layout):
    """Opening the form again stops the slave of the former one"""
    tool = layout.layout_extension
    tool.open_new_slave()
    form = tool.new_slave_form
    form.code_select.value = MEDInterface
    process = form.slave.p
    assert process.is_alive()
    tool.open_new_slave()
    assert not process.is_alive() and tool.new_slave_form is not form
    tool.new_slave_form.cancel()
    assert tool.new_slave_form is None and not tool.new_slave_column.visible


def test_failed_restore_stops_slaves(layout, tmp_path, monkeypatch):
    """The slaves already loaded are stopped when a layout can not be restored"""
    from scivianna.utils import serialization

    path = layout.save_to_zip(tmp_path / "layout.zip")
    slaves = []
    load = serialization.load_slave_from_file

    def load_slave(*args, **kwargs):
        slaves.append(load(*args, **kwargs))
        return slaves[-1]

    def fail(*args, **kwargs):
        raise RuntimeError("Broken file")

    monkeypatch.setattr(serialization, "load_slave_from_file", load_slave)
    monkeypatch.setattr(serialization, "_deserialize_split_item", fail)
    with pytest.raises(RuntimeError):
        SplitLayout.restore_from_zip(path)
    assert slaves and not any(slave.p.is_alive() for slave in slaves)


def test_reload_files(layout):
    """The files are read again, the views of the slave keep their field"""
    panels = layout.visualisation_panels
    loader = next(e for e in panels["A"].extensions if isinstance(e, FileLoader))
    assert loader.reload_button.visible
    slave, process = panels["A"].slave, panels["A"].slave.p
    loader.reload_files()
    assert slave.p is not process and slave.p.is_alive()
    assert [(str(path), label) for path, label in slave.file_read] == [(str(MED_FILE), GEOMETRY)]
    assert panels["A"].displayed_field == panels["B"].displayed_field == FIELD
    assert panels["A"].current_data is not None

    slave.file_read.append((object(), GEOMETRY))
    loader._update_reload_button()
    assert not loader.reload_button.visible


def test_flip_button(layout):
    """The flip changes the direction of the horizontal axis"""
    from scivianna.extension.axes import Axes

    panel = layout.visualisation_panels["A"]
    axes = next(e for e in panel.extensions if isinstance(e, Axes))
    before = [float(x) for x in panel.u]
    axes.flip_horizontal_axis()
    assert [float(x) for x in panel.u] == pytest.approx([-x for x in before])

