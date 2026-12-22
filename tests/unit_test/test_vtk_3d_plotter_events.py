"""Unit tests of the mouse events sent by the VTK 3D plotter."""

import pickle

import pytest


@pytest.mark.pyvista
def test_mouse_location_is_picklable():
    """The location of a browser event can be pickled, as it is sent to the slaves."""
    pytest.importorskip("scivianna_vtk")
    from bokeh.document import Document

    from scivianna.plotter_3d.vtk_3d_plotter import Plotter3D

    plotter = Plotter3D()
    locations = []

    def callback(screen_location, space_location, cell_id):
        locations.append(space_location)

    plotter.provide_on_mouse_move_callback(callback)
    plotter.provide_on_clic_callback(callback)

    doc = Document()
    model = plotter.plotter.get_root(doc)
    doc.add_root(model)

    # Same path as an event received from the browser
    for attr, value in [("hover_cell_id", 1), ("hover_position", [1.0, 2.0, 3.0]), ("clicks", 1)]:
        doc.apply_json_patch(
            {
                "events": [
                    {
                        "kind": "ModelChanged",
                        "model": {"id": model.data.id},
                        "attr": attr,
                        "new": value,
                    }
                ]
            }
        )

    assert len(locations) == 2
    for location in locations:
        assert pickle.loads(pickle.dumps(location)) == (1.0, 2.0, 3.0)
