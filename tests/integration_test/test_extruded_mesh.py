"""Integration test for extruded structured meshes."""

import multiprocessing as mp

import matplotlib.pyplot as plt
import numpy as np
import pytest

from scivianna.data.data2d import Data2D
from scivianna.plotter_2d.api import plot_frame_in_axes
from scivianna.slave import ComputeSlave
from scivianna.utils.polygonize_tools import PolygonCoords, PolygonElement

try:
    from scivianna.utils.extruded_mesh import ExtrudedStructuredMesh

except ImportError:
    from scivianna.interface.generic_interface import Geometry2D
    class ExtrudedStructuredMesh(Geometry2D):
        """Stub used when the real extruded mesh module is unavailable."""
        pass


def _make_test_polygons():
    """Build the standard test polygons (a square with a hole split in two)."""
    outer_square = [(0, 0), (2, 0), (2, 2), (0, 2)]
    inner_hole = [(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)]
    inner_hole_0 = [(0.5, 0.5), (1., 0.5), (1., 1.5), (0.5, 1.5)]
    inner_hole_1 = [(1., 0.5), (1.5, 0.5), (1.5, 1.5), (1., 1.5)]

    outer_coords = PolygonCoords(
        [e[0] for e in outer_square],
        [e[1] for e in outer_square]
    )
    inner_coords = PolygonCoords(
        [e[0] for e in inner_hole],
        [e[1] for e in inner_hole]
    )
    inner_coords_0 = PolygonCoords(
        [e[0] for e in inner_hole_0],
        [e[1] for e in inner_hole_0]
    )
    inner_coords_1 = PolygonCoords(
        [e[0] for e in inner_hole_1],
        [e[1] for e in inner_hole_1]
    )

    p0 = PolygonElement(outer_coords, [inner_coords], 0)
    p1 = PolygonElement(inner_coords_0, [], 1)
    p2 = PolygonElement(inner_coords_1, [], 2)
    return [p0, p1, p2]


@pytest.mark.medcoupling
def test_extruded_mesh_xy_fast_path():
    """When slicing with a plane parallel to the base polygons (XY slice),
    the original polygons should be returned directly."""
    polygons = _make_test_polygons()

    mesh = ExtrudedStructuredMesh(
        xy_mesh=polygons,
        z_coords=np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
        extrusion_vector=(0, 0, 1),
    )

    q_tasks = mp.Queue()

    # XY slice at z=1.5 (layer 1): u=(1,0,0), v=(0,1,0) → normal=(0,0,1)
    data, updated = mesh.compute_2D_data(
        u=(1, 0, 0),
        v=(0, 1, 0),
        origin=(1.0, 1.0, 1.5),
        size_u=4.0,
        size_v=4.0,
        q_tasks=q_tasks,
        options={},
    )

    assert updated is True
    assert len(data.polygons) == 3

    # Cell ids should be layer-encoded: polygon_id + count_cells * layer
    # count_cells=3, layer=1 → ids are 0+3=3, 1+3=4, 2+3=5
    expected_ids = {3, 4, 5}
    assert set(data.cell_ids.tolist()) == expected_ids

    # cell_values should match cell_ids (the "cell_id" field)
    assert set(data.cell_values.tolist()) == expected_ids

    # XY slice outside the mesh bounds should return empty
    data_empty, _ = mesh.compute_2D_data(
        u=(1, 0, 0),
        v=(0, 1, 0),
        origin=(1.0, 1.0, 10.0),
        size_u=4.0,
        size_v=4.0,
        q_tasks=q_tasks,
        options={},
    )
    assert len(data_empty.polygons) == 0


@pytest.mark.medcoupling
def test_extruded_mesh(plot=False):
    """Build an extruded structured mesh and check its 2D slices."""
    outer_square = [(0, 0), (2, 0), (2, 2), (0, 2)]
    inner_hole = [(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)]
    inner_hole_0 = [(0.5, 0.5), (1., 0.5), (1., 1.5), (0.5, 1.5)]
    inner_hole_1 = [(1., 0.5), (1.5, 0.5), (1.5, 1.5), (1., 1.5)]

    outer_coords = PolygonCoords(
        [e[0] for e in outer_square],
        [e[1] for e in outer_square]
    )

    inner_coords = PolygonCoords(
        [e[0] for e in inner_hole],
        [e[1] for e in inner_hole]
    )

    inner_coords_0 = PolygonCoords(
        [e[0] for e in inner_hole_0],
        [e[1] for e in inner_hole_0]
    )

    inner_coords_1 = PolygonCoords(
        [e[0] for e in inner_hole_1],
        [e[1] for e in inner_hole_1]
    )

    p0 = PolygonElement(outer_coords, [inner_coords], 0 )

    p1 = PolygonElement(inner_coords_0, [], 1)

    p2 = PolygonElement(inner_coords_1, [], 2)

    slave = ComputeSlave(ExtrudedStructuredMesh)
    slave.read_file("base_polygons", [p0, p1, p2])
    slave.read_file("z_coords", list(range(5)))
    slave.read_file("extrusion_vector", (0, 0, 1))

    fig, axs = plt.subplots(1, 2, figsize=(10, 5))

    plot_frame_in_axes(
        slave,
        "cell_id",
        axs[0]
    )
    plot_frame_in_axes(
        slave,
        "cell_id",
        axs[1],
        v = (0, 0, 1)
    )

    # fig.savefig("test_extruded.png")

if __name__ == "__main__":
    test_extruded_mesh(plot=True)