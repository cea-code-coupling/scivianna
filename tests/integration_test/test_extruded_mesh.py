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


def _make_rectangle_with_hole():
    exterior = PolygonCoords([0, 3, 3, 0], [0, 0, 1, 1])
    hole = PolygonCoords([1, 2, 2, 1], [0.25, 0.25, 0.75, 0.75])
    return PolygonElement(exterior, [hole], 0)


def _bounds(coords):
    return (
        float(np.min(coords.x_coords)),
        float(np.min(coords.y_coords)),
        float(np.max(coords.x_coords)),
        float(np.max(coords.y_coords)),
    )


def _fail_original_slicing(*args, **kwargs):
    raise RuntimeError("original slicing path")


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
@pytest.mark.parametrize(
    "u, v",
    [
        ((1, 0, 0), (0, 1, 0)),
        ((1, 0, 0), (0, 0, 1)),
    ],
)
def test_extruded_mesh_repeated_frame_uses_cache(u, v):
    mesh = ExtrudedStructuredMesh(
        xy_mesh=[_make_rectangle_with_hole()],
        z_coords=np.array([0.0, 1.0, 2.0]),
        extrusion_vector=(0, 0, 1),
    )
    kwargs = {
        "u": u,
        "v": v,
        "origin": (1.0, 0.5, 0.5),
        "size_u": 4.0,
        "size_v": 4.0,
        "q_tasks": mp.Queue(),
        "options": {},
    }

    first, first_updated = mesh.compute_2D_data(**kwargs)
    second, second_updated = mesh.compute_2D_data(**kwargs)

    assert first_updated is True
    assert second_updated is False
    assert second is first


@pytest.mark.medcoupling
@pytest.mark.parametrize(
    "u, v, expected_exterior, expected_hole",
    [
        (
            (0, 1, 0),
            (1, 0, 0),
            (0, 0, 1, 3),
            (0.25, 1, 0.75, 2),
        ),
        (
            (-1, 0, 0),
            (0, 1, 0),
            (-3, 0, 0, 1),
            (-2, 0.25, -1, 0.75),
        ),
        (
            (2**-0.5, 2**-0.5, 0),
            (-(2**-0.5), 2**-0.5, 0),
            (0, -3 * 2**-0.5, 4 * 2**-0.5, 2**-0.5),
            (
                1.25 * 2**-0.5,
                -1.75 * 2**-0.5,
                2.75 * 2**-0.5,
                -0.25 * 2**-0.5,
            ),
        ),
    ],
)
def test_extruded_mesh_xy_fast_path_projection(
    u, v, expected_exterior, expected_hole
):
    mesh = ExtrudedStructuredMesh(
        xy_mesh=[_make_rectangle_with_hole()],
        z_coords=np.array([0.0, 1.0, 2.0]),
        extrusion_vector=(0, 0, 1),
    )

    data, _ = mesh.compute_2D_data(
        u=u,
        v=v,
        origin=(0, 0, 0.5),
        size_u=10,
        size_v=10,
        q_tasks=mp.Queue(),
        options={},
    )

    polygon = data.polygons[0]
    np.testing.assert_allclose(
        _bounds(polygon.exterior_polygon), expected_exterior
    )
    np.testing.assert_allclose(_bounds(polygon.holes[0]), expected_hole)


@pytest.mark.medcoupling
def test_extruded_mesh_xy_fast_path_oblique_extrusion(monkeypatch):
    mesh = ExtrudedStructuredMesh(
        xy_mesh=[_make_rectangle_with_hole()],
        z_coords=np.array([0.0, 1.0, 2.0]),
        extrusion_vector=(1, 0, 2),
    )
    monkeypatch.setattr(
        mesh.med_interface, "compute_2D_data", _fail_original_slicing
    )

    # t = origin_z / extrusion_z = 1 / 2, so the offset is (0.5, 0, 1).
    data, _ = mesh.compute_2D_data(
        u=(1, 0, 0),
        v=(0, 1, 0),
        origin=(0, 0, 1.0),
        size_u=10,
        size_v=10,
        q_tasks=mp.Queue(),
        options={},
    )

    polygon = data.polygons[0]
    np.testing.assert_allclose(
        _bounds(polygon.exterior_polygon), (0.5, 0, 3.5, 1)
    )
    np.testing.assert_allclose(
        _bounds(polygon.holes[0]), (1.5, 0.25, 2.5, 0.75)
    )


@pytest.mark.medcoupling
def test_extruded_mesh_fast_path_requires_xy_normal(monkeypatch):
    mesh = ExtrudedStructuredMesh(
        xy_mesh=[_make_rectangle_with_hole()],
        z_coords=np.array([0.0, 1.0, 2.0]),
        extrusion_vector=(1, 0, 1),
    )
    monkeypatch.setattr(
        mesh.med_interface, "compute_2D_data", _fail_original_slicing
    )

    # cross(u, v) = (1, 0, 1), parallel to the extrusion but not to Z.
    # This slice must use the original pipeline, not the XY fast path.
    with pytest.raises(RuntimeError, match="original slicing path"):
        mesh.compute_2D_data(
            u=(0, 1, 0),
            v=(-1, 0, 1),
            origin=(0, 0, 0.5),
            size_u=10,
            size_v=10,
            q_tasks=mp.Queue(),
            options={},
        )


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


@pytest.mark.medcoupling
@pytest.mark.pyvista
def test_extruded_mesh_surface_has_no_internal_walls():
    """T-junctions between base polygons must not leave internal faces in the
    extracted VTK surface: coincident but non-matching faces cannot be
    cancelled by surface extraction and show up as overlapping internal
    walls (z-fighting) in the viewer."""
    pytest.importorskip("pyvista")

    mesh = ExtrudedStructuredMesh(
        xy_mesh=_make_test_polygons(),
        z_coords=np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
        extrusion_vector=(0, 0, 1),
    )
    data3d, _ = mesh.compute_3D_data({})
    grid = data3d.polydata

    volumes = grid.compute_cell_sizes()["Volume"]
    assert np.all(volumes > 0)
    assert volumes.sum() == pytest.approx(2 * 2 * 4)

    surface = grid.extract_surface(algorithm="dataset_surface")
    for c in range(surface.n_cells):
        points = surface.get_cell(c).points
        on_boundary = (
            np.allclose(points[:, 0], 0)
            or np.allclose(points[:, 0], 2)
            or np.allclose(points[:, 1], 0)
            or np.allclose(points[:, 1], 2)
            or np.allclose(points[:, 2], 0)
            or np.allclose(points[:, 2], 4)
        )
        assert on_boundary, f"internal face {c} left inside the solid"


if __name__ == "__main__":
    test_extruded_mesh(plot=True)