"""Integration test for extruded structured meshes."""

import multiprocessing as mp

import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapely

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


def _make_rounded_hexagons(n_rings=4, pitch=17.171):
    """Hexagonal lattice rounded to 3 decimals cell by cell: some of the vertices
    shared by several hexagons are rounded differently, up to 1e-3 apart."""
    radius = pitch / np.sqrt(3)
    angles = np.arange(6) * np.pi / 3 + np.pi / 6
    polygons = []
    for q in range(-n_rings, n_rings + 1):
        for r in range(-n_rings, n_rings + 1):
            if abs(q + r) > n_rings:
                continue
            x = radius * np.cos(angles) + pitch * (q + r / 2)
            y = radius * np.sin(angles) + pitch * np.sqrt(3) / 2 * r
            coords = PolygonCoords(np.round(x, 3), np.round(y, 3))
            polygons.append(PolygonElement(coords, [], len(polygons)))
    return polygons


def _count_side_faces(mesh):
    """Number of vertical faces on the surface of the 3D geometry."""
    grid = mesh.compute_3D_data({})[0].polydata
    assert (grid.compute_cell_sizes()["Volume"] > 0).all()
    surface = grid.extract_surface(algorithm="dataset_surface")
    return int((np.abs(surface.face_normals[:, 2]) < 0.5).sum())


@pytest.mark.medcoupling
@pytest.mark.pyvista
def test_merge_tolerance_closes_gaps():
    """Rounded touching polygons are only connected with a large enough tolerance."""
    pytest.importorskip("pyvista")
    n_rings = 4
    # A hexagonal lattice of n rings has 6 * (2n + 1) outer edges
    outer_edges = 6 * (2 * n_rings + 1)
    polygons = _make_rounded_hexagons(n_rings)

    default = ExtrudedStructuredMesh(polygons, [0.0, 1.0, 2.0])
    assert _count_side_faces(default) > 2 * outer_edges

    merged = ExtrudedStructuredMesh(polygons, [0.0, 1.0, 2.0], merge_tolerance=2e-3)
    assert _count_side_faces(merged) == 2 * outer_edges

    from_read_file = ExtrudedStructuredMesh()
    from_read_file.read_file("base_polygons", polygons)
    from_read_file.read_file("z_coords", [0.0, 1.0, 2.0])
    from_read_file.read_file("merge_tolerance", 2e-3)
    assert _count_side_faces(from_read_file) == 2 * outer_edges

    # Inputs given once the geometry is built are taken into account
    default.read_file("merge_tolerance", 2e-3)
    assert _count_side_faces(default) == 2 * outer_edges
    default.read_file("z_coords", [0.0, 1.0, 2.0, 3.0])
    assert _count_side_faces(default) == 3 * outer_edges


@pytest.mark.medcoupling
@pytest.mark.pyvista
def test_merge_tolerance_drops_flat_triangles():
    """Triangles flattened by the merge are removed, keeping the cell ids aligned."""
    pytest.importorskip("pyvista")
    sliver = PolygonElement(PolygonCoords([0, 1, 1, 1, 0], [0, 0, 0.5, 0.501, 1]), [], 0)
    square = PolygonElement(PolygonCoords([1, 2, 2, 1], [0, 0, 1, 1]), [], 1)

    mesh = ExtrudedStructuredMesh([sliver, square], [0.0, 1.0, 2.0], merge_tolerance=2e-3)
    grid = mesh.compute_3D_data({})[0].polydata
    assert (grid.compute_cell_sizes()["Volume"] > 1e-6).all()
    assert mesh.base_2d_mesh.getNumberOfCells() == 4
    assert mesh.cell_id_values.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]

    data, _ = mesh.compute_2D_data(
        (1, 0, 0), (0, 0, 1), (1.0, 0.25, 1.0), 4.0, 4.0, mp.Queue(), {}
    )
    assert sorted(set(data.cell_ids.tolist())) == [0, 1, 2, 3]


@pytest.mark.medcoupling
@pytest.mark.pyvista
def test_merge_tolerance_invalid():
    """Unusable tolerances are rejected."""
    pytest.importorskip("pyvista")
    for value in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            ExtrudedStructuredMesh(merge_tolerance=value)

    mesh = ExtrudedStructuredMesh(_make_test_polygons(), [0.0, 1.0], merge_tolerance=10.0)
    with pytest.raises(ValueError, match="too large"):
        mesh.compute_3D_data({})


@pytest.mark.medcoupling
@pytest.mark.parametrize("merge_tolerance", [1e-8, 2e-3])
@pytest.mark.parametrize("swap_axes", [False, True])
@pytest.mark.parametrize("offset", [0.0, 17.171 / 2, 17.171, 17.171 / np.sqrt(3), 3.3])
def test_vertical_slices_are_complete(offset, swap_axes, merge_tolerance):
    """XZ and YZ slices cover the whole section, even along cell faces or vertices."""
    polygons = _make_rounded_hexagons()
    if swap_axes:
        polygons = [
            PolygonElement(
                PolygonCoords(p.exterior_polygon.y_coords, p.exterior_polygon.x_coords),
                [],
                p.cell_id,
            )
            for p in polygons
        ]
    base = [p.to_shapely() for p in polygons]
    core = shapely.union_all(base)
    z_coords = [0.0, 10.0, 25.0, 30.0]
    mesh = ExtrudedStructuredMesh(polygons, z_coords, merge_tolerance=merge_tolerance)

    for u, origin, line in (
        ((1, 0, 0), (0.0, offset, 12.0), [(-500, offset), (500, offset)]),
        ((0, 1, 0), (offset, 0.0, 12.0), [(offset, -500), (offset, 500)]),
    ):
        data, _ = mesh.compute_2D_data(u, (0, 0, 1), origin, 1.0, 1.0, mp.Queue(), {})
        pieces = [(int(p.cell_id), p.to_shapely()) for p in data.get_polygons()]

        area = shapely.union_all([piece for _, piece in pieces]).area
        expected = core.intersection(shapely.LineString(line)).length * 30.0
        assert area == pytest.approx(expected, rel=2e-3)

        # A face shared by two cells is drawn once (up to the rounding overlaps)
        if merge_tolerance > 1e-3:
            assert sum(piece.area for _, piece in pieces) == pytest.approx(area, rel=2e-3)

        # Each piece lies in the cell and in the layer it is attributed to
        for cell_id, piece in pieces:
            layer, base_id = divmod(cell_id, len(polygons))
            center = piece.centroid
            point = (center.x, offset) if u[0] else (offset, center.x)
            assert base[base_id].distance(shapely.Point(point)) < 3e-3
            assert z_coords[layer] < center.y < z_coords[layer + 1]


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