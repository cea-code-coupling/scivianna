"""Unit tests for node_polygon_edges."""

import numpy as np
import pytest

from scivianna.utils.polygonize_tools import (
    PolygonCoords,
    PolygonElement,
    node_polygon_edges,
)


def _polygon(rings, cell_id):
    exterior = PolygonCoords(
        [p[0] for p in rings[0]], [p[1] for p in rings[0]]
    )
    holes = [
        PolygonCoords([p[0] for p in hole], [p[1] for p in hole])
        for hole in rings[1:]
    ]
    return PolygonElement(exterior, holes, cell_id)


def _t_junction_polygons():
    """A square with a hole, the hole being filled by two half-square
    polygons whose vertices split the hole edges (T-junctions)."""
    outer_square = [(0, 0), (2, 0), (2, 2), (0, 2)]
    inner_hole = [(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)]
    inner_hole_0 = [(0.5, 0.5), (1.0, 0.5), (1.0, 1.5), (0.5, 1.5)]
    inner_hole_1 = [(1.0, 0.5), (1.5, 0.5), (1.5, 1.5), (1.0, 1.5)]
    return [
        _polygon([outer_square, inner_hole], 0),
        _polygon([inner_hole_0], 1),
        _polygon([inner_hole_1], 2),
    ]


def _ring_points(coords):
    return list(zip(coords.x_coords.tolist(), coords.y_coords.tolist()))


def test_node_polygon_edges_empty():
    assert node_polygon_edges([]) == []


def test_node_polygon_edges_inserts_t_junction_vertices():
    polygons = _t_junction_polygons()
    noded = node_polygon_edges(polygons)

    assert len(noded) == 3
    assert [p.cell_id for p in noded] == [0, 1, 2]

    hole_points = _ring_points(noded[0].holes[0])
    assert len(hole_points) == 6
    assert (1.0, 0.5) in hole_points
    assert (1.0, 1.5) in hole_points

    # vertices are inserted in edge order, between the ring corners
    assert hole_points == [
        (0.5, 0.5),
        (1.0, 0.5),
        (1.5, 0.5),
        (1.5, 1.5),
        (1.0, 1.5),
        (0.5, 1.5),
    ]

    # polygons whose vertices already match are left unchanged
    assert _ring_points(noded[1].exterior_polygon) == _ring_points(
        polygons[1].exterior_polygon
    )
    assert _ring_points(noded[2].exterior_polygon) == _ring_points(
        polygons[2].exterior_polygon
    )

    # the input polygons are not modified
    assert len(_ring_points(polygons[0].holes[0])) == 4


def test_node_polygon_edges_preserves_geometry():
    polygons = _t_junction_polygons()
    noded = node_polygon_edges(polygons)

    for before, after in zip(polygons, noded):
        geom_before = before.to_shapely()
        geom_after = after.to_shapely()
        assert geom_after.area == pytest.approx(geom_before.area)
        assert geom_after.symmetric_difference(geom_before).area == pytest.approx(0.0)
        assert after.compo == before.compo


def test_node_polygon_edges_idempotent():
    noded = node_polygon_edges(_t_junction_polygons())
    noded_twice = node_polygon_edges(noded)

    for first, second in zip(noded, noded_twice):
        assert np.array_equal(
            first.exterior_polygon.x_coords, second.exterior_polygon.x_coords
        )
        assert np.array_equal(
            first.exterior_polygon.y_coords, second.exterior_polygon.y_coords
        )
        for hole_first, hole_second in zip(first.holes, second.holes):
            assert np.array_equal(hole_first.x_coords, hole_second.x_coords)
            assert np.array_equal(hole_first.y_coords, hole_second.y_coords)


def test_node_polygon_edges_conforming_input_unchanged():
    polygons = node_polygon_edges(_t_junction_polygons())
    noded = node_polygon_edges(polygons)

    for before, after in zip(polygons, noded):
        assert _ring_points(after.exterior_polygon) == _ring_points(
            before.exterior_polygon
        )
        for hole_before, hole_after in zip(before.holes, after.holes):
            assert _ring_points(hole_after) == _ring_points(hole_before)


def test_node_polygon_edges_closed_ring():
    """Explicitly closed rings (first vertex repeated at the end) are accepted
    and returned without the duplicated closing vertex."""
    closed_square = [(0, 0), (2, 0), (2, 2), (0, 2), (0, 0)]
    inner_hole_0 = [(0.5, 0.5), (1.0, 0.5), (1.0, 1.5), (0.5, 1.5)]
    inner_hole_1 = [(1.0, 0.5), (1.5, 0.5), (1.5, 1.5), (1.0, 1.5)]
    polygons = [
        _polygon([closed_square], 0),
        _polygon([inner_hole_0], 1),
        _polygon([inner_hole_1], 2),
    ]

    noded = node_polygon_edges(polygons)

    exterior_points = _ring_points(noded[0].exterior_polygon)
    assert exterior_points[0] != exterior_points[-1]
    assert len(exterior_points) == 4
    assert noded[0].to_shapely().area == pytest.approx(4.0)
