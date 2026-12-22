"""
Polygon tools for Scivianna.

This module provides utilities for polygon manipulation and rasterization.
"""

import copy
import math
import string
from typing import Any, Dict, List, Tuple, Type, Union, TYPE_CHECKING

import numpy as np

try:
    import rasterio
    import rasterio.features
    from rasterio.transform import Affine

    rasterio_imported = True
except ImportError as e:
    rasterio_imported = False
    rasterio_error = e

from scivianna.logging_config import get_logger

logger = get_logger(__name__)

import shapely
from shapely.geometry import shape
from shapely.geometry.polygon import Polygon

if TYPE_CHECKING:
    import pyvista as pv

class PolygonCoords:
    """Object ontaining the X and Y coordinates of a polygon"""

    def __init__(
        self, x_coords: Union[List[float], np.ndarray], y_coords: Union[List[float], np.ndarray]
    ):
        """PolygonCoords object constructor.

        Parameters
        ----------
        x_coords : Union[List[float], np.ndarray]
            X coordinates of the polygon vertices
        y_coords : Union[List[float], np.ndarray]
            Y coordinates of the polygon vertices
        """
        if type(x_coords) not in (list, np.ndarray):
            raise TypeError(f"x_coords must be a numpy array or list, found {type(x_coords)}")
        if type(y_coords) not in (list, np.ndarray):
            raise TypeError(f"y_coords must be a numpy array or list, found {type(y_coords)}")

        if len(x_coords) != len(y_coords):
            raise ValueError(
                f"Given polygons coords must have the same length, found {len(x_coords)} and {len(y_coords)}"
            )

        self.x_coords: np.ndarray = np.array(x_coords)
        """ X coordinate of each vertex of a polygon
        """
        self.y_coords: np.ndarray = np.array(y_coords)
        """ Y coordinate of each vertex of a polygon
        """

    def deepcopy(self) -> "PolygonCoords":
        """Returns a deep copy of this PolygonCoords instance.

        Returns
        -------
        PolygonCoords
            A new PolygonCoords with independently copied x and y coordinate arrays.
        """
        return PolygonCoords(
            x_coords=copy.deepcopy(self.x_coords),
            y_coords=copy.deepcopy(self.y_coords),
        )

    def translate(self, dx: float, dy: float):
        """Translates the PolygonCoords by (dx, dy)

        Parameters
        ----------
        dx : float
            Horizontal offset
        dy : float
            Vertical offset
        """
        self.x_coords += dx
        self.y_coords += dy

    def rotate(self, origin: Tuple[float, float], angle: float):
        """Rotate the PolygonElement by the angle around the origin

        Parameters
        ----------
        origin : Tuple[float, float]
            Rotation origin
        angle : float
            Angle (in radians)
        """
        dx = self.x_coords - origin[0]
        dy = self.y_coords - origin[1]

        rotation_matrix = np.array(
            [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
        )

        diff = np.array([dx, dy])

        rotated_coords = np.matmul(diff.T, rotation_matrix)

        self.x_coords = rotated_coords[:, 0] + origin[0]
        self.y_coords = rotated_coords[:, 1] + origin[1]

    def get_closed_coords(self,) -> Tuple[np.ndarray, np.ndarray]:
        """Returns the x and y coordinates of the polygon with the first vertex repeated at the end."""
        return (
            np.array(self.x_coords.tolist() + [self.x_coords[-1]]),
            np.array(self.y_coords.tolist() + [self.y_coords[-1]]),
        )

class PolygonElement:
    """Object containing the exterior polygon and the holes of a polygonal object"""

    def __init__(self, exterior_polygon: PolygonCoords, holes: List[PolygonCoords], cell_id: Union[int, str]):
        """PolygonCoords object constructor.

        Parameters
        ----------
        exterior_polygon : PolygonCoords
            Polygon that surrounds a polygonal object
        holes : List[PolygonCoords]
            List of polygonal holes in a polygon object
        cell_id : Union[int, str]
            cell, associated to the polygon, id
        """
        if not isinstance(exterior_polygon, PolygonCoords):
            raise TypeError(
                f"exterior_polygon expects a PolygonCoords object, found {type(exterior_polygon)}"
            )
        if not isinstance(holes, list):
            raise TypeError(f"holes expects a list, found {type(holes)}")

        for i in range(len(holes)):
            if not isinstance(holes[i], PolygonCoords):
                raise TypeError(
                    f"holes expects a list of PolygonCoords objects, found {type(holes[i])} at item {i}"
                )

        self.exterior_polygon: PolygonCoords = exterior_polygon
        """ Polygon that surrounds a polygonal object
        """
        self.holes: List[PolygonCoords] = holes
        """ List of polygonal holes in a polygon object
        """
        self.cell_id: Union[int, str] = cell_id
        """ Cell, associated to the polygon, id
        """
        self.compo: str = ""
        """ Composition in the polygon
        """

    def deepcopy(self) -> "PolygonElement":
        """Returns a deep copy of this PolygonElement instance.

        Returns
        -------
        PolygonElement
            A new PolygonElement with independently copied exterior, holes, and attributes.
        """
        return PolygonElement(
            exterior_polygon=self.exterior_polygon.deepcopy(),
            holes=[hole.deepcopy() for hole in self.holes],
            cell_id=self.cell_id,
        )

    def translate(self, dx: float, dy: float):
        """Translates the PolygonElement by (dx, dy)

        Parameters
        ----------
        dx : float
            Horizontal offset
        dy : float
            Vertical offset
        """
        self.exterior_polygon.translate(dx, dy)
        for poly in self.holes:
            poly.translate(dx, dy)

    def rotate(self, origin: Tuple[float, float], angle: float):
        """Rotate the PolygonElement by the angle around the origin

        Parameters
        ----------
        origin : Tuple[float, float]
            Rotation origin
        angle : float
            Angle (in radians)
        """
        self.exterior_polygon.rotate(origin, angle)
        for poly in self.holes:
            poly.rotate(origin, angle)

    def to_shapely(self, z_coord: float = None) -> shapely.Polygon:
        """Returns a shapely Polygon version of self at the vertical coordinate z_coord

        Parameters
        ----------
        z_coord : float, optional
            If provided, the polygon is 3D at the given height, by default None

        Returns
        -------
        shapely.Polygon
            Shapely polygon
        """
        if z_coord is None:
            return shapely.Polygon(
                np.array(self.exterior_polygon.get_closed_coords()).T,
                [np.array(h.get_closed_coords()).T for h in self.holes],
            )
        else:
            return shapely.Polygon(
                np.array(
                    [
                        *self.exterior_polygon.get_closed_coords(),
                        [z_coord] * (len(self.exterior_polygon.y_coords) + 1),
                    ]
                ).T,
                [
                    np.array([*h.get_closed_coords(), [z_coord] * (len(h.y_coords) + 1)]).T
                    for h in self.holes
                ],
            )

    @classmethod
    def from_shapely(cls, polygon: shapely.Polygon, cell_id: Union[int, str]) -> 'PolygonElement':
        """Creates an instance of PolygonElement from a shapely Polygon.

        Parameters
        ----------
        polygon : shapely.Polygon
            The shapely Polygon to convert from
        cell_id : Union[int, str]
            Polygon cell id

        Returns
        -------
        PolygonElement
            An instance of PolygonElement with the polygon's coordinates
        """
        exterior = np.array(polygon.exterior.coords)
        x_coords = exterior[:, 0]
        y_coords = exterior[:, 1]
        exterior_polygon = PolygonCoords(x_coords=x_coords, y_coords=y_coords)

        # Extract holes
        holes = []
        for interior in polygon.interiors:
            hole_coords = np.array(interior.coords)
            x_coords = hole_coords[:, 0]
            y_coords = hole_coords[:, 1]
            holes.append(PolygonCoords(x_coords=x_coords, y_coords=y_coords))

        return cls(exterior_polygon=exterior_polygon, holes=holes, cell_id=cell_id)


def _open_ring_points(coords: PolygonCoords) -> List[Tuple[float, float]]:
    """Returns the vertices of a polygon ring as (x, y) tuples, dropping the
    duplicated closing vertex when the ring is explicitly closed."""
    points = list(zip(coords.x_coords.tolist(), coords.y_coords.tolist()))
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()
    return points


def _split_ring_at_points(
    points: List[Tuple[float, float]],
    all_points: List[Tuple[float, float]],
    tolerance: float,
) -> List[Tuple[float, float]]:
    """Returns the ring vertices with every vertex of ``all_points`` lying in
    the interior of a ring edge inserted into that edge, in edge order."""
    n = len(points)
    if n < 2:
        return points

    noded: List[Tuple[float, float]] = []
    for i in range(n):
        ax, ay = points[i]
        bx, by = points[(i + 1) % n]
        noded.append((ax, ay))

        dx, dy = bx - ax, by - ay
        seg_len = math.hypot(dx, dy)
        if seg_len == 0.0:
            continue

        tol = tolerance * max(1.0, seg_len)
        t_tol = tol / seg_len
        inserted = []
        for px, py in all_points:
            t = ((px - ax) * dx + (py - ay) * dy) / (seg_len * seg_len)
            if t <= t_tol or t >= 1.0 - t_tol:
                continue
            if abs((px - ax) * dy - (py - ay) * dx) / seg_len <= tol:
                inserted.append((t, px, py))

        inserted.sort(key=lambda item: item[0])
        last_t = None
        for t, px, py in inserted:
            if last_t is not None and t - last_t <= t_tol:
                continue
            noded.append((px, py))
            last_t = t

    return noded


def node_polygon_edges(
    polygons: List[PolygonElement], tolerance: float = 1e-9
) -> List[PolygonElement]:
    """Returns copies of the given polygons with their edges split at the
    vertices of all polygons lying on them.

    Adjacent polygons are often defined with non-matching vertices along their
    common edge: a vertex of one polygon in the middle of an edge of another
    (a T-junction). Triangulating each polygon separately then yields a
    non-conforming mesh, in which coincident faces have different node ids and
    cannot be cancelled by surface extraction. Inserting those vertices into
    the rings makes the shared edges conforming.

    Polygon count, order and cell ids are preserved, and the geometry is
    unchanged (only collinear vertices are added). The input list is not
    modified, and rings are returned without a duplicated closing vertex.

    Parameters
    ----------
    polygons : List[PolygonElement]
        Polygons to node together.
    tolerance : float, optional
        Relative tolerance used to decide whether a vertex lies on an edge,
        by default 1e-9.

    Returns
    -------
    List[PolygonElement]
        New PolygonElement objects with conforming rings.
    """
    if not polygons:
        return []

    rings_per_polygon: List[List[List[Tuple[float, float]]]] = []
    all_points: List[Tuple[float, float]] = []
    for polygon in polygons:
        rings = [_open_ring_points(polygon.exterior_polygon)]
        rings += [_open_ring_points(hole) for hole in polygon.holes]
        rings_per_polygon.append(rings)
        for ring in rings:
            all_points.extend(ring)
    all_points = list(set(all_points))

    noded_polygons = []
    for polygon, rings in zip(polygons, rings_per_polygon):
        noded_rings = [_split_ring_at_points(ring, all_points, tolerance) for ring in rings]

        noded_polygon = polygon.deepcopy()
        noded_polygon.compo = polygon.compo
        noded_polygon.exterior_polygon = PolygonCoords(
            x_coords=[p[0] for p in noded_rings[0]],
            y_coords=[p[1] for p in noded_rings[0]],
        )
        noded_polygon.holes = [
            PolygonCoords(
                x_coords=[p[0] for p in ring],
                y_coords=[p[1] for p in ring],
            )
            for ring in noded_rings[1:]
        ]
        noded_polygons.append(noded_polygon)

    return noded_polygons


def numpy_2D_array_to_polygons(
    x: Union[List[float], np.ndarray],
    y: Union[List[float], np.ndarray],
    arr: np.ndarray,
    simplify: bool,
) -> List[PolygonElement]:
    """Converts a 2D array mapping the cell id to a list of PolygonElements using the python module rasterio

    Parameters
    ----------
    x : Union[List[float], np.ndarray]
        Points coordinates along the X axis
    y : Union[List[float], np.ndarray]
        Points coordinates along the Y acis
    arr : np.ndarray
        2D cell index mapping
    simplify : bool
        Simplify the polygons to smoothen the edges

    Returns
    -------
    List[PolygonElement]
        List of PolygonElements
    """
    if not rasterio_imported:
        logger.error("Rasterio not available, please pip install scivianna[grid]")
        raise rasterio_error

    if not isinstance(arr, np.ndarray):
        raise TypeError(f"arr must be a numpy array, found {type(arr)}")
    if type(x) not in (list, np.ndarray):
        raise TypeError(f"x must be a numpy array or a list, found {type(x)}")
    if type(y) not in (list, np.ndarray):
        raise TypeError(f"y must be a numpy array or a list, found {type(y)}")
    if not len(x) == arr.shape[1]:
        raise ValueError(
            f"len(x) must have the same length as arr first coordinate, found {len(x)} and {arr.shape[1]}"
        )
    if not len(y) == arr.shape[0]:
        raise ValueError(
            f"len(y) must have the same length as arr second coordinate, found {len(y)} and {arr.shape[0]}"
        )

    x0 = min(x)
    x1 = max(x)
    y0 = min(y)
    y1 = max(y)

    # Simplify tolerance
    delta = math.sqrt(math.pow(x[1] - x[0], 2) + math.pow(y[1] - y[0], 2))

    polygon_element_list: List[PolygonElement] = []

    #   We build a new array, we list the string values, and replace them by their index to accept very large values and non floats
    values, direct, inv = np.unique(
        arr.flatten(), return_index=True, return_inverse=True
    )  #   Values found

    # values : found values
    # direct : first index of the value in arr.flatten()
    # inv : for each element in arr.flatten(), index in values of the element

    # values[inv].reshape(arr.shape) = arr

    index_arr = np.array(range(len(values)))[inv].reshape(arr.shape).astype(np.int32)

    transform1 = Affine.translation(
        x0 - (x1 - x0) / len(x) / 2, y0 - (y1 - y0) / len(y) / 2
    ) * Affine.scale((x1 - x0) / len(x), (y1 - y0) / len(y))
    shape_gen = (
        (shape(s), val) for s, val in rasterio.features.shapes(index_arr, transform=transform1)
    )

    polygon: Polygon
    for polygon, value_id in shape_gen:
        #   Checking the polygons of value 1
        if simplify:
            polygon = polygon.simplify(delta)
        polygon_element_list.append(
            PolygonElement(
                exterior_polygon=PolygonCoords(
                    x_coords=np.array([vert[0] for vert in polygon.exterior.coords]),
                    y_coords=np.array([vert[1] for vert in polygon.exterior.coords]),
                ),
                holes=[
                    PolygonCoords(
                        x_coords=np.array([vert[0] for vert in interior.coords]),
                        y_coords=np.array([vert[1] for vert in interior.coords]),
                    )
                    for interior in polygon.interiors
                ],
                cell_id=values[int(value_id)],
            )
        )

    return polygon_element_list

def cast_to_ascii_arr(arr):
    """Convert an array of strings to ASCII-printable characters.

    Filters each string in the input array to keep only printable ASCII characters.
    This is used to handle cell data that may contain non-printable characters
    which VTK cannot process.

    Parameters
    ----------
    arr : array-like
        Array of strings to filter.

    Returns
    -------
    numpy.ndarray
        Array containing only the printable ASCII characters from each string.
    """
    printable = set(string.printable)
    return np.array([filter(lambda x: x in printable, s) for s in arr])

def polygons_to_polydata(
    polygons: List[PolygonElement], cell_values: List, cell_colors: List, cell_edge_colors: List
) -> "pv.PolyData":
    """
    Convert a list of polygons to a pyvista PolyData object.

    Parameters
    ----------
    polygons : List[PolygonElement]
        List of polygon elements with exterior and holes.
    cell_values : List
        List of cell values (one per polygon).
    cell_colors : List
        List of cell colors (RGBA, 0-255).

    Returns
    -------
    pv.PolyData
        PolyData object with geometry and cell data.
    """
    import pyvista as pv

    # Collect all points and faces
    all_points = []
    all_faces = []
    point_offset = 0

    # Build cell data arrays that account for holes (each hole becomes a separate cell)
    cell_ids_data = []
    cell_values_data = []
    cell_colors_data = []
    cell_edge_colors_data = []

    for i, polygon in enumerate(polygons):
        pol = polygon.to_shapely(z_coord=0)

        if not pol.is_valid:
            pol = shapely.make_valid(pol)

        triangulated = shapely.constrained_delaunay_triangles(pol)

        for triangle in triangulated.geoms:
            cell_ids_data.append(polygon.cell_id)
            cell_values_data.append(cell_values[i])
            cell_colors_data.append(cell_colors[i])
            cell_edge_colors_data.append(cell_edge_colors[i])

            ext_x, ext_y = triangle.exterior.xy

            for x, y in zip(ext_x, ext_y):
                all_points.append([x, y, 0.0])

            n_ext = len(ext_x)
            all_faces.append(n_ext)
            all_faces.extend(range(point_offset, point_offset + n_ext))
            point_offset += n_ext

    # Create PolyData
    polydata = pv.PolyData()
    polydata.points = np.array(all_points)
    polydata.faces = np.array(all_faces)

    # Add cell data - now matches the actual number of cells (exteriors + holes)
    if len(cell_ids_data) > 0:
        # Cell IDs - use 'cell_id' to match JS side expectations
        try:
            polydata.cell_data["cell_id"] = np.array(cell_ids_data)
        except ValueError as e:
            if isinstance(cell_ids_data[0], str):
                polydata.cell_data["cell_id"] = cast_to_ascii_arr(cell_ids_data)
            else:
                raise e

        # Cell values - use 'cell_value' to match JS side expectations
        try:
            polydata.cell_data["cell_value"] = np.array(cell_values_data)
        except ValueError as e:
            if isinstance(cell_values_data[0], str):
                polydata.cell_data["cell_value"] = cast_to_ascii_arr(cell_values_data)
            else:
                raise e

        # Cell colors (convert from 0-255 RGBA to 0-1 RGB for VTK)
        # Use 'rgba' name to match JS side expectations (even though we only send RGB)
        colors_array = np.array(cell_colors_data, dtype=float) / 255.0
        edge_colors_array = np.array(cell_edge_colors_data, dtype=float) / 255.0

        polydata.cell_data["rgb"] = colors_array  # Send full RGBA array
        polydata.cell_data["edge_rgb"] = edge_colors_array[:, :3]  # RGB only

    polydata.clean(inplace=True, tolerance=1e-6)
    return polydata


if __name__ == "__main__":
    x_vals = np.arange(10)
    y_vals = np.arange(10)

    z_vals = x_vals * np.expand_dims(y_vals, axis=0).T

    numpy_2D_array_to_polygons(x_vals, y_vals, z_vals, False)
