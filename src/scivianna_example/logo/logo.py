"""Scivianna logo example: an image read as an unstructured polygon mesh with fields."""

import multiprocessing as mp
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import contourpy
import numpy as np
import shapely
from PIL import Image
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, split, unary_union

from scivianna.constants import GEOMETRY, MESH
from scivianna.data.data2d import Data2D
from scivianna.enums import DataType, GeometryType, PanelType, VisualizationMode
from scivianna.interface import register_interface
from scivianna.interface.generic_interface import Geometry2DPolygon
from scivianna.layout.split import SplitLayout
from scivianna.panel.panel_2d import Panel2D
from scivianna.slave import ComputeSlave
from scivianna.utils.color_tools import get_edges_colors, interpolate_cmap_at_values
from scivianna.utils.polygonize_tools import PolygonCoords, PolygonElement

LOGO_FILE = Path(__file__).parent / "logo.png"
"""Logo image provided with the example."""

COLORMAP_VALUE = "BuRd value"
"""Position of the cell color on the BuRd colormap (float)."""
IMAGE_COLORS = "Image colors"
"""Color of the cell in the image (colors set by the interface)."""
COMPONENT = "Component"
"""Part of the logo the cell belongs to (string)."""
AREA = "Cell area"
"""Area of the cell in square pixels (float)."""

DISPLAY_TEXT = "Display text"
"""Option to display the "scivianna" text (bool, by default True)."""

# The lines of the logo mesh, in image pixels (y pointing down). Only the lines are defined
# here: the cells are built from their intersections, the colors are read in the image.
IMAGE_SIZE = (710, 770)

VERTICES = {
    "A": (208, 196), "B": (300, 141), "C": (369, 112), "D": (442, 82),
    "E": (552, 119), "G": (523, 211), "H": (416, 189), "I": (317, 241),
    "J": (208, 293), "K": (442, 292), "L": (559, 340), "M": (559, 452),
    "N": (440, 404), "O": (407, 386), "P": (290, 335), "Q": (314, 472),
    "R": (227, 467), "S": (462, 504), "T": (323, 584), "U": (211, 532),
    "V": (147, 494), "W": (147, 452), "X": (267, 398), "Y": (267, 433),
}  # fmt: skip
SNOUT = [(597, 165), (597, 175), (585, 190), (570, 203), (542, 214)]
OUTLINE = (
    [VERTICES[k] for k in "WXYRQNOPJABCDE"] + SNOUT + [VERTICES[k] for k in "GHIKLMSTUVW"]
)

# Lines drawn in the logo, as pairs of vertices
EDGES = "AI BJ BI CH BH DH HE DG IJ IP KP IO KO LN LS NM NS NT QS QT RT UQ UR".split()
# Cell limits only visible as a change of color
FACETS = [
    (VERTICES["R"], VERTICES["W"]),
    (VERTICES["R"], VERTICES["V"]),
    (VERTICES["R"], VERTICES["X"]),
    (VERTICES["B"], (368.5, 211)),
    (VERTICES["D"], (365, 207)),
    (VERTICES["K"], (529, 442)),
    ((232.5, 253.5), VERTICES["P"]),
]

EYE, EYE_RADIUS = (531.7, 150), 12.6
TONGUE = [[(578, 190), (625.5, 212), (655, 202.7)], [(625.5, 212), (646.7, 235.7)]]
TONGUE_WIDTH = 10

NODES = [(361.5, 38), (140.7, 159.5), (140.7, 338), (548, 525), (381.5, 612.7)]
NODE_RADIUS = 15.7
LINKS = [
    (NODES[0], (458, 90)),
    (NODES[1], NODES[0]),
    (NODES[1], NODES[2]),
    (NODES[2], (264, 401.5)),
    ((548, 455), NODES[3]),
    (NODES[4], NODES[3]),
    (NODES[4], VERTICES["T"]),
]
LINK_WIDTH = 5.6

WORDMARK_BOX = (10, 620, 700, 750)
"""Part of the image containing the "scivianna" text (x min, y min, x max, y max)."""


def _get_polygons(geometry) -> List[Polygon]:
    """Return the polygons of a shapely geometry, without the numerical slivers."""
    return [
        g for g in getattr(geometry, "geoms", [geometry]) if g.geom_type == "Polygon" and g.area > 1
    ]


def _extend(start: Tuple[float, float], end: Tuple[float, float], length: float) -> LineString:
    """Return the [start, end] line extended after its end, to be sure it crosses the next line."""
    start, end = np.array(start, dtype=float), np.array(end, dtype=float)
    return LineString([start, end + (end - start) / np.linalg.norm(end - start) * length])


def _make_snake() -> List[Tuple[str, Polygon]]:
    """Build the cells of the snake from the lines of the logo."""
    snake = Polygon(OUTLINE)
    eye = Point(EYE).buffer(EYE_RADIUS, 24)
    neck = LineString([VERTICES["D"], VERTICES["G"]])
    head = next(part for part in split(snake, neck).geoms if part.contains(Point(EYE)))

    lines = [LineString(OUTLINE)]
    lines += [LineString([VERTICES[start], VERTICES[end]]) for start, end in EDGES]
    lines += [_extend(start, end, 2.0) for start, end in FACETS]

    cells = []
    for polygon in polygonize(unary_union(lines)):
        center = polygon.representative_point()
        if snake.contains(center) and polygon.area > 4:
            name = "head" if head.contains(center) else "body"
            cells += [(name, p) for p in _get_polygons(polygon.difference(eye))]

    tongue = unary_union([LineString(line).buffer(TONGUE_WIDTH / 2, 12) for line in TONGUE])

    return cells + [("eye", eye)] + [("tongue", p) for p in _get_polygons(tongue.difference(snake))]


def _make_graph() -> List[Tuple[str, Polygon]]:
    """Build the nodes around the snake, and the links cut in cells to follow their gradient."""
    nodes = [Point(node).buffer(NODE_RADIUS, 24) for node in NODES]
    occupied = unary_union([Polygon(OUTLINE)] + nodes)

    cells = []
    for start, end in LINKS:
        link = LineString([start, end]).buffer(LINK_WIDTH / 2, cap_style=2).difference(occupied)
        start, end = np.array(start, dtype=float), np.array(end, dtype=float)
        steps = np.linspace(0.0, 1.0, 15 if np.linalg.norm(end - start) > 100 else 8)

        for low, high in zip(steps[:-1], steps[1:]):
            section = LineString([start + (end - start) * low, start + (end - start) * high])
            section = section.buffer(LINK_WIDTH, cap_style=2)
            cells += [("link", p) for p in _get_polygons(link.intersection(section))]

    return cells + [("node", node) for node in nodes]


def _make_wordmark(pixels: np.ndarray) -> List[Tuple[str, Polygon]]:
    """Trace the letters in the image, one cell per letter (the dots of the i are separated)."""
    x_min, y_min, x_max, y_max = WORDMARK_BOX
    contours = contourpy.contour_generator(
        np.arange(x_min, x_max) + 0.5,
        np.arange(y_min, y_max) + 0.5,
        pixels[y_min:y_max, x_min:x_max].mean(axis=2),
    ).lines(125)
    rings = [Polygon(contour).simplify(0.2) for contour in contours if len(contour) > 8]

    letters: List[Polygon] = []
    for ring in sorted((r for r in rings if r.area > 40), key=lambda r: -r.area):
        for i, letter in enumerate(letters):
            if letter.contains(ring.representative_point()):
                letters[i] = letter.difference(ring)
                break
        else:
            letters.append(ring)

    return [("wordmark", letter) for letter in sorted(letters, key=lambda p: p.bounds[0])]


def _get_color(pixels: np.ndarray, polygon: Polygon) -> np.ndarray:
    """Return the median color of the image in a polygon, away from the lines drawn on its edges."""
    for margin in (4, 2.5, 1.2, 0):
        inside = polygon.buffer(-margin)
        if inside.area > 6:
            break

    x_min, y_min, x_max, y_max = (int(e) for e in inside.bounds)
    x, y = np.meshgrid(np.arange(x_min, x_max + 1), np.arange(y_min, y_max + 1))
    mask = shapely.contains_xy(inside, x + 0.5, y + 0.5)

    return np.median(pixels[y[mask], x[mask]], axis=0)


class LogoInterface(Geometry2DPolygon):
    """Reads the scivianna logo image as an unstructured 2D mesh, and its colors as fields."""

    geometry_type: GeometryType = GeometryType._2D_INFINITE
    data_type: DataType = DataType.POLYGONS

    def __init__(
        self,
    ):
        """Logo interface constructor."""
        self.polygons: List[PolygonElement] = []
        """Cells of the mesh"""
        self.colors: np.ndarray = np.empty((0, 4))
        """RGBA color of each cell in the image"""
        self.fields: Dict[str, Dict[int, Union[str, float]]] = {}
        """Value per cell id of each field"""
        self.data: Dict[str, Tuple[bool, Data2D]] = {}
        """Dictionary with caller as key storing the past text option and computed data for each caller"""

    def read_file(self, file_path: str, file_label: str):
        """Read a file and store its content in the interface

        Parameters
        ----------
        file_path : str
            File to read
        file_label : str
            Label to define the file type

        Raises
        ------
        ValueError
            The file label is unknown or the image is not the scivianna logo
        """
        if file_label != GEOMETRY:
            raise ValueError(f"Unknown file label {file_label}, expected {GEOMETRY}.")

        with Image.open(file_path) as image:
            if image.size != IMAGE_SIZE:
                raise ValueError(f"Expected an image of size {IMAGE_SIZE}, found {image.size}.")
            pixels = np.asarray(image.convert("RGB"))

        cells = _make_snake() + _make_graph() + _make_wordmark(pixels)
        colors = np.array([_get_color(pixels, polygon) for _, polygon in cells])

        # The value of a cell is the location of its color on the colormap
        positions = np.linspace(0.0, 1.0, 501)
        colormap = interpolate_cmap_at_values("BuRd", positions)[:, :3].astype(float)
        distances = np.linalg.norm(colors[:, None, :] - colormap[None, :, :], axis=2)
        values = positions[distances.argmin(axis=1)]

        self.polygons = []
        for cell_id, (_, polygon) in enumerate(cells):
            # In the image y points down, in the plot it points up
            rings = [
                PolygonCoords(np.array(ring.xy[0])[:-1], IMAGE_SIZE[1] - np.array(ring.xy[1])[:-1])
                for ring in [polygon.exterior, *polygon.interiors]
            ]
            self.polygons.append(PolygonElement(rings[0], rings[1:], cell_id))

        self.colors = np.column_stack([colors, np.full(len(cells), 255.0)])
        self.fields = {
            COLORMAP_VALUE: {i: float(value) for i, value in enumerate(values)},
            IMAGE_COLORS: {
                i: "#{:02x}{:02x}{:02x}".format(*color.astype(int)) for i, color in enumerate(colors)
            },
            COMPONENT: {i: name for i, (name, _) in enumerate(cells)},
            AREA: {i: float(polygon.area) for i, (_, polygon) in enumerate(cells)},
        }
        self.data = {}

    def compute_2D_data(
        self,
        u: Tuple[float, float, float],
        v: Tuple[float, float, float],
        origin: Tuple[float, float, float],
        size_u: float,
        size_v: float,
        q_tasks: mp.Queue,
        options: Dict[str, Any],
        caller: str = "API",
    ) -> Tuple[Data2D, bool]:
        """Returns a list of polygons that defines the geometry in a given frame

        The geometry is 2D and always fully displayed: the frame is not used.

        Parameters
        ----------
        u : Tuple[float, float, float]
            Horizontal coordinate director vector
        v : Tuple[float, float, float]
            Vertical coordinate director vector
        origin : Tuple[float, float, float]
            Physical 3D position of the slice center
        size_u : float
            Size of the slice along the u axis
        size_v : float
            Size of the slice along the v axis
        q_tasks : mp.Queue
            Queue from which get orders from the master.
        options : Dict[str, Any]
            Additional options for frame computation. DISPLAY_TEXT: False hides the text.
        caller : str
            Identifier of the caller requesting the computation (default: "API")

        Returns
        -------
        Data2D
            Geometry to display
        bool
            Were the polygons updated compared to the past call
        """
        display_text = options.get(DISPLAY_TEXT, True)
        if caller in self.data and self.data[caller][0] == display_text:
            return self.data[caller][1], False

        components = self.fields[COMPONENT]
        polygons = [p for p in self.polygons if display_text or components[p.cell_id] != "wordmark"]
        data = Data2D.from_polygon_list(polygons)

        # Displayed when the coloring mode is VisualizationMode.FROM_COLOR
        cells = [p.cell_id for p in polygons]
        data.cell_colors = self.colors[cells]
        # As in the image, only the cells of the snake are outlined
        outlined = np.array([components[cell] in ("body", "head") for cell in cells])
        data.cell_edge_colors = np.where(
            outlined[:, None], get_edges_colors(data.cell_colors), data.cell_colors
        )
        self.data[caller] = (display_text, data)

        return data, True

    def get_labels(self, panel_type: Optional[PanelType] = None) -> List[str]:
        """Returns a list of fields names displayable with this interface

        Parameters
        ----------
        panel_type : Optional[PanelType]
            Kind of panel requesting the labels, None for an API call.

        Returns
        -------
        List[str]
            List of fields names
        """
        return [COLORMAP_VALUE, IMAGE_COLORS, COMPONENT, AREA, MESH]

    def get_label_coloring_mode(self, label: str) -> VisualizationMode:
        """Returns wheter the given field is colored based on a string value or a float.

        Parameters
        ----------
        label : str
            Field to color name

        Returns
        -------
        VisualizationMode
            Coloring mode
        """
        if label == MESH:
            return VisualizationMode.NONE
        if label == IMAGE_COLORS:
            return VisualizationMode.FROM_COLOR
        if label == COMPONENT:
            return VisualizationMode.FROM_STRING

        return VisualizationMode.FROM_VALUE

    def get_value_dict(
        self,
        value_label: str,
        cells: List[Union[int, str]],
        options: Dict[str, Any],
        caller: str = "API",
    ) -> Dict[Union[int, str], Union[str, float]]:
        """Returns a cell name - field value map for a given field name

        Parameters
        ----------
        value_label : str
            Field name to get values from
        cells : List[Union[int,str]]
            List of cells names
        options : Dict[str, Any]
            Additional options for frame computation.
        caller : str
            Identifier of the caller requesting the computation (default: "API")

        Returns
        -------
        Dict[Union[int,str], Union[str, float]]
            Field value for each requested cell names
        """
        if value_label == MESH:
            return {cell: np.nan for cell in cells}

        if value_label not in self.fields:
            raise NotImplementedError(
                f"The field {value_label} is not implemented, fields available : {self.get_labels()}"
            )

        return {cell: self.fields[value_label][int(cell)] for cell in cells}

    def get_file_input_list(self) -> List[Tuple[str, str]]:
        """Returns a list of file label and its description for the GUI

        Returns
        -------
        List[Tuple[str, str]]
            List of (file label, description)
        """
        return [(GEOMETRY, "Scivianna logo image (.png)")]

    def get_options_dictionnary(self) -> Dict[str, Any]:
        """Returns a current interface state option dictionnary.

        Returns
        -------
        Dict[str, Any]
            Option dictionnary to provide to the interface functions
        """
        return {}

    def save(self, file_path: Path, include_files: bool):
        """Pickle saves the slave content to a file, allows slave state reload.

        Parameters
        ----------
        file_path : Path
            File in which save the file
        include_files : bool
            Included loaded file (the mesh is always saved)
        """
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)

        with open(file_path, "wb") as f:
            pickle.dump((self.polygons, self.colors, self.fields), f)

    def load(self, file_path: Path, include_files: bool):
        """Pickle loads the slave content from a file, allows slave state reload

        Parameters
        ----------
        file_path : Path
            File from which load the slave
        include_files : bool
            Included loaded file (the mesh is always saved)
        """
        with open(file_path, "rb") as f:
            self.polygons, self.colors, self.fields = pickle.load(f)

        self.data = {}


register_interface("LogoInterface", LogoInterface)


def make_panel(
    _, return_slaves=False
) -> Union[SplitLayout, Tuple[SplitLayout, List[ComputeSlave]]]:
    """Build the scivianna logo demo panel."""
    slave = ComputeSlave(LogoInterface)
    slave.read_file(str(LOGO_FILE), GEOMETRY)

    panel = Panel2D(
        slave, name="Scivianna logo", displayed_field=COLORMAP_VALUE, colormap="BuRd"
    )
    layout = SplitLayout(panel)

    if return_slaves:
        return layout, [slave]
    else:
        return layout


if __name__ == "__main__":
    from scivianna.display import serve

    serve(lambda: make_panel(None), title="Scivianna logo")
