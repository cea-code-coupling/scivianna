"""Bokeh-based 2D grid (rasterized) plotter."""

import functools
import os
from typing import IO, Callable, List, Tuple

import bokeh
import bokeh.events
import numpy as np
import panel as pn

# from bokeh.models import CustomJS
from bokeh import events
from bokeh.colors import RGB
from bokeh.events import MouseMove
from bokeh.models import (
    ColorBar,
    ColumnDataSource,
    CustomJS,
    CustomJSHover,
    HoverTool,
    LinearColorMapper,
    LogColorMapper,
    Range1d
)
from bokeh.plotting import figure as Figure
from bokeh.plotting import output_file, save

from scivianna import theme
from scivianna.constants import CELL_NAMES, CELL_VALUES, GEOMETRY, GRID, XS, YS
from scivianna.data.data2d import Data2D
from scivianna.plotter_2d.generic_plotter import Plotter2D
from scivianna.plotter_2d.grid.grid_tools import get_grids
from scivianna.utils.color_tools import beautiful_color_maps, get_edges_colors
from scivianna.utils.polygonize_tools import PolygonElement

from scivianna.logging_config import get_logger
logger = get_logger(__name__)


class Bokeh2DGridPlotter(Plotter2D):
    """2D geometry plotter based on the bokeh python module"""

    display_edges = True
    """Display grid cells edges"""
    dim_hovered_cell = True
    """Sets the hovered cell opacity to 0.6"""

    def __init__(
        self,
    ):
        """Creates the bokeh Figure and ColumnDataSources"""
        self._mouse_inside = False
        self.source_grid = ColumnDataSource(
            {
                GRID: [],
                CELL_NAMES: [],
                CELL_VALUES: [],
            }
        )

        self.dw = 1.0
        self.dh = 1.0

        self.source_coordinates = ColumnDataSource(
            {
                "u_min": [0],
                "dw": [self.dw],
                "v_min": [0],
                "dh": [self.dh],
                "u0": [1.0],
                "u1": [0.0],
                "u2": [0.0],
                "v0": [0.0],
                "v1": [1.0],
                "v2": [0.0],
                "w0": [0.0],
                "w1": [0.0],
                "w2": [1.0],
                "w": [0],
                # "x":[x],
                # "y":[y],
            }
        )

        self.source_mouse = ColumnDataSource(
            {
                # U-V space coordinates
                "u": [0],
                "v": [0],
                # Geometry space coordinates
                "x": [0],
                "y": [0],
                "z": [0],
                # Polygon index
                "index": [0],
                # Plot size?
                "snap_sx": [0],
                "snap_sy": [0],
                # Pixel coordinates in plot
                "sx": [0],
                "sy": [0],
            }
        )

        # Second source mouse used to fetch the mouse location on demand
        self.permanent_source_mouse = ColumnDataSource(
            {
                # Geometry space coordinates
                "x": [0],
                "y": [0],
                "z": [0],
            }
        )

        code_get_mouse_location = """
            const u0 = full_data.data.u0[0]
            const v0 = full_data.data.v0[0]
            const w0 = full_data.data.w0[0]
            const u1 = full_data.data.u1[0]
            const v1 = full_data.data.v1[0]
            const w1 = full_data.data.w1[0]
            const u2 = full_data.data.u2[0]
            const v2 = full_data.data.v2[0]
            const w2 = full_data.data.w2[0]
            const w = full_data.data.w[0]

            const x = special_vars.x;
            const y = special_vars.y;

            const i = special_vars.image_index.i;
            const j = special_vars.image_index.j;
            const new_data = Object.assign({}, mouse.data)

            new_data["u"] = [x];
            new_data["v"] = [y];

            new_data["i"] = [i];
            new_data["j"] = [j];

            new_data["x"] = [x*u0 + y*v0 +w*w0];
            new_data["y"] = [x*u1 + y*v1 +w*w1];
            new_data["z"] = [x*u2 + y*v2 +w*w2];

            new_data["index"] = [special_vars.index]

            new_data["sx"] = [special_vars.sx];
            new_data["sy"] = [special_vars.sy];

            new_data["snap_sx"] = [special_vars.snap_sx];
            new_data["snap_sy"] = [special_vars.snap_sy];

            mouse.data = new_data

            mouse.change.emit();

            console.log(value);
            console.log(special_vars);

            return  "(" + (x*u0 + y*v0 +w*w0).toFixed(3) + ", " + (x*u1 + y*v1 +w*w1).toFixed(3)+", "+  (x*u2 + y*v2 +w*w2 ).toFixed(3) + ")"
        """

        # Manifestement, ca ne marche pas avec un nom a plusieurs caracteres pour x ???
        TOOLTIPS = [
            ("Coordinates", "$coords{custom}"),
            ("Cell ID", "@" + CELL_NAMES),
            ("Value", "@" + CELL_VALUES),
        ]

        hover_tool = HoverTool(
            tooltips=TOOLTIPS,
            formatters={
                "$coords": CustomJSHover(
                    args=dict(full_data=self.source_coordinates, mouse=self.source_mouse),
                    code=code_get_mouse_location,
                )
            },
            point_policy="follow_mouse",
        )

        self.figure = Figure(
            name="plot",
            sizing_mode="stretch_both",
            match_aspect=True,
            toolbar_location=None,
        )

        self.figure.xgrid.grid_line_color = None
        self.figure.ygrid.grid_line_color = None
        self.figure.min_border_left = 0
        self.figure.min_border_right = 0
        self.figure.min_border_top = 0
        self.figure.min_border_bottom = 0

        self.figure.xaxis.visible = False
        self.figure.yaxis.visible = False

        self.figure.add_tools(hover_tool)

        def _on_enter(_):
            self._mouse_inside = True

        def _on_leave(_):
            self._mouse_inside = False

        self.figure.on_event(bokeh.events.MouseEnter, _on_enter)
        self.figure.on_event(bokeh.events.MouseLeave, _on_leave)

        self.figure.js_on_event(
            MouseMove,
            CustomJS(
                args=dict(
                    mouse=self.permanent_source_mouse,
                    full_data=self.source_coordinates,
                ),
                code="""
                const x = cb_obj.x;
                const y = cb_obj.y;
                console.log(x, y);

                const u0 = full_data.data.u0[0];
                const u1 = full_data.data.u1[0];
                const u2 = full_data.data.u2[0];

                const v0 = full_data.data.v0[0];
                const v1 = full_data.data.v1[0];
                const v2 = full_data.data.v2[0];

                const w0 = full_data.data.w0[0];
                const w1 = full_data.data.w1[0];
                const w2 = full_data.data.w2[0];
                const w  = full_data.data.w[0];

                const new_data = Object.assign({}, mouse.data);

                new_data.x = [x*u0 + y*v0 + w*w0];
                new_data.y = [x*u1 + y*v1 + w*w1];
                new_data.z = [x*u2 + y*v2 + w*w2];

                console.log(new_data);

                mouse.data = new_data;
                mouse.change.emit();
                """,
            ),
        )

        self.colormap = "BuRd"
        self.color_mapper = LinearColorMapper(
            palette=self.__get_color_mapper_from_string(self.colormap), low=0.0, high=1.0
        )

        self.figure_color_bar = ColorBar(
            color_mapper=self.color_mapper,
            label_standoff=12,
            border_line_color=None,
            location=(0, 0),
        )

        self.figure.add_layout(self.figure_color_bar, "right")
        theme.style_figure(self.figure, self.figure_color_bar)

        # This is a massive hack, too lazy to do it the right way !
        zoom_tool = [
            t for t in self.figure.toolbar.tools if type(t).__name__.startswith("WheelZoom")
        ][0]
        pan_tool = [t for t in self.figure.toolbar.tools if type(t).__name__.startswith("PanTool")][
            0
        ]
        self.figure.toolbar.active_scroll = zoom_tool
        self.figure.toolbar.active_drag = pan_tool

        if self.dim_hovered_cell:

            def on_mouse_enter(event):
                """Mark the figure as hovered so the cell highlight is active."""
                self.active = True

            self.figure.on_event(bokeh.events.MouseMove, self.on_mouse_move)
            self.figure.on_event(bokeh.events.MouseEnter, on_mouse_enter)
            self.figure.on_event(bokeh.events.MouseLeave, self.reset_hover)

            self.last_update_cell = None
            self.save_data = True

    def display_borders(self, display: bool):
        """Display or hides the figure borders and axis

        Parameters
        ----------
        display : bool
            Display if true, hides otherwise
        """
        if display:
            self.figure.toolbar_location = "right"
            self.figure.xaxis.visible = True
            self.figure.yaxis.visible = True
        else:
            self.figure.toolbar_location = None
            self.figure.xaxis.visible = False
            self.figure.yaxis.visible = False

    def update_colorbar(self, display: bool, value_range: Tuple[float, float], log_scale: bool = None):
        """Displays or hide the color bar, if display, updates its range

        Parameters
        ----------
        display : bool
            Display or hides the color bar
        value_range : Tuple[float, float]
            New colormap range
        log_scale : bool
            Use logarithmic scale. If None, recovers the last used log_scale value.
        """
        if (value_range[0] is not None) and any(np.isnan(value_range)):
            self.figure_color_bar.visible = False
            return

        if display:
            if log_scale is None:
                log_scale = isinstance(self.color_mapper, LogColorMapper)

            palette = self.__get_color_mapper_from_string(self.colormap)
            mapper_class = LogColorMapper if log_scale else LinearColorMapper

            self.color_mapper = mapper_class(
                palette=palette,
                low=value_range[0],
                high=value_range[1],
            )

            self.figure_color_bar.color_mapper = self.color_mapper

        self.figure_color_bar.visible = display

    def set_color_map(self, color_map_name: str):
        """Sets the colorbar color map name

        Parameters
        ----------
        color_map_name : str
            Color map name
        """
        self.colormap = color_map_name
        self.figure_color_bar.color_mapper.update(
            palette=self.__get_color_mapper_from_string(color_map_name),
        )

    def plot_2d_frame(
        self,
        data: Data2D,
    ):
        """Adds a new plot to the figure from a set of polygons

        Parameters
        ----------
        data : Data2D
            Data2D object containing the geometry to plot
        """
        img, view, grid, val_grid = get_grids(data, self.display_edges)

        if self.save_data:
            self.data = data
            self.cell_name_grid = np.array(grid)

        self.source_grid = ColumnDataSource(
            {
                GRID: [img],
                CELL_NAMES: [grid],
                CELL_VALUES: [val_grid],
            }
        )

        self.dw = data.u_values.max() - data.u_values.min()
        self.dh = data.v_values.max() - data.v_values.min()

        self.image = self.figure.image_rgba(
            image=GRID,
            x=data.u_values.min(),
            y=data.v_values.min(),
            dw=self.dw,
            dh=self.dh,
            source=self.source_grid,
        )

    def _ensure_renderer_exists(self, data: Data2D):
        """Ensures the figure has a renderer, creating one if necessary.

        Parameters
        ----------
        data : Data2D
            Data2D object containing the geometry to plot
        """
        # Check if renderer exists by looking for image_rgba glyph in figure renderers
        has_renderer = any(
            hasattr(renderer, 'glyph') and
            hasattr(renderer.glyph, '__class__') and
            renderer.glyph.__class__.__name__ == 'ImageRGBA'
            for renderer in self.figure.renderers
        )

        if not has_renderer:
            # Renderer is missing, recreate it
            logger.info("Replacing missing renderer")
            img, view, grid, val_grid = get_grids(data, self.display_edges)

            if self.save_data:
                self.data = data
                self.cell_name_grid = np.array(grid)

            self.source_grid = ColumnDataSource(
                {
                    GRID: [img],
                    CELL_NAMES: [grid],
                    CELL_VALUES: [val_grid],
                }
            )

            self.dw = data.u_values.max() - data.u_values.min()
            self.dh = data.v_values.max() - data.v_values.min()

            self.image = self.figure.image_rgba(
                image=GRID,
                x=data.u_values.min(),
                y=data.v_values.min(),
                dw=self.dw,
                dh=self.dh,
                source=self.source_grid,
            )
            return True  # Renderer was created
        return False  # Renderer already existed

    def update_2d_frame(
        self,
        data: Data2D,
    ):
        """Updates plot to the figure

        Parameters
        ----------
        data : Data2D
            Data2D object containing the data to update
        """
        # First ensure the renderer exists (recover from edge cases where it's missing)
        renderer_created = self._ensure_renderer_exists(data)

        # If we just created the renderer, we're done
        if renderer_created:
            return

        img, view, grid, val_grid = get_grids(data, self.display_edges)

        if self.save_data:
            self.data = data
            self.cell_name_grid = np.array(grid)

        self.source_grid.update(
            data={
                GRID: [img],
                CELL_NAMES: [grid],
                CELL_VALUES: [val_grid],
            }
        )

        self.dw = data.u_values.max() - data.u_values.min()
        self.dh = data.v_values.max() - data.v_values.min()

        self.image.glyph.update(
            x=data.u_values.min(),
            y=data.v_values.min(),
            dw=self.dw,
            dh=self.dh,
        )

    def update_colors(
        self,
        data: Data2D,
    ):
        """Updates the colors of the displayed polygons

        Parameters
        ----------
        data : Data2D
            Data2D object containing the data to update
        """
        # Check if renderer exists (recover from edge cases where it's missing)
        renderer_created = self._ensure_renderer_exists(data)

        # If we just created the renderer, we're done
        if renderer_created:
            return

        self.update_2d_frame(data)

    def update_range(self, event: events.RangesUpdate):
        """Forward the figure range change to the registered callback."""
        self.range_callback(event.x0, event.x1, event.y0, event.y1)

    def _set_callback_on_range_update(self, callback: IO):
        """Sets a callback to update the x and y ranges in the GUI.

        Parameters
        ----------
        callback : IO
            Function that takes x0, x1, y0, y1 as arguments
        """
        self.range_callback = callback
        self.figure.on_event("rangesupdate", self.update_range)

    def make_panel(self) -> pn.viewable.Viewable:
        """Makes the Holoviz panel viewable displayed in the web app.

        Returns
        -------
        pn.viewable.Viewable
            Displayed viewable
        """
        return pn.pane.Bokeh(
            self.figure,
            name=GEOMETRY,
            sizing_mode="stretch_both",
            margin=0,
            styles={"border": "2px solid lightgray"},
        )

    def _disable_interactions(self, disable: bool):
        """Disables de plot interactions for multi panel web-app resizing

        Parameters
        ----------
        disable : bool
            Disable if True, enable if False
        """
        if disable:
            self.figure.toolbar.active_drag = None
        else:
            self.figure.toolbar.active_drag = [
                t for t in self.figure.toolbar.tools if type(t).__name__.startswith("PanTool")
            ][0]

    def __get_color_mapper_from_string(self, color_map_name: str) -> List[RGB]:
        """Gets a color list from a color map name

        Parameters
        ----------
        color_map_name : str
            Color map name

        Returns
        -------
        List[RGB]
            List of RGB colors
        """
        return [RGB(*c) for c in beautiful_color_maps[color_map_name]]

    def get_resolution(self) -> Tuple[float, float]:
        """Returns the current plot resolution to display. For resolution based codes, it will be replaced by the value present in the gui

        Returns
        -------
        Tuple[float, float]
            Resolution if possible, else (None, None)
        """
        # Try catch here in case the figure does not have inner_width or inner_height set.
        try:
            res_x = self.figure.inner_width
            res_y = self.figure.inner_height

            return res_x, res_y
        except:
            return None, None

    def export(self, file_name: str, title="Bokeh 2D plot"):
        """Exports the plot in a file

        Parameters
        ----------
        file_name : str
            Export file path
        """
        filename, file_extension = os.path.splitext(file_name)
        if not file_extension.lower() == ".html":
            raise ValueError(
                f"This plotter can only export to .html format, requested {file_extension}."
            )

        output_file(filename=file_name, title=title)

        # Moving sizing to auto to prevent over sizing
        self.figure.match_aspect = False
        self.figure.width_policy = "fixed"
        self.figure.height_policy = "fixed"

        save(self.figure)

        self.figure.match_aspect = True
        self.figure.width_policy = "max"
        self.figure.height_policy = "max"

    def _polygons_to_coords(
        self, polygons: List[PolygonElement]
    ) -> Tuple[List[List[Tuple[List[float]]]], List[List[Tuple[List[float]]]]]:
        """Convert polygon elements into the nested xs/ys lists Bokeh patches expect."""
        xs_dict = [
            [
                {
                    "exterior": p.exterior_polygon.x_coords,
                    "holes": [h.x_coords for h in p.holes],
                }
            ]
            for p in polygons
        ]

        ys_dict = [
            [
                {
                    "exterior": p.exterior_polygon.y_coords,
                    "holes": [h.y_coords for h in p.holes],
                }
            ]
            for p in polygons
        ]

        xs: List[List[Tuple[List[float]]]] = [
            [[p["exterior"], *p["holes"]] for p in mp] for mp in xs_dict
        ]
        ys: List[List[Tuple[List[float]]]] = [
            [[p["exterior"], *p["holes"]] for p in mp] for mp in ys_dict
        ]

        return xs, ys

    def send_event(self, callback):
        """Calling the callback to update the position and current cell_id to the layout

        Parameters
        ----------
        callback : function
            Function to call
        """
        # If the mouse is hovered while a range update triggered update is done, the self.source_grid.data length is updated faster than the data coming from the mouse.
        #   The value of self.source_mouse.data["index"][0] will be greater than the polygon length. In this case, the callback is not called.
        hovered_cell = None
        if "i" in self.source_mouse.data:
            i, j = int(self.source_mouse.data["i"][0]), int(self.source_mouse.data["j"][0])

            if (
                self.cell_name_grid is not None
                and j < len(self.cell_name_grid)
                and i < len(self.cell_name_grid[j])
            ):
                hovered_cell = self.cell_name_grid[j, i]

        callback(
            screen_location=(self.source_mouse.data["sx"][0], self.source_mouse.data["sy"][0]),
            space_location=(
                self.source_mouse.data["x"][0],
                self.source_mouse.data["y"][0],
                self.source_mouse.data["z"][0],
            ),
            cell_id=hovered_cell,
        )

    def on_mouse_move(self, _):
        """Callback called when the mouse is moved. The mouse location in the grid is saved, and an update is requested at the current location after a timeout.

        Parameters
        ----------
        _ : Any
            Calling event
        """
        if "i" in self.source_mouse.data:
            i, j = int(self.source_mouse.data["i"][0]), int(self.source_mouse.data["j"][0])

            if pn.state.curdoc is not None:
                pn.state.curdoc.add_timeout_callback(
                    functools.partial(self.update_plot_after_mouse_move, i=i, j=j), 250
                )

    def update_plot_after_mouse_move(self, i: int, j: int):
        """Updates the plot after changing the cell at location (i, j) to 0.6. The update is only done if the mouse is currently at (i, j)

        Parameters
        ----------
        i : int
            U coordinate
        j : int
            V coordinate
        """
        i_, j_ = int(self.source_mouse.data["i"][0]), int(self.source_mouse.data["j"][0])

        if self.active and i == i_ and j == j_:
            if self.cell_name_grid is not None:
                hovered_cell = self.cell_name_grid[j, i]

                if hovered_cell != self.last_update_cell:
                    self.save_data = False
                    data = self.data.copy()

                    data.cell_colors[list(data.cell_ids).index(hovered_cell)][3] = 0.6 * 255

                    self.update_2d_frame(data)

                    self.last_update_cell = hovered_cell
                    self.save_data = True

    def reset_hover(
        self,
    ):
        """Clear the hovered cell highlight and restore the frame."""
        self.active = False
        self.save_data = False
        self.update_2d_frame(self.data)
        self.last_update_cell = None
        self.save_data = True

    def provide_on_mouse_move_callback(self, callback: Callable):
        """Stores a function to call everytime the user moves the mouse on the plot.
        Functions arguments are location, cell_id.

        Parameters
        ----------
        callback : Callable
            Function to call.
        """
        super().provide_on_mouse_move_callback(callback)

        self.figure.on_event(bokeh.events.MouseMove, functools.partial(self.send_event, callback))

    def provide_on_clic_callback(self, callback: Callable):
        """Stores a function to call everytime the user clics on the plot.
        Functions arguments are location, cell_id.

        Parameters
        ----------
        callback : Callable
            Function to call.
        """
        super().provide_on_clic_callback(callback)

        self.figure.on_event(bokeh.events.Tap, functools.partial(self.send_event, callback))
        # self.figure.add_tools(TapTool())

    def set_axes(
        self,
        u: Tuple[float, float, float],
        v: Tuple[float, float, float],
        origin: Tuple[float, float, float],
    ):
        """Stores the u v axes of the current plot

        Parameters
        ----------
        u : Tuple[float, float, float]
            Horizontal axis direction vector
        v : Tuple[float, float, float]
            Vertical axis direction vector
        origin : Tuple[float, float, float]
            Frame center
        """
        w_vector = np.cross(np.array(u), np.array(v))

        new_data = self.source_coordinates.data.copy()
        new_data["u0"] = [u[0]]
        new_data["u1"] = [u[1]]
        new_data["u2"] = [u[2]]
        new_data["v0"] = [v[0]]
        new_data["v1"] = [v[1]]
        new_data["v2"] = [v[2]]
        new_data["w0"] = [w_vector[0]]
        new_data["w1"] = [w_vector[1]]
        new_data["w2"] = [w_vector[2]]

        umin = np.dot(u, origin) - self.dw / 2
        vmin = np.dot(v, origin) - self.dh / 2
        w = np.dot(w_vector, origin)

        new_data["u_min"] = [umin]
        new_data["dw"] = [self.dw]
        new_data["v_min"] = [vmin]
        new_data["dh"] = [self.dh]
        new_data["w"] = [w]

        self.source_coordinates.update(data=new_data)

    def get_mouse_location(self) -> Tuple[float, float, float]:
        """Returns the current mouse location (returns the panel exit location if out)

        Returns
        -------
        Tuple[float, float, float]
            Mouse location
        """
        return (
            self.permanent_source_mouse.data["x"],
            self.permanent_source_mouse.data["y"],
            self.permanent_source_mouse.data["z"],
        )

    def get_mouse_info(self) -> str:
        """Returns a human-readable string describing the hovered cell (coordinates, cell id, value).

        Returns an empty string when the mouse is not over this figure.
        """
        if not self._mouse_inside:
            return ""
        x = self.source_mouse.data["x"][0]
        y = self.source_mouse.data["y"][0]
        z = self.source_mouse.data["z"][0]
        info = f"({x:.3f}, {y:.3f}, {z:.3f})"
        if "i" in self.source_mouse.data and self.cell_name_grid is not None:
            i, j = int(self.source_mouse.data["i"][0]), int(self.source_mouse.data["j"][0])
            if j < len(self.cell_name_grid) and i < len(self.cell_name_grid[j]):
                cell_id = self.cell_name_grid[j, i]
                info += f" | Cell: {cell_id}"
                if CELL_VALUES in self.source_grid.data:
                    val_grid = self.source_grid.data[CELL_VALUES][0]
                    if j < val_grid.shape[0] and i < val_grid.shape[1]:
                        info += f" | Value: {val_grid[j, i]}"
        return info

    def set_range(self, u_range: Tuple[float, float], v_range: Tuple[float, float]):
        """Updates the plot ranges

        Parameters
        ----------
        u_range : Tuple[float, float]
            Range along the horizontal axis
        v_range : Tuple[float, float]
            Range along the vertical axis
        """
        u_center = (u_range[0] + u_range[1]) / 2
        v_center = (v_range[0] + v_range[1]) / 2

        u_span = abs(u_range[1] - u_range[0])
        v_span = abs(v_range[1] - v_range[0])

        # Forcing the plot to move to the data ranges for smoother use
        res_x, res_y = self.get_resolution()
        # The size is null while the plot is hidden
        if res_x and res_y:
            aspect = res_x / res_y

            if u_span / v_span > aspect:
                v_span = u_span / aspect
            else:
                u_span = v_span * aspect

        self.figure.x_range.start = u_center - u_span / 2
        self.figure.x_range.end = u_center + u_span / 2
        self.figure.y_range.start = v_center - v_span / 2
        self.figure.y_range.end = v_center + v_span / 2
