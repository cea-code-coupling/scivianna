# Scivianna Logo Example

This example reads the scivianna logo as an unstructured 2D mesh. It is a compact example of a `Geometry2DPolygon` interface which uses every `VisualizationMode`.

## Files

| File | Description |
|------|-------------|
| `__init__.py` | Package initialization file |
| `logo.py` | Interface definition and panel creation |
| `plot_api.py` | Plot of the logo with the matplotlib API, makes the icons of scivianna |
| `logo.png` | Logo image read by the interface |
| `description.md` | Example description for the demonstrator |
| `readme.md` | This documentation file |

## Fields

| Field | Coloring mode | Description |
|-------|---------------|-------------|
| **BuRd value** | `FROM_VALUE` | Closest position of the cell color on the `BuRd` colormap, from 0 to 1 |
| **Image colors** | `FROM_COLOR` | Color of the cell in the image |
| **Component** | `FROM_STRING` | Part of the logo: body, head, eye, tongue, node, link or wordmark |
| **Cell area** | `FROM_VALUE` | Area of the cell, in square pixels |
| **Mesh** | `NONE` | Cell edges only |

## How it works

1. The lines of the snake are defined in `logo.py`, in image pixels. The cells are built from their intersections with `shapely.ops.polygonize`.
2. The letters are traced in the image with `contourpy`.
3. The color of a cell is the median color of the image inside the cell, away from its edges.

As the lines are specific to this logo, the interface can't read another image.

## Icons

`plot_api.py` plots the logo without its text with `scivianna.plotter_2d.api`, using the `DISPLAY_TEXT` option of the interface. Run it to update the images of `scivianna/icon`:

- `logo.svg`: readme and top bar of the window
- `logo_tile.svg`: same on a white tile, for the dark backgrounds
- `logo.ico`: window icon in the task bar

## Usage

Run the `logo.py` file, or:

```python
from scivianna_example.logo.logo import make_panel

panel = make_panel(None)
panel.show()
```
