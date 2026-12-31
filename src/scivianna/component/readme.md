# Scivianna Component Module

The `component` module provides custom UI components for building interactive Scivianna dashboards using Panel.

## Files

| File | Description |
|------|-------------|
| `__init__.py` | Package initialization file |
| `gridstack_component.py` | GridStack layout component for resizable, draggable panels |
| `overlay_component.py` | Frame of a view: name and buttons above the plot, with keyboard event support |
| `tool_widgets.py` | Building blocks of the tool settings (captions, segmented choices, switches...) |
| `sidebar_edge.py` | Invisible edge dragged to resize the settings |
| `server_file_browser.py` | File browser component for server-side file navigation |
| `splitjs_component.py` | Split-pane component using Split.js for resizable divisions |
| `dist/` | Compiled JavaScript bundles for custom components |

## Components Overview

### GridStack Component
Implements a grid-based layout system where panels can be:
- Resized dynamically
- Dragged to new positions
- Added or removed interactively

### Overlay Component
Frame displaying a visualization plot under a line with its name. Features:
- **Name line**: Name, displayed field and buttons above the plot, never over the data. A click on it increments `picked`, `hide_buttons()` leaves all the space to the plot
- **Proportions**: Both axes of a 2D plot keep the same scale when the size of the frame changes
- **Keyboard events**: Captures keyboard input when mouse is inside the figure area (via the `key` parameter)

### SplitJS Component
Creates split-pane layouts with draggable dividers for flexible horizontal or vertical divisions.

### Server File Browser
Enables browsing and loading files from the server filesystem directly within the Panel application.
