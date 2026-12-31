"""Invisible edge of the settings, dragged to change their width."""

import param
from panel.custom import JSComponent


class SidebarEdge(JSComponent):
    """Edge resizing the component placed just before it in a row. It takes no space and is not
    visible, only the mouse cursor changes above it.

    A double click gives back the default width, the arrow keys resize it from the keyboard.
    """

    size = param.Integer(300, doc="Width of the resized component (px), updated after the drag")
    default_size = param.Integer(300, doc="Width after a double click (px)")
    smallest = param.Integer(240, doc="Smallest width (px)")
    color = param.String("", doc="Color of the edge when it is selected with the keyboard")

    _esm = """
    export function render({ model, view }) {
        const edge = document.createElement("div");
        edge.className = "edge";
        edge.tabIndex = 0;
        edge.setAttribute("role", "separator");
        edge.setAttribute("aria-orientation", "vertical");
        edge.setAttribute("aria-label", "Settings width");
        edge.style.setProperty("--color", model.color);

        let start = null;
        let size = model.size;
        // Large enough for the widgets, and always leaves space to the plots
        const limit = (value) =>
            Math.round(Math.max(model.smallest, Math.min(value, window.innerWidth * 0.6)));
        const show = (value) => {
            size = limit(value);
            const target = view.el.previousElementSibling;
            if (target) target.style.width = `${size}px`;
            edge.setAttribute("aria-valuenow", size);
        };
        const send = () => { model.size = size; };

        edge.addEventListener("pointerdown", (event) => {
            if (event.button !== 0) return;
            start = { x: event.clientX, size: view.el.previousElementSibling.offsetWidth };
            edge.setPointerCapture(event.pointerId);
            event.preventDefault();
        });
        edge.addEventListener("pointermove", (event) => {
            if (start) show(start.size + event.clientX - start.x);
        });
        const stop = () => {
            if (!start) return;
            start = null;
            send();
        };
        edge.addEventListener("pointerup", stop);
        edge.addEventListener("pointercancel", stop);
        edge.addEventListener("dblclick", () => { show(model.default_size); send(); });
        edge.addEventListener("keydown", (event) => {
            const step = { ArrowLeft: -16, ArrowRight: 16 }[event.key];
            if (!step) return;
            event.preventDefault();
            event.stopPropagation();
            show(size + step);
            send();
        });
        model.on("size", () => { if (!start && model.size !== size) show(model.size); });
        return edge;
    }
    """

    _stylesheets = [
        """
:host {width: 0 !important; flex: none !important; position: relative; z-index: 5;
    overflow: visible;}
.edge {position: absolute; top: 0; bottom: 0; left: -3px; width: 10px; cursor: col-resize;
    touch-action: none; outline: none;}
.edge:focus-visible {box-shadow: inset 2px 0 0 var(--color);}
"""
    ]
