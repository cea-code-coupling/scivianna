"""Panel component displaying a figure under a line with its name and its buttons."""

import panel as pn
import param
from panel.custom import Child, ReactiveHTML


class Overlay(ReactiveHTML):
    """Frame of a view: a line with the view name and buttons, above the figure.

    A click on the name line increments ``picked``. The component also tracks keyboard events
    while the mouse is inside the figure and stores the last pressed key in the ``key`` parameter."""

    key = param.String("")
    """Last key pressed while the mouse was in the frame"""
    picked = param.Integer(0)
    """Number of clicks on the name line"""

    figure = Child()
    """Figure : main component"""
    title = Child()
    """View name (left of the name line)"""
    subtitle = Child()
    """Displayed field, next to the name. Hidden first when the frame is narrow"""
    tools = Child()
    """Buttons (right of the name line)"""

    full_title = param.String("")
    """Text displayed when the mouse stays on the name"""
    line_color = param.String("#e2e2e2")
    """Color of the line between the name and the figure"""
    header_display = param.String("none")
    """CSS display of the name line: flex, or none if hidden"""
    figure_height = param.String("100%")
    """CSS height of the figure, depends on the name line visibility"""
    narrow_tools = param.String("none")
    """CSS display of the buttons when the frame is narrow and not hovered"""

    _stylesheets = [
        """
.scivianna-frame {position: relative; width: 100%; height: 100%; display: flex;
    flex-direction: column; overflow: hidden; border-radius: inherit;}
.scivianna-header {container-type: inline-size; flex: none; height: 36px; width: 100%;
    box-sizing: border-box; cursor: pointer;}
.scivianna-line {display: flex; align-items: center; gap: 6px; height: 100%;
    padding: 0 6px 0 12px; box-sizing: border-box;}
.scivianna-names {display: flex; gap: 10px; flex: 1; min-width: 0; overflow: hidden;
    white-space: nowrap;
    -webkit-mask-image: linear-gradient(to right, #000 calc(100% - 18px), transparent);
    mask-image: linear-gradient(to right, #000 calc(100% - 18px), transparent);}
.scivianna-names > div {flex: none;}
@container (max-width: 330px) {.scivianna-field {display: none;}}
@container (max-width: 240px) {
    .scivianna-tools {display: var(--narrow-tools);}
    .scivianna-line:hover .scivianna-tools {display: block;}
}
"""
    ]

    _template = """
<div id="figure-container" class="scivianna-frame"
     onmouseenter="${script('enter')}"
     onmouseleave="${script('leave')}">
  <div id="header" class="scivianna-header" onpointerdown="${script('pick')}"
       style="display: ${header_display}; border-bottom: 1px solid ${line_color}; --narrow-tools: ${narrow_tools}">
    <div class="scivianna-line" style="width: 100%">
      <div id="names" class="scivianna-names" title="${full_title}">
        <div id="title-container">${title}</div>
        <div id="subtitle-container" class="scivianna-field">${subtitle}</div>
      </div>
      <div id="tools-container" class="scivianna-tools">${tools}</div>
    </div>
  </div>
  <div id="figure" style="width: 100%; height: ${figure_height};">${figure}</div>
</div>
"""
    """HTML code of the elemet display"""

    _scripts = {
        "enter": """
        state.inside = true;

        if (!state.keyHandler) {
            state.keyHandler = (event) => {
                if (state.inside)
                    data.key = event.key;
            };
            window.addEventListener("keydown", state.keyHandler);
        }
    """,
        "leave": """
        state.inside = false;
    """,
        "remove": """
        if (state.keyHandler)
            window.removeEventListener("keydown", state.keyHandler);
        if (state.observer)
            state.observer.disconnect();
    """,
        "pick": """
        data.picked = data.picked + 1;
    """,
        # Each time the size of the figure changes:
        #   - Bokeh may miss a change of height, then the plot is laid out again
        #   - a plot keeps its ranges in a frame of another shape, so it is stretched. Its center is
        #     kept, and both axes get the same scale. If the whole geometry was visible, it is fitted
        #     in the new frame, otherwise the user zoomed and nothing gets hidden.
        "render": """
        const plots = () => {
            const found = [], seen = new Set();
            const visit = (v) => {
                if (!v || seen.has(v)) return;
                seen.add(v);
                if (v.model && v.model.type == "Figure") found.push(v);
                else for (const child of v.child_views || []) visit(child);
            };
            visit(view);
            return found;
        };
        const extent = (values) => {
            let low = Infinity, high = -Infinity;
            const visit = (x) => {
                if (typeof x == "number") {
                    if (x < low) low = x;
                    if (x > high) high = x;
                } else if (x && x.length != null && typeof x != "string") {
                    for (const y of x) visit(y);
                }
            };
            visit(values);
            return [low, high];
        };
        const restore = (m) => {
            if (!m.match_aspect || !m.inner_width || !m.inner_height) return;
            let x = [m.x_range.start, m.x_range.end], y = [m.y_range.start, m.y_range.end];
            const ratio = ((x[1] - x[0]) / m.inner_width) / ((y[1] - y[0]) / m.inner_height);
            if (!isFinite(ratio) || ratio <= 0 || Math.abs(ratio - 1) < 0.01) return;
            for (const r of m.renderers) {
                const columns = r.data_source && r.data_source.data;
                const get = (n) => columns && (columns.get ? columns.get(n) : columns[n]);
                if (!get("xs") || !get("ys")) continue;
                const dx = extent(get("xs")), dy = extent(get("ys"));
                if (!isFinite(dx[0]) || !isFinite(dy[0])) break;
                if (dx[0] >= x[0] && dx[1] <= x[1] && dy[0] >= y[0] && dy[1] <= y[1]) {
                    const px = 0.02 * (dx[1] - dx[0]), py = 0.02 * (dy[1] - dy[0]);
                    x = [dx[0] - px, dx[1] + px];
                    y = [dy[0] - py, dy[1] + py];
                }
                break;
            }
            const scale = Math.max((x[1] - x[0]) / m.inner_width, (y[1] - y[0]) / m.inner_height);
            const cx = (x[0] + x[1]) / 2, cy = (y[0] + y[1]) / 2;
            const w = scale * m.inner_width / 2, h = scale * m.inner_height / 2;
            m.x_range.setv({start: cx - w, end: cx + w});
            m.y_range.setv({start: cy - h, end: cy + h});
        };
        const check = () => {
            for (const plot of plots()) {
                const box = plot.el.getBoundingClientRect(), m = plot.model;
                if (!box.width || !box.height) continue;
                // Only the selected frame is outlined, not the last clicked plot
                const canvas = plot.canvas_view && plot.canvas_view.shadow_el;
                const events = canvas && canvas.querySelector(".bk-events");
                if (events) events.style.outline = "none";
                if (Math.abs(box.height - m.outer_height) > 1 || Math.abs(box.width - m.outer_width) > 1)
                    plot.compute_layout();
                setTimeout(() => restore(m), 50);
            }
        };
        if (state.observer) state.observer.disconnect();
        state.observer = new ResizeObserver(() => {
            for (const timer of state.timers || []) clearTimeout(timer);
            state.timers = [100, 700].map((delay) => setTimeout(check, delay));
        });
        state.observer.observe(figure);
    """,
    }

    @pn.io.hold()
    def hide_buttons(self, *args, **kwargs):
        """Hides the name line, the figure takes all the space"""
        self.param.update(header_display="none", figure_height="100%")

    @pn.io.hold()
    def show_buttons(self, *args, **kwargs):
        """Shows the name line above the figure"""
        self.param.update(header_display="block", figure_height="calc(100% - 36px)")
