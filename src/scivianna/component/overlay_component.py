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

    range_events = param.Boolean(False)
    """Whether the panel is recomputed when its range changes (``UpdateEvent.RANGE_CHANGE``)"""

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
        for (const timer of state.timers || [])
            clearTimeout(timer);
        if (state.pointerHandler)
            for (const type of ["pointerdown", "pointerup", "pointercancel"])
                window.removeEventListener(type, state.pointerHandler, true);
    """,
        "pick": """
        data.picked = data.picked + 1;
    """,
        # While the size of the figure changes:
        #   - Bokeh lays its plots out once the size is stable, they are laid out on each frame
        #   - a plot keeps its ranges in a frame of another shape, so it is stretched. Both axes get
        #     the same scale, around the same center. If the whole geometry was visible it still is,
        #     with the same margin, otherwise the user zoomed and nothing gets hidden.
        # The ranges are computed from the last ones chosen by the user (stored in state.chosen), not
        # from the previous size: a frame given back its size displays what it did.
        # The new ranges stay in the page until the size is stable and the mouse is released. They are
        # then sent once to the server, which recomputes the panels updated on a range change.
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
        // An edited range is no longer adapted to a new geometry by Bokeh, unless its flag is kept
        const assign = (range, start, end, options) => {
            const interactive = range.have_updated_interactively;
            range.setv({start, end}, options);
            range.have_updated_interactively = interactive;
        };
        const same = (a, b) => Math.abs(a - b) <= 1e-6 * (Math.abs(a) + Math.abs(b));
        // Region that stays visible: the one displayed, or the geometry if it is fully displayed
        const region = (m) => {
            const x = [m.x_range.start, m.x_range.end], y = [m.y_range.start, m.y_range.end];
            if (data.range_events) return {x, y};
            for (const r of m.renderers) {
                const columns = r.data_source && r.data_source.data;
                const get = (n) => columns && (columns.get ? columns.get(n) : columns[n]);
                if (!get("xs") || !get("ys")) continue;
                const dx = extent(get("xs")), dy = extent(get("ys"));
                // No scale can be deduced from a point or a line
                if (!(dx[1] > dx[0] && dy[1] > dy[0])) break;
                const margin = Math.min(
                    ((x[1] - x[0]) / (dx[1] - dx[0]) - 1) / 2,
                    ((y[1] - y[0]) / (dy[1] - dy[0]) - 1) / 2,
                );
                if (dx[0] >= x[0] && dx[1] <= x[1] && dy[0] >= y[0] && dy[1] <= y[1]) {
                    const px = margin * (dx[1] - dx[0]), py = margin * (dy[1] - dy[0]);
                    return {x: [dx[0] - px, dx[1] + px], y: [dy[0] - py, dy[1] + py]};
                }
                break;
            }
            return {x, y};
        };
        const restore = (m) => {
            if (!m.match_aspect || !m.inner_width || !m.inner_height) return;
            const xr = m.x_range, yr = m.y_range;
            const now = [xr.start, xr.end, yr.start, yr.end];
            // The geometry follows the range, so Bokeh must not adapt the range to the geometry
            if (data.range_events && now.every(isFinite))
                xr.have_updated_interactively = yr.have_updated_interactively = true;
            const ratio = ((now[1] - now[0]) / m.inner_width) / ((now[3] - now[2]) / m.inner_height);
            if (!isFinite(ratio) || ratio <= 0 || Math.abs(ratio - 1) < 0.002) return;
            let chosen = state.chosen.get(m.id);
            if (!chosen || !chosen.given.every((value, i) => same(value, now[i])))
                chosen = region(m);
            const {x, y} = chosen;
            const scale = Math.max((x[1] - x[0]) / m.inner_width, (y[1] - y[0]) / m.inner_height);
            const cx = (x[0] + x[1]) / 2, cy = (y[0] + y[1]) / 2;
            const w = scale * m.inner_width / 2, h = scale * m.inner_height / 2;
            chosen.given = [cx - w, cx + w, cy - h, cy + h];
            state.chosen.set(m.id, chosen);
            state.unsent.add(m.id);
            assign(xr, cx - w, cx + w, {sync: false});
            assign(yr, cy - h, cy + h, {sync: false});
        };
        // Bokeh sends the values that change, so the ranges are silently emptied first
        const send = (plot) => {
            const m = plot.model, now = [m.x_range, m.y_range].flatMap((r) => [r.start, r.end]);
            const sent = state.sent.get(m.id);
            const moved = !sent || !sent.every((value, i) => same(value, now[i]));
            const recompute = data.range_events && m.match_aspect && now.every(isFinite) && moved;
            if (!state.unsent.delete(m.id) && !recompute) return;
            state.sent.set(m.id, now);
            for (const range of [m.x_range, m.y_range]) {
                const {start, end} = range;
                range.setv({start: NaN, end: NaN}, {silent: true, sync: false});
                assign(range, start, end);
            }
            if (recompute) plot.trigger_ranges_update_event();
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
                restore(m);
            }
        };
        const settle = () => {
            check();
            if (!state.pressed) plots().forEach(send);
        };
        state.chosen = state.chosen || new Map();
        state.unsent = state.unsent || new Set();
        state.sent = state.sent || new Map();
        state.timers = state.timers || [];
        if (!state.pointerHandler) {
            state.pointerHandler = (event) => {
                state.pressed = event.type == "pointerdown";
                if (!state.pressed && state.unsent.size) state.timers.push(setTimeout(settle, 50));
            };
            for (const type of ["pointerdown", "pointerup", "pointercancel"])
                window.addEventListener(type, state.pointerHandler, true);
        }
        if (state.observer) state.observer.disconnect();
        state.observer = new ResizeObserver(() => {
            cancelAnimationFrame(state.frame);
            state.frame = requestAnimationFrame(check);
            // Once the size is stable, for a plot which was not ready
            for (const timer of state.timers || []) clearTimeout(timer);
            state.timers = [150, 700].map((delay) => setTimeout(settle, delay));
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
