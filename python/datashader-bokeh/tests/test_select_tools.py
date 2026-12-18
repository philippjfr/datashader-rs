"""DatashaderBoxSelectTool, DatashaderLassoSelectTool and how a selection is drawn.

The tools combine each selection with the current one by their mode or the modifier keys,
in client mode in the browser and in server mode through the server's answer, and clear it
on Escape. The renderer draws the selected rows over the others.
"""

import base64
import json
import shutil
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pytest
import server_stub
from bokeh.embed import file_html
from bokeh.events import LegendItemClick
from bokeh.models import ColumnDataSource, Legend
from bokeh.plotting import figure
from bokeh.resources import INLINE

from datashader_bokeh import DatashaderBoxSelectTool, DatashaderLassoSelectTool, DatashaderRenderer
from datashader_bokeh.selection import check_selection_request, decode_selection
from helpers import HELPER_JS, WAIT_FRAMES_GT, bokeh_serve, grab_frame, open_page
from test_selection import B64, app_data

TESTS = Path(__file__).resolve().parent
N = 200_000

APP = textwrap.dedent(
    """
    import json
    import sys
    sys.path.insert(0, {tests!r})
    from bokeh.io import curdoc
    from bokeh.models import Button, ColumnDataSource, ResetTool
    from bokeh.plotting import figure

    from datashader_bokeh import DatashaderBoxSelectTool, DatashaderLassoSelectTool, DatashaderRenderer, DatashaderTapTool
    import numpy as np
    import server_stub

    rng = np.random.default_rng(5)
    centers = np.array([(-1.5, -1.0), (1.2, 0.8), (0.0, 1.8)])
    idx = rng.integers(0, 3, 200_000)
    pts = centers[idx] + rng.normal(0, 1, (200_000, 2)) * np.array([0.5, 0.35, 0.25])[idx, None]
    data = {{"x": pts[:, 0], "y": pts[:, 1]}}
    args = curdoc().session_context.request.arguments
    mode = args["mode"][0].decode()
    if "geometry" in args:
        data = dict(x=[-2., 0.], y=[-1., 0.], vessel=[10, 20], name=["A", "B"], kind=[0, 1])
    fig = figure(width=500, height=400, x_range=(-4, 4), y_range=(-3, 4), tools="")
    box = DatashaderBoxSelectTool()
    lasso = DatashaderLassoSelectTool(mode="replace" if "replace" in args else "xor")
    fig.add_tools(box, lasso)
    fig.toolbar.active_drag = box
    if mode == "server":
        r = DatashaderRenderer(aggregation="server", x="x", y="y", data_bounds=(-4, 4, -3, 4))
        r.on_aggregate_request(lambda request: server_stub.aggregate(data, request))
        r.on_selection_request(lambda request: server_stub.select(data, request))
    else:
        r = DatashaderRenderer(source=ColumnDataSource(data), x="x", y="y", backend="wasm")
    fig.renderers.append(r)
    if "geometry" in args:
        fig.add_tools(ResetTool())
        fig.add_tools(DatashaderTapTool(datashader_renderers=[r], mode="replace"))
        fig.toolbar.active_tap = None
        box.overlay.fill_color = "red"
        box.overlay.fill_alpha = 0.5
        r.selection_policy = "geometry"
        r.hover_columns = None if "private" in args else ["vessel", "name"]
        if "service" in args:
            from datashader_rs import AggregationService
            service = AggregationService(data["x"], data["y"], dict(vessel=data["vessel"]))
            r.on_hover_request(service.nearest_rows)
        elif "delayed" not in args:
            r.on_hover_request(lambda request: server_stub.nearest_rows(data, request))
        clear = Button(label="Clear brush")
        clear.on_click(lambda: r.clear_selection_geometry())
        curdoc().add_root(clear)
        r.category = "kind"
        r.categories = ["Boat", "Ferry"]
        for name in r.categories:
            fig.scatter([], [], legend_label=name)
        r.link_legend(fig.legend[0])
        def echo(attr, old, new):
            fig.tags = [json.dumps(new)]
        r.on_change("selection_geometry", echo)
    curdoc().add_root(fig)
    """
)


@pytest.fixture(scope="module")
def tools_server(tmp_path_factory):
    d = tmp_path_factory.mktemp("tools_app")
    (d / "main.py").write_text(APP.format(tests=str(TESTS)))
    with bokeh_serve(d, "?mode=client") as (url, _):
        yield url


def drag(pg, points, modifiers=()):
    for key in modifiers:
        pg.keyboard.down(key)
    pg.mouse.move(*points[0])
    pg.mouse.down()
    for p in points[1:]:
        pg.mouse.move(*p, steps=4)
    pg.mouse.up()
    for key in modifiers:
        pg.keyboard.up(key)


SELECTION_JS = f"""() => {{
  const {{r}} = window.__ds()
  return {{b64: ({B64})(r.model.selection), id: r.model.selection_id, stats: {{...r.stats}}}}
}}"""


@pytest.mark.parametrize("mode", ["client", "server"])
def test_tool_modes_and_escape(browser, tools_server, mode):
    data = app_data()
    pg = browser.new_page(viewport={"width": 800, "height": 600})
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    try:
        pg.goto(f"{tools_server}?mode={mode}")
        pg.wait_for_function("window.Bokeh && Bokeh.index && Object.keys(Bokeh.index).length > 0", timeout=30000)
        pg.evaluate(HELPER_JS)
        pg.wait_for_function(
            "() => { const d = window.__ds(); return d != null && d.r.stats.frames > 0 }", timeout=30000
        )
        left, top = pg.evaluate("() => { const b = window.__ds().view.frame.bbox; return [b.left, b.top] }")
        canvas = pg.locator(".bk-Canvas, canvas").first.bounding_box()
        ox, oy = canvas["x"] + left, canvas["y"] + top

        # Frame-relative points in data coordinates; the scales map canvas coordinates.
        def to_data(points):
            return pg.evaluate(
                """(pts) => { const f = window.__ds().view.frame
                return pts.map(([sx, sy]) => [f.x_scale.invert(sx), f.y_scale.invert(sy)]) }""",
                [[left + sx, top + sy] for sx, sy in points],
            )

        def box_mask(sx0, sy0, sx1, sy1):
            (x0, y0), (x1, y1) = to_data([(sx0, sy0), (sx1, sy1)])
            req = {"type": "rect", "x0": x0, "x1": x1, "y0": y0, "y1": y1}
            return server_stub.select(data, check_selection_request({"id": 0, "geometry": req}))

        def wait_selection(n):
            key = "local_selections" if mode == "client" else "server_selections"
            pg.wait_for_function(f"() => window.__ds().r.stats.{key} >= {n}", timeout=10000)
            sel = pg.evaluate(SELECTION_JS)
            return None if sel["b64"] is None else decode_selection(base64.b64decode(sel["b64"]), N), sel

        boxes = [
            ((120, 90, 300, 250), (), lambda cur, m: m),
            ((250, 150, 420, 330), ("Shift",), lambda cur, m: cur | m),
            ((200, 100, 350, 300), ("Control",), lambda cur, m: cur & m),
            ((220, 120, 280, 200), ("Shift", "Control"), lambda cur, m: cur & ~m),
        ]
        expected = np.zeros(N, bool)
        for k, ((sx0, sy0, sx1, sy1), keys, op) in enumerate(boxes, 1):
            drag(pg, [(ox + sx0, oy + sy0), (ox + sx1, oy + sy1)], keys)
            expected = op(expected, box_mask(sx0, sy0, sx1, sy1))
            mask, sel = wait_selection(k)
            assert mask is not None and np.array_equal(mask, expected), (k, mask.sum(), expected.sum())
            # One selection per drag: the base tool's SelectionGeometry event is not handled too.
            if mode == "client":
                assert sel["stats"]["local_selections"] == k
            else:
                assert sel["stats"]["selection_requests"] == sel["stats"]["server_selections"] == k
        assert 1000 < expected.sum() < N // 2

        # The lasso tool is in xor mode: rows inside it toggle.
        pg.evaluate(
            """() => { const tb = window.__ds().view.model.toolbar
            tb.active_drag = tb.tools.find((t) => t.tool_name == "Lasso Select") }"""
        )
        lasso = [(150, 120), (380, 140), (330, 320), (160, 280)]
        drag(pg, [(ox + x, oy + y) for x, y in lasso + lasso[:1]])
        poly = to_data(lasso)
        req = {"type": "poly", "x": [p[0] for p in poly], "y": [p[1] for p in poly]}
        expected ^= server_stub.select(data, check_selection_request({"id": 0, "geometry": req}))
        mask, _ = wait_selection(len(boxes) + 1)
        # Lasso vertices are pointer positions, so a few rows on its edges may differ.
        assert np.count_nonzero(mask != expected) <= 20, np.count_nonzero(mask != expected)

        # Escape clears the selection of the active tool's renderers.
        pg.evaluate(
            """() => { const {view} = window.__ds()
            view.canvas_view.ui_event_bus.hit_area.dispatchEvent(new KeyboardEvent("keyup", {key: "Escape", bubbles: true})) }"""
        )
        pg.wait_for_function("() => window.__ds().r.model.selection == null", timeout=10000)
        assert not errors, errors
    finally:
        pg.close()


def test_simplify_polygon():
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs Node.js")
    subprocess.run([node, "--test", TESTS / "js" / "selection_geometry.test.mjs"], check=True, timeout=30)


def test_geometry_policy_is_opt_in():
    renderer = DatashaderRenderer()
    assert renderer.selection_policy == "mask"
    assert renderer.selection_geometry is None
    with pytest.raises(ValueError):
        renderer.selection_policy = "unknown"

    renderer.selection_policy = "geometry"
    renderer.on_selection_request(lambda request: pytest.fail("geometry should never request a mask"))
    box = {"type": "rect", "x0": 0, "x1": 1, "y0": 0, "y1": 1}
    renderer.set_from_json("selection_request", {"id": 0, "geometry": box})


def test_link_legend_once_per_renderer():
    renderer = DatashaderRenderer()
    legend = Legend()
    renderer.link_legend(legend)
    renderer.link_legend(legend)
    assert len(legend.js_event_callbacks[LegendItemClick.event_name]) == 1


@pytest.mark.parametrize("mode", ["client", "server"])
def test_geometry_reaches_python_without_selecting_rows(browser, tools_server, mode):
    """The server echoes what Python received, not just what the browser set."""
    pg = open_page(browser, f"{tools_server}?mode={mode}&geometry=1")
    try:
        before, geo = grab_frame(pg)
        canvas = pg.locator(".bk-Canvas, canvas").first.bounding_box()
        ox, oy = canvas["x"] + geo["left"], canvas["y"] + geo["top"]

        def point(x, y):
            return ox + (x + 4) * geo["width"] / 8, oy + (4 - y) * geo["height"] / 7

        def report(kind):
            pg.wait_for_function(
                "kind => JSON.parse(window.__ds().view.model.tags[0] ?? 'null')?.geometry.type === kind",
                arg=kind,
                timeout=5000,
            )
            return json.loads(pg.evaluate("window.__ds().view.model.tags[0]"))

        drag(pg, [point(1, 2), point(-3, -2)], ["Shift"])
        box = report("rect")
        assert box["mode"] == "append"
        rect = box["geometry"]
        assert (rect["x0"], rect["x1"], rect["y0"], rect["y1"]) == pytest.approx((-3, 1, -2, 2), abs=0.03)
        pg.mouse.click(*point(-3, 3))
        after, _ = grab_frame(pg)
        assert pg.evaluate("window.__ds().r.model.hover_request") is None
        assert pg.evaluate("window.__ds().r.model.selection_geometry") == box
        assert np.count_nonzero((after[:, :, 0] > 240) & (after[:, :, 1] < 150)) > 1000

        pg.keyboard.press("Escape")
        pg.wait_for_function("window.__ds().view.model.tags[0] === 'null'")
        assert np.array_equal(before, grab_frame(pg)[0])
        pg.locator(".bk-tool-icon-lasso-select").first.click()
        drag(pg, [point(-3, 2), point(1, 2), point(1, -2), point(-3, -2), point(-3, 2)])
        lasso = report("poly")
        assert lasso["mode"] == "xor"
        vertices = check_selection_request(lasso)["polygon"]
        assert 4 <= len(vertices) <= 6
        assert vertices.mean(axis=0) == pytest.approx((-1, 0), abs=0.6)

        drag(pg, [point(-3, 1), point(-2, 1), point(-1, 1)])
        assert pg.evaluate("window.__ds().r.model.selection_geometry") == lasso
        pg.get_by_role("button", name="Clear brush").click()
        pg.wait_for_function(
            "window.__ds().view.model.tags[0] === 'null' && window.__ds().r.model.selection_geometry == null"
        )
        assert np.array_equal(before, grab_frame(pg)[0])

        pg.locator(".bk-tool-icon-tap-select").first.click()
        pg.keyboard.down("Shift")
        pg.mouse.click(*point(0, 0))
        pg.keyboard.up("Shift")
        hit = report("tap")
        assert hit["mode"] == "append"
        tap = hit["geometry"]
        assert tap["row"] == 1 and tap["keys"] == {"vessel": 20, "name": "B"}
        assert tap["bin"]["x0"] <= tap["x"] < tap["bin"]["x1"]
        assert tap["bin"]["y0"] <= tap["y"] < tap["bin"]["y1"]
        pg.get_by_text("Ferry", exact=True).click()
        assert report("legend")["geometry"] == {"type": "legend", "column": "kind", "category": "Ferry"}
        assert pg.evaluate("window.__ds().r.model.selection == null && window.__ds().r.model.selection_request == null")
        stats = pg.evaluate("window.__ds().r.stats")
        assert stats["local_selections"] == stats["selection_requests"] == 0
        assert stats["frames"] == geo["stats"]["frames"]
        assert not pg.errors
    finally:
        pg.close()


def test_reversed_axis_box_and_reset(browser, tools_server):
    pg = open_page(browser, f"{tools_server}?mode=server&geometry=1")
    try:
        pg.evaluate("window.__ds().view.model.y_range.setv({start: 4, end: -3})")
        canvas = pg.locator(".bk-Canvas, canvas").first.bounding_box()
        x, y = canvas["x"], canvas["y"]
        drag(pg, [(x + 80, y + 100), (x + 320, y + 260)])
        pg.wait_for_function("window.__ds().view.model.tags.length > 0")
        rect = json.loads(pg.evaluate("window.__ds().view.model.tags[0]"))["geometry"]
        assert rect["x0"] < rect["x1"] and rect["y0"] < rect["y1"]
        pg.locator('[title="Reset"]').click()
        pg.wait_for_function("window.__ds().view.model.tags[0] === 'null'")
        assert not pg.errors
    finally:
        pg.close()


def test_collapsed_replace_lasso_clears_the_brush(browser, tools_server):
    pg = open_page(browser, f"{tools_server}?mode=client&geometry=1&replace=1")
    try:
        canvas = pg.locator(".bk-Canvas, canvas").first.bounding_box()
        x, y = canvas["x"], canvas["y"]
        drag(pg, [(x + 80, y + 100), (x + 320, y + 260)])
        pg.wait_for_function("window.__ds().view.model.tags.length > 0")
        pg.locator(".bk-tool-icon-lasso-select").first.click()
        drag(pg, [(x + 80, y + 150), (x + 180, y + 150), (x + 280, y + 150)])
        pg.wait_for_function("window.__ds().view.model.tags[0] === 'null'", timeout=5000)
        assert not pg.errors
    finally:
        pg.close()


def test_switching_to_mask_removes_the_brush(browser, tools_server):
    pg = open_page(browser, f"{tools_server}?mode=client&geometry=1")

    def wait_for_brush(visible):
        pg.wait_for_function(
            """visible => {
              const {view} = window.__ds()
              const {x_scale, y_scale} = view.frame
              const ctx = view.canvas_view.primary.ctx
              const [r, g] = ctx.getImageData(x_scale.compute(-1), y_scale.compute(1), 1, 1).data
              return (r > g) === visible
            }""",
            arg=visible,
            timeout=5000,
        )

    try:
        pg.evaluate('window.__ds().r.model.selection_color = "red"')
        pg.evaluate('window.__ds().r.select_geometry({type: "rect", x0: 1, x1: -3, y0: 2, y1: -2})')
        pg.wait_for_function("window.__ds().view.model.tags.length > 0")
        report = json.loads(pg.evaluate("window.__ds().view.model.tags[0]"))
        assert report["geometry"] == {"type": "rect", "x0": -3, "x1": 1, "y0": -2, "y1": 2}
        wait_for_brush(True)
        pg.evaluate('window.__ds().r.select_geometry({type: "rect", x0: Infinity, x1: 1, y0: 2, y1: -2})')
        assert pg.evaluate("window.__ds().r.model.selection_geometry") == report
        pg.evaluate("window.__ds().r.model.show_selection = false")
        wait_for_brush(False)
        assert pg.evaluate("window.__ds().r.model.selection_geometry") == report
        pg.evaluate("window.__ds().r.model.show_selection = true")
        wait_for_brush(True)
        pg.evaluate('window.__ds().r.model.selection_policy = "mask"')
        pg.wait_for_function("window.__ds().view.model.tags[0] === 'null'")
        wait_for_brush(False)
        assert not pg.errors
    finally:
        pg.close()


@pytest.mark.datashader_rs
@pytest.mark.parametrize(
    ("x", "y", "query", "row", "keys"),
    [(0, 0, "", 1, {"vessel": 20}), (-3, 3, "", None, {}), (0, 0, "&private=1", 1, {})],
)
def test_tap_uses_service_index(browser, tools_server, x, y, query, row, keys):
    pg = open_page(browser, f"{tools_server}?mode=server&geometry=1&service=1{query}")
    try:
        pg.locator(".bk-tool-icon-tap-select").first.click()
        sx, sy = pg.evaluate(
            """([x, y]) => {
              const {frame} = window.__ds().view
              return [frame.x_scale.compute(x), frame.y_scale.compute(y)]
            }""",
            [x, y],
        )
        canvas = pg.locator(".bk-Canvas, canvas").first.bounding_box()
        pg.mouse.click(canvas["x"] + sx, canvas["y"] + sy)
        pg.wait_for_function("window.__ds().view.model.tags.length > 0", timeout=5000)
        report = json.loads(pg.evaluate("window.__ds().view.model.tags[0]"))
        assert report["mode"] == "replace"
        assert report["geometry"]["row"] == row and report["geometry"]["keys"] == keys
        assert not pg.errors
    finally:
        pg.close()


def test_tap_waits_for_its_own_answer(browser, tools_server):
    """Deliver a later hover answer first, then clear or time out an unanswered tap."""
    pg = open_page(browser, f"{tools_server}?mode=server&geometry=1&delayed=1")
    try:
        hit = pg.evaluate(
            """async () => {
              const {r, view} = window.__ds()
              const sx = view.frame.x_scale.compute(0), sy = view.frame.y_scale.compute(0)
              window.tap = () => r.select_tap({type: "point", sx, sy}, "replace")
              const tap = window.tap()
              const request = r.model.hover_request
              const hover = r.nearest_rows(-2, -1, 0.1)
              r.model.hover_response = {id: r.model.hover_request.id, rows: [0], data: {vessel: [10]}}
              await hover
              r.model.hover_response = {id: request.id, tap: true, rows: [1], data: {vessel: [20]}}
              await tap
              return r.model.selection_geometry
            }"""
        )
        assert hit["geometry"]["row"] == 1 and hit["geometry"]["keys"] == {"vessel": 20}
        pg.evaluate("window.tap()")
        assert pg.evaluate("window.__ds().r.model.selection_geometry") == hit

        pg.get_by_role("button", name="Clear brush").click()
        pg.wait_for_function("window.__ds().r.model.selection_geometry == null")
        pg.evaluate("() => { window.pending = window.tap() }")
        pg.get_by_role("button", name="Clear brush").click()
        pg.wait_for_function("window.__ds().r.model.geometry_clear_id === 2")
        pg.evaluate(
            """() => {
              const {model} = window.__ds().r
              model.hover_response = {id: model.hover_request.id, tap: true, rows: [1], data: {}}
              return window.pending
            }"""
        )
        assert pg.evaluate("window.__ds().r.model.selection_geometry") is None
        assert not pg.errors
    finally:
        pg.close()


# ---------------------------------------------------------------- drawing the selection


def styled_page(pages_dir, server, name, backend, **kw):
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 1, 500_000)
    y = rng.uniform(0, 1, 500_000)
    fig = figure(width=400, height=300, x_range=(0, 1), y_range=(0, 1), tools="")
    r = DatashaderRenderer(
        source=ColumnDataSource({"x": x, "y": y}), x="x", y="y", backend=backend, cmap=["green", "green"], **kw
    )
    r.set_selection(x < 0.5)
    fig.renderers.append(r)
    (pages_dir / f"{name}.html").write_text(file_html(fig, INLINE, "test"))
    return f"{server}/{name}.html"


def halves(frame):
    h, w = frame.shape[:2]
    pad = w // 10
    left = frame[:, pad : w // 2 - pad, :3].reshape(-1, 3).mean(axis=0)
    right = frame[:, w // 2 + pad : w - pad, :3].reshape(-1, 3).mean(axis=0)
    return left, right


STYLE = {"selection_color": "blue", "nonselection_color": "red", "nonselection_alpha": 0.4}


@pytest.mark.parametrize("backend", [pytest.param("webgpu", marks=pytest.mark.gpu), "wasm"])
def test_selected_rows_are_drawn_over_the_others(browser, server, pages_dir, backend):
    pg = open_page(browser, styled_page(pages_dir, server, f"styled_{backend}", backend, **STYLE))
    try:
        frame, geo = grab_frame(pg)
        left, right = halves(frame)
        # Left: selected rows in blue. Right: the others in red at 0.4 opacity over white, so pink.
        assert left[2] > 230 and left[0] < 170 and left[1] < 170, left
        assert right[0] > 240 and 120 < right[1] < 245 and abs(right[1] - right[2]) < 15, right
        assert right[1] > left[0] + 30, (left, right)
        assert geo["stats"]["aggregations"] == 3

        # A new style re-shades without aggregating again; hiding the selection draws all rows alike.
        frames = geo["stats"]["frames"]
        pg.evaluate("() => { window.__ds().r.model.nonselection_alpha = 0 }")
        pg.wait_for_function(WAIT_FRAMES_GT, arg=frames, timeout=10000)
        frame, geo = grab_frame(pg)
        assert halves(frame)[1].min() > 250
        assert geo["stats"]["aggregations"] == 3
        frames = geo["stats"]["frames"]
        pg.evaluate("() => { window.__ds().r.model.show_selection = false }")
        pg.wait_for_function(WAIT_FRAMES_GT, arg=frames, timeout=10000)
        left, right = halves(grab_frame(pg)[0])
        assert np.abs(left - right).max() < 10 and left[1] > left[0] + 50, (left, right)

        assert not pg.errors, pg.errors
    finally:
        pg.close()


def test_selection_on_the_cpu_backend_is_not_drawn(browser, server, pages_dir):
    pg = open_page(browser, styled_page(pages_dir, server, "styled_cpu", "cpu", **STYLE))
    try:
        left, right = halves(grab_frame(pg)[0])
        assert np.abs(left - right).max() < 10 and left[1] > left[0] + 50, (left, right)
        assert not pg.errors, pg.errors
    finally:
        pg.close()


def test_tools_are_bokeh_select_tools():
    from bokeh.models import BoxSelectTool, LassoSelectTool

    r = DatashaderRenderer(x="x", y="y")
    box = DatashaderBoxSelectTool(datashader_renderers=[r], mode="append")
    assert isinstance(box, BoxSelectTool) and box.datashader_renderers == [r]
    assert isinstance(DatashaderLassoSelectTool(), LassoSelectTool)
    assert DatashaderLassoSelectTool().datashader_renderers == "auto"


@pytest.mark.parametrize("alpha", [-0.1, 1.5])
def test_nonselection_alpha_is_an_opacity(alpha):
    with pytest.raises(ValueError):
        DatashaderRenderer(x="x", y="y", nonselection_alpha=alpha)


def test_tool_selects_only_its_renderers_and_inverts_and_clears(browser, server, pages_dir):
    rng = np.random.default_rng(7)
    data = {"x": rng.uniform(0, 1, 20_000), "y": rng.uniform(0, 1, 20_000)}
    fig = figure(width=400, height=300, x_range=(0, 1), y_range=(0, 1), tools="")
    r1 = DatashaderRenderer(source=ColumnDataSource(data), x="x", y="y", backend="wasm")
    r2 = DatashaderRenderer(source=ColumnDataSource(data), x="x", y="y", backend="wasm")
    tool = DatashaderBoxSelectTool(datashader_renderers=[r1])
    fig.add_tools(tool)
    fig.toolbar.active_drag = tool
    fig.renderers.extend([r1, r2])
    (pages_dir / "two_renderers.html").write_text(file_html(fig, INLINE, "test"))
    pg = open_page(browser, f"{server}/two_renderers.html")
    try:
        state = f"""() => {{
          const {{view}} = window.__ds()
          const [a, b] = [...view.renderer_views.values()].filter((v) => v.stats != null)
          const dec = ({B64})
          return [a, b].map((v) => ({{b64: dec(v.model.selection), n: v.stats.local_selections}}))
        }}"""
        left, top, width, height = pg.evaluate(
            "() => { const b = window.__ds().view.frame.bbox; return [b.left, b.top, b.width, b.height] }"
        )
        canvas = pg.locator(".bk-Canvas, canvas").first.bounding_box()
        ox, oy = canvas["x"] + left, canvas["y"] + top
        drag(pg, [(ox + 0.2 * width, oy + 0.2 * height), (ox + 0.6 * width, oy + 0.7 * height)])
        pg.wait_for_function(f"() => ({state})()[0].n >= 1", timeout=10000)
        (a, b) = pg.evaluate(state)
        selected = decode_selection(base64.b64decode(a["b64"]), 20_000)
        assert 1000 < selected.sum() < 10_000
        assert b["b64"] is None and b["n"] == 0, b

        invert = """() => { const t = window.__ds().view.model.toolbar.tools[0]; t.invert.emit() }"""
        pg.evaluate(invert)
        (a, b) = pg.evaluate(state)
        assert np.array_equal(decode_selection(base64.b64decode(a["b64"]), 20_000), ~selected)
        assert b["b64"] is None

        pg.evaluate("() => { window.__ds().view.model.toolbar.tools[0].clear.emit() }")
        (a, b) = pg.evaluate(state)
        assert a["b64"] is None and b["b64"] is None
        assert not pg.errors, pg.errors
    finally:
        pg.close()
