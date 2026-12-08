"""Zoom-to-points: points_renderer draws the rows in view as markers when there are few of them."""

import math

import numpy as np
import pytest
from bokeh.embed import file_html
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure
from bokeh.resources import INLINE

from datashader_bokeh import DatashaderHoverTool, DatashaderRenderer
from helpers import BACKENDS, FRAME_JS, open_page

N = 1_000_000
SPARSE = 20_000
NAMES = ["a", "b", "c", "d"]
COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd"]
FULL = ((-10, 10), (-10, 10))
# Views of the sparse uniform background, away from the dense cluster at the origin.
SMALL = ((5, 7), (5, 7))
LARGE = ((4, 8), (4, 8))


def make_points(n=N, sparse=SPARSE):
    """A dense cluster at the origin and a sparse uniform background over FULL."""
    rng = np.random.default_rng(3)
    dense = rng.normal(0, 0.5, (n - sparse, 2))
    background = rng.uniform(-10, 10, (sparse, 2))
    xy = np.concatenate([dense, background])
    cat = rng.integers(0, len(NAMES), n).astype(np.int16)
    return xy[:, 0], xy[:, 1], cat


def in_view(x, y, view):
    (x0, x1), (y0, y1) = view
    return np.flatnonzero((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))


@pytest.fixture(scope="module")
def data():
    x, y, cat = make_points()
    small, large = len(in_view(x, y, SMALL)), len(in_view(x, y, LARGE))
    # LARGE holds more rows than the threshold but no more than 1.25 times it: markers shown
    # for SMALL stay when zooming out to LARGE, and LARGE reached from FULL stays aggregated.
    threshold = math.ceil(large / 1.1)
    assert small <= threshold < large <= 1.25 * threshold
    return {"x": x, "y": y, "cat": cat, "threshold": threshold}


@pytest.fixture(scope="module", params=BACKENDS)
def built(request, server, pages_dir, data):
    backend = request.param
    source = ColumnDataSource({"x": data["x"], "y": data["y"], "cat": data["cat"]})
    fig = figure(width=800, height=600, x_range=FULL[0], y_range=FULL[1])
    renderer = DatashaderRenderer(
        source=source, x="x", y="y", category="cat", categories=NAMES, color_key=COLORS, agg="count_cat",
        backend=backend,
    )  # fmt: skip
    fig.renderers.append(renderer)
    glyph = renderer.add_points(fig, threshold=data["threshold"], size=9, line_color=None)
    fig.add_tools(DatashaderHoverTool(renderers=[renderer]))
    assert glyph.data_source is source
    assert list(glyph.view.filter.indices) == []
    name = f"points_{backend}.html"
    (pages_dir / name).write_text(file_html(fig, INLINE, "test"))
    return {"url": f"{server}/{name}", "backend": backend}


@pytest.fixture
def page(browser, built):
    pg = open_page(browser, built["url"])
    yield pg
    pg.close()


STATE_JS = """() => {
  const {view, r} = window.__ds()
  const glyph = r.model.points_renderer
  const gv = view.views.find_one(glyph)
  return {
    points_mode: r.points_mode, busy: r.busy, stats: {...r.stats},
    filter: Array.from(glyph.view.filter.indices ?? []),
    drawn_rows: gv.all_indices.count,
    selected: Array.from(r.model.source.selected.indices),
  }
}"""


def zoom(page, view, switches=None):
    """Sets the ranges and waits for the frame or markers of the new view."""
    before = page.evaluate(STATE_JS)["stats"]
    (x0, x1), (y0, y1) = view
    page.evaluate(
        """([x0, x1, y0, y1]) => {
      const {view} = window.__ds()
      view.frame.x_range.setv({start: x0, end: x1})
      view.frame.y_range.setv({start: y0, end: y1})
    }""",
        [x0, x1, y0, y1],
    )
    key = json_view(view)
    page.wait_for_function(
        """([key, switches]) => {
      const {r} = window.__ds()
      return !r.busy && r.last_key != null && r.last_key.startsWith(key) &&
        (switches == null || r.stats.points_switches == switches)
    }""",
        arg=[key, switches],
        timeout=30000,
    )
    page.wait_for_timeout(150)
    state = page.evaluate(STATE_JS)
    state["before"] = before
    return state


def json_view(view):
    (x0, x1), (y0, y1) = view
    return '[{"xr":[%s,%s],"yr":[%s,%s]' % tuple(_num(v) for v in (x0, x1, y0, y1))


def _num(v):
    return str(int(v)) if float(v).is_integer() else repr(float(v))


def pixel(page, x, y):
    """RGBA of Bokeh's canvas at data point (x, y)."""
    return page.evaluate(
        """([x, y]) => {
      const {view} = window.__ds()
      const dpr = view.canvas_view.pixel_ratio
      const sx = view.frame.x_scale.compute(x), sy = view.frame.y_scale.compute(y)
      const ctx = view.canvas_view.primary.ctx
      return Array.from(ctx.getImageData(Math.round(sx*dpr), Math.round(sy*dpr), 1, 1).data)
    }""",
        [x, y],
    )


def hex_rgb(c):
    return [int(c[i : i + 2], 16) for i in (1, 3, 5)]


def isolated_rows(data, rows, min_dist):
    """Rows of `rows` with no other row within `min_dist`, so a marker's centre shows its colour."""
    x, y = data["x"][rows], data["y"][rows]
    d = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    np.fill_diagonal(d, np.inf)
    return rows[d.min(axis=1) > min_dist]


def test_switches_to_markers_and_back(page, data):
    state = page.evaluate(STATE_JS)
    assert not state["points_mode"] and state["filter"] == [] and state["drawn_rows"] == 0
    frames = state["stats"]["frames"]

    state = zoom(page, SMALL, switches=1)
    expected = in_view(data["x"], data["y"], SMALL)
    assert state["points_mode"]
    assert state["filter"] == expected.tolist()
    assert state["drawn_rows"] == len(expected)
    assert state["stats"]["points_rows"] == len(expected)
    into = state["stats"]
    # No image was shaded for the zoomed view.
    assert state["stats"]["frames"] == frames
    # Each marker has its category's colour from color_key, at full opacity.
    rows = isolated_rows(data, expected, 0.12)
    assert len(rows) > 20
    for row in rows[:20]:
        rgba = pixel(page, data["x"][row], data["y"][row])
        want = hex_rgb(COLORS[data["cat"][row]])
        assert max(abs(a - b) for a, b in zip(rgba[:3], want, strict=True)) <= 3, (row, rgba, want)

    state = zoom(page, FULL, switches=2)
    assert not state["points_mode"]
    assert state["filter"] == [] and state["drawn_rows"] == 0
    assert state["stats"]["frames"] > frames
    out = state["stats"]
    print(
        f"points ({page.evaluate('() => window.__ds().r.model.active_backend')}): {len(expected)} of {N} rows, "
        f"pass {into['points_pass_ms']:.1f} ms, to markers {into['points_switch_ms']:.1f} ms, "
        f"to image {out['points_switch_ms']:.1f} ms"
    )
    assert not page.errors, page.errors


def test_hysteresis(page, data):
    large = in_view(data["x"], data["y"], LARGE)
    state = zoom(page, SMALL, switches=1)
    assert state["points_mode"]
    # More than the threshold, but within 1.25 times it: the markers stay.
    state = zoom(page, LARGE, switches=1)
    assert state["points_mode"] and state["filter"] == large.tolist()
    state = zoom(page, FULL, switches=2)
    assert not state["points_mode"]
    # Coming from the aggregate, the same view stays aggregated.
    state = zoom(page, LARGE, switches=2)
    assert not state["points_mode"] and state["filter"] == []
    assert state["stats"]["frames"] > state["before"]["frames"]
    assert not page.errors, page.errors


def test_selection_and_hover_on_markers(page, data):
    zoom(page, SMALL, switches=1)
    visible = in_view(data["x"], data["y"], SMALL)
    box = ((5, 6), (5, 7))
    page.evaluate(
        """([x0, x1, y0, y1]) => window.__ds().r.select_geometry({type: "rect", x0, x1, y0, y1})""",
        [box[0][0], box[0][1], box[1][0], box[1][1]],
    )
    page.wait_for_function(
        "() => { const {r} = window.__ds(); return !r.busy && r.model.source.selected.indices.length > 0 }",
        timeout=30000,
    )
    state = page.evaluate(STATE_JS)
    assert state["stats"]["local_selections"] == 1
    assert state["selected"] == in_view(data["x"], data["y"], box).tolist()
    assert state["points_mode"] and state["filter"] == visible.tolist()

    # The aggregate behind the markers still answers the hover tool.
    row = int(visible[0])
    cell = page.evaluate(
        """([x, y]) => {
      const {view, r} = window.__ds()
      const c = r.hover_cell(view.frame.x_scale.compute(x), view.frame.y_scale.compute(y))
      return c == null ? null : [c.col, c.row]
    }""",
        [float(data["x"][row]), float(data["y"][row])],
    )
    assert cell is not None

    # Back on the image the selection lives in `selection` only.
    state = zoom(page, FULL, switches=2)
    assert state["selected"] == []
    assert not page.errors, page.errors
