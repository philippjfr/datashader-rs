"""Zoom-to-points: points_renderer draws the rows in view as markers when there are few of them."""

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from bokeh.embed import file_html
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure
from bokeh.resources import INLINE

from datashader_bokeh import DatashaderHoverTool, DatashaderRenderer
from helpers import (
    BACKENDS,
    POINTS_STATE_JS,
    ds_cmap,
    hex_rgb,
    in_view,
    isolated_rows,
    open_page,
    pixel,
    points_rows,
    zoom,
)

HERE = Path(__file__).resolve().parent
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
    assert glyph.data_source is not source
    assert glyph.data_source.data == {"x": [], "y": [], "cat": []}
    name = f"points_{backend}.html"
    (pages_dir / name).write_text(file_html(fig, INLINE, "test"))
    return {"url": f"{server}/{name}", "backend": backend}


@pytest.fixture
def page(browser, built):
    pg = open_page(browser, built["url"])
    yield pg
    pg.close()


HOVER_JS = """() => {
  const {view} = window.__ds()
  const tv = [...view.tool_views.values()].find(t => t.ttmodels != null && t.stats != null)
  const [tooltip] = tv.ttmodels.values()
  const rows = [...tooltip.content.querySelectorAll("div")].filter(d => d.style.display == "table-row")
  return {
    visible: tooltip.position != null && rows.length > 0,
    rows: rows.map(r => [r.children[0].textContent.replace(/: $/, ""), r.children[1].textContent.trim()]),
    stats: {...tv.stats},
  }
}"""
WAIT_HOVER = """(n) => {
  const {view} = window.__ds()
  const tv = [...view.tool_views.values()].find(t => t.ttmodels != null && t.stats != null)
  return tv.stats.shown + tv.stats.hidden > n && !tv.reading && tv.pending == null
}"""


def hover_at(page, x, y):
    """Moves the mouse to data point (x, y) and returns the hover tooltip."""
    before = page.evaluate(HOVER_JS)["stats"]
    sx, sy = page.evaluate(
        """([x, y]) => {
      const {view} = window.__ds()
      return [view.frame.x_scale.compute(x), view.frame.y_scale.compute(y)]
    }""",
        [float(x), float(y)],
    )
    box = page.locator(".bk-Figure").first.bounding_box()
    page.mouse.move(box["x"] + sx, box["y"] + sy)
    page.wait_for_function(WAIT_HOVER, arg=before["shown"] + before["hidden"], timeout=10000)
    return page.evaluate(HOVER_JS)


def test_switches_to_markers_and_back(page, data):
    state = page.evaluate(POINTS_STATE_JS)
    assert not state["points_mode"] and state["shown"] == [] and state["drawn_rows"] == 0
    frames = state["stats"]["frames"]

    state = zoom(page, SMALL, switches=1)
    expected = points_rows(data["x"], data["y"], SMALL, data["threshold"])
    # The rows of a box around the view, so that zooming in and small pans need no others.
    assert len(expected) > len(in_view(data["x"], data["y"], SMALL))
    assert state["points_mode"]
    assert state["shown"] == expected.tolist()
    assert state["drawn_rows"] == len(expected)
    assert state["marker_x"] == data["x"][expected].tolist()
    assert state["stats"]["points_rows"] == len(expected)
    into = state["stats"]
    # Nothing was aggregated or shaded for the zoomed view.
    assert state["stats"]["frames"] == frames
    assert state["stats"]["aggregations"] == state["before"]["aggregations"]
    # Each marker has its category's colour from color_key, at the density alpha: the background
    # is sparse, so it is near 1.
    alpha = wait_alpha(page)["alpha"]
    assert 0.8 <= alpha <= 1
    rows = np.intersect1d(isolated_rows(data, expected, 0.12), in_view(data["x"], data["y"], SMALL))
    assert len(rows) >= 10
    for row in rows[:10]:
        rgba = pixel(page, data["x"][row], data["y"][row])
        want = [alpha * c + (1 - alpha) * 255 for c in hex_rgb(COLORS[data["cat"][row]])]
        assert max(abs(a - b) for a, b in zip(rgba[:3], want, strict=True)) <= 4, (row, rgba, want)

    state = zoom(page, FULL, switches=2)
    assert not state["points_mode"]
    assert state["shown"] == [] and state["drawn_rows"] == 0
    assert state["stats"]["frames"] > frames
    out = state["stats"]
    print(
        f"points ({page.evaluate('() => window.__ds().r.model.active_backend')}): {len(expected)} of {N} rows, "
        f"pass {into['points_pass_ms']:.1f} ms, to markers {into['points_switch_ms']:.1f} ms, "
        f"to image {out['points_switch_ms']:.1f} ms"
    )
    assert not page.errors, page.errors


def test_hysteresis(page, data):
    large = points_rows(data["x"], data["y"], LARGE, data["threshold"], hysteresis=True)
    state = zoom(page, SMALL, switches=1)
    assert state["points_mode"]
    # More than the threshold, but within 1.25 times it: the markers stay.
    state = zoom(page, LARGE, switches=1)
    assert state["points_mode"] and state["shown"] == large.tolist()
    state = zoom(page, FULL, switches=2)
    assert not state["points_mode"]
    # Coming from the aggregate, the same view stays aggregated.
    state = zoom(page, LARGE, switches=2)
    assert not state["points_mode"] and state["shown"] == []
    assert state["stats"]["frames"] > state["before"]["frames"]
    assert not page.errors, page.errors


def test_selection_and_hover_on_markers(page, data):
    frames = zoom(page, SMALL, switches=1)["stats"]["frames"]
    visible = points_rows(data["x"], data["y"], SMALL, data["threshold"])
    box = ((5, 6), (5, 7))
    page.evaluate(
        """([x0, x1, y0, y1]) => window.__ds().r.select_geometry({type: "rect", x0, x1, y0, y1})""",
        [box[0][0], box[0][1], box[1][0], box[1][1]],
    )
    page.wait_for_function(
        "() => { const {r} = window.__ds(); return !r.busy && r.model.points_renderer.data_source.selected.indices.length > 0 }",
        timeout=30000,
    )
    state = page.evaluate(POINTS_STATE_JS)
    assert state["stats"]["local_selections"] == 1
    selected = in_view(data["x"], data["y"], box)
    assert state["selected"] == np.flatnonzero(np.isin(visible, selected)).tolist()
    # Python's copy of the source never sees the markers' selection.
    assert page.evaluate("() => window.__ds().r.model.source.selected.indices.length") == 0
    assert state["points_mode"] and state["shown"] == visible.tolist()

    # The hover tool describes the marker under the cursor: its row's values, codes as names.
    row = int(np.intersect1d(isolated_rows(data, visible, 0.1), in_view(data["x"], data["y"], SMALL))[0])
    aggregations = page.evaluate(POINTS_STATE_JS)["stats"]["aggregations"]
    tip = hover_at(page, data["x"][row], data["y"][row])
    assert tip["visible"] and tip["stats"]["last_row"] == row
    assert dict(tip["rows"]) == {
        "x": f"{data['x'][row]:.3f}",
        "y": f"{data['y'][row]:.3f}",
        "cat": NAMES[data["cat"][row]],
    }
    # Away from every marker there is no tooltip, and no aggregate was made for it.
    tip = hover_at(page, 6.995, 5.005)
    assert not tip["visible"]
    state = page.evaluate(POINTS_STATE_JS)
    assert state["points_mode"] and state["stats"]["frames"] == frames
    assert state["stats"]["aggregations"] == aggregations

    # Back on the image the selection lives in `selection` only.
    state = zoom(page, FULL, switches=2)
    assert state["selected"] == []
    assert not page.errors, page.errors


def test_markers_follow_patched_rows(page, data):
    zoom(page, SMALL, switches=1)
    visible = points_rows(data["x"], data["y"], SMALL, data["threshold"])
    row, pos = int(visible[3]), 3
    code = (int(data["cat"][row]) + 1) % len(NAMES)
    page.evaluate("([row, code]) => window.__ds().r.model.source.patch(new Map([['cat', [[row, code]]]]))", [row, code])
    page.wait_for_function(
        """([pos, code]) => {
      const {r} = window.__ds()
      return !r.busy && r.model.points_renderer.data_source.get_column("cat")[pos] == code
    }""",
        arg=[pos, code],
        timeout=30000,
    )
    state = page.evaluate(POINTS_STATE_JS)
    assert state["points_mode"] and state["shown"] == visible.tolist()
    assert not page.errors, page.errors


def test_zooming_in_and_panning_within_the_box_keep_the_rows(page, data):
    state = zoom(page, SMALL, switches=1)
    shown, fills = state["shown"], state["stats"]["points_fills"]
    # SMALL's box reaches a quarter of its size past each side.
    for view in [((5.5, 6.5), (5.5, 6.5)), ((5.8, 6.3), (5.6, 6.1)), ((4.8, 6.8), (5.2, 7.2))]:
        state = zoom(page, view)
        assert state["points_mode"] and state["shown"] == shown
        assert state["stats"]["points_fills"] == fills
    # Past the box, the rows are found again for the new view.
    view = ((7.0, 9.0), (5, 7))
    state = zoom(page, view)
    assert state["points_mode"] and state["stats"]["points_fills"] == fills + 1
    assert state["shown"] == points_rows(data["x"], data["y"], view, data["threshold"], hysteresis=True).tolist()
    assert not page.errors, page.errors


def test_selection_away_from_the_markers(page, data):
    warnings = []
    page.on("console", lambda m: warnings.append(m.text) if m.type == "warning" else None)
    state = zoom(page, SMALL, switches=1)
    shown = state["shown"]
    row = int(np.intersect1d(isolated_rows(data, np.array(shown), 0.12), in_view(data["x"], data["y"], SMALL))[0])
    before = pixel(page, data["x"][row], data["y"][row])
    page.evaluate("() => window.__ds().r.select_geometry({type: 'rect', x0: -9, x1: -8, y0: -9, y1: -8})")
    page.wait_for_function(
        "() => { const {r} = window.__ds(); return !r.busy && r.model.points_renderer.data_source.selected.indices.length > 0 }",
        timeout=30000,
    )
    for dx in (0.01, 0.02):
        state = zoom(page, ((5 + dx, 7 + dx), (5, 7)))
    # Every marker is drawn as not selected: one more, never drawn, row is the selected one.
    assert state["points_mode"] and state["shown"] == shown
    assert state["selected"] == [len(shown)]
    assert math.isnan(state["marker_x"][-1]) and state["marker_x"][:-1] == data["x"][shown].tolist()
    assert pixel(page, data["x"][row], data["y"][row]) != before
    assert not [w for w in warnings if "out of bounds" in w], warnings
    assert not page.errors, page.errors


def test_hiding_the_renderer_hides_the_markers(page, data):
    shown = zoom(page, SMALL, switches=1)["shown"]
    row = int(np.intersect1d(isolated_rows(data, np.array(shown), 0.12), in_view(data["x"], data["y"], SMALL))[0])
    marker = pixel(page, data["x"][row], data["y"][row])
    page.evaluate("() => { window.__ds().r.model.visible = false }")
    page.wait_for_function("() => window.__ds().r.model.points_renderer.data_source.get_length() == 0", timeout=30000)
    page.wait_for_timeout(150)
    state = page.evaluate(POINTS_STATE_JS)
    assert not state["points_mode"] and state["drawn_rows"] == 0
    assert pixel(page, data["x"][row], data["y"][row]) != marker
    page.evaluate("() => { window.__ds().r.model.visible = true }")
    page.wait_for_function("() => { const {r} = window.__ds(); return !r.busy && r.points_mode }", timeout=30000)
    page.wait_for_timeout(150)
    state = page.evaluate(POINTS_STATE_JS)
    assert state["shown"] == shown and state["drawn_rows"] == len(shown)
    assert pixel(page, data["x"][row], data["y"][row]) == marker
    assert not page.errors, page.errors


def test_failed_frame_leaves_the_markers(page, data):
    """Zooming out of points mode to a view whose aggregate fails clears the markers and draws
    the last image again, instead of leaving the markers of the view that was left."""
    frames = zoom(page, SMALL, switches=1)["stats"]["frames"]
    page.evaluate(
        """() => {
      const {r} = window.__ds()
      r.points.aggregate = () => Promise.reject(new Error("forced aggregation failure"))
    }"""
    )
    state = zoom(page, FULL, switches=2)
    assert not state["points_mode"]
    assert state["shown"] == [] and state["drawn_rows"] == 0 and state["marker_x"] == []
    assert state["stats"]["frames"] == frames
    # The first frame, of FULL, is drawn again: the dense cluster at the origin, an even mix of
    # the four colours, is dark where the background and grid lines are near white.
    rgba = pixel(page, 0.3, 0.3)
    assert max(rgba[:3]) < 200, rgba
    assert len(page.errors) == 1 and "forced aggregation failure" in page.errors[0], page.errors


# Density alpha: the markers fade by how much they overlap in the view.

BLOB = 3000
DENSE = ((-1, 1), (-1, 1))
INSIDE_BLOB = ((-0.05, 0.05), (-0.05, 0.05))
NAVY = [0, 0, 128]
ALPHAS_JS = """() => {
  const {view, r} = window.__ds()
  const gv = view.views.find_one(r.model.points_renderer)
  const a = (g) => [g.model.fill_alpha.value, g.model.line_alpha.value]
  return {
    alpha: r.stats.points_alpha, overlap: r.stats.points_overlap, ms: r.stats.points_density_ms,
    fills: r.stats.points_fills, glyph: a(gv.glyph), selection: a(gv.selection_glyph),
    nonselection: a(gv.nonselection_glyph), muted: a(gv.muted_glyph),
  }
}"""


ANY = object()


def wait_alpha(page, alpha=ANY):
    """Waits until the markers have the density alpha `alpha` (None when it is off; by default
    whatever the view has) and returns the alphas."""
    page.wait_for_function(
        """([any, alpha]) => {
      const {r} = window.__ds()
      return !r.busy && (any || r.stats.points_alpha === alpha)
    }""",
        arg=[alpha is ANY, None if alpha is ANY else alpha],
        timeout=30000,
    )
    # The glyphs' visuals are updated, and then repainted, after the alpha is set.
    page.wait_for_timeout(150)
    return page.evaluate(ALPHAS_JS)


def test_points_density_units():
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs Node.js")
    out = subprocess.run(
        [node, "--test", str(HERE / "js" / "points_density.test.mjs")], capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stdout + out.stderr


@pytest.fixture(scope="module")
def dense():
    """A tight blob of BLOB rows at the origin over a sparse uniform background on FULL."""
    rng = np.random.default_rng(7)
    xy = np.concatenate([rng.normal(0, 0.02, (BLOB, 2)), rng.uniform(-10, 10, (20_000, 2))])
    return {"x": xy[:, 0].copy(), "y": xy[:, 1].copy()}


@pytest.fixture(scope="module")
def dense_pages(server, pages_dir, dense):
    urls = {}
    pages = {"default": {"color": "navy"}, "alpha": {"color": "navy", "alpha": 0.5}, "count": {}}
    for name, kwargs in pages.items():
        source = ColumnDataSource(dense)
        fig = figure(width=800, height=600, x_range=FULL[0], y_range=FULL[1])
        renderer = DatashaderRenderer(source=source, x="x", y="y", backend="cpu", cmap="viridis")
        fig.renderers.append(renderer)
        renderer.add_points(fig, threshold=6000, size=6, **kwargs)
        # An explicit alpha or colour is the user's: the density alpha or colour is off.
        assert renderer.points_density_alpha == ("alpha" not in kwargs)
        assert renderer.points_density_color == ("color" not in kwargs)
        (pages_dir / f"dense_{name}.html").write_text(file_html(fig, INLINE, "test"))
        urls[name] = f"{server}/dense_{name}.html"
    return urls


@pytest.fixture
def dense_page(browser, dense_pages):
    pg = open_page(browser, dense_pages["default"])
    yield pg
    pg.close()


def blend(alpha):
    return [alpha * c + (1 - alpha) * 255 for c in NAVY]


def test_density_alpha_follows_the_view(dense_page, dense):
    page = dense_page
    zoom(page, DENSE, switches=1)
    state = wait_alpha(page)
    # The blob piles up hundreds of markers per cell: the floor.
    dense_alpha = state["alpha"]
    assert dense_alpha == pytest.approx(0.15) and state["overlap"] > 50
    assert state["ms"] is not None and state["ms"] < 50
    # Fill and line alike; Bokeh's nonselection (0.1) and muted (0.2) alphas are faded with them.
    assert state["glyph"] == [dense_alpha, dense_alpha]
    assert state["nonselection"] == pytest.approx([0.1 * dense_alpha] * 2)
    assert state["muted"] == pytest.approx([0.2 * dense_alpha] * 2)
    # An explicit colour is kept.
    colors = page.evaluate(COLORS_JS)
    assert colors["glyph"] == [{"value": "navy"}] * 2 and colors["column"] is None, colors
    # The blob is dark and an isolated marker of the background light.
    assert max(abs(a - b) for a, b in zip(pixel(page, 0, 0)[:3], NAVY, strict=True)) <= 8
    rows = np.flatnonzero(
        (np.abs(dense["x"]) < 1) & (np.abs(dense["y"]) < 1) & (np.hypot(dense["x"], dense["y"]) > 0.3)
    )
    row = int(isolated_rows(dense, rows, 0.05)[0])
    rgba = pixel(page, dense["x"][row], dense["y"][row])
    assert max(abs(a - b) for a, b in zip(rgba[:3], blend(dense_alpha), strict=True)) <= 4, rgba
    fills = state["fills"]

    # Zoomed into the blob, inside the box of the shown rows: no new rows, but they spread out
    # and overlap less, so the alpha rises.
    zoom(page, INSIDE_BLOB)
    state = wait_alpha(page)
    assert state["fills"] == fills
    assert state["alpha"] > dense_alpha + 0.3
    assert state["glyph"] == [state["alpha"]] * 2
    # And falls again on the way out.
    zoom(page, DENSE)
    state = wait_alpha(page, dense_alpha)
    assert state["glyph"] == [dense_alpha, dense_alpha] and state["fills"] == fills
    # Small changes of the view keep the quantised alpha.
    zoom(page, ((-1.02, 1.0), (-1, 1.02)))
    assert wait_alpha(page)["alpha"] == dense_alpha

    # Back on the image the glyph has its own alpha again.
    state = zoom(page, FULL, switches=2)
    assert not state["points_mode"]
    assert page.evaluate(ALPHAS_JS)["glyph"] == [1, 1]
    assert not page.errors, page.errors


def test_selected_markers_stay_emphasised(dense_page):
    page = dense_page
    zoom(page, DENSE, switches=1)
    dense_alpha = wait_alpha(page)["alpha"]
    # Half the blob and some of the background.
    page.evaluate("() => window.__ds().r.select_geometry({type: 'rect', x0: 0, x1: 1, y0: -1, y1: 1})")
    page.wait_for_function(
        "() => { const {r} = window.__ds(); return !r.busy && r.model.points_renderer.data_source.selected.indices.length > 0 }",
        timeout=30000,
    )
    state = wait_alpha(page)
    assert state["alpha"] == dense_alpha
    # The selected markers get the alpha of their own overlap, never lower than all markers'; the
    # others are faded further by Bokeh's nonselection alpha.
    assert state["selection"][0] >= dense_alpha
    assert state["nonselection"] == pytest.approx([0.1 * dense_alpha] * 2)
    assert state["selection"][0] > 5 * state["nonselection"][0]
    assert not page.errors, page.errors


def test_a_new_selection_gets_its_own_alpha_at_once(dense_page):
    page = dense_page
    zoom(page, DENSE, switches=1)
    dense_alpha = wait_alpha(page)["alpha"]
    assert dense_alpha < 1
    # Only background rows, which barely overlap: the selected markers are opaque as soon as the
    # selection is shown, without a view change to recompute the alpha.
    page.evaluate("() => window.__ds().r.select_geometry({type: 'rect', x0: 0.4, x1: 1, y0: 0.4, y1: 1})")
    page.wait_for_function(
        "() => { const {r} = window.__ds(); return !r.busy && r.model.points_renderer.data_source.selected.indices.length > 0 }",
        timeout=30000,
    )
    state = page.evaluate(ALPHAS_JS)
    assert state["alpha"] == dense_alpha
    assert state["selection"] == [1, 1]
    assert not page.errors, page.errors


def test_turning_density_alpha_off_keeps_the_glyph_alpha(dense_page):
    page = dense_page
    zoom(page, DENSE, switches=1)
    dense_alpha = wait_alpha(page)["alpha"]
    assert dense_alpha < 1
    page.evaluate("() => { window.__ds().r.model.points_density_alpha = false }")
    state = wait_alpha(page, None)
    assert state["alpha"] is None
    assert state["glyph"] == [1, 1] and state["nonselection"] == pytest.approx([0.1, 0.1])
    assert pixel(page, 0, 0)[:3] == NAVY
    page.evaluate("() => { window.__ds().r.model.points_density_alpha = true }")
    state = wait_alpha(page, dense_alpha)
    assert state["glyph"] == [dense_alpha, dense_alpha]

    # An alpha set on the glyph meanwhile (by Python, say) becomes the one the density alpha scales.
    page.evaluate("() => { window.__ds().r.model.points_renderer.glyph.fill_alpha = 0.5 }")
    zoom(page, ((-1.01, 1.0), (-1, 1.01)))
    state = wait_alpha(page)
    assert state["glyph"] == pytest.approx([0.5 * dense_alpha, dense_alpha])
    page.evaluate("() => { window.__ds().r.model.points_density_alpha = false }")
    assert wait_alpha(page, None)["glyph"] == [0.5, 1]
    assert not page.errors, page.errors


def test_an_explicit_alpha_is_kept(browser, dense_pages):
    page = open_page(browser, dense_pages["alpha"])
    try:
        zoom(page, DENSE, switches=1)
        state = wait_alpha(page, None)
        assert state["alpha"] is None and state["glyph"] == [0.5, 0.5]
        assert not page.errors, page.errors
    finally:
        page.close()


# Density colour: for count, each marker takes the colormap's colour for its local count.

VIRIDIS = np.array(ds_cmap("viridis"))
COLORS_JS = """() => {
  const {view, r} = window.__ds()
  const gv = view.views.find_one(r.model.points_renderer)
  const src = r.model.points_renderer.data_source
  // Specs without their type, which Python's have and the browser's own do not, and unset keys.
  const spec = ({type, ...rest}) => Object.fromEntries(Object.entries(rest).filter(([, v]) => v != null))
  const c = (g) => [spec(g.model.fill_color), spec(g.model.line_color)]
  const col = src.get_column("__ds_density_color")
  return {
    glyph: c(gv.glyph), selection: c(gv.selection_glyph), nonselection: c(gv.nonselection_glyph),
    muted: c(gv.muted_glyph), fills: r.stats.points_fills,
    column: col == null ? null : Array.from(col), x: Array.from(src.get_column("x")), y: Array.from(src.get_column("y")),
  }
}"""
DENSITY_FIELD = {"field": "__ds_density_color"}


def levels(colors):
    """The viridis level of each marker's packed colour (0xRRGGBBAA)."""
    packed = np.asarray(colors, dtype=np.uint64)
    rgb = np.stack([(packed >> 24) & 0xFF, (packed >> 16) & 0xFF, (packed >> 8) & 0xFF], axis=1).astype(int)
    dist = np.abs(rgb[:, None, :] - VIRIDIS[None, :, :]).sum(axis=2)
    assert (dist.min(axis=1) <= 3).all()
    return dist.argmin(axis=1)


@pytest.fixture
def count_page(browser, dense_pages):
    pg = open_page(browser, dense_pages["count"])
    yield pg
    pg.close()


def test_density_colors_follow_the_view(count_page, dense):
    page = count_page
    zoom(page, DENSE, switches=1)
    alpha = wait_alpha(page)["alpha"]
    state = page.evaluate(COLORS_JS)
    # The glyphs' own colour (viridis's last, from points_color) points at the colour column.
    for kind in ("glyph", "selection", "nonselection", "muted"):
        assert state[kind] == [DENSITY_FIELD] * 2, (kind, state[kind])
    x, y = np.array(state["x"]), np.array(state["y"])
    level = levels(state["column"])
    assert len(level) == len(x)
    r = np.hypot(x, y)
    # An isolated marker has the colour of a single-count pixel, the colormap's first; the
    # blob's core is at the top.
    rows = np.flatnonzero((np.abs(x) < 1) & (np.abs(y) < 1) & (r > 0.3))
    isolated = isolated_rows({"x": x, "y": y}, rows, 0.05)
    assert len(isolated) >= 10 and (level[isolated] == 0).all()
    assert level[r < 0.005].min() >= 200
    want = [alpha * c + (1 - alpha) * 255 for c in VIRIDIS[0]]
    rgba = pixel(page, x[isolated[0]], y[isolated[0]])
    assert max(abs(a - b) for a, b in zip(rgba[:3], want, strict=True)) <= 4, (rgba, want)
    rim = (r > 0.03) & (r < 0.045)
    rim_level = level[rim].mean()
    assert rim_level > 100

    # Zoomed into the blob, inside the box of the shown rows: the same rows, but spread over
    # many more pixels, so that most have one row as on the image of that view, and the colours
    # fall.
    zoom(page, INSIDE_BLOB)
    wait_alpha(page)
    zoomed = page.evaluate(COLORS_JS)
    assert zoomed["fills"] == state["fills"] and zoomed["x"] == state["x"]
    assert levels(zoomed["column"])[rim].mean() < rim_level - 50
    assert levels(zoomed["column"])[r < 0.005].mean() < level[r < 0.005].mean() - 50

    # Back on the image the glyph has its own colour again.
    zoom(page, FULL, switches=2)
    own = {"value": DatashaderRenderer(cmap="viridis").points_color()}
    assert page.evaluate(COLORS_JS)["glyph"] == [own] * 2
    assert not page.errors, page.errors


def test_turning_density_color_off_keeps_the_glyph_color(count_page, dense):
    page = count_page
    zoom(page, DENSE, switches=1)
    wait_alpha(page)
    assert page.evaluate(COLORS_JS)["glyph"] == [DENSITY_FIELD] * 2
    page.evaluate("() => { window.__ds().r.model.points_density_color = false }")
    page.wait_for_timeout(300)
    state = page.evaluate(COLORS_JS)
    assert all("value" in g for g in state["glyph"] + state["nonselection"]), state
    page.evaluate("() => { window.__ds().r.model.points_density_color = true }")
    page.wait_for_timeout(300)
    assert page.evaluate(COLORS_JS)["glyph"] == [DENSITY_FIELD] * 2

    # A colour set on the glyph meanwhile (by Python, say) becomes its own: still coloured by
    # density while it is a single colour, and back to it when turned off.
    page.evaluate("() => { window.__ds().r.model.points_renderer.glyph.fill_color = 'red' }")
    zoom(page, ((-1.01, 1.0), (-1, 1.01)))
    wait_alpha(page)
    assert page.evaluate(COLORS_JS)["glyph"][0] == DENSITY_FIELD
    page.evaluate("() => { window.__ds().r.model.points_density_color = false }")
    page.wait_for_timeout(300)
    assert page.evaluate(COLORS_JS)["glyph"][0] == {"value": "red"}
    assert not page.errors, page.errors
