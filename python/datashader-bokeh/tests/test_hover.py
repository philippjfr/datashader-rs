"""DatashaderHoverTool: the tooltip shows datashader's aggregate value for the pixel under the cursor."""

import datashader as ds
import numpy as np
import pandas as pd
import pytest
from bokeh.core.serialization import Serializer
from bokeh.embed import file_html
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure
from bokeh.resources import INLINE

from datashader_bokeh import DatashaderHoverTool, DatashaderRenderer
from demo import make_data
from helpers import BACKENDS, FRAME_JS, WAIT_FRAMES_GT, open_page

N = 300_000
NAMES = ["a", "b", "c", "d"]
# Every value to full precision, plus the cell the tool resolved the cursor to.
EXACT = [("col", "$col"), ("row", "$row"), ("value", "@value{%.9g}")]
EXACT_FORMATTERS = {"@value": "printf"}

HOVER_JS = """() => {
  const {view} = window.__ds()
  const tv = [...view.tool_views.values()].find(t => t.ttmodels != null && t.stats != null)
  const [tooltip] = tv.ttmodels.values()
  const rows = [...tooltip.content.querySelectorAll("div")].filter(d => d.style.display == "table-row")
  return {
    visible: tooltip.position != null,
    rows: rows.map(r => [r.children[0].textContent.replace(/: $/, ""), r.children[1].textContent.trim()]),
    text: tooltip.content.textContent,
    swatches: rows.map(r => r.querySelector("span[style*='background']")?.style.backgroundColor ?? null),
    stats: {...tv.stats},
    reading: tv.reading || tv.pending != null,
  }
}"""
WAIT_HOVER = """(n) => {
  const {view} = window.__ds()
  const tv = [...view.tool_views.values()].find(t => t.ttmodels != null && t.stats != null)
  return tv.stats.shown + tv.stats.hidden > n && !tv.reading && tv.pending == null
}"""


def make_hover_data(n=N):
    x, y, v = make_data(n)
    rng = np.random.default_rng(3)
    cat = np.where(rng.random(n) < 0.6, (x > 0).astype(int) + 2 * (y > 1).astype(int), rng.integers(0, 4, n))
    return {"x": x, "y": y, "v": v, "cat": cat.astype(np.int16)}


def build_page(pages_dir, server, name, backend, tool_kw=None, **renderer_kw):
    data = make_hover_data()
    source = ColumnDataSource(data)
    fig = figure(
        width=800, height=600, x_range=(-4, 4), y_range=(-3, 4), tools="pan,wheel_zoom", active_scroll="wheel_zoom"
    )
    renderer = DatashaderRenderer(
        source=source, x="x", y="y", values="v", category="cat", categories=NAMES, backend=backend, **renderer_kw
    )
    fig.renderers.append(renderer)
    fig.add_tools(DatashaderHoverTool(**(tool_kw or {})))
    (pages_dir / name).write_text(file_html(fig, INLINE, "test"))
    return {"url": f"{server}/{name}", "data": data, "backend": backend}


@pytest.fixture(scope="module", params=BACKENDS)
def built(request, server, pages_dir):
    backend = request.param
    return build_page(
        pages_dir, server, f"hover_{backend}.html", backend, {"tooltips": EXACT, "formatters": EXACT_FORMATTERS}
    )


@pytest.fixture(scope="module", params=BACKENDS)
def built_auto(request, server, pages_dir):
    backend = request.param
    return build_page(pages_dir, server, f"hover_auto_{backend}.html", backend, agg="count_cat")


def ref_agg(data, geo, agg):
    """Datashader's aggregate for the frame at device resolution, rows from y_min, plus the
    cells a float32 binning could put a point in differently (a point within 1e-3 px of an edge)."""
    dpr = geo["dpr"]
    w, h = round(geo["width"] * dpr), round(geo["height"] * dpr)
    df = pd.DataFrame({k: np.asarray(v) for k, v in data.items()})
    (x0, x1), (y0, y1) = geo["xr"], geo["yr"]
    cvs = ds.Canvas(plot_width=w, plot_height=h, x_range=(x0, x1), y_range=(y0, y1))
    if agg == "count_cat":
        df["cat"] = pd.Categorical.from_codes(df["cat"], categories=NAMES)
        arr = cvs.points(df, "x", "y", ds.by("cat", ds.count())).values
    else:
        arr = cvs.points(df, "x", "y", ds.count() if agg == "count" else getattr(ds, agg)("v")).values
    fx = (df.x.to_numpy(float) - x0) * w / (x1 - x0)
    fy = (df.y.to_numpy(float) - y0) * h / (y1 - y0)
    eps = 1e-3
    near = (np.abs(fx - np.round(fx)) < eps) | (np.abs(fy - np.round(fy)) < eps)
    unsure = set()
    for a, b in zip(fx[near], fy[near], strict=True):
        for c in {int(np.floor(a - eps)), int(np.floor(a + eps))}:
            for r in {int(np.floor(b - eps)), int(np.floor(b + eps))}:
                unsure.add((c, r))
    return arr, unsure


def pick_cells(arr, unsure, agg, k=6, seed=0):
    """Non-empty cells with values from dense to sparse, away from ambiguous cells."""
    full = arr.sum(axis=-1) if agg == "count_cat" else arr
    empty = full == 0 if agg in ("count", "count_cat") else np.isnan(full)
    rows, cols = np.where(~empty)
    order = np.argsort(np.nan_to_num(full[rows, cols], nan=0.0))
    picks = []
    for q in np.linspace(0.05, 0.98, 4 * k):
        if len(picks) == k:
            break
        i = order[int(q * (len(order) - 1))]
        c, r = int(cols[i]), int(rows[i])
        # The cursor's cell must be unambiguous, and so must its neighbours, in case the
        # browser rounds the cursor position to a CSS pixel.
        if all((c + dc, r + dr) not in unsure for dc in (-1, 0, 1) for dr in (-1, 0, 1)):
            picks.append((c, r))
    assert len(picks) == k
    return picks


def hover(page, col, row):
    """Move the mouse over device cell (col, row) of the aggregate and return the tooltip."""
    geo = page.evaluate(FRAME_JS)
    dpr = geo["dpr"]
    h = round(geo["height"] * dpr)
    n0 = page.evaluate(HOVER_JS)["stats"]
    n0 = n0["shown"] + n0["hidden"]
    sx = geo["left"] + (col + 0.5) / dpr
    sy = geo["top"] + (h - 1 - row + 0.5) / dpr
    box = page.locator(".bk-Figure").first.bounding_box()
    page.mouse.move(box["x"] + sx, box["y"] + sy)
    page.wait_for_function(WAIT_HOVER, arg=n0, timeout=10000)
    return page.evaluate(HOVER_JS)


def check_cells(page, built, agg):
    geo = page.evaluate(FRAME_JS)
    arr, unsure = ref_agg(built["data"], geo, agg)
    for col, row in pick_cells(arr, unsure, agg):
        tip = hover(page, col, row)
        assert tip["visible"], (col, row, tip)
        rows = dict(tip["rows"])
        c, r = int(rows["col"]), int(rows["row"])
        assert abs(c - col) <= 1 and abs(r - row) <= 1, (col, row, rows)
        expected = arr[r, c]
        value = float(rows["value"])
        if agg == "count_cat":
            assert value == expected.sum(), (c, r, rows, expected)
        elif agg == "count":
            assert value == expected, (c, r, rows, expected)
        else:
            # The GPU accumulates sum and mean in float32, datashader in float64.
            assert value == pytest.approx(float(expected), rel=1e-5, abs=1e-5), (c, r, rows, expected)
    assert not page.errors, page.errors
    return tip


def set_agg(page, agg):
    s0 = page.evaluate(FRAME_JS)["stats"]
    page.evaluate("(agg) => { window.__ds().r.model.agg = agg }", agg)
    page.wait_for_function(WAIT_FRAMES_GT, arg=s0["frames"], timeout=30000)


@pytest.fixture(params=[1, 2], ids=["dpr1", "dpr2"])
def page(request, browser, built):
    pg = open_page(browser, built["url"], dpr=request.param)
    yield pg
    pg.close()


@pytest.mark.parametrize("agg", ["count", "mean", "count_cat"])
def test_value_matches_datashader(page, built, agg):
    if agg != "count":
        set_agg(page, agg)
    check_cells(page, built, agg)


def test_value_after_zoom(page, built):
    """After a wheel zoom and a programmatic range change the tooltip reads the new aggregate."""
    set_agg(page, "mean")
    geo = page.evaluate(FRAME_JS)
    box = page.locator(".bk-Figure").first.bounding_box()
    s0 = geo["stats"]["frames"]
    page.mouse.move(box["x"] + geo["left"] + geo["width"] * 0.4, box["y"] + geo["top"] + geo["height"] * 0.6)
    page.mouse.wheel(0, -300)
    page.wait_for_function(WAIT_FRAMES_GT, arg=s0, timeout=30000)
    page.wait_for_timeout(500)
    zoomed = page.evaluate(FRAME_JS)
    assert zoomed["xr"][1] - zoomed["xr"][0] < 8
    check_cells(page, built, "mean")
    s1 = page.evaluate(FRAME_JS)["stats"]["frames"]
    page.evaluate("""() => {
      const {view} = window.__ds()
      view.frame.x_range.setv({start: -2.1, end: 0.3}); view.frame.y_range.setv({start: -2.2, end: 0.1})
    }""")
    page.wait_for_function(WAIT_FRAMES_GT, arg=s1, timeout=30000)
    check_cells(page, built, "mean")


def test_tooltip_follows_new_frames(page, built):
    """With the cursor still, a range change updates the tooltip once the new frame lands."""
    geo = page.evaluate(FRAME_JS)
    arr, unsure = ref_agg(built["data"], geo, "count")
    col, row = pick_cells(arr, unsure, "count")[-1]
    tip = hover(page, col, row)
    shown = tip["stats"]["shown"]
    page.evaluate("""() => {
      const {view} = window.__ds()
      view.frame.x_range.setv({start: -3.5, end: 3.5}); view.frame.y_range.setv({start: -2.5, end: 3.5})
    }""")
    page.wait_for_function(
        f"""() => {{ const t = ({HOVER_JS})(); return t.stats.shown + t.stats.hidden > {shown} && !t.reading
          && window.__ds().r.stats.drawn == window.__ds().r.stats.frames && !window.__ds().r.busy }}""",
        timeout=30000,
    )
    page.wait_for_timeout(300)
    tip = page.evaluate(HOVER_JS)
    geo = page.evaluate(FRAME_JS)
    arr, unsure = ref_agg(built["data"], geo, "count")
    c, r = tip["stats"]["last_cell"]
    if (c, r) in unsure:
        pytest.skip("the cursor landed on a cell float32 binning may fill differently")
    if arr[r, c] > 0:
        assert tip["visible"]
        assert float(dict(tip["rows"])["value"]) == arr[r, c]
    else:
        assert not tip["visible"]


def test_empty_cell_hides_the_tooltip(page, built):
    geo = page.evaluate(FRAME_JS)
    arr, _ = ref_agg(built["data"], geo, "count")
    rows, cols = np.where(arr == 0)
    # A corner of the frame, far from the blobs.
    i = np.argmax(rows - cols)
    tip = hover(page, int(cols[i]), int(rows[i]))
    assert not tip["visible"]
    page.mouse.move(1, 1)
    page.wait_for_timeout(100)
    assert not page.evaluate(HOVER_JS)["visible"]


@pytest.fixture
def auto_page(browser, built_auto):
    pg = open_page(browser, built_auto["url"])
    yield pg
    pg.close()


def test_default_tooltips_count_cat(auto_page, built_auto):
    """The default tooltip lists x, y, the total and each category in the pixel with its colour."""
    page = auto_page
    geo = page.evaluate(FRAME_JS)
    arr, unsure = ref_agg(built_auto["data"], geo, "count_cat")
    for col, row in pick_cells(arr, unsure, "count_cat", k=4):
        tip = hover(page, col, row)
        assert tip["visible"]
        c, r = tip["stats"]["last_cell"]
        counts = arr[r, c]
        labels = [label for label, _ in tip["rows"]]
        present = [n for n, k in zip(NAMES, counts, strict=True) if k > 0]
        assert labels == ["x", "y", "count", *present]
        rows = dict(tip["rows"])
        assert int(rows["count"]) == counts.sum()
        for name, k in zip(NAMES, counts, strict=True):
            if k > 0:
                assert int(rows[name]) == k
        # Sets1to3 colours for the categories, none for x, y and count.
        assert tip["swatches"][:3] == [None, None, None]
        assert all(s is not None and s.startswith("rgb(") for s in tip["swatches"][3:])
        x = float(rows["x"])
        assert geo["xr"][0] <= x <= geo["xr"][1]
    assert not page.errors, page.errors


def test_default_tooltips_mean(auto_page, built_auto):
    page = auto_page
    set_agg(page, "mean")
    geo = page.evaluate(FRAME_JS)
    arr, unsure = ref_agg(built_auto["data"], geo, "mean")
    col, row = pick_cells(arr, unsure, "mean")[2]
    tip = hover(page, col, row)
    assert [label for label, _ in tip["rows"]] == ["x", "y", "mean(v)"]
    c, r = tip["stats"]["last_cell"]
    # The default number format has three decimals.
    assert float(dict(tip["rows"])["mean(v)"]) == pytest.approx(float(arr[r, c]), abs=6e-4)


def test_model_serializes():
    renderer = DatashaderRenderer(source=ColumnDataSource({"x": [0.0], "y": [0.0]}), x="x", y="y")
    tool = DatashaderHoverTool(renderers=[renderer], tooltips=[("n", "@count")])
    rep = Serializer().encode(tool)
    assert rep["name"] == "datashader_bokeh.DatashaderHoverTool"
    assert rep["attributes"]["tooltips"] == [["n", "@count"]]
    assert DatashaderHoverTool().renderers == "auto"
    with pytest.raises(ValueError):
        DatashaderHoverTool(renderers=[figure().scatter([0], [0])])
    assert DatashaderHoverTool().radius == 5
    with pytest.raises(ValueError):
        DatashaderHoverTool(radius=-1)


# Sparse points on a frame whose data units are CSS pixels, each a quarter pixel into its cell
# so it bins into the same cell whether the browser rounds the cursor or not. L is alone; D1 and
# D2 are one CSS pixel apart; T1 and T2 are six apart, with the cursor between them.
SPARSE = {
    "L": (50.25, 50.25),
    "D1": (150.25, 50.25),
    "D2": (151.25, 50.25),
    "T1": (100.25, 20.25),
    "T2": (100.25, 26.25),
}
SNAP_TIPS = [("col", "$col"), ("row", "$row"), ("x", "$x{%.4f}"), ("value", "@value")]


@pytest.fixture(scope="module", params=BACKENDS)
def sparse_pages(request, server, pages_dir):
    backend = request.param
    xs, ys = zip(*SPARSE.values(), strict=True)
    urls = {}
    for radius in (5, 0):
        fig = figure(
            width=200, height=100, x_range=(0, 200), y_range=(0, 100), min_border=0, toolbar_location=None,
            x_axis_location=None, y_axis_location=None, tools="",
        )  # fmt: skip
        source = ColumnDataSource({"x": np.array(xs), "y": np.array(ys)})
        fig.renderers.append(DatashaderRenderer(source=source, x="x", y="y", backend=backend))
        fig.add_tools(DatashaderHoverTool(radius=radius, tooltips=SNAP_TIPS, formatters={"$x": "printf"}))
        name = f"hover_sparse_{backend}_{radius}.html"
        (pages_dir / name).write_text(file_html(fig, INLINE, "test"))
        urls[radius] = f"{server}/{name}"
    return urls


@pytest.fixture(params=[1, 2], ids=["dpr1", "dpr2"])
def dpr(request):
    return request.param


def hover_at(page, x, y):
    """Move the mouse to data point (x, y) of the sparse frame and return the tooltip."""
    geo = page.evaluate(FRAME_JS)
    n0 = page.evaluate(HOVER_JS)["stats"]
    box = page.locator(".bk-Figure").first.bounding_box()
    page.mouse.move(box["x"] + geo["left"] + x, box["y"] + geo["top"] + geo["height"] - y)
    page.wait_for_function(WAIT_HOVER, arg=n0["shown"] + n0["hidden"], timeout=10000)
    return page.evaluate(HOVER_JS)


def cell_of(name, dpr):
    x, y = SPARSE[name]
    return int(x * dpr), int(y * dpr)


def test_snaps_to_a_lone_point(browser, sparse_pages, dpr):
    """3 px off a lone point the tooltip describes the point's own cell; moving within the window
    read for it reads nothing more."""
    page = open_page(browser, sparse_pages[5], dpr=dpr)
    try:
        x, y = SPARSE["L"]
        tip = hover_at(page, x + 3, y)
        assert tip["visible"], tip
        rows = dict(tip["rows"])
        col, row = cell_of("L", dpr)
        assert (int(rows["col"]), int(rows["row"])) == (col, row)
        assert float(rows["x"]) == pytest.approx((col + 0.5) / dpr)
        assert float(rows["value"]) == 1
        assert tip["stats"]["snapped"] == 1
        reads = tip["stats"]["reads"]
        tip = hover_at(page, x - 2, y + 2)
        assert tip["visible"] and tip["stats"]["last_cell"] == [col, row]
        assert tip["stats"]["reads"] == reads
        assert tip["stats"]["cached"] >= 1
        # 8 px away is outside the radius.
        assert not hover_at(page, x + 8, y)["visible"]
        assert not page.errors, page.errors
    finally:
        page.close()


def test_radius_zero_needs_the_exact_pixel(browser, sparse_pages, dpr):
    page = open_page(browser, sparse_pages[0], dpr=dpr)
    try:
        x, y = SPARSE["L"]
        assert not hover_at(page, x + 3, y)["visible"]
        tip = hover_at(page, x, y)
        assert tip["visible"] and tip["stats"]["last_cell"] == list(cell_of("L", dpr))
        assert tip["stats"]["snapped"] == 0
    finally:
        page.close()


def test_filled_pixels_report_their_own_cell(browser, sparse_pages, dpr):
    """A non-empty pixel never snaps to a neighbour; between two points the nearer wins, and a
    tie goes to the lower row."""
    page = open_page(browser, sparse_pages[5], dpr=dpr)
    try:
        for name in ("D1", "D2"):
            tip = hover_at(page, *SPARSE[name])
            assert tip["visible"] and tip["stats"]["last_cell"] == list(cell_of(name, dpr)), (name, tip)
        tip = hover_at(page, SPARSE["D1"][0] - 1, SPARSE["D1"][1])
        assert tip["stats"]["last_cell"] == list(cell_of("D1", dpr))
        tip = hover_at(page, SPARSE["T1"][0], (SPARSE["T1"][1] + SPARSE["T2"][1]) / 2)
        assert tip["visible"] and tip["stats"]["last_cell"] == list(cell_of("T1", dpr))
        assert tip["stats"]["snapped"] == 2
    finally:
        page.close()
