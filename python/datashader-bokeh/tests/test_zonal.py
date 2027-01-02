"""ZonalChoropleth: polygons filled by the count, sum, mean, min, max or per-category counts of the
points inside each, computed by datashader_rs.AggregationService.zonal and drawn as Bokeh
MultiPolygons, with a time window, predicates and selections recomputing the values."""

import numpy as np
import pytest
from bokeh.embed import file_html
from bokeh.models import EqHistColorMapper, LinearColorMapper, LogColorMapper, MultiPolygons
from bokeh.plotting import figure
from bokeh.resources import INLINE

rs = pytest.importorskip("datashader_rs")
if not hasattr(rs, "Zones"):
    pytest.skip("datashader-rs without Zones", allow_module_level=True)

from datashader_rs.server import AggregationService  # noqa: E402

from datashader_bokeh import DatashaderRenderer, ZonalChoropleth, time_slider  # noqa: E402

N = 60_000
DAY = 86_400_000
T0 = 1_700_000_000_000


def grid(nx=4, ny=3, x0=0.0, y0=0.0, dx=1.0, dy=1.0):
    """nx * ny squares as ``(coords, offsets)``, row by row from (x0, y0)."""
    coords, rings = [], [0]
    for j in range(ny):
        for i in range(nx):
            a, b = x0 + i * dx, y0 + j * dy
            coords += [(a, b), (a + dx, b), (a + dx, b + dy), (a, b + dy), (a, b)]
            rings.append(len(coords))
    n = nx * ny
    return np.array(coords, dtype=np.float64), [np.array(rings), np.arange(n + 1)]


def points(n=N, seed=5, x=(0, 4), y=(0, 3)):
    rng = np.random.default_rng(seed)
    px = rng.uniform(*x, n)
    py = rng.uniform(*y, n)
    # Denser towards the origin, so that the zones have clearly different counts.
    px, py = x[0] + (px - x[0]) ** 1.5 / (x[1] - x[0]) ** 0.5, y[0] + (py - y[0]) ** 1.5 / (y[1] - y[0]) ** 0.5
    return {
        "x": px,
        "y": py,
        "v": rng.normal(10, 3, n),
        "t": (T0 + np.floor(rng.random(n) * 10 * DAY)).astype("datetime64[ms]"),
        "k": rng.integers(0, 3, n).astype(np.int32),
    }


@pytest.fixture(scope="module")
def data():
    return points()


@pytest.fixture(scope="module")
def zones():
    return rs.Zones(grid())


def service_of(data, **kw):
    return AggregationService(data["x"], data["y"], {"v": data["v"]}, time=data["t"], **kw)


# ---------------------------------------------------------------- values and source


def test_source_columns_and_values(data, zones):
    ch = ZonalChoropleth(data, grid(), time="t", point_columns=["v"])
    want = zones.aggregate(data["x"], data["y"])
    np.testing.assert_array_equal(ch.values, want)
    assert len(ch) == 12 and ch.value_name == "count"
    src = ch.source.data
    assert set(src) == {"xs", "ys", "zone", "count"}
    assert src["count"].dtype == np.uint32
    np.testing.assert_array_equal(src["count"], want)
    np.testing.assert_array_equal(src["zone"], np.arange(12))
    # One part with one ring per square, as drawn.
    assert [len(p) for p in src["xs"]] == [1] * 12 and [len(p[0]) for p in src["xs"]] == [1] * 12
    np.testing.assert_array_equal(src["xs"][5][0][0], [1, 2, 2, 1, 1])
    np.testing.assert_array_equal(src["ys"][5][0][0], [1, 1, 2, 2, 1])
    assert isinstance(ch.renderer.glyph, MultiPolygons) and ch.renderer.data_source is ch.source
    fill = ch.renderer.glyph.fill_color
    assert fill.field == "count" and fill.transform is ch.mapper


@pytest.mark.parametrize("reduction", ["sum", "mean", "min", "max"])
def test_value_reductions_match_zones(data, zones, reduction):
    ch = ZonalChoropleth(service_of(data), grid(), reduction, "v")
    want = zones.aggregate(data["x"], data["y"], reduction, data["v"])
    np.testing.assert_allclose(ch.values, want)
    assert ch.value_name == f"{reduction}_v"
    np.testing.assert_allclose(ch.source.data[f"{reduction}_v"], want)


def test_empty_zones_are_nan_for_means_and_zero_for_counts(data):
    # A fifth column of squares to the right of every point.
    polys = grid(nx=5)
    mean = ZonalChoropleth(service_of(data), polys, "mean", "v")
    assert np.isnan(mean.values[4]) and np.isfinite(mean.values[:4]).all()
    count = ZonalChoropleth(service_of(data), polys)
    assert count.values[4] == 0
    assert mean.mapper.nan_color == "#00000000"


def test_count_cat(data, zones):
    pd = pytest.importorskip("pandas")
    svc = AggregationService(data["x"], data["y"], {"kind": pd.Categorical.from_codes(data["k"], ["a", "b", "c"])})
    ch = ZonalChoropleth(svc, grid(), "count_cat", "kind", color_key={"a": "red", "b": "green", "c": "blue"})
    want = zones.aggregate(data["x"], data["y"], "count_cat", data["k"])
    np.testing.assert_array_equal(ch.values, want)
    src = ch.source.data
    np.testing.assert_array_equal(src["count"], want.sum(axis=1))
    for j, label in enumerate("abc"):
        np.testing.assert_array_equal(src[label], want[:, j])
    assert list(src["kind"]) == list(np.array(["a", "b", "c"])[want.argmax(axis=1)])
    assert ch.mapper.factors == ["a", "b", "c"] and ch.mapper.palette == ["red", "green", "blue"]
    assert ch.renderer.glyph.fill_color.field == "kind"
    assert [row[0] for row in ch.hover.tooltips] == ["zone", "kind", "count", "a", "b", "c"]


# ---------------------------------------------------------------- updates


def test_update_time_window_and_predicates(data, zones):
    ch = ZonalChoropleth(data, grid(), time="t", point_columns=["v"])
    t = data["t"].astype(np.int64)
    window = (T0 + 2 * DAY, T0 + 5 * DAY)
    got = ch.update(time_window=window)
    in_window = (t >= window[0]) & (t < window[1])
    np.testing.assert_array_equal(got, zones.aggregate(data["x"], data["y"], selection=in_window))
    np.testing.assert_array_equal(ch.source.data["count"], got)
    assert ch.time_window == window
    # Predicates narrow the window's rows; the window is kept.
    got = ch.update(predicates=[{"field": "v", "op": "range", "values": [10, 100]}])
    keep = in_window & (data["v"] >= 10)
    np.testing.assert_array_equal(got, zones.aggregate(data["x"], data["y"], selection=keep))
    np.testing.assert_array_equal(ch.source.data["count"], got)
    # Datetimes and open sides; None clears.
    start = np.datetime64(T0 + 8 * DAY, "ms")
    got = ch.update(time_window=(start, None), predicates=None)
    np.testing.assert_array_equal(got, zones.aggregate(data["x"], data["y"], selection=t >= T0 + 8 * DAY))
    got = ch.update(time_window=None)
    np.testing.assert_array_equal(got, zones.aggregate(data["x"], data["y"]))
    # compute() leaves the state and the source alone.
    before = ch.source.data["count"].copy()
    ch.compute(time_window=window)
    assert ch.time_window is None
    np.testing.assert_array_equal(ch.source.data["count"], before)


def test_update_mask(data, zones):
    ch = ZonalChoropleth(service_of(data), grid(), "mean", "v")
    mask = data["x"] < 1.5
    got = ch.update(mask=mask)
    np.testing.assert_allclose(got, zones.aggregate(data["x"], data["y"], "mean", data["v"], selection=mask))
    assert np.isnan(got[[2, 3]]).all()


def test_update_sends_only_the_value_column(data, session_doc):
    ch = ZonalChoropleth(service_of(data), grid())
    fig = figure()
    ch.add_to(fig)
    session_doc.add_root(fig)
    events = []
    session_doc.on_change(lambda event: events.append(event))
    ch.update(time_window=(T0, T0 + DAY))
    cols = [getattr(e, "cols", None) for e in events if type(e).__name__ == "ColumnDataChangedEvent"]
    assert cols == [["count"]]


# ---------------------------------------------------------------- colour mapping and hover


def test_mapper_span(data):
    svc = service_of(data)
    lin = ZonalChoropleth(svc, grid(nx=5))
    assert isinstance(lin.mapper, LinearColorMapper)
    assert (lin.mapper.low, lin.mapper.high) == (0, lin.values.max())
    # Log spans the positive counts; the empty fifth column is below low.
    log = ZonalChoropleth(svc, grid(nx=5), how="log")
    assert isinstance(log.mapper, LogColorMapper)
    assert (log.mapper.low, log.mapper.high) == (lin.values[lin.values > 0].min(), lin.values.max())
    assert log.mapper.low_color == log.mapper.nan_color
    assert isinstance(ZonalChoropleth(svc, grid(), how="eq_hist").mapper, EqHistColorMapper)
    # The span follows every update, unless fixed.
    lin.update(time_window=(T0, T0 + DAY))
    assert lin.mapper.high == lin.values.max()
    fixed = ZonalChoropleth(svc, grid(), span=(0, 5000), cmap="Greys9")
    fixed.update(time_window=(T0, T0 + DAY))
    assert (fixed.mapper.low, fixed.mapper.high) == (0, 5000)
    assert len(fixed.mapper.palette) == 9
    mean = ZonalChoropleth(svc, grid(nx=5), "mean", "v")
    finite = mean.values[np.isfinite(mean.values)]
    assert (mean.mapper.low, mean.mapper.high) == (finite.min(), finite.max())
    with pytest.raises(ValueError, match="unknown colormap"):
        ZonalChoropleth(svc, grid(), cmap="no-such-map")
    with pytest.raises(ValueError, match="how must be"):
        ZonalChoropleth(svc, grid(), how="cbrt")


def test_hover_tooltips(data):
    svc = service_of(data)
    ch = ZonalChoropleth(svc, grid())
    assert ch.hover.renderers == [ch.renderer]
    assert ch.hover.tooltips == [("zone", "@zone"), ("count", "@{count}{0,0}")]
    names = np.array([f"region {i}" for i in range(12)])
    ch = ZonalChoropleth(svc, grid(), "mean", "v", properties={"name": names, "area": np.ones(12)})
    assert ch.hover.tooltips == [("name", "@{name}"), ("area", "@{area}"), ("mean_v", "@{mean_v}{0,0.[000]}")]
    np.testing.assert_array_equal(ch.source.data["name"], names)
    ch = ZonalChoropleth(svc, grid(), tooltips=[("n", "@count")])
    assert ch.hover.tooltips == [("n", "@count")]
    fig = figure()
    ch.add_to(fig, color_bar=True)
    assert ch.renderer in fig.renderers and ch.hover in fig.toolbar.tools
    assert fig.right[0].color_mapper is ch.mapper and fig.right[0].title == "count"
    with pytest.raises(ValueError, match="shape"):
        ZonalChoropleth(svc, grid(), properties={"name": names[:3]})


# ---------------------------------------------------------------- coordinates


def test_lnglat_polygons_are_drawn_in_metres(data):
    polys = grid(x0=4.0, y0=50.0, dx=0.5, dy=0.5)
    lon = 4.0 + data["x"] / 2
    lat = 50.0 + data["y"] / 2
    pts = {"lon": lon, "lat": lat}
    ch = ZonalChoropleth(pts, polys, x="lon", y="lat", coordinates="lnglat")
    assert ch.zones.coordinates == "lnglat" and ch.mercator
    np.testing.assert_array_equal(ch.values, rs.Zones(grid(), coordinates="cartesian").aggregate(data["x"], data["y"]))
    mx, my = rs.lnglat_to_meters(np.array([4.0, 4.5]), np.array([50.0, 50.5]))
    np.testing.assert_allclose(ch.source.data["xs"][0][0][0][:2], mx)
    np.testing.assert_allclose(ch.source.data["ys"][0][0][0][[0, 2]], my)
    degrees = ZonalChoropleth(pts, polys, x="lon", y="lat", coordinates="lnglat", mercator=False)
    np.testing.assert_array_equal(degrees.source.data["xs"][0][0][0][:2], [4.0, 4.5])
    np.testing.assert_array_equal(degrees.values, ch.values)
    # Polygons in metres over points in degrees: drawn as given.
    coords, offsets = polys
    in_metres = (np.column_stack(rs.lnglat_to_meters(coords[:, 0].copy(), coords[:, 1].copy())), offsets)
    metres = ZonalChoropleth(pts, in_metres, x="lon", y="lat", coordinates="lnglat", polygon_coordinates="mercator")
    np.testing.assert_array_equal(metres.values, ch.values)
    np.testing.assert_allclose(metres.source.data["xs"][0][0][0][:2], mx)
    with pytest.raises(ValueError, match="mercator=True"):
        ZonalChoropleth(data, grid(), mercator=True)


def test_geodataframe_crs_properties_and_holes(data):
    gpd = pytest.importorskip("geopandas")
    shapely = pytest.importorskip("shapely")
    ring = [(4.0, 50.0), (6.0, 50.0), (6.0, 51.5), (4.0, 51.5)]
    hole = [(4.5, 50.5), (5.5, 50.5), (5.5, 51.0), (4.5, 51.0)]
    geoms = [
        shapely.Polygon(ring, holes=[hole]),
        shapely.MultiPolygon([shapely.box(4.6, 50.6, 5.4, 50.9), shapely.box(4.0, 49.0, 6.0, 49.5)]),
    ]
    frame = gpd.GeoDataFrame({"name": ["ring", "islands"], "rank": [1, 2]}, geometry=geoms, crs="EPSG:4326")
    lon = 4.0 + data["x"] / 2
    lat = 49.0 + data["y"] * 2.5 / 3
    ch = ZonalChoropleth({"lon": lon, "lat": lat}, frame, x="lon", y="lat", coordinates="lnglat")
    assert ch.zones.coordinates == "lnglat" and ch.mercator
    np.testing.assert_array_equal(ch.values, rs.zonal({"x": lon, "y": lat}, frame, coordinates="lnglat"))
    assert list(ch.properties) == ["name", "rank"]
    assert ch.hover.tooltips[:2] == [("name", "@{name}"), ("rank", "@{rank}")]
    xs = ch.source.data["xs"]
    assert [len(part) for part in xs[0]] == [2] and [len(part) for part in xs[1]] == [1, 1]
    assert ZonalChoropleth(
        {"lon": lon, "lat": lat}, frame, x="lon", y="lat", coordinates="lnglat", properties=["rank"]
    ).properties.keys() == {"rank"}


# ---------------------------------------------------------------- following other models


def test_follows_a_time_slider_and_a_renderer_window(data, zones):
    t = data["t"].astype(np.int64)
    ch = ZonalChoropleth(service_of(data), grid())
    ts = time_slider(ch, T0, T0 + 10 * DAY, window=DAY)
    assert ts.renderers == [ch] and ch.time_window == (T0, T0 + DAY)
    np.testing.assert_array_equal(ch.values, zones.aggregate(data["x"], data["y"], selection=t < T0 + DAY))
    ts.slider.value = (T0 + DAY, T0 + 3 * DAY)
    keep = (t >= T0 + DAY) & (t < T0 + 3 * DAY)
    np.testing.assert_array_equal(ch.source.data["count"], zones.aggregate(data["x"], data["y"], selection=keep))
    ts.link(ch)
    assert len(ts.slider._callbacks["value"]) == 1
    r = DatashaderRenderer(aggregation="server", x="x", y="y")
    ch.follow_time(r)
    assert ch.time_window is None
    r.time_window = (T0, T0 + 2 * DAY)
    assert ch.time_window == (T0, T0 + 2 * DAY)


def test_follows_a_renderer_selection(data, zones):
    svc = service_of(data)
    ch = ZonalChoropleth(svc, grid())
    r = DatashaderRenderer(aggregation="server", x="x", y="y")
    ch.follow_selection(r)
    mask = data["y"] > 1.5
    r.set_selection(mask)
    np.testing.assert_array_equal(ch.source.data["count"], zones.aggregate(data["x"], data["y"], selection=mask))
    r.selection = None
    np.testing.assert_array_equal(ch.source.data["count"], zones.aggregate(data["x"], data["y"]))
    # A box gesture with selection_policy="geometry", answered by the service's index.
    geo = DatashaderRenderer(aggregation="server", x="x", y="y", selection_policy="geometry")
    gesture = {"geometry": {"type": "rect", "x0": 0.0, "x1": 2.0, "y0": 0.0, "y1": 1.0}}
    selected = ch._selected(geo, "selection_geometry", gesture)
    box = (data["x"] >= 0) & (data["x"] <= 2) & (data["y"] >= 0) & (data["y"] <= 1)
    np.testing.assert_array_equal(selected.to_bools(), box)
    with pytest.raises(TypeError):
        ch.follow_selection(ch.renderer)


# ---------------------------------------------------------------- static output


def test_static_output_carries_one_set_of_values(data, zones):
    window = (T0, T0 + 2 * DAY)
    ch = ZonalChoropleth(service_of(data), grid(), time_window=window)
    fig = figure()
    ch.add_to(fig)
    html = file_html(fig, INLINE, "zonal")
    assert "MultiPolygons" in html and "HoverTool" in html and ch.source.id in html
    t = data["t"].astype(np.int64)
    keep = (t >= window[0]) & (t < window[1])
    np.testing.assert_array_equal(ch.source.data["count"], zones.aggregate(data["x"], data["y"], selection=keep))


# ---------------------------------------------------------------- browser


PLOT_JS = """() => {
  const v = [...Bokeh.index][0]
  return v != null && v.has_finished()
}"""

PICK_JS = """([x, y]) => {
  const v = [...Bokeh.index][0]
  const sx = v.frame.x_scale.compute(x), sy = v.frame.y_scale.compute(y)
  const dpr = v.canvas_view.pixel_ratio
  const ctx = v.canvas_view.primary.ctx
  const px = ctx.getImageData(Math.round(sx * dpr), Math.round(sy * dpr), 1, 1).data
  return {sx, sy, rgba: [...px]}
}"""

TOOLTIP_JS = """() => {
  const v = [...Bokeh.index][0]
  const tv = [...v.tool_views.values()].find(t => t.ttmodels != null)
  const [tooltip] = tv.ttmodels.values()
  return {visible: tooltip.position != null, text: tooltip.content?.textContent ?? ""}
}"""


def test_patches_render_and_hover_shows_the_value(browser, server, pages_dir, data):
    svc = service_of(data)
    names = np.array([f"square {i}" for i in range(12)])
    ch = ZonalChoropleth(
        svc, grid(), properties={"name": names}, fill_alpha=1.0, line_width=0, cmap=["#000000", "#ff0000"]
    )
    fig = figure(width=500, height=400, x_range=(0, 4), y_range=(0, 3), tools="")
    ch.add_to(fig)
    (pages_dir / "zonal.html").write_text(file_html(fig, INLINE, "zonal"))

    pg = browser.new_page(viewport={"width": 800, "height": 600})
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    try:
        pg.goto(f"{server}/zonal.html")
        pg.wait_for_function("() => window.Bokeh && Bokeh.index && [...Bokeh.index].length > 0", timeout=30000)
        pg.wait_for_function(PLOT_JS, timeout=30000)
        # Two colours: the densest square is red, the sparsest black.
        for zone, want in ((int(np.argmax(ch.values)), [255, 0, 0, 255]), (int(np.argmin(ch.values)), [0, 0, 0, 255])):
            pick = pg.evaluate(PICK_JS, [zone % 4 + 0.5, zone // 4 + 0.5])
            assert pick["rgba"] == want, (zone, pick)
        zone = 6
        pick = pg.evaluate(PICK_JS, [zone % 4 + 0.5, zone // 4 + 0.5])
        box = pg.locator(".bk-Figure").first.bounding_box()
        pg.mouse.move(box["x"] + pick["sx"], box["y"] + pick["sy"])
        pg.wait_for_function("() => { const f = " + TOOLTIP_JS + "; return f().visible }", timeout=10000)
        tip = pg.evaluate(TOOLTIP_JS)
        assert "square 6" in tip["text"], tip
        assert f"{int(ch.values[zone]):,}" in tip["text"], tip
        assert errors == []
    finally:
        pg.close()
