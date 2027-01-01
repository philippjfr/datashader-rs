"""Server-only glyphs: Bokeh never receives the paths, only the grids."""

from pathlib import Path

import datashader as ds
import datashader.transfer_functions as tf
import holoviews as hv
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from bokeh.document import Document
from bokeh.models import GraphRenderer
from glyph_data import KINDS, element
from holoviews.operation.datashader import rasterize

from datashader_bokeh import DatashaderRenderer
from datashader_bokeh.glyphs import _path_buffers
from datashader_bokeh.wire import decode_aggregate
from helpers import bokeh_serve, compare, grab_frame, open_page
from test_holoviews_curve import served_plot
from test_holoviews_hybrid import pushed as pushed
from test_server_aggregation import WAIT_SETTLED, open_raw, set_view

pytestmark = [pytest.mark.datashader_rs, pytest.mark.usefixtures("registered")]
VIEW = dict(width=51, height=39, x_range=(0.2, 3.6), y_range=(0.3, 3.5))


def reference(el, agg, width, height, x_range, y_range):
    if isinstance(el, hv.Polygons):
        pytest.importorskip("spatialpandas")
    if isinstance(el, hv.Graph) and agg.column:
        # rasterize(Graph) discards edge attributes when it extracts edgepaths.
        paths = el.edgepaths.split(datatype="columns")
        for path, value in zip(paths, el.dimension_values(agg.column), strict=True):
            path[agg.column] = value
        el = hv.Path(paths, vdims=[agg.column])
    if isinstance(el, hv.Spikes) and isinstance(agg, ds.count_cat):
        # spikes_aggregate wraps even a category cube in a 2D Image. Compare its Canvas call.
        canvas = ds.Canvas(plot_width=width, plot_height=height, x_range=x_range, y_range=y_range)
        return canvas.line(el.data.assign(y0=0.0), "x", ["y0", "height"], agg, axis=1).values
    result = rasterize(
        el, dynamic=False, aggregator=agg, line_width=0, x_range=x_range, y_range=y_range, width=width, height=height
    )
    if isinstance(result, hv.NdOverlay):
        return np.stack([layer.data[layer.vdims[0].name].values for layer in result.values()], axis=-1)
    if isinstance(result, hv.ImageStack):
        return result.data.values
    return result.data[result.vdims[0].name].values


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("reduction", ["count", "sum", "count_cat"])
def test_viewport_matches_rasterize(kind, reduction, session_doc):
    el = element(kind)
    style = {"edge_color" if kind == "Graph" else "color": "weight"} if reduction == "sum" else {}
    if reduction == "count_cat":
        style = dict(by="grouping", color_key={"b": "blue", "a": "red"}, show_legend=True)
    plot = served_plot(el.opts(server_threshold=0, agg=reduction, **style), session_doc)
    r = plot.handles["aggregate_renderer"]
    assert r.aggregation == "server" and not r.source.data and r.static_aggregate is None
    if kind == "Graph":
        graph = plot.state.select_one(GraphRenderer)
        assert len(graph.node_renderer.data_source.data["index"]) == 3
        assert not len(graph.edge_renderer.data_source.data["start"])
    if reduction == "count_cat":
        assert r.categories == ["a", "b"] and r.color_key == ["red", "blue"]
        assert len(plot.handles["legend_proxies"]) == 2
    request = dict(VIEW, id=7, agg=r.agg, values=r.values, category=r.category, categories=r.categories)
    r.set_from_json("aggregate_request", request)
    header, data = decode_aggregate(r.aggregate_response)
    assert header["id"] == 7 and header["agg"] == reduction
    agg = dict(count=ds.count(), sum=ds.sum("weight"), count_cat=ds.count_cat("grouping"))[reduction]
    np.testing.assert_array_equal(data, reference(el, agg, **VIEW))


@pytest.mark.parametrize("kind", KINDS)
def test_threshold_and_static_view(kind, session_doc, caplog):
    small = served_plot(element(kind).opts(server_threshold=100), session_doc)
    assert not small.state.select(DatashaderRenderer)
    plot = hv.renderer("bokeh").get_plot(element(kind).opts(server_threshold=2, xlim=(0, 4), ylim=(0, 4)))
    plot.document = plot.document
    r = plot.handles["aggregate_renderer"]
    assert r._aggregate_callback is None
    header, grid = decode_aggregate(r.static_aggregate)
    assert tuple(header["x_range"]) == (0, 4) and grid.any()
    assert caplog.text.count("zooming will not re-aggregate") == 1


def test_path_threshold_counts_vertices(session_doc, caplog):
    el = hv.Path([np.array([[0, 0], [1, 1], [1, 2]]), np.array([[1, 0], [1, 1], [2, 1]])])
    plot = served_plot(el.opts(server_threshold=5, line_width=2), session_doc)
    r = plot.handles["aggregate_renderer"]
    np.testing.assert_array_equal(plot._service.aggregate(VIEW), reference(el, ds.count(), **VIEW))
    assert r._aggregate_background and caplog.text.count("aliased") == 1


@pytest.mark.parametrize(
    "data",
    [
        dict(x=[0, 2, 2, 0], y=[0.0, 0.0, 1.25, 1.25]),
        pd.DataFrame(dict(x=[0.0, 2.25, 2.25, 0.0], y=[0, 0, 1, 1])),
    ],
    ids=["integer_x_dict", "integer_y_dataframe"],
)
def test_polygon_mixed_coordinate_types(data, session_doc):
    plot = served_plot(hv.Polygons([data]).opts(server_threshold=0), session_doc)
    grid = plot._service.aggregate(dict(width=3, height=2, x_range=(0, 3), y_range=(0, 2)))
    np.testing.assert_array_equal(grid, [[1, 1, 0], [0, 0, 0]])


def test_dataframe_polygon_reduces_one_value_per_geometry(session_doc):
    df = pd.DataFrame(dict(x=[0, 2, 2, 0], y=[0, 0, 1, 1], v=[3, 3, 3, 3]))
    el = hv.Polygons(df, vdims="v", datatype=["dataframe"]).opts(server_threshold=0, color="v")
    service = served_plot(el, session_doc)._service
    grid = service.aggregate(dict(width=3, height=2, x_range=(0, 3), y_range=(0, 2), agg="sum", column="v"))
    np.testing.assert_array_equal(grid, [[3, 3, np.nan], [np.nan, np.nan, np.nan]])
    with pytest.raises(ValueError, match="one value per geometry"):
        served_plot(el.clone(df.assign(v=[3, 3, 4, 4])), session_doc)

    # Parts separated by an all-NaN row still carry one value.
    parts = pd.DataFrame(
        dict(x=[0, 1, 1, 0, np.nan, 2, 3, 3], y=[0, 0, 1, 1, np.nan, 0, 0, 1], v=[3, 3, 3, 3, np.nan, 3, 3, 3])
    )
    el = hv.Polygons(parts, vdims="v", datatype=["dataframe"]).opts(server_threshold=0, color="v")
    service = served_plot(el, session_doc)._service
    view = dict(width=6, height=2, x_range=(0, 3), y_range=(0, 1))
    covered = service.aggregate(view) > 0
    assert covered.any()
    np.testing.assert_array_equal(service.aggregate(dict(view, agg="sum", column="v")), np.where(covered, 3.0, np.nan))


def test_polygon_parts_separated_by_nan_in_y(session_doc):
    data = dict(x=[0.0, 1, 1, 0, 0, 2, 3, 3, 2], y=[0.0, 0, 1, 1, np.nan, 2, 2, 3, 3])
    plot = served_plot(hv.Polygons([data]).opts(server_threshold=0), session_doc)
    grid = plot._service.aggregate(dict(width=3, height=3, x_range=(0, 3), y_range=(0, 3)))
    np.testing.assert_array_equal(grid, [[1, 0, 0], [0, 0, 0], [0, 0, 1]])


@pytest.mark.parametrize("kind", ["Path", "Polygons"])
@pytest.mark.parametrize("source", ["spatialpandas", "geopandas"])
def test_geometry_frames(kind, source, session_doc):
    geo = pytest.importorskip(source)
    el = element(kind)
    if source == "spatialpandas":
        el = el.clone(datatype=[source])
    else:
        from shapely.geometry import LineString, Polygon

        shape = LineString if kind == "Path" else Polygon
        geoms = [shape(coords) for coords in el.split(datatype="array", dimensions=el.kdims)]
        el = getattr(hv, kind)(geo.GeoDataFrame(dict(geometry=geoms, weight=[3.0, 1.0, 5.0])), vdims=["weight"])
    plot = served_plot(el.opts(server_threshold=2, color="weight"), session_doc)
    grid = plot._service.aggregate(dict(VIEW, agg="mean", column="weight"))
    np.testing.assert_array_equal(grid, reference(el, ds.mean("weight"), **VIEW))


@pytest.mark.parametrize("reduction", ["min", "max", "mean"])
def test_per_vertex_values_follow_segment_start(reduction, session_doc):
    paths = [np.array([[0, 0, 1], [1, 1, 3], [2, 1, 2]]), np.array([[0, 1, 6], [1, 3, 5]])]
    el = hv.Path(paths, vdims=["value"]).opts(server_threshold=0, color="value", agg=reduction)
    service = served_plot(el, session_doc)._service
    actual = service.aggregate(dict(VIEW, reduction=reduction, column="value"))
    np.testing.assert_array_equal(actual, reference(el, getattr(ds, reduction)("value"), **VIEW))


@pytest.mark.parametrize("label", ["b", "nan"])
def test_per_vertex_categories_skip_path_breaks(label, session_doc):
    paths = [dict(x=[0, 1, 2], y=[1, 2, 1], c=["a", label, "a"]), dict(x=[1, 2, 3], y=[2, 3, 2], c=[label, "a", label])]
    el = hv.Path(paths, vdims="c").opts(server_threshold=0, by="c", show_legend=True)
    plot = served_plot(el, session_doc)
    assert [proxy.name for proxy in plot.handles["legend_proxies"]] == ["a", label]
    np.testing.assert_array_equal(plot._service.codes, [0, 1, 0, -1, 1, 0, 1])


def test_flat_path_preserves_repeated_vertices_and_values(session_doc):
    df = pd.DataFrame(dict(x=[0, 1, 1, np.nan, 2, 3], y=[1, 1, 2, np.nan, 2, 1], v=[1, 2, 1, 0, 1, 2]))
    el = hv.Path(df, vdims="v", datatype=["dataframe"]).opts(server_threshold=5, color="v")
    plot = served_plot(el, session_doc)
    grid = plot._service.aggregate(dict(VIEW, agg="sum", column="v"))
    canvas = ds.Canvas(plot_width=51, plot_height=39, x_range=VIEW["x_range"], y_range=VIEW["y_range"])
    np.testing.assert_array_equal(grid, canvas.line(df, "x", "y", ds.sum("v")).values)


def test_null_spatial_paths_keep_row_values(session_doc):
    sp = pytest.importorskip("spatialpandas")
    lines = sp.geometry.LineArray([[0.0, 1, 1, 2], None, [2.0, 2, 3, 1]])
    frame = sp.GeoDataFrame(dict(geometry=lines, v=[1, 2, 3]))
    el = hv.Path(frame, vdims="v").opts(server_threshold=1, color="v")
    plot = served_plot(el, session_doc)
    grid = plot._service.aggregate(dict(VIEW, agg="sum", column="v"))
    np.testing.assert_array_equal(grid, reference(hv.Path(frame.dropna(), vdims="v"), ds.sum("v"), **VIEW))


def test_geopandas_z_paths_keep_parts_and_row_indices():
    geo = pytest.importorskip("geopandas")
    from shapely.geometry import LineString, MultiLineString

    first = LineString([(0, 1, 2), (1, 2, 3)])
    second = LineString([(2, 2, 4), (3, 1, 5)])
    lines = geo.GeoSeries([first, None, MultiLineString([first, second])])
    xy, _, layout, rows = _path_buffers(lines.array, geo=True)
    np.testing.assert_array_equal(xy, [[0, 1], [1, 2], [0, 1], [1, 2], [2, 2], [3, 1]])
    np.testing.assert_array_equal(layout["offsets"], [0, 2, 4, 6])
    np.testing.assert_array_equal(rows, [0, 2, 2])


def test_explicit_graph_edgepaths(session_doc):
    graph = element("Graph")
    edges = [np.array([[0, 0], [1, 1], [1, i]]) for i in (2, 3, 4)]
    el = hv.Graph((graph.data, graph.nodes, edges), vdims=graph.vdims).opts(server_threshold=1)
    plot = served_plot(el, session_doc)
    np.testing.assert_array_equal(plot._service.aggregate(VIEW), reference(el, ds.count(), **VIEW))


@pytest.mark.parametrize("palette, expected", [(["red", "blue", "green"], ["red", "blue"]), (["red"], ["red", "red"])])
def test_category_palette_fits_the_data(palette, expected, session_doc):
    el = element("Path").opts(server_threshold=0, by="grouping", color_key=palette)
    assert served_plot(el, session_doc).handles["aggregate_renderer"].color_key == expected


def test_entropy_palette_independent_of_color_key(session_doc):
    opts = dict(server_threshold=0, by="grouping", shading="entropy", cmap="viridis")
    expected = served_plot(element("Path").opts(**opts), session_doc).handles["aggregate_renderer"]
    el = element("Path").opts(**opts, color_key={"b": "blue", "a": "red"})
    renderer = served_plot(el, session_doc).handles["aggregate_renderer"]
    assert renderer.color_key == ["red", "blue"]
    assert renderer.cmap == expected.cmap


@pytest.mark.parametrize(
    "summary, wire", [("entropy", "entropy_count"), ("predominance", "predominance"), ("color_sum", "color_sum")]
)
def test_glyph_summary_matches_category_counts(summary, wire, session_doc):
    import datashader_rs as rs

    el = hv.Segments([(0, i, 3, 0, i) for i in range(8)], vdims="g").opts(server_threshold=0, by="g")
    service = served_plot(el, session_doc)._service
    colors = [(i, 2 * i, 255 - i) for i in range(8)]
    req = dict(VIEW, agg="count_cat", column="g", id=13, summary=summary, color_key=colors)
    header, data = decode_aggregate(service.handle(req))
    assert (header["agg"], header["ncat"], header["id"]) == (wire, 8, 13)
    counts = service.aggregate(req)
    expected = rs.color_sum(counts, colors) if summary == "color_sum" else rs.summary(counts, summary)
    np.testing.assert_array_equal(data, expected)


def test_category_styles_and_server_options(session_doc):
    def preview(request):
        return None

    el = element("Path").opts(
        server_threshold=0,
        by="grouping",
        shading="entropy",
        alpha=0.5,
        spread=2,
        how="log",
        hybrid_options=dict(preview=preview, background=False, unlocked=None),
    )
    r = served_plot(el, session_doc).handles["aggregate_renderer"]
    assert (r.alpha, r.spread, r.how, r.shading) == (128, 2, "log", "entropy")
    assert r._preview_callback is preview and not r._aggregate_background and r._unlocked is None


def test_comm_pushes_frame_and_cleanup_stops_requests(pushed):
    calls, comm, doc = pushed
    el = element("Path").opts(server_threshold=0)
    plot = hv.renderer("bokeh").get_plot(el, doc=doc, comm=comm)
    doc.add_root(plot.state)
    r = plot.handles["aggregate_renderer"]
    assert r.static_aggregate is None
    request = dict(VIEW, id=1, agg=r.agg, values=r.values, category=r.category, categories=r.categories)
    r.set_from_json("aggregate_request", request, setter=comm.id)
    assert [event["attr"] for _, msg in calls for event in msg.content["events"]] == [
        "aggregate_timing",
        "aggregate_response",
    ]
    plot.cleanup()
    assert r._aggregate_callback is None


def test_live_plot_export_detaches_requests(session_doc, monkeypatch, dsh):
    monkeypatch.setattr(dsh, "_current_document", lambda: session_doc)
    plot = served_plot(element("Path").opts(server_threshold=0), session_doc)
    r = plot.handles["aggregate_renderer"]
    assert r._aggregate_callback is not None
    plot.document = Document()
    assert r._aggregate_callback is None
    assert decode_aggregate(r.static_aggregate)[1].any()
    plot.document = session_doc
    assert r._aggregate_callback is not None and r.static_aggregate is None


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("threshold", [0, 1])
def test_hover_on_map_updates(dynamic, threshold, session_doc):
    def segments(n):
        return hv.Segments([(1, 1, 2, 2)] * n).opts(server_threshold=threshold, tools=["hover"])

    if dynamic:
        frames = hv.DynamicMap(segments, kdims=[hv.Dimension("n", values=[1, 2])])
    else:
        frames = hv.HoloMap({n: segments(n) for n in [1, 2]})
    plot = served_plot(frames, session_doc)
    for i in [1, 2, 1]:
        plot.update((i,))
        (renderer,) = plot.state.renderers
        assert isinstance(renderer, DatashaderRenderer) == (i > threshold)
        targets = plot.handles["hover"].renderers
        if i > threshold:
            assert targets == "auto" or not targets
        else:
            assert targets == [renderer]


def test_labelled_overlay_drops_replaced_glyphs(session_doc):
    frames = hv.HoloMap({n: hv.Segments([(1, 1, 2, 2)] * n, label="edges").opts(server_threshold=1) for n in (1, 2)})
    plot = served_plot(frames * hv.Curve([1, 2], label="line"), session_doc)
    for n in (1, 2, 1, 2):
        plot.update((n,))
        items = plot.state.legend[0].items
        assert len(items) == 2
        for item in [*plot.handles["legend_items"], *items]:
            assert all(r in plot.state.renderers for r in item.renderers)


def test_graph_nodes_keep_hover(session_doc):
    frames = hv.HoloMap({n: element("Graph").opts(server_threshold=0, tools=["hover"]) for n in [1, 2]})
    plot = served_plot(frames, session_doc)
    plot.update((2,))
    assert plot.handles["hover"].renderers == [plot.state.select_one(GraphRenderer)]


APP = """
import sys
sys.path.insert(0, {tests!r})
import holoviews as hv
from bokeh.io import curdoc
from glyph_data import element
from datashader_bokeh.holoviews import register

hv.extension('bokeh')
register()
doc = curdoc()
kind = doc.session_context.request.arguments['kind'][0].decode()
if kind == 'multi_y':
    first = hv.Segments([(0, 0, 1, 1)])
    second = hv.Segments([(0, 100, 1, 200)], kdims=['x', 'y2', 'x1', 'y2_1']).opts(server_threshold=0)
    el = (first * second).opts(multi_y=True)
else:
    el = element(kind).opts(server_threshold=0, xlim=(0,4), ylim=(0,4), frame_width=360, frame_height=280,
                            cmap='viridis', dynspread=False, show_grid=False)
if kind == 'Graph':
    el = el.opts(node_alpha=0, node_size=0)
plot = hv.renderer('bokeh').instance(mode='server').get_plot(el, doc=doc)
doc.add_root(plot.state)
"""


@pytest.fixture(scope="module")
def glyph_url(tmp_path_factory):
    app = tmp_path_factory.mktemp("glyphs")
    (app / "main.py").write_text(APP.format(tests=str(Path(__file__).parent)))
    with bokeh_serve(app, probe="?kind=Path") as (url, _):
        yield url


@pytest.mark.parametrize("kind", KINDS)
def test_served_ranges(browser, glyph_url, kind):
    if kind == "Polygons":
        pytest.importorskip("spatialpandas")
    pg = open_raw(browser, f"{glyph_url}?kind={kind}")
    try:
        pg.wait_for_function(WAIT_SETTLED, arg=0)
        for i in range(2):
            if i:
                set_view(pg, VIEW["x_range"], VIEW["y_range"])
            frame, geo = grab_frame(pg)
            assert not pg.errors and geo["stats"]["responses"] >= i + 1
            grid = reference(
                element(kind), ds.count(), int(geo["width"]), int(geo["height"]), tuple(geo["xr"]), tuple(geo["yr"])
            )

            cmap = pg.evaluate("() => window.__ds().r.model.cmap")
            img = tf.shade(xr.DataArray(grid), cmap=cmap, how="eq_hist")
            same, _ = compare(frame, np.asarray(img.to_pil()), inked=True)
            assert same > 0.99
    finally:
        pg.close()


def test_multi_y_requests_the_layer_range(browser, glyph_url):
    pg = open_raw(browser, f"{glyph_url}?kind=multi_y")
    try:
        pg.wait_for_function(WAIT_SETTLED, arg=0)
        assert pg.evaluate("() => window.__ds().r.model.y_range_name") == "y2"
        n = pg.evaluate("() => window.__ds().r.stats.frames")
        pg.evaluate("() => window.__ds().view.frame.y_ranges.get('y2').setv({start: 120, end: 180})")
        pg.wait_for_function(WAIT_SETTLED, arg=n)
        assert pg.evaluate("() => window.__ds().r.model.aggregate_request.y_range") == [120, 180]
        assert pg.evaluate("() => window.__ds().r.aggregate.data.some(v => v > 0)")
    finally:
        pg.close()


def test_standalone_frame(browser, tmp_path):
    page = tmp_path / "glyph.html"
    hv.save(element("Segments").opts(server_threshold=0, dynspread=False), page, resources="inline")
    pg = open_page(browser, page.as_uri())
    try:
        assert pg.evaluate("() => window.__ds().r.model.aggregate_request == null")
        assert pg.evaluate("() => window.__ds().r.aggregate.data.some(v => v > 0)")
        assert not pg.errors
    finally:
        pg.close()
