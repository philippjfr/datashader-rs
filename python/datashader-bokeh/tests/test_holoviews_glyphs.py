"""Server-only glyphs: Bokeh never receives the paths, only the grids."""

from pathlib import Path

import datashader as ds
import datashader.transfer_functions as tf
import holoviews as hv
import numpy as np
import pytest
import xarray as xr
from bokeh.models import GraphRenderer
from glyph_data import KINDS, element
from holoviews.operation.datashader import rasterize

from datashader_bokeh import DatashaderRenderer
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


def test_explicit_graph_edgepaths(session_doc):
    graph = element("Graph")
    edges = [np.array([[0, 0], [1, 1], [1, i]]) for i in (2, 3, 4)]
    el = hv.Graph((graph.data, graph.nodes, edges), vdims=graph.vdims).opts(server_threshold=1)
    plot = served_plot(el, session_doc)
    np.testing.assert_array_equal(plot._service.aggregate(VIEW), reference(el, ds.count(), **VIEW))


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


def test_dynamic_threshold_crossing(session_doc):
    frames = hv.HoloMap({n: hv.Segments([(1, 1, 2, 2)] * n).opts(server_threshold=1) for n in [1, 2]})
    plot = served_plot(frames, session_doc)
    for i in [1, 2, 1]:
        plot.update((i,))
        (renderer,) = plot.state.renderers
        assert isinstance(renderer, DatashaderRenderer) == (i == 2)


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
