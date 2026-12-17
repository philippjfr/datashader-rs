import numpy as np
import pytest
from bokeh.plotting import figure

from datashader_bokeh import DatashaderRenderer, add_histogram
from datashader_bokeh.wire import decode_aggregate
from helpers import FRAME_JS, bokeh_serve, grab_frame
from test_hover import hover
from test_server_aggregation import open_raw


def test_holoviews_threshold():
    hv = pytest.importorskip("holoviews")
    hv.extension("bokeh")
    from datashader_bokeh.holoviews import histogram

    ds = hv.Dataset({"x": np.arange(10.0)}, kdims=["x"])
    assert isinstance(histogram(ds, "x", datashade_threshold=10), hv.Histogram)
    h = histogram(ds, "x", datashade_threshold=9).opts(bin_px=7, logy=True)
    (r,) = hv.render(h).renderers
    assert isinstance(r, DatashaderRenderer) and r.histogram and r.bin_px == 7
    np.testing.assert_array_equal(r.source.data["x"], np.arange(10.0))


def test_parquet_histogram(tmp_path):
    rs = pytest.importorskip("datashader_rs")
    hv = pytest.importorskip("holoviews")
    hv.extension("bokeh")
    from datashader_bokeh.holoviews import histogram

    path = tmp_path / "sample.parquet"
    x = np.arange(6, dtype="float32")
    rs.write_parquet(path, x, x, {"w": x * 2})
    h = histogram(source=rs.read_parquet(path), dimension="x", weights="w", agg="mean", bins=2)
    p = hv.render(h)
    (r,) = p.renderers
    assert not r.source.data and r.aggregation == "server"
    assert (p.x_range.start, p.x_range.end) == (0, 5)
    r._answer(dict(id=0, width=2, height=1, x_range=[0, 4], y_range=[0, 1], agg="mean", values="w"))
    _, result = decode_aggregate(r.aggregate_response)
    np.testing.assert_array_equal(result, [[2, 3], [2, 18]])


def test_missing_categories_and_weights():
    data = dict(x=[0.0, 0.5, 0.5, 1.0], c=["a", None, "b", "b"], w=[1.0, 2.0, np.nan, 3.0])
    r = add_histogram(figure(), data, "x", category="c", weights="w")
    assert r.categories == ["a", "b"]
    np.testing.assert_array_equal(r.source.data["c"], [0, -1, 1, 1])


def test_empty_and_constant():
    for x, bounds in [([], (0, 1)), ([np.nan], (0, 1)), ([1], (0.5, 1.5))]:
        p = figure()
        add_histogram(p, {"x": x}, "x")
        assert (p.x_range.start, p.x_range.end) == bounds


@pytest.mark.parametrize("server", [False, pytest.param(True, marks=pytest.mark.datashader_rs)])
def test_zoomable_histogram(browser, tmp_path, server):
    app = tmp_path / "histogram"
    app.mkdir()
    (app / "main.py").write_text(f"""
from bokeh.plotting import figure, curdoc
from datashader_bokeh import add_histogram
p = figure(width=500, height=300, x_range=(0, 4))
add_histogram(p, dict(x=[0., .5, 1., 2., 4.], c=['a','a','b','a','b']), 'x', category='c',
              color_key=['#ff0000', '#0000ff'], server_threshold={0 if server else None}, bins=2, log=True, normalize=True, backend='wasm')
curdoc().add_root(p)
""")
    with bokeh_serve(app) as (url, _):
        page = open_raw(browser, url)
        try:
            page.wait_for_function("() => __ds().r.stats.drawn > 0", timeout=10000)
            image, frame = grab_frame(page)
            np.testing.assert_array_equal(image[-30, 50, :3], [255, 0, 0])
            np.testing.assert_array_equal(image[25, 50, :3], [0, 0, 255])
            assert frame["active_backend"] == ("server" if server else "wasm")
            assert frame["yr"] == pytest.approx([0.05, 0.315])
            if server:
                assert page.evaluate("() => Object.keys(__ds().r.model.source.data)") == []
            assert hover(page, 50, 30)["rows"] == [["x", "[0, 2)"], ["count", "3"], ["a", "2"], ["b", "1"]]
            page.evaluate("() => __ds().view.frame.x_range.end = 2")
            page.wait_for_function(
                "() => __ds().r.bars.xr[1] == 2 && __ds().r.stats.drawn == __ds().r.stats.frames && __ds().r.has_finished()",
                timeout=10000,
            )
            assert page.evaluate("() => [...__ds().r.bars.data]") == [2, 0, 1, 1]
            assert page.evaluate(FRAME_JS)["yr"] == pytest.approx([0.125, 0.525])
            assert not page.errors
        finally:
            page.close()
