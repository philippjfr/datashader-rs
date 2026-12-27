import numpy as np
import pytest
from bokeh.embed import file_html
from bokeh.plotting import figure
from bokeh.resources import INLINE

from datashader_bokeh import add_histogram
from helpers import FRAME_JS, WAIT_FRAME, bokeh_serve, grab_frame, open_page
from test_hover import hover
from test_server_aggregation import open_raw


def test_histograms_share_a_stable_y_range(browser, server, pages_dir):
    p = figure(x_range=(0, 2))
    add_histogram(p, dict(x=[0.0, 1.0, 2.0]), "x", bins=2, backend="wasm")
    add_histogram(p, dict(x=[0.0] * 5), "x", bins=2, backend="wasm")
    (pages_dir / "overlay.html").write_text(file_html(p, INLINE))
    page = open_page(browser, f"{server}/overlay.html")
    try:
        page.wait_for_function("() => __ds().view.frame.y_range.end === 5.25")
        changes = page.evaluate("""async () => {
            const y = __ds().view.frame.y_range
            let changes = 0
            y.change.connect(() => changes++)
            for (let i = 0; i < 12; i++) await new Promise(requestAnimationFrame)
            return changes
        }""")
        assert changes == 0
        page.evaluate("() => __ds().view.model.renderers[1].visible = false")
        page.wait_for_function("() => __ds().view.frame.y_range.end === 2.1")
        assert not page.errors
    finally:
        page.close()


def test_ylim_and_other_layers_set_the_y_range(browser, server, pages_dir):
    fixed = figure(x_range=(0, 2))
    add_histogram(fixed, dict(x=[0.0, 1.0, 2.0]), "x", bins=2, backend="wasm", ylim=(0, 50))
    (pages_dir / "ylim.html").write_text(file_html(fixed, INLINE))
    overlay = figure(x_range=(0, 2))
    overlay.line([0, 2], [0, 1000])
    add_histogram(overlay, dict(x=[0.0, 1.0, 2.0]), "x", bins=2, backend="wasm", ylim=(None, None))
    (pages_dir / "curve.html").write_text(file_html(overlay, INLINE))
    for name, expected in (("ylim", [0, 50]), ("curve", [0, 1050])):
        page = open_page(browser, f"{server}/{name}.html")
        try:
            page.wait_for_function(WAIT_FRAME, arg=1)
            page.wait_for_function(f"() => __ds().view.frame.y_range.end === {expected[1]}")
            assert page.evaluate(FRAME_JS)["yr"] == pytest.approx(expected)
            assert not page.errors
        finally:
            page.close()


def test_data_update_keeps_the_bars_until_new_ones_arrive(browser, server, pages_dir):
    p = figure(x_range=(0, 4))
    add_histogram(p, dict(x=[0.0, 1.0, 4.0]), "x", bins=2, backend="wasm")
    (pages_dir / "update.html").write_text(file_html(p, INLINE))
    page = open_page(browser, f"{server}/update.html")
    try:
        page.wait_for_function(WAIT_FRAME, arg=1)
        kept = page.evaluate("""() => {
            const {r} = __ds()
            r.model.source.data = {x: [0, 0, 1, 4]}
            return r.bars != null && r.bars.data.length
        }""")
        assert kept == 2
        page.wait_for_function("() => [...__ds().r.bars.data].join() == '3,1'")
        assert not page.errors
    finally:
        page.close()


@pytest.mark.parametrize("server_mode", [False, pytest.param(True, marks=pytest.mark.datashader_rs)])
def test_integer_columns_have_no_empty_interior_bins(browser, tmp_path, server_mode):
    app = tmp_path / "integers"
    app.mkdir()
    (app / "main.py").write_text(f"""
import numpy as np
from bokeh.plotting import figure, curdoc
from datashader_bokeh import add_histogram
p = figure(width=500, height=300)
add_histogram(p, dict(x=np.repeat(np.arange(100), 50)), 'x', server_threshold={0 if server_mode else None}, backend='wasm')
curdoc().add_root(p)
""")
    with bokeh_serve(app) as (url, _):
        page = open_raw(browser, url)
        try:
            page.wait_for_function("() => __ds().r.stats.drawn > 0", timeout=10000)
            bars = page.evaluate("() => ({xr: __ds().r.bars.xr, data: [...__ds().r.bars.data]})")
            assert bars["xr"] == [-0.5, 99.5]
            assert bars["data"] == [50] * 100
            page.evaluate("() => __ds().view.frame.x_range.setv({start: 9.2, end: 40.9})")
            page.wait_for_function(
                "() => __ds().r.bars.xr[0] == 8.5 && __ds().r.stats.drawn == __ds().r.stats.frames && __ds().r.has_finished()",
                timeout=10000,
            )
            bars = page.evaluate("() => ({xr: __ds().r.bars.xr, data: [...__ds().r.bars.data]})")
            width = (bars["xr"][1] - bars["xr"][0]) / len(bars["data"])
            assert width == round(width) and bars["xr"][0] % 1 == 0.5
            assert all(count % 50 == 0 and count > 0 for count in bars["data"])
            assert not page.errors
        finally:
            page.close()


@pytest.mark.gpu
def test_histogram_gpu_buffers_and_recovery(browser, gpu_adapter, server, pages_dir):
    if gpu_adapter is None:
        pytest.skip("no WebGPU adapter")
    p = figure(x_range=(0, 4))
    add_histogram(p, dict(x=[0.0, 1.0, 2.0, 4.0], c=[0, 1, 0, 1]), "x", category="c", bins=2, visible=False)
    (pages_dir / "hist_gpu.html").write_text(file_html(p, INLINE))
    page = open_raw(browser, f"{server}/hist_gpu.html")
    try:
        page.evaluate("() => { window.hist = __ds().r }")
        stats = "async () => (await hist._gpu_stats()).liveBuffers"
        baseline = page.evaluate(stats)
        page.evaluate("() => hist.model.visible = true")
        page.wait_for_function(WAIT_FRAME, arg=1)
        frame = page.evaluate(FRAME_JS)
        assert frame["active_backend"] == "webgpu"
        assert frame["yr"] == pytest.approx([0, 2.1])
        assert page.evaluate("() => [...hist.bars.data]") == [1, 1, 1, 1]
        assert page.evaluate(stats) == baseline + 2
        page.evaluate("() => hist.model.source.data = {x: [0, 0, 1, 4], c: [1, 1, 0, 0]}")
        page.wait_for_function(WAIT_FRAME, arg=2)
        assert page.evaluate(FRAME_JS)["yr"] == pytest.approx([0, 3.15])
        assert page.evaluate("() => [...hist.bars.data]") == [1, 2, 1, 0]
        assert page.evaluate(stats) == baseline + 2
        assert page.evaluate("() => hist._force_device_loss()")
        page.wait_for_function(WAIT_FRAME, arg=3)
        frame = page.evaluate(FRAME_JS)
        assert frame["active_backend"] == "webgpu"
        assert frame["stats"]["device_losses"] == 1 and frame["stats"]["uploads"] == 3
        assert page.evaluate("() => [...hist.bars.data]") == [1, 2, 1, 0]
        assert page.evaluate(stats) == baseline + 2
        page.evaluate("() => { __ds().view.remove() }")
        assert page.evaluate(stats) == baseline
        assert not page.errors
    finally:
        page.close()


@pytest.mark.datashader_rs
def test_weighted_category_server_histogram(browser, tmp_path):
    app = tmp_path / "weighted"
    app.mkdir()
    (app / "main.py").write_text("""
from bokeh.plotting import figure, curdoc
from datashader_bokeh import add_histogram
p = figure(width=500, height=300, x_range=(0, 4))
add_histogram(p, dict(x=[0., .5, 1., 2., 4.], c=['a','a','b','a','b'], w=[1., 3., 6., 1., 2.]),
              'x', category='c', weights='w', agg='mean', server_threshold=0, bins=2,
              color_key=['#ff0000', '#0000ff'])
curdoc().add_root(p)
""")
    with bokeh_serve(app) as (url, _):
        page = open_page(browser, url)
        try:
            image, frame = grab_frame(page)
            assert frame["active_backend"] == "server"
            assert frame["yr"] == pytest.approx([0, 8.4])
            assert page.evaluate("() => [...__ds().r.bars.data]") == [2, 1, 1, 1, 4, 6, 1, 2]
            # The first stack changes from red to blue at 2, the mean of 1 and 3.
            height = len(image)
            np.testing.assert_array_equal(image[-round(height * 1.9 / 8.4), 50, :3], [255, 0, 0])
            np.testing.assert_array_equal(image[-round(height * 2.1 / 8.4), 50, :3], [0, 0, 255])
            assert hover(page, 50, 30)["rows"] == [["x", "[0, 2)"], ["count", "3"], ["a", "2"], ["b", "1"]]
            assert not page.errors
        finally:
            page.close()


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


def test_histogram_derives_ncat_when_categories_is_none(browser, server, pages_dir):
    from bokeh.models import ColumnDataSource

    from datashader_bokeh import DatashaderHoverTool, DatashaderRenderer

    p = figure(width=360, height=240, x_range=(0, 3), y_range=(0, 5))
    r = DatashaderRenderer(
        histogram=True,
        x="v",
        y="v",
        category="c",
        color_key={"a": "#ff0000", "b": "#0000ff"},
        source=ColumnDataSource({"v": [0.5, 1.5, 2.5], "c": [0, 1, 1]}),
        bins=3,
        backend="cpu",
    )
    p.renderers.append(r)
    p.add_tools(DatashaderHoverTool(renderers=[r]))
    assert r.categories is None
    (pages_dir / "hist_derived_ncat.html").write_text(file_html(p, INLINE))
    page = open_page(browser, f"{server}/hist_derived_ncat.html")
    try:
        page.wait_for_function(WAIT_FRAME, arg=1)
        out = page.evaluate("() => ({ncat: __ds().r.bars.ncat, data: [...__ds().r.bars.data]})")
        assert out == {"ncat": 2, "data": [1, 0, 0, 1, 0, 1]}
        # Derived string labels (in reversed input order) keep sorted names for colours and hover.
        n = page.evaluate("() => __ds().r.stats.frames")
        page.evaluate(
            """() => {
               const {r} = __ds()
               r.model.source.data = {v: [0.5, 1.5, 2.5], c: ["b", "a", "b"]}
            }"""
        )
        page.wait_for_function(WAIT_FRAME, arg=n + 1)
        page.wait_for_function("() => __ds().r.stats.drawn === __ds().r.stats.frames")
        out2 = page.evaluate(
            "() => ({ncat: __ds().r.bars.ncat, names: __ds().r.bars.names, data: [...__ds().r.bars.data]})"
        )
        assert out2 == {"ncat": 2, "names": ["a", "b"], "data": [0, 1, 1, 0, 0, 1]}
        image, _ = grab_frame(page)
        w = image.shape[1]
        mid_y = image.shape[0] - 20
        # Bin 0 ("b") is blue, bin 1 ("a") is red, bin 2 ("b") is blue (not fallback default blue for both).
        np.testing.assert_array_equal(image[mid_y, w // 6, :3], [0, 0, 255])
        np.testing.assert_array_equal(image[mid_y, w // 2, :3], [255, 0, 0])
        np.testing.assert_array_equal(image[mid_y, (5 * w) // 6, :3], [0, 0, 255])
        assert hover(page, w // 6, mid_y)["rows"] == [["v", "[0, 1)"], ["count", "1"], ["a", "0"], ["b", "1"]]
        assert hover(page, w // 2, mid_y)["rows"] == [["v", "[1, 2)"], ["count", "1"], ["a", "1"], ["b", "0"]]
        assert not page.errors
    finally:
        page.close()


def test_bokeh_adapter_skips_wide_out_of_range_category_codes(browser, server, pages_dir):
    from bokeh.models import ColumnDataSource

    from datashader_bokeh import DatashaderRenderer

    p_hist = figure(width=240, height=180, x_range=(0, 1), y_range=(0, 5))
    r_hist = DatashaderRenderer(
        histogram=True,
        x="v",
        y="v",
        category="c",
        source=ColumnDataSource({"v": [0.5, 0.5], "c": [0, 1]}),
        bins=1,
        backend="cpu",
    )
    p_hist.renderers.append(r_hist)
    (pages_dir / "hist_wide_codes.html").write_text(file_html(p_hist, INLINE))

    p_2d = figure(width=20, height=20, x_range=(0, 1), y_range=(0, 1))
    r_2d = DatashaderRenderer(
        x="x",
        y="y",
        agg="count_cat",
        category="c",
        color_baseline=1,
        source=ColumnDataSource({"x": [0.5, 0.5], "y": [0.5, 0.5], "c": [0, 1]}),
        backend="cpu",
    )
    p_2d.renderers.append(r_2d)
    (pages_dir / "agg_wide_codes.html").write_text(file_html(p_2d, INLINE))

    for kind, html in (("hist", "hist_wide_codes.html"), ("2d", "agg_wide_codes.html")):
        page = open_page(browser, f"{server}/{html}")
        try:
            page.wait_for_function(WAIT_FRAME, arg=1)
            for names in (["a", "b"], None):
                for expr in (
                    "Float64Array.of(4294967296, 1)",
                    "Float64Array.of(-4294967295, 1)",
                    "BigInt64Array.of(4294967296n, 1n)",
                    "Uint32Array.of(0x80000000, 1)",
                    "[1.5, 1]",
                    "[NaN, 1]",
                ):
                    n = page.evaluate("() => __ds().r.stats.frames")
                    if kind == "hist":
                        page.evaluate(
                            f"""(names) => {{
                                const {{r}} = __ds()
                                r.model.categories = names
                                r.model.source.data = {{v: Float64Array.of(0.5, 0.5), c: {expr}}}
                            }}""",
                            names,
                        )
                        page.wait_for_function(WAIT_FRAME, arg=n + 1)
                        out = page.evaluate("() => ({ncat: __ds().r.bars.ncat, data: [...__ds().r.bars.data]})")
                        assert out == {"ncat": 2, "data": [0, 1]}, (kind, names, expr, out)
                    else:
                        page.evaluate(
                            f"""(names) => {{
                                const {{r}} = __ds()
                                r.model.categories = names
                                r.model.source.data = {{x: Float64Array.of(0.5, 0.5), y: Float64Array.of(0.5, 0.5), c: {expr}}}
                            }}""",
                            names,
                        )
                        page.wait_for_function(WAIT_FRAME, arg=n + 1)
                        out = page.evaluate(
                            """() => {
                                const agg = __ds().r.aggregate
                                const sums = new Array(agg.ncat).fill(0)
                                for (let i = 0; i < agg.data.length; i++) sums[i % agg.ncat] += agg.data[i]
                                return {ncat: agg.ncat, sums}
                            }"""
                        )
                        assert out == {"ncat": 2, "sums": [0, 1]}, (kind, names, expr, out)
            assert not page.errors
        finally:
            page.close()


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (np.array([2, np.nan, 3], dtype=object), (2.0, 3.0)),
        ([2, None, 3], (2.0, 3.0)),
        (["2", "3"], (2.0, 3.0)),
        (np.array([2.0, np.inf, 3.0], dtype=np.float64), (2.0, 3.0)),
        (np.array([2.0, np.inf, 2.0], dtype=np.float64), (1.5, 2.5)),
        (np.array([], dtype=np.int64), (0.0, 1.0)),
        (np.array([np.nan, np.nan], dtype=np.float64), (0.0, 1.0)),
    ],
)
def test_add_histogram_bounds_preserve_float64_reduction(values, expected):
    p = figure()
    r = add_histogram(p, {"x": values}, "x", server_threshold=None)
    assert (p.x_range.start, p.x_range.end) == expected
    assert r.data_bounds[:2] == expected
