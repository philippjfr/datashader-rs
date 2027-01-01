"""Unit and Playwright tests for DatashaderCurvePlot and DatashaderCurve."""

import gc
import re
import sys
import textwrap
import threading
import time
import types
import weakref

import numpy as np
import pandas as pd
import pytest
from bokeh.models import DataRange1d, Range1d
from bokeh.plotting import figure

hv = pytest.importorskip("holoviews")

import datashader_bokeh.curve as curve_mod  # noqa: E402
from datashader_bokeh import DatashaderCurve  # noqa: E402
from datashader_bokeh.curve import (  # noqa: E402
    CurveDataSource,
    ParquetCurveSource,
    _check_request,
    _convert_x_range,
    add_curve,
)
from helpers import bokeh_serve, in_session  # noqa: E402
from test_server_aggregation import open_raw  # noqa: E402

pytestmark = pytest.mark.usefixtures("registered")
needs_rs = pytest.mark.datashader_rs


def served_plot(obj, doc):
    return hv.renderer("bokeh").instance(mode="server").get_plot(obj, doc=doc)


def curve_controllers(plot):
    return [r for r in plot.state.renderers if isinstance(r, DatashaderCurve)]


def test_below_threshold_is_a_normal_curve(session_doc):
    x = np.linspace(0, 10, 500)
    y = np.sin(x)
    curve = hv.Curve((x, y), "x", "y").opts(downsample_threshold=1000)
    plot = served_plot(curve, session_doc)
    assert curve_controllers(plot) == []
    assert len(plot.handles["source"].data["x"]) == 500

    # downsample_threshold=None disables server downsampling regardless of row count.
    curve_off = hv.Curve((x, y), "x", "y").opts(downsample_threshold=None)
    plot_off = served_plot(curve_off, session_doc)
    assert curve_controllers(plot_off) == []
    assert len(plot_off.handles["source"].data["x"]) == 500


@needs_rs
def test_above_threshold_downsamples_and_tracks_extra_columns(session_doc):
    n = 20_000
    x = np.linspace(0.0, 100.0, n)
    y = np.sin(x * 2.0) + 0.3 * np.cos(x * 17.0)
    df = pd.DataFrame({"x": x, "y": y, "row_id": np.arange(n, dtype=np.int64)})
    curve = hv.Curve(df, "x", ["y", "row_id"]).opts(
        downsample_threshold=1000,
        algorithm="lttb",
        n_out=200,
    )
    plot = served_plot(curve, session_doc)
    (ctrl,) = curve_controllers(plot)
    src = plot.handles["source"]
    assert len(src.data["x"]) == 200
    assert src.data["x"][0] == pytest.approx(0.0)
    assert src.data["x"][-1] == pytest.approx(100.0)
    # Extra column follows the selected row indices.
    rows = src.data["row_id"].astype(np.int64)
    np.testing.assert_array_equal(src.data["y"], y[rows])

    # Synchronous response via _answer on a zoomed-in x range includes boundary neighbors.
    ctrl._downsample_background = False
    for alg in ("lttb", "minmax", "m4", "minmax-lttb"):
        ctrl._answer(
            dict(
                id=1 if alg == "lttb" else 2,
                generation=ctrl.generation,
                x_range=[20.0, 25.0],
                n_out=100,
                algorithm=alg,
                minmax_ratio=4,
            )
        )
        resp = ctrl.downsample_response
        assert resp is not None
        xs = resp["data"]["x"]
        ys = resp["data"]["y"]
        rids = resp["data"]["row_id"].astype(np.int64)
        assert 0 < len(xs) <= 100
        assert xs[0] <= 20.0 and xs[-1] >= 25.0
        np.testing.assert_array_equal(ys, y[rids])


@needs_rs
@pytest.mark.parametrize("layers", [1, 16])
def test_dense_curve_switch_and_rasterize(layers, session_doc):
    import datashader as ds

    from datashader_bokeh.wire import decode_aggregate
    from test_holoviews_glyphs import reference

    x = np.arange(16384 // layers, dtype=float)
    curves = {}
    for i in range(layers):
        y = np.sin(x / 8 + i)
        y[25:28] = np.nan
        curves[i] = hv.Curve((x, y)).opts(downsample_threshold=12000, n_out=40)
    el = hv.NdOverlay(curves) if layers > 1 else curves[0]
    plot = served_plot(el, session_doc)
    (ctrl,) = curve_controllers(plot)
    ctrl._downsample_background = False
    assert ctrl.aggregate_renderer.aggregation == "server"
    assert len(ctrl.extra_sources) == layers - 1
    dense = False
    for i, (per_pixel, expected) in enumerate(
        [(127, False), (128, True), (100, True), (64, True), (63, False), (100, False)]
    ):
        view = dict(width=64, height=39, x_range=(0, 64 * per_pixel // layers - 0.5), y_range=(-0.7, 0.9))
        if i == 1:
            # The rule counts CSS pixels, so a device-pixel grid at dpr 2 does not move the switch.
            ctrl._answer(dict(view, width=128, height=78, extent_px=64, id=100, dense=False, n_out=40))
            assert isinstance(ctrl.downsample_response["data"], bytes)
        ctrl._answer(dict(view, id=i, dense=dense, n_out=40))
        data = ctrl.downsample_response["data"]
        dense = isinstance(data, bytes)
        assert dense == expected
        if dense:
            header, grid = decode_aggregate(data)
            assert header["id"] == i
            np.testing.assert_array_equal(grid, reference(el, ds.count(), **view))
        else:
            lines = data if layers > 1 else [data]
            assert len(lines) == layers
            for j, line in enumerate(lines):
                assert len(line["x"]) == 40
                np.testing.assert_array_equal(line["y"], curves[j].dimension_values(1)[line["x"].astype(int)])


@needs_rs
@pytest.mark.parametrize("layers", [1, 8])
def test_dense_curve_static_initial_view(layers, caplog):
    from datashader_bokeh import DatashaderRenderer
    from datashader_bokeh.wire import decode_aggregate

    x = np.arange(20000 // layers, dtype=float)
    curves = {i: hv.Curve((x, np.sin(x / 10 + i))).opts(downsample_threshold=10000) for i in range(layers)}
    obj = hv.NdOverlay(curves) if layers > 1 else curves[0]
    plot = hv.renderer("bokeh").get_plot(obj.opts(frame_width=100, frame_height=60, xlim=(10, x[-1]), ylim=(-1, 1)))
    plot.document = plot.document
    assert not curve_controllers(plot)
    (renderer,) = plot.state.select(DatashaderRenderer)
    header, data = decode_aggregate(renderer.static_aggregate)
    assert tuple(header["x_range"]) == (10, x[-1])
    assert data.shape == (60, 100) and data.any()
    assert caplog.text.count("zooming will not re-aggregate") == 1


@needs_rs
def test_dense_curve_invert_axes_and_opt_outs(session_doc):
    import datashader as ds

    from datashader_bokeh.wire import decode_aggregate
    from test_holoviews_glyphs import reference

    x = np.arange(12000, dtype=float)
    y = np.sin(x / 8)
    curve = hv.Curve((x, y)).opts(downsample_threshold=1000, invert_axes=True, n_out=40)
    plot = served_plot(curve, session_doc)
    (ctrl,) = curve_controllers(plot)
    ctrl._downsample_background = False
    assert ctrl.aggregate_renderer.x == "y" and ctrl.aggregate_renderer.y == "x"
    view = dict(width=39, height=64, x_range=(0.0, 9000.0), y_range=(-0.8, 0.8))
    ctrl._answer(dict(view, id=1, dense=False, n_out=40))
    header, grid = decode_aggregate(ctrl.downsample_response["data"])
    assert (header["x_range"], header["y_range"]) == ([-0.8, 0.8], [0.0, 9000.0])
    expected = reference(hv.Curve((y, x)), ds.count(), width=39, height=64, x_range=(-0.8, 0.8), y_range=(0.0, 9000.0))
    np.testing.assert_array_equal(grid, expected)

    # Non-linear axes, stepped interpolation and rasterize_threshold=None keep LTTB only.
    for opts in [dict(rasterize_threshold=None), dict(logx=True), dict(logy=True), dict(interpolation="steps-post")]:
        c = hv.Curve((x + 1.0, y + 2.0)).opts(downsample_threshold=1000, **opts)
        (c_ctrl,) = curve_controllers(served_plot(c, session_doc))
        assert c_ctrl.aggregate_renderer is None


@needs_rs
def test_dense_curve_stream_update_keeps_aggregate_renderer(session_doc, monkeypatch):
    from panel.io.state import state

    # Refresh on the event instead of on the next server tick.
    monkeypatch.setattr(state, "_unblocked", lambda doc: True)
    x = np.arange(40_000, dtype=float)
    pipe = hv.streams.Pipe(data=(x, np.sin(x / 8)))
    opts = dict(downsample_threshold=1000, n_out=40, frame_width=100, frame_height=60)
    dmap = hv.DynamicMap(lambda data: hv.Curve(data).opts(**opts), streams=[pipe])
    plot = served_plot(dmap, session_doc)
    (ctrl,) = curve_controllers(plot)
    ctrl._downsample_background = False
    renderer = ctrl.aggregate_renderer
    src = plot.handles["source"]
    view = dict(width=100, height=60, y_range=(-1.0, 1.0), n_out=40)

    def update(y):
        generation = ctrl.generation
        pipe.event(data=(x, y))
        np.testing.assert_array_equal(plot.current_frame.dimension_values(1), y)
        assert plot.handles["aggregate_renderer"] is renderer and renderer in plot.state.renderers
        assert curve_controllers(plot) == [ctrl] and ctrl.aggregate_renderer is renderer
        assert ctrl.generation > generation

    # The browser shows the aggregate (400 samples/px): an update must not send lines.
    ctrl._answer(dict(view, id=1, dense=False, x_range=(0.0, 40_000.0)))
    assert isinstance(ctrl.downsample_response["data"], bytes)
    update(np.cos(x / 8))
    assert len(src.data["x"]) == 0

    # In the hysteresis band (100 samples/px) the lines stay lines across an update.
    ctrl._answer(dict(view, id=2, dense=True, x_range=(0.0, 5_000.0)))
    assert not isinstance(ctrl.downsample_response["data"], bytes)
    ctrl._answer(dict(view, id=3, dense=False, x_range=(0.0, 10_000.0)))
    assert not isinstance(ctrl.downsample_response["data"], bytes)
    update(np.sin(x / 8))
    assert len(src.data["x"]) == 40


@needs_rs
def test_overlay_layers_are_not_rasterized_per_curve(session_doc):
    x = np.arange(20_000, dtype=float)
    opts = dict(downsample_threshold=1000)
    a = hv.Curve((x, np.sin(x / 8)), label="a").opts(color="red", **opts)
    b = hv.Curve((x, np.cos(x / 8)), label="b").opts(color="blue", **opts)
    nd = hv.NdOverlay({i: hv.Curve((x, np.sin(x / 8 + i))).opts(**opts) for i in range(4)})
    for obj in [a * b, hv.HoloMap({0: nd, 1: nd.map(lambda c: c.clone(), hv.Curve)})]:
        plot = served_plot(obj, session_doc)
        ctrls = curve_controllers(plot)
        assert len(ctrls) == len(plot.subplots)
        assert all(c.aggregate_renderer is None for c in ctrls)
        assert not any(type(r).__name__ == "DatashaderRenderer" for r in plot.state.renderers)


@needs_rs
@pytest.mark.parametrize("layers", [1, 16])
def test_browser_dense_curve_switches_across_threshold(browser, tmp_path, layers):
    import datashader as ds
    import datashader.transfer_functions as tf
    import xarray as xr

    from helpers import compare, grab_frame
    from test_holoviews_glyphs import reference

    n_per = 64_000 // layers
    x = np.linspace(0.0, 1000.0, n_per)
    curves = {i: hv.Curve((x, np.sin(x * 0.08 + i * 0.35) + 0.3 * np.cos(x * 1.7 + i))) for i in range(layers)}
    ref_el = hv.NdOverlay(curves) if layers > 1 else curves[0]

    app = tmp_path / f"dense_curve_{layers}"
    app.mkdir()
    (app / "main.py").write_text(
        textwrap.dedent(f"""
        import holoviews as hv
        import numpy as np
        from bokeh.models import Div
        from bokeh.plotting import curdoc
        import datashader_bokeh.holoviews as dsh

        hv.extension("bokeh")
        dsh.register()

        layers = {layers}
        n_per = {n_per}
        x = np.linspace(0.0, 1000.0, n_per)
        opts = dict(
            downsample_threshold=5000,
            rasterize_threshold=64,
            n_out=120,
            cmap="viridis",
            how="eq_hist",
        )
        def y(i):
            return np.sin(x * 0.08 + i * 0.35) + 0.3 * np.cos(x * 1.7 + i)

        if layers > 1:
            obj = hv.NdOverlay({{i: hv.Curve((x, y(i))).opts(**opts) for i in range(layers)}})
        else:
            # A stream update while dense must keep the aggregate on screen.
            pipe = hv.streams.Pipe(data=(x, y(0)))
            obj = hv.DynamicMap(lambda data: hv.Curve(data).opts(**opts), streams=[pipe])
            trigger = Div(name="trigger", text="")
            trigger.on_change("text", lambda attr, old, new: pipe.send((x.copy(), y(0))))
        obj = obj.opts(frame_width=320, frame_height=200, xlim=(0.0, 1000.0), ylim=(-1.5, 1.5), show_grid=False)
        plot = hv.renderer("bokeh").instance(mode="server").get_plot(obj, doc=curdoc()).state
        curdoc().add_root(plot)
        if layers == 1:
            curdoc().add_root(trigger)
        """)
    )

    state_js = """() => {
        const pv = Object.values(window.Bokeh.index.roots)[0]
        const views = Array.from(pv.renderer_views.values())
        const rv = views.find(v => v.model.type.endsWith('DatashaderRenderer'))
        const cv = views.find(v => v.model.type.endsWith('DatashaderCurve'))
        const sources = [cv.model.source, ...cv.model.extra_sources]
        return {
            visible: rv.model.visible,
            pending: rv.model.pending_curve != null,
            busy: rv.busy,
            frames: rv.stats.frames,
            drawn: rv.stats.drawn,
            responses: cv.stats.responses,
            lengths: sources.map(s => s.data.x.length),
            xr: [pv.frame.x_range.start, pv.frame.x_range.end],
            yr: [pv.frame.y_range.start, pv.frame.y_range.end],
        }
    }"""

    def assert_dense_frame_matches(page):
        frame, geo = grab_frame(page)
        grid = reference(ref_el, ds.count(), int(geo["width"]), int(geo["height"]), tuple(geo["xr"]), tuple(geo["yr"]))
        cmap = page.evaluate("() => window.__ds().r.model.cmap")
        img = tf.shade(xr.DataArray(grid), cmap=cmap, how="eq_hist")
        same, _ = compare(frame, np.asarray(img.to_pil()), inked=True)
        assert same > 0.99

    with bokeh_serve(app, command="panel") as (url, _):
        page = open_raw(browser, url)
        try:
            # Initial view [0, 1000]: 64,000 / 320 = 200 samples/px >= 64 -> dense aggregate.
            page.wait_for_function(
                f"""() => {{
                    const s = ({state_js})()
                    return s.visible && !s.pending && !s.busy && s.frames >= 1 && s.drawn === s.frames && s.lengths.every(n => n === 0)
                }}""",
                timeout=15000,
            )
            assert_dense_frame_matches(page)

            # Track every visible transition across the zoom-in and zoom-out sequence.
            page.evaluate("""() => {
                const pv = Object.values(window.Bokeh.index.roots)[0]
                const rv = Array.from(pv.renderer_views.values()).find(v => v.model.type.endsWith('DatashaderRenderer'))
                window.__modes = []
                rv.model.properties.visible.change.connect(() => {
                    window.__modes.push(rv.model.visible ? 'dense' : 'line')
                })
            }""")

            # Zoom in to hysteresis band [250, 500]: 16,000 / 320 = 50 samples/px (in [32, 64)) -> stays dense.
            prev = page.evaluate(state_js)
            page.evaluate(
                "() => Object.values(window.Bokeh.index.roots)[0].model.x_range.setv({start: 250.0, end: 500.0})"
            )
            page.wait_for_function(
                f"""(n) => {{
                    const s = ({state_js})()
                    return s.responses > n && s.visible && !s.pending && !s.busy && s.frames > {prev["frames"]} && s.drawn === s.frames
                }}""",
                arg=prev["responses"],
                timeout=15000,
            )
            assert page.evaluate("() => window.__modes") == []
            assert_dense_frame_matches(page)

            # Zoom in below half-threshold [300, 400]: 6,400 / 320 = 20 samples/px < 32 -> switches to line once.
            prev = page.evaluate(state_js)
            page.evaluate(
                "() => Object.values(window.Bokeh.index.roots)[0].model.x_range.setv({start: 300.0, end: 400.0})"
            )
            page.wait_for_function(
                f"""(n) => {{
                    const s = ({state_js})()
                    return s.responses > n && !s.visible && s.lengths.every(len => len === 120)
                }}""",
                arg=prev["responses"],
                timeout=15000,
            )
            assert page.evaluate("() => window.__modes") == ["line"]

            # Zoom out into hysteresis band [250, 500]: 50 samples/px (< 64) -> stays line (no flicker).
            prev = page.evaluate(state_js)
            page.evaluate(
                "() => Object.values(window.Bokeh.index.roots)[0].model.x_range.setv({start: 250.0, end: 500.0})"
            )
            page.wait_for_function(
                f"""(n) => {{
                    const s = ({state_js})()
                    return s.responses > n && !s.visible && s.lengths.every(len => len === 120)
                }}""",
                arg=prev["responses"],
                timeout=15000,
            )
            assert page.evaluate("() => window.__modes") == ["line"]

            # Zoom out past upper threshold [100, 600]: 32,000 / 320 = 100 samples/px >= 64 -> switches back once.
            prev = page.evaluate(state_js)
            page.evaluate(
                "() => Object.values(window.Bokeh.index.roots)[0].model.x_range.setv({start: 100.0, end: 600.0})"
            )
            page.wait_for_function(
                f"""(n) => {{
                    const s = ({state_js})()
                    return s.responses > n && s.visible && !s.pending && !s.busy && s.frames > {prev["frames"]} && s.drawn === s.frames && s.lengths.every(len => len === 0)
                }}""",
                arg=prev["responses"],
                timeout=15000,
            )
            assert page.evaluate("() => window.__modes") == ["line", "dense"]
            assert_dense_frame_matches(page)

            if layers == 1:
                renderer_id = page.evaluate("""() => {
                    const pv = Object.values(window.Bokeh.index.roots)[0]
                    const cv = Array.from(pv.renderer_views.values()).find(v => v.model.type.endsWith('DatashaderCurve'))
                    window.__rows = []
                    cv.model.source.properties.data.change.connect(() => window.__rows.push(cv.model.source.data.x.length))
                    return cv.model.aggregate_renderer.id
                }""")
                prev = page.evaluate(state_js)
                page.evaluate("() => { window.Bokeh.documents[0].get_model_by_name('trigger').text = 'update' }")
                page.wait_for_function(
                    f"""(n) => {{
                        const s = ({state_js})()
                        return s.responses > n && s.visible && !s.pending && !s.busy && s.frames > {prev["frames"]} && s.drawn === s.frames
                    }}""",
                    arg=prev["responses"],
                    timeout=15000,
                )
                assert page.evaluate("() => window.__modes") == ["line", "dense"]
                assert set(page.evaluate("() => window.__rows")) <= {0}
                assert (
                    page.evaluate(
                        """() => {
                        const pv = Object.values(window.Bokeh.index.roots)[0]
                        const rv = Array.from(pv.renderer_views.values()).find(v => v.model.type.endsWith('DatashaderRenderer'))
                        return rv.model.id
                    }"""
                    )
                    == renderer_id
                )
                assert_dense_frame_matches(page)
            assert not page.errors
        finally:
            page.close()


@needs_rs
def test_browser_dense_curve_standalone_html(browser, tmp_path):
    from helpers import open_page

    x = np.linspace(0.0, 1000.0, 64_000)
    curve = hv.Curve((x, np.sin(x * 0.05))).opts(
        downsample_threshold=5000, rasterize_threshold=64, frame_width=320, frame_height=200
    )
    out = tmp_path / "dense_curve.html"
    hv.save(curve, out, resources="inline")
    pg = open_page(browser, out.as_uri())
    try:
        assert pg.evaluate("() => window.__ds().r.model.aggregate_request == null")
        assert pg.evaluate("() => window.__ds().r.aggregate.data.some(v => v > 0)")
        assert not pg.errors
    finally:
        pg.close()


@needs_rs
def test_datetime_x_and_nan_gaps(session_doc):
    n = 5000
    t = pd.date_range("2025-01-01", periods=n, freq="s")
    y = np.sin(np.linspace(0, 20, n))
    y[2000:2200] = np.nan
    df = pd.DataFrame({"t": t, "y": y})
    curve = hv.Curve(df, "t", "y").opts(downsample_threshold=100, n_out=100)
    plot = served_plot(curve, session_doc)
    (ctrl,) = curve_controllers(plot)
    ctrl._downsample_background = False

    # Initial data preserves the interior NaN gap.
    init_y = plot.handles["source"].data["y"]
    assert np.count_nonzero(np.isnan(init_y)) == 1

    # Bokeh DatetimeAxis sends millisecond-epoch floats.
    t0_ms = t[1000].value / 1e6
    t1_ms = t[3000].value / 1e6
    ctrl._answer(
        dict(
            id=0,
            generation=ctrl.generation,
            x_range=[t0_ms, t1_ms],
            n_out=80,
            algorithm="lttb",
            minmax_ratio=4,
        )
    )
    resp = ctrl.downsample_response["data"]
    assert len(resp["y"]) <= 80
    assert np.count_nonzero(np.isnan(resp["y"])) == 1


@needs_rs
def test_parquet_source_reads_only_visible_row_groups(session_doc, tmp_path):
    rs = pytest.importorskip("datashader_rs")
    n = 50_000
    x = np.linspace(0.0, 1000.0, n, dtype=np.float64)
    y = np.sin(x * 0.1) + 0.2 * np.cos(x * 3.0)
    path = tmp_path / "series.parquet"
    rs.write_parquet(path, x, y, names=("t", "v"), row_group_rows=5000, order="none")

    # Supports (path, x_col, y_col) tuple as well as ParquetPoints.
    pts = rs.read_parquet(path, x="t", y="v")
    empty = hv.Curve((np.empty(0), np.empty(0)), "t", "v").opts(
        source=(pts, "t", "v"),
        algorithm="minmax-lttb",
        n_out=100,
    )
    plot = served_plot(empty, session_doc)
    (ctrl,) = curve_controllers(plot)
    ctrl._downsample_background = False
    assert (plot.state.x_range.start, plot.state.x_range.end) == pytest.approx((0.0, 1000.0))
    assert len(plot.handles["source"].data["t"]) == 100

    # Zoomed-in view touches only the overlapping row groups plus neighbors, not the whole file.
    pts.groups_read = 0
    ctrl._answer(
        dict(
            id=1,
            generation=ctrl.generation,
            x_range=[420.0, 460.0],
            n_out=80,
            algorithm="lttb",
            minmax_ratio=4,
        )
    )
    assert pts.groups_read < pts.row_groups
    xs = ctrl.downsample_response["data"]["t"]
    assert len(xs) == 80
    assert xs[0] <= 420.0 and xs[-1] >= 460.0

    # Streaming batch path for views larger than batch_rows.
    pq_src = ParquetCurveSource(pts, "t", "v", batch_rows=8000)
    streamed = pq_src.downsample(x_range=None, n_out=100, algorithm="minmax-lttb", minmax_ratio=4)
    assert 0 < len(streamed["t"]) <= 100
    assert streamed["t"][0] == pytest.approx(0.0)
    assert streamed["t"][-1] == pytest.approx(1000.0)


@needs_rs
def test_browser_zoom_replaces_line_with_denser_one_and_threshold_fallback(browser, tmp_path):
    app = tmp_path / "curve_app"
    app.mkdir()
    (app / "main.py").write_text(
        textwrap.dedent("""
        import holoviews as hv
        import numpy as np
        from bokeh.layouts import column
        from bokeh.plotting import curdoc

        import datashader_bokeh.holoviews as dsh

        hv.extension("bokeh")
        dsh.register()

        # Large curve above downsample_threshold (server-downsampled).
        n = 200_000
        x = np.linspace(0.0, 1000.0, n)
        y = np.sin(x * 0.05) + 0.4 * np.sin(x * 2.5)
        big = hv.Curve((x, y), "x", "y").opts(
            width=600, height=260, downsample_threshold=5000, rasterize_threshold=None, algorithm="lttb", n_out=200
        )

        # Small curve below downsample_threshold (plain Bokeh line, all rows sent).
        small = hv.Curve((np.linspace(0.0, 10.0, 150), np.cos(np.linspace(0.0, 10.0, 150))), "x", "y").opts(
            width=600, height=200, downsample_threshold=5000
        )

        p_big = hv.renderer("bokeh").instance(mode="server").get_plot(big, doc=curdoc()).state
        p_small = hv.renderer("bokeh").instance(mode="server").get_plot(small, doc=curdoc()).state
        curdoc().add_root(column(p_big, p_small))
        """)
    )

    with bokeh_serve(app) as (url, _):
        page = open_raw(browser, url)
        try:
            page.wait_for_function(
                """() => {
                    const doc = window.Bokeh?.documents?.[0]
                    if (!doc) return false
                    const views = Object.values(window.Bokeh.index.roots[0]?.child_views ?? [])
                    return views.length === 2
                }""",
                timeout=15000,
            )

            # Inspect initial state of both plots.
            state = page.evaluate("""() => {
                const col = window.Bokeh.documents[0].roots()[0]
                const [pBig, pSmall] = col.children
                const bigLine = pBig.renderers.find(r => r.data_source != null)
                const bigCtrl = pBig.renderers.find(r => r.type.endsWith('DatashaderCurve'))
                const smallLine = pSmall.renderers.find(r => r.data_source != null)
                const smallCtrl = pSmall.renderers.find(r => r.type.endsWith('DatashaderCurve'))
                const bx = Array.from(bigLine.data_source.data.x)
                return {
                    bigCount: bx.length,
                    bigSpan: [bx[0], bx[bx.length - 1]],
                    bigSpacing: (bx[bx.length - 1] - bx[0]) / Math.max(1, bx.length - 1),
                    hasBigCtrl: bigCtrl != null,
                    smallCount: smallLine.data_source.data.x.length,
                    hasSmallCtrl: smallCtrl != null,
                }
            }""")
            assert state["hasBigCtrl"] is True
            assert state["bigCount"] == 200
            assert state["bigSpan"][0] == pytest.approx(0.0)
            assert state["bigSpan"][1] == pytest.approx(1000.0)
            assert state["hasSmallCtrl"] is False
            assert state["smallCount"] == 150

            # Zoom into [400, 420] on the big curve; server replaces line with denser samples.
            page.evaluate("""() => {
                const pBig = window.Bokeh.documents[0].roots()[0].children[0]
                pBig.x_range.setv({start: 400.0, end: 420.0})
            }""")
            page.wait_for_function(
                """() => {
                    const pBig = window.Bokeh.documents[0].roots()[0].children[0]
                    const bigLine = pBig.renderers.find(r => r.data_source != null)
                    const bx = bigLine.data_source.data.x
                    return bx.length > 0 && bx[0] >= 399.0 && bx[0] <= 400.0 && bx[bx.length - 1] >= 420.0 && bx[bx.length - 1] <= 421.0
                }""",
                timeout=15000,
            )

            zoomed = page.evaluate("""() => {
                const pBig = window.Bokeh.documents[0].roots()[0].children[0]
                const bigLine = pBig.renderers.find(r => r.data_source != null)
                const bx = Array.from(bigLine.data_source.data.x)
                return {
                    count: bx.length,
                    first: bx[0],
                    last: bx[bx.length - 1],
                    spacing: (bx[bx.length - 1] - bx[0]) / Math.max(1, bx.length - 1),
                }
            }""")
            assert zoomed["count"] == 200
            assert zoomed["first"] <= 400.0 and zoomed["last"] >= 420.0
            # Zooming 50x in makes the downsampled line ~50x denser!
            assert zoomed["spacing"] < state["bigSpacing"] / 20.0

            # Switching algorithm and n_out live re-downsamples the current zoomed range.
            page.evaluate("""() => {
                const pBig = window.Bokeh.documents[0].roots()[0].children[0]
                const ctrl = pBig.renderers.find(r => r.type.endsWith('DatashaderCurve'))
                ctrl.algorithm = 'minmax-lttb'
                ctrl.n_out = 300
            }""")
            page.wait_for_function(
                """() => {
                    const pBig = window.Bokeh.documents[0].roots()[0].children[0]
                    const bigLine = pBig.renderers.find(r => r.data_source != null)
                    return bigLine.data_source.data.x.length === 300
                }""",
                timeout=15000,
            )

            # A stale response with an older id is dropped without overwriting the line.
            kept = page.evaluate("""() => {
                const pBig = window.Bokeh.documents[0].roots()[0].children[0]
                const ctrl = pBig.renderers.find(r => r.type.endsWith('DatashaderCurve'))
                const bigLine = pBig.renderers.find(r => r.data_source != null)
                ctrl.downsample_response = {id: 0, generation: ctrl.generation, data: {x: [0, 1], y: [0, 1]}}
                return bigLine.data_source.data.x.length
            }""")
            assert kept == 300

            # A response with a mismatched generation is dropped as stale.
            kept_gen = page.evaluate("""() => {
                const pBig = window.Bokeh.documents[0].roots()[0].children[0]
                const ctrl = pBig.renderers.find(r => r.type.endsWith('DatashaderCurve'))
                const bigLine = pBig.renderers.find(r => r.data_source != null)
                ctrl.downsample_response = {id: 9999, generation: ctrl.generation + 1, data: {x: [0, 1], y: [0, 1]}}
                return bigLine.data_source.data.x.length
            }""")
            assert kept_gen == 300
            assert not page.errors
        finally:
            page.close()


@needs_rs
def test_holomap_distinct_parquet_files_both_directions(session_doc, tmp_path):
    # HoloMap with per-frame Parquet sources must render and serve the active frame's file.
    rs = pytest.importorskip("datashader_rs")
    frames = {}
    for i in range(2):
        x = np.arange(128.0, dtype=np.float64)
        y = np.sin(x) + 10.0 * i
        p = tmp_path / f"frame_{i}.parquet"
        rs.write_parquet(p, x, y, names=("x", "y"), order="none")
        frames[i] = hv.Curve((np.empty(0), np.empty(0)), "x", "y").opts(source=(str(p), "x", "y"), n_out=32)
    hmap = hv.HoloMap(frames, kdims="i")
    plot = served_plot(hmap, session_doc)
    (ctrl,) = curve_controllers(plot)
    ctrl._downsample_background = False

    # Initial frame is (0,) -> y[0] == sin(0) == 0.0, not 10.0.
    assert plot.current_key == (0,)
    assert plot.handles["source"].data["y"][0] == pytest.approx(0.0)
    ctrl._answer(dict(id=1, generation=ctrl.generation, x_range=[0.0, 20.0], n_out=20, algorithm="lttb"))
    assert ctrl.downsample_response["data"]["y"][0] == pytest.approx(0.0)

    # Switch to (1,) -> y[0] == 10.0.
    plot.update((1,))
    assert plot.handles["source"].data["y"][0] == pytest.approx(10.0)
    ctrl._answer(dict(id=2, generation=ctrl.generation, x_range=[0.0, 20.0], n_out=20, algorithm="lttb"))
    assert ctrl.downsample_response["data"]["y"][0] == pytest.approx(10.0)

    # Switch back to (0,) -> y[0] == 0.0 again.
    plot.update((0,))
    assert plot.handles["source"].data["y"][0] == pytest.approx(0.0)
    ctrl._answer(dict(id=3, generation=ctrl.generation, x_range=[0.0, 20.0], n_out=20, algorithm="lttb"))
    assert ctrl.downsample_response["data"]["y"][0] == pytest.approx(0.0)


@needs_rs
def test_streamed_parquet_straddling_windows_gaps_and_bounded_extras(tmp_path):
    # Batch boundaries must not drop segments, join across gaps, or over-read extras.
    rs = pytest.importorskip("datashader_rs")
    n = 10_240
    x = np.arange(n, dtype=np.float64)
    y = np.sin(x)
    extra = np.arange(n, dtype=np.int64) * 5
    path = tmp_path / "split.parquet"
    rs.write_parquet(path, x, y, columns={"extra": extra}, row_group_rows=1024, order="none")
    pts = rs.read_parquet(path)

    split = ParquetCurveSource(pts, "x", "y", extra_columns={"extra": "extra", "row": "row"}, batch_rows=1024)
    unsplit = ParquetCurveSource(pts, "x", "y", extra_columns={"extra": "extra", "row": "row"}, batch_rows=n * 2)

    # Window strictly between batch 0 (0..1023) and batch 1 (1024..2047) must return [1023, 1024].
    got = split.downsample(x_range=(1023.2, 1023.8), n_out=100, algorithm="lttb")
    want = unsplit.downsample(x_range=(1023.2, 1023.8), n_out=100, algorithm="lttb")
    np.testing.assert_array_equal(got["x"], [1023.0, 1024.0])
    np.testing.assert_array_equal(got["x"], want["x"])
    np.testing.assert_array_equal(got["extra"], extra[[1023, 1024]])

    # Gap spanning batch boundary y[1023:1025] = NaN must keep a NaN break in streamed mode.
    yg = y.copy()
    yg[1023:1025] = np.nan
    path_gap = tmp_path / "gap.parquet"
    rs.write_parquet(path_gap, x, yg, columns={"extra": extra}, row_group_rows=1024, order="none")
    pts_gap = rs.read_parquet(path_gap)

    orig_read = pts_gap.read
    max_rows_per_read = 0

    def tracked_read(name, groups=None):
        nonlocal max_rows_per_read
        if groups is not None and len(groups) > 0:
            rows_in_call = int(pts_gap.group_rows[np.asarray(groups, np.int64)].sum())
            max_rows_per_read = max(max_rows_per_read, rows_in_call)
        return orig_read(name, groups)

    pts_gap.read = tracked_read
    split_gap = ParquetCurveSource(pts_gap, "x", "y", extra_columns={"extra": "extra", "row": "row"}, batch_rows=1024)
    out_gap = split_gap.downsample(x_range=(0.0, 10239.0), n_out=100, algorithm="lttb")
    assert np.count_nonzero(np.isnan(out_gap["y"])) == 1
    assert out_gap["x"][0] == pytest.approx(0.0)
    assert out_gap["x"][-1] == pytest.approx(10239.0)
    # Peak rows per read across x, y, extra and row-id columns stays <= batch_rows.
    assert max_rows_per_read <= 1024
    # Extra columns stay aligned with selected finite rows.
    fin = ~np.isnan(out_gap["y"])
    np.testing.assert_array_equal(out_gap["extra"][fin], extra[out_gap["row"][fin].astype(np.int64)])

    # Unsorted cross-group Parquet (Hilbert order) is rejected on construction.
    path_hilbert = tmp_path / "hilbert.parquet"
    rs.write_parquet(path_hilbert, x, y, row_group_rows=1024, order="hilbert")
    with pytest.raises(ValueError, match="sorted"):
        ParquetCurveSource(rs.read_parquet(path_hilbert), "x", "y")


@needs_rs
def test_minmax_preserves_viewport_edges_and_hover_alignment(tmp_path):
    # MinMax must not leave viewport edges blank on flat or non-monotone edge bins.
    rs = pytest.importorskip("datashader_rs")
    n = 10_240
    x = np.arange(n, dtype=np.float64)
    hover = np.arange(n, dtype=np.int64) * 7

    for label, y in [("flat", np.ones(n, dtype=np.float64)), ("nonmonotone", np.sin(x * 0.3))]:
        mem = CurveDataSource({"x": x, "y": y, "hover": hover}, "x", "y")
        out = mem.downsample(x_range=(100.0, 200.0), n_out=10, algorithm="minmax")
        assert len(out["x"]) <= 10
        assert out["x"][0] == pytest.approx(99.0), f"{label} left edge"
        assert out["x"][-1] == pytest.approx(201.0), f"{label} right edge"
        np.testing.assert_array_equal(out["hover"], hover[out["x"].astype(np.int64)])

        # Parquet source preserves the exact same boundaries.
        p = tmp_path / f"mm_{label}.parquet"
        rs.write_parquet(p, x, y, columns={"hover": hover}, row_group_rows=1024, order="none")
        pq = ParquetCurveSource(rs.read_parquet(p), "x", "y", extra_columns={"hover": "hover"}, batch_rows=1024)
        out_pq = pq.downsample(x_range=(100.0, 200.0), n_out=10, algorithm="minmax")
        assert len(out_pq["x"]) <= 10
        assert out_pq["x"][0] == pytest.approx(99.0)
        assert out_pq["x"][-1] == pytest.approx(201.0)
        np.testing.assert_array_equal(out_pq["hover"], hover[out_pq["x"].astype(np.int64)])

    # Leading NaNs + interior NaN with MinMax must not duplicate gap indices on inner passthrough.
    y_lead = np.array([np.nan, np.nan, np.nan, 1.0, np.nan, 2.0, 3.0], dtype=np.float64)
    x_lead = np.arange(len(y_lead), dtype=np.float64)
    mem_lead = CurveDataSource({"x": x_lead, "y": y_lead}, "x", "y")
    out_lead = mem_lead.downsample(x_range=None, n_out=6, algorithm="minmax")
    assert np.all(np.diff(out_lead["x"]) > 0)
    np.testing.assert_array_equal(out_lead["x"], [3.0, 4.0, 5.0, 6.0])


def test_old_or_absent_datashader_rs_does_not_break_curves(monkeypatch, session_doc, tmp_path, dsh):
    # register() must retain CurvePlot when datashader_rs.downsample is missing/absent,
    # and explicit Parquet requests must raise a clear version requirement.
    from holoviews.core.options import Store
    from holoviews.plotting.bokeh.chart import CurvePlot

    dsh.unregister()
    try:
        # 1. Old datashader_rs without downsample attribute.
        fake_old = types.ModuleType("datashader_rs")
        monkeypatch.setitem(sys.modules, "datashader_rs", fake_old)
        dsh.register()
        assert Store.registry["bokeh"][hv.Curve] is CurvePlot

        # Normal 100,001-row ascending curve renders without ImportError.
        n = 100_001
        curve = hv.Curve((np.arange(n, dtype=np.float64), np.zeros(n, dtype=np.float64)), "x", "y")
        plot = served_plot(curve, session_doc)
        assert len(plot.handles["source"].data["x"]) == n

        # Explicit Parquet request via add_curve raises clear version requirement.
        with pytest.raises(ImportError, match="datashader-rs"):
            add_curve(figure(), str(tmp_path / "missing.parquet"), "x", "y")

        # 2. Absent datashader_rs.
        dsh.unregister()
        monkeypatch.setitem(sys.modules, "datashader_rs", None)
        dsh.register()
        assert Store.registry["bokeh"][hv.Curve] is CurvePlot
    finally:
        dsh.unregister()


@needs_rs
def test_invert_axes_steps_and_holomap_zoomed_frame_change(session_doc):
    # invert_axes tracks independent axis, steps-post preserved, HoloMap keeps active zoom + generation.
    n = 10_000
    x = np.arange(n, dtype=np.float64)
    y = np.sin(x)

    # 1. invert_axes=True sets controller.invert_axes=True and samples independent dimension.
    inv = hv.Curve((x, y), "x", "y").opts(downsample_threshold=100, n_out=50, invert_axes=True)
    plot_inv = served_plot(inv, session_doc)
    (ctrl_inv,) = curve_controllers(plot_inv)
    assert ctrl_inv.invert_axes is True
    assert plot_inv.handles["source"].data["x"][-1] == pytest.approx(9999.0)

    # 2. steps-post / steps-mid above threshold stay on the server, downsample first, and step-expand.
    steps = hv.Curve((x[:500], y[:500]), "x", "y").opts(downsample_threshold=100, n_out=50, interpolation="steps-post")
    plot_steps = served_plot(steps, session_doc)
    (ctrl_steps,) = curve_controllers(plot_steps)
    ctrl_steps._downsample_background = False
    assert len(plot_steps.handles["source"].data["x"]) == 2 * 50 - 1
    ctrl_steps._answer(dict(id=1, generation=ctrl_steps.generation, x_range=[100.0, 200.0], n_out=20, algorithm="lttb"))
    assert len(ctrl_steps.downsample_response["data"]["x"]) == 2 * 20 - 1

    steps_mid = hv.Curve((x[:500], y[:500]), "x", "y").opts(
        downsample_threshold=100, n_out=50, interpolation="steps-mid"
    )
    plot_mid = served_plot(steps_mid, session_doc)
    assert len(curve_controllers(plot_mid)) == 1
    assert len(plot_mid.handles["source"].data["x"]) == 2 * 50

    # 3. HoloMap frame change while zoomed to (100, 120) samples (100, 120) and bumps generation.
    hmap = hv.HoloMap(
        {i: hv.Curve((x, np.sin(x) + 10.0 * i), "x", "y").opts(downsample_threshold=100, n_out=50) for i in range(2)},
        kdims="i",
    )
    plot_hm = served_plot(hmap, session_doc)
    (ctrl_hm,) = curve_controllers(plot_hm)
    ctrl_hm._downsample_background = False
    gen0 = ctrl_hm.generation

    plot_hm.handles["x_range"].update(start=100.0, end=120.0)
    plot_hm.update((1,))
    xs_after = plot_hm.handles["source"].data["x"]
    ys_after = plot_hm.handles["source"].data["y"]
    assert xs_after[0] == pytest.approx(99.0)
    assert xs_after[-1] == pytest.approx(121.0)
    assert ys_after[0] == pytest.approx(np.sin(99.0) + 10.0)
    assert ctrl_hm.generation > gen0

    # Stale request carrying old generation is ignored by server.
    ctrl_hm.downsample_response = None
    ctrl_hm._answer(dict(id=10, generation=gen0, x_range=[0.0, 9999.0], n_out=50, algorithm="lttb"))
    assert ctrl_hm.downsample_response is None


@needs_rs
def test_add_curve_worker_lifecycle_gc_and_reattach():
    # Root removal + GC, session teardown, and callback replacement during in-flight call.
    # 1. Root removal stops worker immediately, and flushing synced models + GC collects controller.
    doc1, _s1 = in_session()
    p1 = figure(width=400, height=200)
    x = np.arange(2000.0)
    y = np.sin(x)
    line1, ctrl1 = add_curve(p1, {"x": x, "y": y}, "x", "y", server_threshold=100, n_out=50)
    doc1.add_root(p1)
    ctrl1._answer(dict(id=1, generation=0, x_range=[0.0, 1000.0], n_out=50, algorithm="lttb"))
    worker1 = ctrl1._worker
    assert worker1 is not None and worker1.alive
    ctrl1_ref = weakref.ref(ctrl1)
    doc1.remove_root(p1)
    deadline = time.monotonic() + 5.0
    while worker1.alive and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not worker1.alive
    doc1.models.flush_synced(lambda m: False)
    del p1, line1, ctrl1
    gc.collect()
    assert ctrl1_ref() is None

    # 2. Two sessions closing stop both workers.
    workers = []
    for _ in range(2):
        doc, sess = in_session()
        p = figure(width=400, height=200)
        _, ctrl = add_curve(p, {"x": x, "y": y}, "x", "y", server_threshold=100, n_out=50)
        doc.add_root(p)
        ctrl._answer(dict(id=1, generation=0, x_range=[0.0, 1000.0], n_out=50, algorithm="lttb"))
        workers.append((doc, ctrl._worker, ctrl))
        for cb in list(doc.callbacks._session_destroyed_callbacks):
            cb(sess)
    deadline = time.monotonic() + 5.0
    for _, w, _ in workers:
        while w.alive and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not w.alive

    # 3. Reattaching callback during an in-flight call stops old worker without resurrecting it.
    doc3, _s3 = in_session()
    p3 = figure(width=400, height=200)
    _, ctrl3 = add_curve(p3, {"x": x, "y": y}, "x", "y", server_threshold=100, n_out=50)
    doc3.add_root(p3)

    started = threading.Event()
    release = threading.Event()

    def slow_cb(req):
        started.set()
        release.wait(timeout=5.0)
        return {"x": np.array([0.0]), "y": np.array([0.0])}

    ctrl3.on_downsample_request(slow_cb, background=True)
    ctrl3._answer(dict(id=1, generation=0, x_range=[0.0, 100.0], n_out=50, algorithm="lttb"))
    assert started.wait(timeout=5.0)
    old_worker = ctrl3._worker

    done_new = threading.Event()

    def fast_cb(req):
        done_new.set()
        return {"x": np.array([1.0, 2.0]), "y": np.array([3.0, 4.0])}

    # Replace callback while slow_cb is still running.
    ctrl3.on_downsample_request(fast_cb, background=True)
    ctrl3._answer(dict(id=2, generation=0, x_range=[0.0, 100.0], n_out=50, algorithm="lttb"))
    assert done_new.wait(timeout=5.0)
    new_worker = ctrl3._worker
    assert new_worker is not old_worker
    assert old_worker._stop is True

    release.set()
    deadline = time.monotonic() + 5.0
    while old_worker.alive and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not old_worker.alive
    ctrl3.close()


@needs_rs
def test_unified_budget_bounds_and_datetime_prepared_once():
    # Unified [2, 16384] budget contract; datetime CurveDataSource prepares once.
    assert _check_request(dict(id=1, x_range=[0, 1], n_out=1)) is None
    assert _check_request(dict(id=1, x_range=[0, 1], n_out=16385)) is None
    assert _check_request(dict(id=1, x_range=[0, 1], n_out=2)) is not None

    x = np.arange(500.0)
    y = np.sin(x)
    with pytest.raises(ValueError, match="n_out"):
        add_curve(figure(), {"x": x, "y": y}, "x", "y", server_threshold=10, n_out=1)
    with pytest.raises(ValueError, match="n_out"):
        hv.renderer("bokeh").get_plot(hv.Curve((x, y), "x", "y").opts(n_out=1))
    with pytest.raises(ValueError, match="n_out"):
        hv.renderer("bokeh").get_plot(hv.Curve((x, y), "x", "y").opts(n_out=16385))

    t = pd.date_range("2025-01-01", periods=5000, freq="s").to_numpy()
    cds = CurveDataSource({"t": t, "y": np.sin(np.arange(5000.0))}, "t", "y")
    arr_id = id(cds._prepared_x._x)
    lo_ms = float(t[100].astype("datetime64[ms]").astype("int64"))
    hi_ms = float(t[200].astype("datetime64[ms]").astype("int64"))
    out = cds.downsample(
        x_range=(lo_ms, hi_ms),
        n_out=50,
        algorithm="lttb",
    )
    assert id(cds._prepared_x._x) == arr_id
    assert len(out["t"]) == 50


@needs_rs
def test_browser_invert_axes_queries_y_range(browser, tmp_path):
    # invert_axes=True queries vertical y_range, not horizontal signal range.
    app = tmp_path / "invert_app"
    app.mkdir()
    (app / "main.py").write_text(
        textwrap.dedent("""
        import holoviews as hv
        import numpy as np
        from bokeh.plotting import curdoc
        import datashader_bokeh.holoviews as dsh

        hv.extension("bokeh")
        dsh.register()

        x = np.arange(10_000.0)
        y = np.sin(x)
        curve = hv.Curve((x, y), "x", "y").opts(
            width=400, height=500, downsample_threshold=100, n_out=100, invert_axes=True
        )
        p = hv.renderer("bokeh").instance(mode="server").get_plot(curve, doc=curdoc()).state
        curdoc().add_root(p)
        """)
    )
    with bokeh_serve(app) as (url, _):
        page = open_raw(browser, url)
        try:
            page.wait_for_function(
                """() => {
                    const pv = Object.values(window.Bokeh?.index?.roots ?? {})[0]
                    if (!pv?.renderer_views) return false
                    const cv = Array.from(pv.renderer_views.values()).find(v => v.model.type.endsWith('DatashaderCurve'))
                    return cv != null && cv.stats.responses >= 1
                }""",
                timeout=15000,
            )
            info = page.evaluate("""() => {
                const p = window.Bokeh.documents[0].roots()[0]
                const line = p.renderers.find(r => r.data_source != null)
                const xs = Array.from(line.data_source.data.x)
                return {len: xs.length, first: xs[0], last: xs[xs.length - 1]}
            }""")
            assert info["len"] == 100
            assert info["first"] == pytest.approx(0.0)
            assert info["last"] == pytest.approx(9999.0)

            # Zoom y_range (independent axis when invert_axes=True) to [1000, 1200].
            page.evaluate("""() => {
                const p = window.Bokeh.documents[0].roots()[0]
                p.y_range.setv({start: 1000.0, end: 1200.0})
            }""")
            page.wait_for_function(
                """() => {
                    const p = window.Bokeh.documents[0].roots()[0]
                    const line = p.renderers.find(r => r.data_source != null)
                    const xs = line.data_source.data.x
                    return xs.length > 0 && xs[0] >= 998.0 && xs[0] <= 1000.0 && xs[xs.length - 1] >= 1200.0 && xs[xs.length - 1] <= 1202.0
                }""",
                timeout=15000,
            )
            assert not page.errors
        finally:
            page.close()


@needs_rs
def test_mixed_holomap_inmemory_and_parquet_both_orders(session_doc, tmp_path):
    # Mixed HoloMap (small in-memory frame + Parquet frame) must not inherit
    # the other frame's Parquet source in either frame order, without needing source=None.
    rs = pytest.importorskip("datashader_rs")
    x = np.arange(100.0, dtype=np.float64)
    p = tmp_path / "mixed.parquet"
    rs.write_parquet(p, x, x + 101.0, names=("x", "y"), order="none")

    # Order A: frame 0 in-memory (y = x + 1), frame 1 Parquet (y = x + 101).
    hm_a = hv.HoloMap(
        {
            0: hv.Curve((x, x + 1.0), "x", "y"),
            1: hv.Curve((np.empty(0), np.empty(0)), "x", "y").opts(source=(str(p), "x", "y"), n_out=50),
        },
        kdims="i",
    )
    plot_a = served_plot(hm_a, session_doc)
    assert plot_a.handles["source"].data["y"][0] == pytest.approx(1.0)
    assert curve_controllers(plot_a) == []
    assert plot_a._curve_parquet is None

    plot_a.update((1,))
    assert plot_a.handles["source"].data["y"][0] == pytest.approx(101.0)
    assert len(curve_controllers(plot_a)) == 1

    plot_a.update((0,))
    assert plot_a.handles["source"].data["y"][0] == pytest.approx(1.0)
    assert curve_controllers(plot_a) == []
    assert plot_a._curve_parquet is None
    assert plot_a._curve_backend is None

    # Order B: frame 0 Parquet (y = x + 101), frame 1 in-memory (y = x + 1).
    hm_b = hv.HoloMap(
        {
            0: hv.Curve((np.empty(0), np.empty(0)), "x", "y").opts(source=(str(p), "x", "y"), n_out=50),
            1: hv.Curve((x, x + 1.0), "x", "y"),
        },
        kdims="i",
    )
    plot_b = served_plot(hm_b, session_doc)
    assert plot_b.handles["source"].data["y"][0] == pytest.approx(101.0)
    assert len(curve_controllers(plot_b)) == 1

    plot_b.update((1,))
    assert plot_b.handles["source"].data["y"][0] == pytest.approx(1.0)
    assert curve_controllers(plot_b) == []
    assert plot_b._curve_parquet is None

    plot_b.update((0,))
    assert plot_b.handles["source"].data["y"][0] == pytest.approx(101.0)
    assert len(curve_controllers(plot_b)) == 1

    # Genuine plot-wide default via HoloMap .opts(source=...) still applies to all frames.
    hm_wide = hv.HoloMap(
        {0: hv.Curve((np.empty(0), np.empty(0)), "x", "y"), 1: hv.Curve((np.empty(0), np.empty(0)), "x", "y")},
        kdims="i",
    ).opts(source=(str(p), "x", "y"), n_out=50)
    plot_w = served_plot(hm_wide, session_doc)
    assert plot_w.handles["source"].data["y"][0] == pytest.approx(101.0)
    plot_w.update((1,))
    assert plot_w.handles["source"].data["y"][0] == pytest.approx(101.0)


@needs_rs
def test_minmax_adapter_never_bridges_nans_budgets_2_to_5(tmp_path):
    # The MinMax edge-preserving adapter never connects finite points across a NaN.
    rs = pytest.importorskip("datashader_rs")
    x = np.arange(5.0, dtype=np.float64)
    y = np.array([0.0, 1.0, np.nan, 3.0, 4.0], dtype=np.float64)
    mem = CurveDataSource({"x": x, "y": y}, "x", "y")

    p = tmp_path / "mm_gap.parquet"
    rs.write_parquet(p, x, y, names=("x", "y"), row_group_rows=2, order="none")
    pq_unsplit = ParquetCurveSource(rs.read_parquet(p), "x", "y", batch_rows=1024)

    # Also test a large enough file to exercise the streamed (> batch_rows) Parquet path.
    n_big = 2048
    xb = np.arange(n_big, dtype=np.float64)
    yb = np.arange(n_big, dtype=np.float64)
    yb[1024] = np.nan
    pb = tmp_path / "mm_gap_big.parquet"
    rs.write_parquet(pb, xb, yb, names=("x", "y"), row_group_rows=512, order="none")
    pq_streamed = ParquetCurveSource(rs.read_parquet(pb), "x", "y", batch_rows=1024)
    mem_big = CurveDataSource({"x": xb, "y": yb}, "x", "y")

    for src in (mem, pq_unsplit):
        for n_out in (2, 3, 4, 5):
            out = src.downsample(x_range=None, n_out=n_out, algorithm="minmax")
            xs, ys = out["x"], out["y"]
            assert len(xs) <= n_out
            assert np.all(np.diff(xs) > 0)
            has_left = bool(np.any((xs < 2.0) & ~np.isnan(ys)))
            has_right = bool(np.any((xs > 2.0) & ~np.isnan(ys)))
            has_break = bool(np.any(np.isnan(ys)))
            if has_left and has_right:
                assert has_break, f"n_out={n_out} bridged across NaN: xs={xs}, ys={ys}"
            finite = ~np.isnan(ys)
            assert np.any(finite[:-1] & finite[1:]), f"n_out={n_out} draws no segment: xs={xs}"
            if n_out < 5:
                # Two runs need 2 + 1 + 2 slots to both draw as lines, so only one is kept.
                assert not (has_left and has_right), f"n_out={n_out} must keep one run, got xs={xs}"
            else:
                assert has_left and has_right and has_break, f"n_out={n_out} lost a side or break: xs={xs}"

    for n_out in (2, 3, 4, 5):
        out_m = mem_big.downsample(x_range=None, n_out=n_out, algorithm="minmax")
        out_s = pq_streamed.downsample(x_range=None, n_out=n_out, algorithm="minmax")
        np.testing.assert_array_equal(out_s["x"], out_m["x"])
        np.testing.assert_array_equal(np.isnan(out_s["y"]), np.isnan(out_m["y"]))


@needs_rs
def test_streamed_parquet_peak_live_buffers_and_exact_parity(tmp_path):
    # Boundary NaNs must not retain batch arrays; streamed Parquet must match
    # unsplit exactly across concentrated gaps, uneven row groups, and all 4 algorithms.
    rs = pytest.importorskip("datashader_rs")
    n = 10_240
    x = np.arange(n, dtype=np.float64)

    # 1. Boundary NaNs at every batch edge must keep peak live read buffers bounded.
    y_bnd = np.sin(x)
    y_bnd[1023::1024] = np.nan
    p_bnd = tmp_path / "bnd_nan.parquet"
    rs.write_parquet(p_bnd, x, y_bnd, names=("x", "y"), row_group_rows=512, order="none")
    pts_bnd = rs.read_parquet(p_bnd)

    live_refs = []
    peak_live = 0
    orig_read = pts_bnd.read

    def tracked_read(name, groups=None):
        nonlocal peak_live
        arr = orig_read(name, groups)

        class _TrackedArray(np.ndarray):
            pass

        tracked = arr.view(_TrackedArray)
        live_refs.append(weakref.ref(tracked))
        gc.collect()
        alive = sum(1 for r in live_refs if r() is not None)
        peak_live = max(peak_live, alive)
        return tracked

    pts_bnd.read = tracked_read
    split_bnd = ParquetCurveSource(pts_bnd, "x", "y", batch_rows=1024)
    out_bnd = split_bnd.downsample(x_range=None, n_out=1000, algorithm="lttb")
    assert len(out_bnd["x"]) == 1000
    # 10 batches = 20 x/y reads per pass; peak live read buffers must stay <= 4 (never 20).
    assert peak_live <= 4, f"boundary NaNs retained {peak_live} batch buffers simultaneously"

    # 2. Concentrated gaps (300 breaks in first 600 rows) retain all 300 breaks and
    # match unsplit output index-for-index across all four algorithms.
    y_conc = np.sin(x)
    y_conc[1:601:2] = np.nan
    p_conc = tmp_path / "conc_gaps.parquet"
    rs.write_parquet(p_conc, x, y_conc, names=("x", "y"), row_group_rows=512, order="none")
    pts_conc = rs.read_parquet(p_conc)
    split_conc = ParquetCurveSource(pts_conc, "x", "y", batch_rows=1024)
    unsplit_conc = ParquetCurveSource(pts_conc, "x", "y", batch_rows=11_000)

    for alg in ("lttb", "minmax", "m4", "minmax-lttb"):
        got = split_conc.downsample(x_range=None, n_out=1000, algorithm=alg)
        want = unsplit_conc.downsample(x_range=None, n_out=1000, algorithm=alg)
        assert np.count_nonzero(np.isnan(got["y"])) == 300, f"{alg} lost interior breaks"
        np.testing.assert_array_equal(got["x"], want["x"])
        np.testing.assert_array_equal(np.isnan(got["y"]), np.isnan(want["y"]))

    # 3. Gap-free series with uneven row groups matches unsplit exactly for all 4 algorithms.
    y_clean = np.sin(x * 0.03) + 0.4 * np.cos(x * 0.17)
    p_clean = tmp_path / "clean_uneven.parquet"
    rs.write_parquet(p_clean, x, y_clean, names=("x", "y"), row_group_rows=700, order="none")
    pts_clean = rs.read_parquet(p_clean)
    split_clean = ParquetCurveSource(pts_clean, "x", "y", batch_rows=1024)
    unsplit_clean = ParquetCurveSource(pts_clean, "x", "y", batch_rows=11_000)
    for alg in ("lttb", "minmax", "m4", "minmax-lttb"):
        got = split_clean.downsample(x_range=None, n_out=1000, algorithm=alg)
        want = unsplit_clean.downsample(x_range=None, n_out=1000, algorithm=alg)
        np.testing.assert_array_equal(got["x"], want["x"], err_msg=f"{alg} split vs unsplit mismatch")


@needs_rs
def test_descending_curve_falls_back_cleanly_after_register(session_doc, tmp_path):
    # Registering DatashaderCurvePlot must not break existing large descending/unsorted
    # in-memory curves; raw kernels and explicit unsorted Parquet remain strict.
    rs = pytest.importorskip("datashader_rs")
    n = 100_001
    x_desc = np.arange(n, 0, -1, dtype=np.float64)
    y = np.sin(x_desc * 0.01)

    curve = hv.Curve((x_desc, y), "x", "y")
    plot = served_plot(curve, session_doc)
    assert curve_controllers(plot) == []
    assert len(plot.handles["source"].data["x"]) == n
    assert plot.handles["source"].data["x"][0] == pytest.approx(float(n))

    # Raw kernel remains strict.
    with pytest.raises(ValueError, match="sorted"):
        rs.lttb(x_desc, y, 100)

    # Explicit unsorted Parquet source remains strict.
    p = tmp_path / "unsorted.parquet"
    rs.write_parquet(p, x_desc[:2000], y[:2000], names=("x", "y"), row_group_rows=500, order="none")
    with pytest.raises(ValueError, match="sorted"):
        served_plot(hv.Curve((np.empty(0), np.empty(0)), "x", "y").opts(source=(str(p), "x", "y")), session_doc)


@needs_rs
def test_hover_sanitized_fields_and_overlay_dims(session_doc):
    # Tooltip fields needing sanitization and NdOverlay dims must exist in CDS on
    # both initial render and live zoom responses.
    n = 10_000
    x = np.arange(n, dtype=np.float64)
    y = np.sin(x * 0.05)
    hover_id = 2.0 * x
    curve = hv.Curve((x, y, hover_id), "Elapsed time", ["Signal", "Hover ID"]).opts(
        tools=["hover"], downsample_threshold=100, n_out=50
    )
    plot = served_plot(curve, session_doc)
    (ctrl,) = curve_controllers(plot)
    ctrl._downsample_background = False

    tooltips = plot.handles["hover"].tooltips
    requested_fields = {m.group(1) for _, spec in tooltips for m in re.finditer(r"@\{([^}]+)\}", spec)}
    assert {"Elapsed_time", "Signal", "Hover_ID"}.issubset(requested_fields)

    # Initial render supplies all sanitized tooltip fields aligned to selected rows.
    init_data = plot.handles["source"].data
    assert requested_fields.issubset(init_data.keys())
    np.testing.assert_array_equal(init_data["Elapsed_time"], init_data["Elapsed time"])
    np.testing.assert_array_equal(init_data["Hover_ID"], 2.0 * init_data["Elapsed time"])

    # Live zoom response also supplies all sanitized tooltip fields.
    ctrl._answer(dict(id=1, generation=ctrl.generation, x_range=[1000.0, 2000.0], n_out=40, algorithm="lttb"))
    live_data = ctrl.downsample_response["data"]
    assert requested_fields.issubset(live_data.keys())
    np.testing.assert_array_equal(live_data["Elapsed_time"], live_data["Elapsed time"])
    np.testing.assert_array_equal(live_data["Hover_ID"], 2.0 * live_data["Elapsed time"])

    # NdOverlay with spaced kdim supplies overlay_dims column on initial and live responses.
    ov = hv.NdOverlay(
        {
            "Series A": hv.Curve((x, y), "Elapsed time", "Signal").opts(
                tools=["hover"], downsample_threshold=100, n_out=40
            )
        },
        kdims=["Group name"],
    )
    ov_plot = served_plot(ov, session_doc)
    sub = next(iter(ov_plot.subplots.values()))
    (ov_ctrl,) = curve_controllers(sub)
    ov_ctrl._downsample_background = False
    assert "Group_name" in sub.handles["source"].data
    assert sub.handles["source"].data["Group_name"][0] == "Series A"
    ov_ctrl._answer(dict(id=1, generation=ov_ctrl.generation, x_range=[100.0, 500.0], n_out=25, algorithm="lttb"))
    assert "Group_name" in ov_ctrl.downsample_response["data"]
    assert len(ov_ctrl.downsample_response["data"]["Group_name"]) == len(ov_ctrl.downsample_response["data"]["Signal"])


@needs_rs
def test_parquet_categorical_hover_shows_labels(session_doc, tmp_path):
    import datashader_rs as rs

    n = 4096
    x = np.arange(float(n))
    y = np.sin(x / 50)
    labels = np.array(["even", "odd", "third"], dtype=object)
    codes = np.arange(n) % 3
    codes[::7] = -1
    cat = pd.Categorical.from_codes(codes, labels)
    want = np.where(codes >= 0, labels[np.maximum(codes, 0)], None)
    p = tmp_path / "cat.parquet"
    rs.write_parquet(p, x, y, names=("x", "y"), columns={"category": cat}, row_group_rows=256, order="none")
    pts = rs.read_parquet(p)

    def check(data):
        rows = np.asarray(data["x"], dtype=np.int64)
        assert len(rows) > 2
        got = np.asarray(data["category"], dtype=object)
        missing = codes[rows] < 0
        assert all(isinstance(v, float) and np.isnan(v) for v in got[missing])
        assert list(got[~missing]) == list(want[rows][~missing])

    # Batches smaller than the view stream; larger ones gather once.
    for batch_rows in (512, 2 * n):
        src = ParquetCurveSource(pts, "x", "y", extra_columns={"category": "category"}, batch_rows=batch_rows)
        for algorithm in ("lttb", "minmax", "m4", "minmax-lttb"):
            check(src.downsample(x_range=None, n_out=200, algorithm=algorithm))
            check(src.downsample(x_range=(1000.0, 1500.0), n_out=200, algorithm=algorithm))

    # The served Parquet and in-memory sampled lines carry the same labels and missing values
    # as a plain CurvePlot (NaN, not the string 'nan').
    empty = pd.DataFrame({"x": np.empty(0), "y": np.empty(0), "category": pd.Categorical([], labels)})
    df = pd.DataFrame({"x": x, "y": y, "category": cat})
    plain_cat = (
        served_plot(
            hv.Curve(df, "x", ["y", "category"]).opts(tools=["hover"], downsample_threshold=None),
            session_doc,
        )
        .handles["source"]
        .data["category"]
    )
    opts = dict(tools=["hover"], n_out=200, downsample_threshold=100)
    initial, zoomed = [], []
    for curve in (
        hv.Curve(empty, "x", ["y", "category"]).opts(source=str(p), **opts),
        hv.Curve(df, "x", ["y", "category"]).opts(**opts),
    ):
        plot = served_plot(curve, session_doc)
        initial.append(plot.handles["source"].data)
        (ctrl,) = curve_controllers(plot)
        ctrl._downsample_background = False
        ctrl._answer(dict(id=1, generation=ctrl.generation, x_range=[1000.0, 1500.0], n_out=200, algorithm="lttb"))
        zoomed.append(ctrl.downsample_response["data"])
    for pq_data, mem_data in (initial, zoomed):
        np.testing.assert_array_equal(pq_data["x"], mem_data["x"])
        rows = np.asarray(pq_data["x"], dtype=np.int64)
        missing = codes[rows] < 0
        assert missing.any()
        for data in (pq_data, mem_data):
            col = data["category"]
            assert isinstance(col, list)
            for idx, (got_v, row) in enumerate(zip(col, rows, strict=True)):
                plain_v = plain_cat[row]
                if missing[idx]:
                    assert isinstance(got_v, float) and np.isnan(got_v)
                    assert isinstance(plain_v, float) and np.isnan(plain_v)
                else:
                    assert got_v == want[row] == plain_v

    # Step interpolation also keeps missing categories as NaN, not 'nan'.
    step_plot = served_plot(
        hv.Curve(df, "x", ["y", "category"]).opts(interpolation="steps-post", **opts),
        session_doc,
    )
    step_cat = step_plot.handles["source"].data["category"]
    assert isinstance(step_cat, list)
    assert any(isinstance(v, float) and np.isnan(v) for v in step_cat)
    assert "nan" not in step_cat


@needs_rs
def test_temporal_bounds_precision_and_inverted_holomap_switch(session_doc):
    # 1. 1 ms datetime64[ns] samples starting at 2025-01-01 preserve both neighbours from Bokeh ms floats.
    t0 = np.datetime64("2025-01-01T00:00:00", "ns")
    ts_ns = t0 + np.arange(30, dtype=np.int64) * np.timedelta64(1, "ms")
    y_ns = np.arange(30, dtype=np.float64)
    cds_ns = CurveDataSource({"t": ts_ns, "y": y_ns}, "t", "y")
    out_ns = cds_ns.downsample(x_range=(1735689600003.0, 1735689600013.0), n_out=30, algorithm="lttb")
    np.testing.assert_array_equal(out_ns["y"], np.arange(2.0, 15.0))

    # 2. datetime64[s] bounds 1500..2500 ms with neighbors=False return only [2], not [1, 2].
    ts_s = np.arange(0, 5, dtype="datetime64[s]")
    cds_s = CurveDataSource({"t": ts_s, "y": np.arange(5.0)}, "t", "y")
    xr_s = _convert_x_range(ts_s.dtype, (1500.0, 2500.0))
    assert cds_s._prepared_x.visible_range(xr_s, neighbors=False) == (2, 3)

    # 3. Two-frame datetime64[ms] HoloMap with invert_xaxis=True switches frames cleanly.
    t_ms = np.datetime64("2025-01-01T00:00:00", "ms") + np.arange(1000, dtype=np.int64) * np.timedelta64(100, "ms")
    hm = hv.HoloMap(
        {
            i: hv.Curve((t_ms, np.sin(np.arange(1000.0)) + i * 5.0), "t", "y").opts(
                downsample_threshold=100, n_out=50, invert_xaxis=True
            )
            for i in range(2)
        },
        kdims="i",
    )
    plot = served_plot(hm, session_doc)
    plot.update((1,))
    assert len(plot.handles["source"].data["y"]) == 50


@needs_rs
def test_browser_late_response_dropped_and_no_cds_upload(browser, tmp_path):
    # - A late response for [10000, 20000] arriving during the debounce of a pan to [90000, 100000]
    #   must be dropped as stale without blanking the new viewport.
    # - Accepted responses must repaint the line without uploading source.data back to Python.
    app = tmp_path / "stale_ws_app"
    app.mkdir()
    (app / "main.py").write_text(
        textwrap.dedent("""
        import time
        import numpy as np
        from bokeh.plotting import curdoc, figure
        from datashader_bokeh.curve import CurveDataSource, add_curve

        n = 100_000
        x = np.arange(n, dtype=np.float64)
        y = np.sin(x * 0.001)
        p = figure(width=600, height=300, x_range=(0, n - 1))
        line, ctrl = add_curve(p, {"x": x, "y": y}, "x", "y", server_threshold=100, n_out=200)
        src = CurveDataSource({"x": x, "y": y}, "x", "y")

        def delayed_answer(req):
            # Delay responses for the [10000, 20000] range so a pan to [90000, 100000] overtakes it.
            lo, hi = req["x_range"]
            if 9000.0 <= lo <= 11000.0 and 19000.0 <= hi <= 21000.0:
                time.sleep(0.25)
            return src.downsample(
                x_range=req["x_range"],
                n_out=req["n_out"],
                algorithm=req["algorithm"],
                minmax_ratio=req["minmax_ratio"],
            )

        ctrl.on_downsample_request(delayed_answer, background=True)
        curdoc().add_root(p)
        """)
    )
    with bokeh_serve(app) as (url, _):
        outbound_frames = []
        page = open_raw(browser, url, sent=outbound_frames)
        try:
            page.wait_for_function(
                """() => {
                    const pv = Object.values(window.Bokeh?.index?.roots ?? {})[0]
                    if (!pv?.renderer_views) return false
                    const cv = Array.from(pv.renderer_views.values()).find(v => v.model.type.endsWith('DatashaderCurve'))
                    return cv != null && cv.stats.responses >= 1
                }""",
                timeout=15000,
            )
            outbound_frames.clear()

            # Pan to [10000, 20000] (server delays 250ms), wait until request is sent, then pan to
            # [90000, 100000] ~200ms after sending so response 1 arrives during the new 50ms debounce.
            result = page.evaluate("""() => new Promise((resolve) => {
                const pv = Object.values(window.Bokeh.index.roots)[0]
                const cv = Array.from(pv.renderer_views.values()).find(v => v.model.type.endsWith('DatashaderCurve'))
                const saw_wrong = []
                const check_data = () => {
                    const xs = cv.model.source.data.x
                    if (xs && xs.length > 0 && xs[0] >= 9900 && xs[0] <= 10100) {
                        saw_wrong.push(xs[0])
                    }
                }
                cv.model.source.properties.data.change.connect(check_data)
                const req0 = cv.stats.requests
                pv.model.x_range.setv({start: 10000, end: 20000})
                const waitSent = () => {
                    if (cv.stats.requests > req0) {
                        setTimeout(() => {
                            const respBefore = cv.stats.responses
                            pv.model.x_range.setv({start: 90000, end: 100000})
                            const waitDone = () => {
                                const xs = cv.model.source.data.x
                                if (cv.stats.responses > respBefore && xs && xs[0] >= 89990 && xs[xs.length - 1] <= 100010) {
                                    resolve({
                                        stale: cv.stats.stale,
                                        saw_wrong,
                                        first_x: xs[0],
                                        last_x: xs[xs.length - 1],
                                        len: xs.length,
                                    })
                                    return
                                }
                                setTimeout(waitDone, 10)
                            }
                            waitDone()
                        }, 200)
                        return
                    }
                    setTimeout(waitSent, 5)
                }
                waitSent()
            })""")
            assert result["saw_wrong"] == [], f"Late response overwrote viewport: {result}"
            assert result["stale"] >= 1, f"Late response was not counted as stale: {result}"
            assert result["first_x"] == pytest.approx(89999.0)
            assert result["last_x"] == pytest.approx(99999.0)
            assert result["len"] == 200

            # Verify no outbound PATCH-DOC uploaded ColumnDataSource.data back to Python.
            text_frames = [f for f in outbound_frames if isinstance(f, str)]
            binary_frames = [f for f in outbound_frames if isinstance(f, (bytes, bytearray))]
            cds_uploads = [f for f in text_frames if '"attr":"data"' in f or '"attr": "data"' in f]
            assert cds_uploads == [], f"Browser uploaded source.data back to Python: {cds_uploads}"
            assert binary_frames == [], f"Unexpected binary WebSocket upload frames: {len(binary_frames)}"
            assert not page.errors
        finally:
            page.close()


@needs_rs
def test_streamed_lttb_non_finite_areas_independent_of_batch_size(tmp_path):
    # An inf makes every area in the first bucket NaN; the chosen row and its coordinates must
    # not depend on where batches split.
    import datashader_rs as rs

    x = np.arange(1026.0)
    y = np.sin(x)
    y[0] = np.inf
    p = tmp_path / "inf.parquet"
    rs.write_parquet(p, x, y, names=("x", "y"), row_group_rows=512, order="none")
    pts = rs.read_parquet(p)
    for n_out in (4, 7, 30):
        ref = CurveDataSource({"x": x, "y": y}, "x", "y").downsample(x_range=None, n_out=n_out)["x"]
        np.testing.assert_array_equal(ref, x[rs.lttb(x, y, n_out)])
        for batch_rows in (512, 1024, 2000):
            got = ParquetCurveSource(pts, "x", "y", batch_rows=batch_rows).downsample(x_range=None, n_out=n_out)
            np.testing.assert_array_equal(got["x"], ref, err_msg=f"n_out={n_out} batch_rows={batch_rows}")


@needs_rs
def test_streamed_minmax_lttb_offset_golden(tmp_path):
    # tsdownsample 0.1.5.1 golden on epoch-scale x, where an expanded triangle area cancels.
    import datashader_rs as rs

    i = np.arange(400.0)
    x = 1.7e12 + i
    y = 1e5 + np.sin(0.37 * i) + 0.5 * np.sin(0.051 * i)
    want = [0, 4, 38, 47, 72, 98, 123, 131, 157, 183, 208, 233, 242, 267, 293, 318, 329, 369, 378, 399]
    p = tmp_path / "offset.parquet"
    rs.write_parquet(p, x, y, names=("x", "y"), row_group_rows=64, order="none")
    pts = rs.read_parquet(p)
    kw = dict(x_range=None, n_out=20, algorithm="minmax-lttb", minmax_ratio=4)
    np.testing.assert_array_equal(CurveDataSource({"x": x, "y": y}, "x", "y").downsample(**kw)["x"], x[want])
    for batch_rows in (64, 128, 1000):
        got = ParquetCurveSource(pts, "x", "y", batch_rows=batch_rows).downsample(**kw)
        np.testing.assert_array_equal(got["x"], x[want], err_msg=f"batch_rows={batch_rows}")


@needs_rs
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_streamed_lttb_matches_native_in_column_precision(tmp_path, dtype):
    import datashader_rs as rs

    n = 6000
    x = (1e6 + np.arange(n) * 0.37).astype(dtype)
    y = (np.sin(np.arange(n) * 0.01) * 1e3 + np.cos(np.arange(n) * 0.7)).astype(dtype)
    p = tmp_path / "prec.parquet"
    rs.write_parquet(p, x, y, names=("x", "y"), row_group_rows=300, order="none")
    pts = rs.read_parquet(p)
    for n_out in (3, 25, 400):
        want = x[rs.lttb(x, y, n_out)]
        for batch_rows in (700, 10_000):
            got = ParquetCurveSource(pts, "x", "y", batch_rows=batch_rows).downsample(x_range=None, n_out=n_out)
            np.testing.assert_array_equal(got["x"], want, err_msg=f"n_out={n_out} batch_rows={batch_rows}")


@needs_rs
@pytest.mark.parametrize("algorithm", ["lttb", "minmax", "m4", "minmax-lttb"])
def test_tight_gap_budget_draws_segments_on_every_path(tmp_path, algorithm):
    import datashader_rs as rs

    x = np.arange(1200.0)
    y = np.sin(x)
    y[99::100] = np.nan
    p = tmp_path / "gaps.parquet"
    rs.write_parquet(p, x, y, names=("x", "y"), row_group_rows=128, order="none")
    pts = rs.read_parquet(p)
    sources = [
        CurveDataSource({"x": x, "y": y}, "x", "y"),
        ParquetCurveSource(pts, "x", "y", batch_rows=4096),
        ParquetCurveSource(pts, "x", "y", batch_rows=256),
    ]
    for n_out in (20, 40):
        outs = [src.downsample(x_range=None, n_out=n_out, algorithm=algorithm) for src in sources]
        for out in outs:
            xs, ys = out["x"], out["y"]
            assert len(xs) <= n_out
            finite = ~np.isnan(ys)
            pairs = np.flatnonzero(finite[:-1] & finite[1:])
            assert len(pairs) >= min((n_out + 1) // 3, 12), f"{algorithm} n_out={n_out}: {len(pairs)} segments"
            for i in pairs:
                lo, hi = int(xs[i]), int(xs[i + 1])
                assert not np.isnan(y[lo : hi + 1]).any(), "segment bridges a gap"
        for out in outs[1:]:
            np.testing.assert_array_equal(out["x"], outs[0]["x"])


@needs_rs
def test_minmax_lttb_candidates_capped_on_server(tmp_path, monkeypatch):
    import datashader_rs as rs

    monkeypatch.setattr(curve_mod, "MAX_MINMAX_CANDIDATES", 1000)
    n = 10_240
    x = np.arange(n, dtype=np.float64)
    y = np.sin(x * 0.01) + np.cos(x * 0.37)
    p = tmp_path / "cand.parquet"
    rs.write_parquet(p, x, y, names=("x", "y"), row_group_rows=512, order="none")
    pts = rs.read_parquet(p)

    taken: list[int] = []
    orig_take = pts.take

    def take(name, rows, **kw):
        taken.append(len(rows))
        return orig_take(name, rows, **kw)

    pts.take = take
    bins: list[int] = []
    orig_init = curve_mod._BinScanTask.__init__

    def init(self, *args, **kw):
        orig_init(self, *args, **kw)
        bins.append(self.nb_bins)

    monkeypatch.setattr(curve_mod._BinScanTask, "__init__", init)
    src = ParquetCurveSource(pts, "x", "y", batch_rows=1024)
    out = src.downsample(x_range=None, n_out=100, algorithm="minmax-lttb", minmax_ratio=99)
    assert len(out["x"]) == 100
    # Ratio 99 asks for 9,900 candidates; the cap of 1,000 allows ratio 10 at n_out=100.
    assert bins and max(bins) <= 500
    assert taken and max(taken) <= 1002
    want = curve_mod.CurveDataSource({"x": x, "y": y}, "x", "y").downsample(
        x_range=None, n_out=100, algorithm="minmax-lttb", minmax_ratio=99
    )
    np.testing.assert_array_equal(out["x"], want["x"])
    np.testing.assert_array_equal(out["x"], x[rs.minmax_lttb(x, y, 100, minmax_ratio=10)])


def _assert_no_line_through_gap(xs, ys, gap):
    """No finite vertex inside ``gap`` and no finite segment spanning it."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    finite = ~np.isnan(ys)
    lo_gap, hi_gap = gap
    assert not np.any(finite & (xs >= lo_gap) & (xs < hi_gap)), xs[finite & (xs >= lo_gap) & (xs < hi_gap)]
    seg = np.flatnonzero(finite[:-1] & finite[1:])
    a, b = np.minimum(xs[seg], xs[seg + 1]), np.maximum(xs[seg], xs[seg + 1])
    bridging = (a < hi_gap) & (b > lo_gap)
    assert not np.any(bridging), list(zip(a[bridging], b[bridging], strict=True))


@needs_rs
@pytest.mark.parametrize("interpolation", ["steps-pre", "steps-post", "steps-mid"])
def test_steps_never_draw_through_gaps(session_doc, tmp_path, interpolation):
    import datashader_rs as rs

    x = np.arange(1000.0)
    y = np.sin(x)
    y[110:890] = np.nan
    gap = (109.5, 890.0) if interpolation == "steps-mid" else (110.0, 890.0)
    path = tmp_path / "gap.parquet"
    rs.write_parquet(path, x, y, names=("x", "y"), row_group_rows=64, order="none")
    opts = dict(downsample_threshold=100, n_out=20, interpolation=interpolation)
    for curve in (
        hv.Curve((x, y), "x", "y").opts(**opts),
        hv.Curve((np.empty(0), np.empty(0)), "x", "y").opts(source=str(path), **opts),
    ):
        plot = served_plot(curve, session_doc)
        (ctrl,) = curve_controllers(plot)
        ctrl._downsample_background = False
        data = plot.handles["source"].data
        _assert_no_line_through_gap(data["x"], data["y"], gap)
        assert np.count_nonzero(~np.isnan(np.asarray(data["y"], dtype=float))) > 10
        for req_id, xr in enumerate(([0.0, 999.0], [50.0, 950.0], [100.0, 900.0]), start=1):
            ctrl._answer(dict(id=req_id, generation=ctrl.generation, x_range=xr, n_out=20, algorithm="lttb"))
            resp = ctrl.downsample_response["data"]
            _assert_no_line_through_gap(resp["x"], resp["y"], gap)


@needs_rs
def test_sampled_curves_keep_their_own_source_in_shared_layouts(session_doc):
    from datashader_bokeh.holoviews import DatashaderCurvePlot

    x = np.arange(1000.0)
    df = pd.DataFrame({"x": x, "y": np.sin(x), "z": np.cos(x)})
    opts = dict(downsample_threshold=100, n_out=20)
    layout = (hv.Curve(df, "x", "y").opts(**opts) + hv.Curve(df, "x", "z").opts(**opts)).opts(shared_datasource=True)
    plot = served_plot(layout, session_doc)
    subplots = plot.traverse(lambda p: p, [DatashaderCurvePlot])
    assert len(subplots) == 2
    sources = [p.handles["source"] for p in subplots]
    assert sources[0] is not sources[1]
    for p, col, fn in zip(subplots, ("y", "z"), (np.sin, np.cos), strict=True):
        data = p.handles["source"].data
        assert len(data["x"]) == len(data[col]) == 20
        np.testing.assert_allclose(data[col], fn(np.asarray(data["x"])))
        (ctrl,) = curve_controllers(p)
        assert ctrl.source is p.handles["source"]
        ctrl._downsample_background = False
        ctrl._answer(dict(id=1, generation=ctrl.generation, x_range=[100.0, 300.0], n_out=30, algorithm="lttb"))
        resp = ctrl.downsample_response["data"]
        assert set(resp) == {"x", col}
        np.testing.assert_allclose(resp[col], fn(np.asarray(resp["x"])))

    # Below the threshold, HoloViews' normal source sharing is unchanged.
    small = (hv.Curve(df, "x", "y") + hv.Curve(df, "x", "z")).opts(shared_datasource=True)
    small_plot = served_plot(small, session_doc)
    small_sources = [p.handles["source"] for p in small_plot.traverse(lambda p: p, [DatashaderCurvePlot])]
    assert small_sources[0] is small_sources[1]


@needs_rs
def test_dynamic_curves_crossing_the_threshold_keep_their_own_source(session_doc):
    from datashader_bokeh.holoviews import DatashaderCurvePlot

    def frame(n):
        x = np.arange(float(n))
        return pd.DataFrame({"x": x, "y": np.sin(x), "z": np.cos(x)})

    frames = {0: frame(50), 1: frame(1000), 2: frame(60)}
    opts = dict(downsample_threshold=100, n_out=20)
    dmaps = [
        hv.DynamicMap(lambda i, col=col: hv.Curve(frames[i], "x", col).opts(**opts), kdims="i").redim.values(
            i=[0, 1, 2]
        )
        for col in ("y", "z")
    ]
    layout = (dmaps[0] + dmaps[1]).opts(shared_datasource=True)
    plot = served_plot(layout, session_doc)
    subplots = plot.traverse(lambda p: p, [DatashaderCurvePlot])
    assert len(subplots) == 2

    def check(n_rows):
        sources = [p.handles["source"] for p in subplots]
        assert sources[0] is not sources[1]
        for p, col, fn in zip(subplots, ("y", "z"), (np.sin, np.cos), strict=True):
            data = p.handles["source"].data
            assert len(data["x"]) == len(data[col]) == n_rows
            np.testing.assert_allclose(data[col], fn(np.asarray(data["x"], dtype=float)))

    check(50)
    plot.update((1,))
    check(20)
    for p, col, fn in zip(subplots, ("y", "z"), (np.sin, np.cos), strict=True):
        (ctrl,) = [c for c in curve_controllers(p) if c.source is p.handles["source"]]
        ctrl._downsample_background = False
        ctrl._answer(dict(id=1, generation=ctrl.generation, x_range=[100.0, 300.0], n_out=30, algorithm="lttb"))
        resp = ctrl.downsample_response["data"]
        assert set(resp) == {"x", col}
        np.testing.assert_allclose(resp[col], fn(np.asarray(resp["x"])))
    plot.update((2,))
    check(60)


@needs_rs
def test_dynamic_curves_none_threshold_later_parquet_source_keep_own_source(session_doc, tmp_path):
    import datashader_rs as rs

    from datashader_bokeh.holoviews import DatashaderCurvePlot

    x = np.arange(500.0)
    df0 = pd.DataFrame({"x": x[:50], "y": np.sin(x[:50]), "z": np.cos(x[:50])})
    df2 = pd.DataFrame({"x": x[:60], "y": np.sin(x[:60]), "z": np.cos(x[:60])})
    paths = {}
    for col, fn in (("y", np.sin), ("z", np.cos)):
        path = tmp_path / f"{col}.parquet"
        rs.write_parquet(path, x, fn(x), names=("x", col), row_group_rows=128, order="none")
        paths[col] = str(path)

    def make_dmap(col):
        empty = pd.DataFrame({"x": np.empty(0), col: np.empty(0)})

        def fn(i):
            if i == 0:
                return hv.Curve(df0, "x", col).opts(downsample_threshold=None, n_out=20)
            if i == 1:
                return hv.Curve(empty, "x", col).opts(downsample_threshold=None, source=paths[col], n_out=20)
            return hv.Curve(df2, "x", col).opts(downsample_threshold=None, n_out=20)

        return hv.DynamicMap(fn, kdims="i").redim.values(i=[0, 1, 2])

    layout = (make_dmap("y") + make_dmap("z")).opts(shared_datasource=True)
    plot = served_plot(layout, session_doc)
    subplots = plot.traverse(lambda p: p, [DatashaderCurvePlot])
    assert len(subplots) == 2

    def check(n_rows):
        sources = [p.handles["source"] for p in subplots]
        assert sources[0] is not sources[1]
        for p, col, fn in zip(subplots, ("y", "z"), (np.sin, np.cos), strict=True):
            data = p.handles["source"].data
            assert len(data["x"]) == len(data[col]) == n_rows
            np.testing.assert_allclose(data[col], fn(np.asarray(data["x"], dtype=float)))

    check(50)
    plot.update((1,))
    check(20)
    for p, col, fn in zip(subplots, ("y", "z"), (np.sin, np.cos), strict=True):
        (ctrl,) = [c for c in curve_controllers(p) if c.source is p.handles["source"]]
        ctrl._downsample_background = False
        ctrl._answer(dict(id=1, generation=ctrl.generation, x_range=[100.0, 300.0], n_out=30, algorithm="lttb"))
        resp = ctrl.downsample_response["data"]
        assert set(resp) == {"x", col}
        np.testing.assert_allclose(resp[col], fn(np.asarray(resp["x"])))
    plot.update((2,))
    check(60)


@needs_rs
def test_overlay_without_legend_downsamples_each_curve(session_doc, tmp_path):
    import datashader_rs as rs

    from datashader_bokeh.holoviews import DatashaderCurvePlot

    x = np.arange(1000.0)
    opts = dict(downsample_threshold=100, rasterize_threshold=None, n_out=20)
    overlay = hv.NdOverlay({i: hv.Curve((x, np.sin(x) + i), "x", "y").opts(**opts) for i in range(2)}).opts(
        show_legend=False
    )
    paths = []
    for i in range(2):
        path = tmp_path / f"c{i}.parquet"
        rs.write_parquet(path, x, np.sin(x) + i, names=("x", "y"), row_group_rows=128, order="none")
        paths.append(str(path))
    pq_overlay = hv.NdOverlay(
        {i: hv.Curve((np.empty(0), np.empty(0)), "x", "y").opts(source=paths[i], **opts) for i in range(2)}
    ).opts(show_legend=False)
    for obj in (overlay, pq_overlay):
        plot = served_plot(obj, session_doc)
        assert not plot.batched
        subplots = plot.traverse(lambda p: p, [DatashaderCurvePlot])
        assert len(subplots) == 2
        for i, p in enumerate(subplots):
            data = p.handles["source"].data
            assert len(data["x"]) == 20
            np.testing.assert_allclose(data["y"], np.sin(np.asarray(data["x"])) + i)
            assert p.handles["curve_controller"].source is p.handles["source"]
        assert len(curve_controllers(plot)) == 2


@needs_rs
def test_unsupported_int64_y_falls_back_after_register(session_doc):
    import datashader_rs as rs

    from datashader_bokeh.holoviews import DatashaderCurvePlot

    n = 100_001
    x = np.linspace(0.0, 1.0, n)
    y = np.arange(n, dtype=np.int64)
    y[-1] = 2**54
    plot = served_plot(hv.Curve((x, y), "x", "y"), session_doc)
    assert isinstance(plot, DatashaderCurvePlot)
    assert curve_controllers(plot) == []
    assert len(plot.handles["source"].data["x"]) == n
    # Raw kernels keep the strict precision error.
    with pytest.raises(ValueError, match="2\\*\\*53"):
        rs.lttb(x, y, 100)


@needs_rs
@pytest.mark.parametrize("invert_axes", [False, True])
def test_add_curve_follows_named_ranges(invert_axes):
    x = np.arange(1000.0)
    y = np.sin(x)
    p = figure(x_range=(0, 1), y_range=(0, 1))
    dim = "y" if invert_axes else "x"
    setattr(p, f"extra_{dim}_ranges", {"ticks": Range1d(450, 480)})
    kw = {f"{dim}_range_name": "ticks"}
    line, ctrl = add_curve(
        p, {"x": x, "y": y}, "x", "y", server_threshold=100, n_out=200, invert_axes=invert_axes, **kw
    )
    assert getattr(ctrl, f"{dim}_range_name") == "ticks"
    assert getattr(line, f"{dim}_range_name") == "ticks"
    # The initial line covers the visible named range plus one neighbour on each side.
    np.testing.assert_array_equal(line.data_source.data["x"], np.arange(449.0, 482.0))

    # A named DataRange1d is replaced by the data extent; the default ranges are untouched.
    p2 = figure(x_range=(0, 1), y_range=(0, 1))
    setattr(p2, f"extra_{dim}_ranges", {"ticks": DataRange1d()})
    add_curve(p2, {"x": x, "y": y}, "x", "y", server_threshold=100, n_out=200, invert_axes=invert_axes, **kw)
    named = getattr(p2, f"extra_{dim}_ranges")["ticks"]
    assert (named.start, named.end) == (0.0, 999.0)
    assert (p2.x_range.start, p2.x_range.end) == (0, 1)

    with pytest.raises(ValueError, match="no x range named 'missing'"):
        add_curve(figure(), {"x": x, "y": y}, "x", "y", server_threshold=100, x_range_name="missing")


@needs_rs
@pytest.mark.parametrize(
    ("values", "lo", "hi"),
    [
        (["2024-01-05", "2024-01-01", "2024-01-09", "2024-01-03"], "2024-01-01", "2024-01-09"),
        (["2024-01-09", "2024-01-07", "2024-01-05", "2024-01-03"], "2024-01-03", "2024-01-09"),
        (["NaT", "2024-01-05", "2024-01-02", "NaT"], "2024-01-02", "2024-01-05"),
        (["2024-01-04"] * 4, "2024-01-04", "2024-01-04"),
    ],
)
def test_add_curve_temporal_y_autorange(values, lo, hi):
    y = np.resize(np.array(values, dtype="datetime64[D]"), 400)
    x = np.arange(400.0)
    p = figure()
    add_curve(p, {"x": x, "y": y}, "x", "y", server_threshold=100, n_out=50)
    ms = lambda d: float(np.datetime64(d, "ms").astype(np.int64))  # noqa: E731
    assert p.y_range.start < ms(lo) <= ms(hi) < p.y_range.end
    if lo == hi:
        assert p.y_range.end - p.y_range.start == 86_400_000.0
    else:
        np.testing.assert_allclose(p.y_range.start, ms(lo) - 0.05 * (ms(hi) - ms(lo)))


@needs_rs
def test_parquet_curve_source_rejects_non_float_coordinates(tmp_path):
    import datashader_rs as rs

    n = 2048
    path = tmp_path / "int_y.parquet"
    rs.write_parquet(
        path,
        np.arange(n, dtype=np.float64),
        np.arange(n, dtype=np.float64),
        columns={
            "count": (np.arange(n) % 97).astype(np.int64),
            "cat": (np.arange(n) % 3, ["a", "b", "c"]),
        },
        order="none",
        row_group_rows=512,
    )
    pts = rs.read_parquet(path)
    with pytest.raises(ValueError, match="not float"):
        ParquetCurveSource(pts, "x", "count")
    with pytest.raises(ValueError, match="not float"):
        ParquetCurveSource(pts, "x", "cat")
    with pytest.raises(ValueError, match="not float"):
        ParquetCurveSource(pts, "count", "y")
