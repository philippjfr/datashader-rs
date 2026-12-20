"""Unit and Playwright tests for DatashaderCurvePlot and DatashaderCurve."""

import textwrap
import weakref

import numpy as np
import pandas as pd
import pytest
from bokeh.document import Document

hv = pytest.importorskip("holoviews")

from datashader_bokeh import DatashaderCurve  # noqa: E402
from datashader_bokeh.curve import ParquetCurveSource  # noqa: E402
from helpers import bokeh_serve  # noqa: E402
from test_server_aggregation import open_raw  # noqa: E402

needs_rs = pytest.mark.datashader_rs


@pytest.fixture(scope="module")
def dsh():
    hv.extension("bokeh")
    import datashader_bokeh.holoviews as dsh

    return dsh


@pytest.fixture(autouse=True)
def registered(dsh):
    dsh.register()
    yield
    dsh.unregister()


class _Session:
    pass


@pytest.fixture
def session_doc():
    doc = Document()
    session = _Session()
    doc._session_context = weakref.ref(session)
    doc._test_session = session
    return doc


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
    ctrl._answer(dict(id=0, x_range=[t0_ms, t1_ms], n_out=80, algorithm="lttb", minmax_ratio=4))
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
    ctrl._answer(dict(id=1, x_range=[420.0, 460.0], n_out=80, algorithm="lttb", minmax_ratio=4))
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
            width=600, height=260, downsample_threshold=5000, algorithm="lttb", n_out=200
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
                ctrl.downsample_response = {id: 0, data: {x: [0, 1], y: [0, 1]}}
                return bigLine.data_source.data.x.length
            }""")
            assert kept == 300
            assert not page.errors
        finally:
            page.close()
