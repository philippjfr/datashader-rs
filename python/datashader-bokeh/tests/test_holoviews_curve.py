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
    # Finding 1: HoloMap with per-frame Parquet sources must render and serve the active frame's file.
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
    # Findings 2, 7, 13: batch boundaries must not drop segments, join across gaps, or over-read extras.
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
    # Finding 8: MinMax must not leave viewport edges blank on flat or non-monotone edge bins.
    from datashader_bokeh.curve import CurveDataSource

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


def test_old_or_absent_datashader_rs_does_not_break_curves(monkeypatch, session_doc, tmp_path):
    # Finding 9: register() must retain CurvePlot when datashader_rs.downsample is missing/absent,
    # and explicit Parquet requests must raise a clear version requirement.
    import sys
    import types

    from holoviews.core.options import Store
    from holoviews.plotting.bokeh.chart import CurvePlot

    import datashader_bokeh.holoviews as dsh_mod

    dsh_mod.unregister()
    try:
        # 1. Old datashader_rs without downsample attribute.
        fake_old = types.ModuleType("datashader_rs")
        monkeypatch.setitem(sys.modules, "datashader_rs", fake_old)
        dsh_mod.register()
        assert Store.registry["bokeh"][hv.Curve] is CurvePlot

        # Normal 100,001-row ascending curve renders without ImportError.
        n = 100_001
        curve = hv.Curve((np.arange(n, dtype=np.float64), np.zeros(n, dtype=np.float64)), "x", "y")
        plot = served_plot(curve, session_doc)
        assert len(plot.handles["source"].data["x"]) == n

        # Explicit Parquet request via DatashaderCurvePlot or add_curve raises clear version requirement.
        from bokeh.plotting import figure

        from datashader_bokeh.curve import add_curve

        with pytest.raises(ImportError, match="datashader-rs"):
            add_curve(figure(), str(tmp_path / "missing.parquet"), "x", "y")

        # 2. Absent datashader_rs.
        dsh_mod.unregister()
        monkeypatch.setitem(sys.modules, "datashader_rs", None)
        dsh_mod.register()
        assert Store.registry["bokeh"][hv.Curve] is CurvePlot
    finally:
        dsh_mod.unregister()


@needs_rs
def test_invert_axes_steps_and_holomap_zoomed_frame_change(session_doc):
    # Finding 10: invert_axes tracks independent axis, steps-post preserved, HoloMap keeps active zoom + generation.
    n = 10_000
    x = np.arange(n, dtype=np.float64)
    y = np.sin(x)

    # 1. invert_axes=True sets controller.invert_axes=True and samples independent dimension.
    inv = hv.Curve((x, y), "x", "y").opts(downsample_threshold=100, n_out=50, invert_axes=True)
    plot_inv = served_plot(inv, session_doc)
    (ctrl_inv,) = curve_controllers(plot_inv)
    assert ctrl_inv.invert_axes is True
    assert plot_inv.handles["source"].data["x"][-1] == pytest.approx(9999.0)

    # 2. steps-post above threshold falls back to CurvePlot so step vertices are preserved (2*n - 1).
    steps = hv.Curve((x[:500], y[:500]), "x", "y").opts(downsample_threshold=100, interpolation="steps-post")
    plot_steps = served_plot(steps, session_doc)
    assert curve_controllers(plot_steps) == []
    assert len(plot_steps.handles["source"].data["x"]) == 2 * 500 - 1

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
    # Finding 11: root removal + GC, session teardown, and callback replacement during in-flight call.
    import gc
    import threading
    import time

    from bokeh.plotting import figure

    from datashader_bokeh.curve import add_curve

    # 1. Root removal stops worker immediately, and flushing synced models + GC collects controller.
    doc1 = Document()
    s1 = _Session()
    doc1._session_context = weakref.ref(s1)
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
        doc = Document()
        sess = _Session()
        doc._session_context = weakref.ref(sess)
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
    doc3 = Document()
    s3 = _Session()
    doc3._session_context = weakref.ref(s3)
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
    # Findings 12 & 14: unified [2, 16384] budget contract; datetime CurveDataSource prepares once.
    from bokeh.plotting import figure

    from datashader_bokeh.curve import CurveDataSource, _check_request, add_curve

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
    # Finding 10 browser check: invert_axes=True queries vertical y_range, not horizontal signal range.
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
