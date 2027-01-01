"""TrackAggregationService and HoloViews tracks: whole-track selection, highlight and hover."""

import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

rs = pytest.importorskip("datashader_rs")
if not hasattr(rs, "Tracks"):
    pytest.skip("datashader-rs without Tracks", allow_module_level=True)

from datashader_bokeh import DatashaderRenderer, TrackAggregationService  # noqa: E402
from datashader_bokeh.selection import check_selection_request, decode_selection  # noqa: E402
from helpers import bokeh_serve  # noqa: E402
from test_server_aggregation import open_raw  # noqa: E402

TESTS = Path(__file__).resolve().parent


def ships(n_tracks=40, n=20, seed=3):
    """Horizontal tracks at y = 0.1 k across x in [-3.5, 3.5]; every other one has only its two
    end points, so a region in the middle meets its segment but none of its vertices."""
    rng = np.random.default_rng(seed)
    frames = []
    for k in range(n_tracks):
        m = 2 if k % 2 else n
        x = np.linspace(-3.5, 3.5, m)
        frames.append(
            pd.DataFrame(
                dict(
                    x=x,
                    y=np.full(m, -2 + 0.1 * k),
                    ship=1000 + k,
                    t=pd.Timestamp("2024-05-01") + pd.to_timedelta(np.arange(m) * 60, unit="s"),
                    speed=rng.uniform(0, 20, m),
                    kind=np.where(k % 3, "cargo", "tanker"),
                )
            )
        )
    df = pd.concat(frames, ignore_index=True)
    # Rows interleaved by time, as a raw AIS feed is.
    return df.sort_values("t", kind="stable").reset_index(drop=True)


def service(df, **kw):
    tracks = rs.Tracks.from_dataframe(df, "x", "y", "ship", "t")
    return TrackAggregationService(tracks, values={"speed": df["speed"]}, categories={"kind": df["kind"]}, **kw)


REQ = dict(id=1, x_range=[-4, 4], y_range=[-3, 3], width=80, height=60)


def test_aggregates():
    df = ships()
    svc = service(df)
    count = svc.aggregate(dict(REQ, agg="count"))
    assert count.shape == (60, 80) and count.sum() > 0
    dense = service(df, density="tracks").aggregate(dict(REQ, agg="count"))
    assert dense.max() <= 40 and (dense <= count).all()
    assert svc.aggregate(dict(REQ, agg="count_cat", column="kind")).shape == (60, 80, 2)
    assert np.nanmax(svc.aggregate(dict(REQ, agg="mean", column="speed"))) <= 20
    with pytest.raises(ValueError):
        svc.aggregate(dict(REQ, agg="mean", column="nope"))
    assert rs.decode_aggregate(svc.handle(dict(REQ, agg="count")))[1]["id"] == 1


def test_selection_is_whole_tracks_and_highlights_them():
    df = ships()
    svc = service(df)
    r = DatashaderRenderer(aggregation="server", x="x", y="y")
    svc.attach(r)
    # A box in the middle holds no vertex of the two-point tracks, only their segments.
    req = check_selection_request(
        {"id": 2, "geometry": {"type": "rect", "x0": -0.2, "x1": 0.2, "y0": -1.05, "y1": -0.55}}
    )
    rows = svc.select(req)
    picked = set(df["ship"][rows.to_bools()])
    assert picked == {1000 + k for k in range(10, 15)}
    assert any(k % 2 for k in range(10, 15))
    for ship in picked:
        assert rows.to_bools()[df["ship"] == ship].all()
    r.selection = rows.encode()
    assert r.highlight_predicates == [{"field": "track", "op": "in", "values": sorted(picked)}]
    assert sorted(svc.selected_ids) == sorted(picked)
    overlay = svc.handle_overlay(dict(REQ, agg="count", predicates=r.highlight_predicates))
    only = rs.decode_aggregate(overlay)[0]
    alone = svc.aggregate(dict(REQ, agg="count"), tracks=svc.tracks.select_ids(sorted(picked)))
    np.testing.assert_array_equal(only, alone)
    r.selection = None
    assert r.highlight_predicates == []
    tap = {"type": "Circle", "coordinates": [1.0, -2 + 0.1 * 7], "radius": 0.01}
    circle = svc.select(check_selection_request({"id": 3, "geometry": tap}))
    assert set(df["ship"][circle.to_bools()]) == {1007}
    ring = [[0.9, -1.35], [1.1, -1.35], [1.1, -1.25], [0.9, -1.25], [0.9, -1.35]]
    polygon = svc.select(check_selection_request({"id": 4, "geometry": {"type": "Polygon", "coordinates": [ring]}}))
    assert set(df["ship"][polygon.to_bools()]) == {1007}


def test_hover_gives_the_nearest_track():
    df = ships()
    svc = service(df)
    hit = svc.nearest_rows({"x": 0.3, "y": -2 + 0.1 * 4 + 0.01, "max_dist": 0.05})
    assert hit["data"]["track"] == [1004] and hit["data"]["points"] == [20]
    assert hit["data"]["start"] == ["2024-05-01 00:00:00"] and hit["data"]["end"] == ["2024-05-01 00:19:00"]
    assert hit["data"]["length"] == [pytest.approx(7.0)]
    assert df["ship"][hit["rows"][0]] == 1004
    assert svc.nearest_rows({"x": 0.3, "y": 2.9, "max_dist": 0.05}) == {"rows": [], "data": {}}


@pytest.mark.parametrize("kind", ["Points", "Path"])
def test_holoviews_track_option(session_doc, kind):
    hv = pytest.importorskip("holoviews")
    hv.extension("bokeh")
    from datashader_bokeh import DatashaderHoverTool, DatashaderLassoSelectTool, DatashaderTapTool
    from datashader_bokeh.holoviews import register, unregister

    register()
    try:
        df = ships()
        el = getattr(hv, kind)(df, ["x", "y"], ["ship", "t", "speed", "kind"]).opts(
            track="ship", track_time="t", color="kind", tools=["lasso_select", "tap", "hover"]
        )
        plot = hv.renderer("bokeh").instance(mode="server").get_plot(el, doc=session_doc)
        (r,) = [r for r in plot.state.renderers if isinstance(r, DatashaderRenderer)]
        assert r.aggregation == "server" and r.agg == "count_cat" and r.categories == ["cargo", "tanker"]
        tools = {type(t) for t in plot.state.toolbar.tools}
        assert {DatashaderLassoSelectTool, DatashaderTapTool, DatashaderHoverTool} <= tools
        svc = plot._tracks_service
        assert svc.tracks.count == 40
        rows = svc.select({"type": "box", "x_range": (-0.2, 0.2), "y_range": (-1.05, -0.55)})
        r.selection = rows.encode()
        assert r.highlight_predicates[0]["values"] == [1010, 1011, 1012, 1013, 1014]
        assert r.hover_columns == ["track", "points", "start", "end", "length"]
    finally:
        unregister()


APP = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, {tests!r})
    from bokeh.io import curdoc
    from bokeh.plotting import figure
    from datashader_bokeh import (
        DatashaderHoverTool, DatashaderLassoSelectTool, DatashaderRenderer, DatashaderTapTool,
        TrackAggregationService,
    )
    from datashader_bokeh.tracks import TRACK_TOOLTIPS
    from test_tracks import service, ships

    svc = service(ships())
    fig = figure(width=500, height=400, x_range=(-4, 4), y_range=(-3, 3), tools="")
    lasso = DatashaderLassoSelectTool(mode="replace")
    tap = DatashaderTapTool(mode="replace")
    hover = DatashaderHoverTool(rows=True, tooltips=TRACK_TOOLTIPS)
    fig.add_tools(lasso, tap, hover)
    fig.toolbar.active_drag = lasso
    r = DatashaderRenderer(aggregation="server", x="x", y="y", data_bounds=(-4, 4, -3, 3))
    svc.attach(r, background=False)
    fig.renderers.append(r)
    curdoc().add_root(fig)
    """
)


@pytest.fixture(scope="module")
def tracks_url(tmp_path_factory):
    d = tmp_path_factory.mktemp("tracks_app")
    (d / "main.py").write_text(APP.format(tests=str(TESTS)))
    with bokeh_serve(d) as (url, _):
        yield url


def test_browser_lasso_tap_and_hover(browser, tracks_url):
    df = ships()
    svc = service(df)
    pg = open_raw(browser, tracks_url, viewport={"width": 800, "height": 600})
    try:
        pg.wait_for_function(
            "() => { const d = window.__ds(); return d != null && d.r.stats.frames > 0 }", timeout=30000
        )
        left, top = pg.evaluate("() => { const b = window.__ds().view.frame.bbox; return [b.left, b.top] }")
        canvas = pg.locator(".bk-Canvas, canvas").first.bounding_box()
        ox, oy = canvas["x"] + left, canvas["y"] + top

        def screen(x, y):
            return pg.evaluate(
                """([x, y]) => { const f = window.__ds().view.frame
                return [f.x_scale.compute(x) - f.bbox.left, f.y_scale.compute(y) - f.bbox.top] }""",
                [x, y],
            )

        # A lasso in the middle of the tracks, away from every two-point track's vertices.
        corners = [screen(-0.3, -1.05), screen(0.3, -1.05), screen(0.3, -0.55), screen(-0.3, -0.55)]
        pg.mouse.move(ox + corners[0][0], oy + corners[0][1])
        pg.mouse.down()
        for sx, sy in [*corners[1:], corners[0]]:
            pg.mouse.move(ox + sx, oy + sy, steps=4)
        pg.mouse.up()
        pg.wait_for_function("() => window.__ds().r.stats.server_selections == 1", timeout=30000)
        req = pg.evaluate("() => window.__ds().r.model.selection_request")
        want = svc.select(check_selection_request(req))
        got = decode_selection(
            bytes(pg.evaluate("() => Array.from(new Uint8Array(window.__ds().r.model.selection))")), len(df)
        )
        np.testing.assert_array_equal(got, want.to_bools())
        assert set(df["ship"][got]) == {1000 + k for k in range(10, 15)}
        pg.wait_for_function("() => window.__ds().r.model.overlay_response != null", timeout=30000)
        assert pg.evaluate("() => window.__ds().r.model.highlight_predicates[0].values") == [
            1010,
            1011,
            1012,
            1013,
            1014,
        ]

        # A tap on a two-point track, between its vertices, selects all of it.
        sx, sy = screen(1.0, -2 + 0.1 * 21)
        pg.mouse.click(ox + sx, oy + sy)
        pg.wait_for_function(
            "() => window.__ds().r.model.highlight_predicates?.[0]?.values?.[0] == 1021", timeout=30000
        )
        assert pg.evaluate("() => window.__ds().r.model.highlight_predicates[0].values") == [1021]

        # Hover on a track reports it.
        sx, sy = screen(-1.0, -2 + 0.1 * 30)
        pg.mouse.move(ox + sx, oy + sy)
        # Earlier pointer moves may have answered for other tracks; wait for this one.
        pg.wait_for_function("() => window.__ds().r.model.hover_response?.data?.track?.[0] === 1030", timeout=30000)
        assert pg.evaluate("() => window.__ds().r.model.hover_response.data.points") == [20]
        assert not pg.errors
    finally:
        pg.close()
