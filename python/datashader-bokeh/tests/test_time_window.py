"""Time windows: the renderer's time column and time_window, the time_slider helper and its play
button, in client mode (resident points re-aggregated for each window) and server mode
(time_window in the aggregate requests, answered by datashader_rs.AggregationService)."""

import textwrap
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from bokeh.embed import file_html
from bokeh.layouts import column
from bokeh.models import ColumnDataSource, CustomJS, DatetimeRangeSlider, Toggle
from bokeh.plotting import figure
from bokeh.resources import INLINE

from conftest import HAS_RS
from datashader_bokeh import DatashaderRenderer, TimeSlider, time_slider
from helpers import FRAME_JS, WAIT_FRAMES_GT, bokeh_serve, compare, grab_frame, open_page, reference

N = 200_000
DAY = 86_400_000
T0 = 1_700_000_000_000


def events(n=N, seed=11):
    """Synthetic events: three blobs whose centres drift over 30 days, times in whole ms."""
    rng = np.random.default_rng(seed)
    t = T0 + np.floor(rng.random(n) * 30 * DAY)
    phase = (t - T0) / (30 * DAY) * 2 * np.pi
    k = rng.integers(0, 3, n)
    cx = np.array([-1.5, 1.2, 0.0])[k] + 0.8 * np.cos(phase)
    cy = np.array([-1.0, 0.8, 1.8])[k] + 0.8 * np.sin(phase)
    x = cx + rng.normal(0, 0.4, n)
    y = cy + rng.normal(0, 0.3, n)
    return {"x": x, "y": y, "t": t}


def windowed(data, window):
    a, b = window
    t = data["t"]
    keep = np.ones(len(t), bool)
    if a is not None:
        keep &= t >= np.ceil(a)
    if b is not None:
        keep &= t < np.ceil(b)
    return {k: v[keep] for k, v in data.items()}


# ---------------------------------------------------------------- Python side


def test_checked_request_keeps_a_valid_time_window():
    r = DatashaderRenderer(aggregation="server", x="x", y="y")
    base = {"id": 1, "x_range": [0, 1], "y_range": [0, 1], "width": 10, "height": 10, "agg": "count"}
    base.update(values=None, category=None, categories=None)
    checked = r._checked_request({**base, "time_window": [T0, None], "time_unit": "ms"})
    assert checked["time_window"] == [T0, None] and checked["time_unit"] == "ms"
    assert "time_window" not in r._checked_request(base)
    for bad in ([T0], [T0, "x"], [True, None], [float("nan"), 1], "ab"):
        assert r._checked_request({**base, "time_window": bad}) is None


def test_time_slider_models_and_link():
    r = DatashaderRenderer(x="x", y="y", time="t")
    start, end = datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 1, 31, tzinfo=UTC)
    ts = time_slider(r, start, end, window=DAY, play_step=DAY / 2, interval=50)
    assert isinstance(ts, TimeSlider)
    assert isinstance(ts.slider, DatetimeRangeSlider) and isinstance(ts.play, Toggle)
    ms = start.timestamp() * 1000
    assert ts.slider.value == (ms, ms + DAY)
    assert r.time_window == (ms, ms + DAY)
    [link] = ts.slider.js_property_callbacks["change:value"]
    assert link.args["other"] is r and link.code == "other.time_window = this.value"
    [play] = ts.play.js_property_callbacks["change:active"]
    assert isinstance(play, CustomJS) and play.args["step"] == DAY / 2 and play.args["interval"] == 50
    # Linking again does not add a second link.
    ts.link(r)
    assert len(ts.slider.js_property_callbacks["change:value"]) == 1
    with pytest.raises(ValueError, match="start < end"):
        time_slider(None, end, start)
    with pytest.raises(ValueError, match="start and end"):
        time_slider(None, start)
    with pytest.raises(TypeError):
        ts.link(ts.play)


def test_time_slider_accepts_timedeltas_and_numpy_scalars():
    import pandas as pd

    t0 = np.int64(T0)
    for window in (DAY, np.float64(DAY), timedelta(days=1), np.timedelta64(1, "D"), pd.Timedelta("1D")):
        ts = time_slider(None, t0, np.int64(T0 + 30 * DAY), window=window, play_step=window, step=window)
        assert ts.slider.value == (T0, T0 + DAY), window
        assert ts.play.js_property_callbacks["change:active"][0].args["step"] == DAY
        assert ts.slider.step == DAY
    with pytest.raises(TypeError, match="window"):
        time_slider(None, T0, T0 + DAY, window="6h")
    with pytest.raises(TypeError, match="play_step"):
        time_slider(None, T0, T0 + DAY, play_step=True)
    with pytest.raises(ValueError, match="NaT"):
        time_slider(None, T0, T0 + DAY, window=np.timedelta64("NaT", "ms"))
    with pytest.raises(ValueError):
        time_slider(None, np.True_, T0)


def test_time_window_accepts_datetimes():
    r = DatashaderRenderer(x="x", y="y", time="t", time_window=(datetime(2024, 1, 1, tzinfo=UTC), None))
    assert r.time_window[1] is None


# ---------------------------------------------------------------- client mode in the browser

BACKENDS = [pytest.param("webgpu", marks=pytest.mark.gpu), "wasm"]
WINDOW = (T0 + 5 * DAY, T0 + 8 * DAY)


@pytest.fixture(scope="module", params=BACKENDS)
def client_page(request, server, pages_dir):
    backend = request.param
    data = events()
    fig = figure(width=600, height=450, x_range=(-4, 4), y_range=(-3, 4), tools="pan,wheel_zoom")
    source = ColumnDataSource({"x": data["x"], "y": data["y"], "t": data["t"].astype("datetime64[ms]")})
    r = DatashaderRenderer(source=source, x="x", y="y", time="t", backend=backend, how="linear", dynspread=False)
    fig.renderers.append(r)
    ts = time_slider(r, T0, T0 + 30 * DAY, value=WINDOW, play_step=DAY, interval=100, loop=False)
    name = f"time_window_{backend}.html"
    (pages_dir / name).write_text(file_html(column(fig, ts.layout), INLINE, "time window"))
    return {"url": f"{server}/{name}", "data": data, "backend": backend}


SLIDER_JS = "() => [...Bokeh.documents[0].all_models].find(m => m.type == 'DatetimeRangeSlider')"


def assert_window_frame(pg, data, window, label):
    arr, geo = grab_frame(pg)
    assert not pg.errors, pg.errors
    w, h = round(geo["width"]), round(geo["height"])
    ref = reference(windowed(data, window), geo["xr"], geo["yr"], w, h, how="linear")
    same, mae = compare(arr, ref)
    print(f"{label}: {same:.4f} within 8/255, mean abs err {mae:.2f}")
    assert same > 0.99
    return geo


def test_slider_redraws_the_window_without_uploading(browser, client_page):
    pg = open_page(browser, client_page["url"])
    try:
        data = client_page["data"]
        geo = assert_window_frame(pg, data, WINDOW, f"initial ({client_page['backend']})")
        assert geo["active_backend"] == client_page["backend"]
        # The frame is the window's, not that of every row or of another window.
        arr, _ = grab_frame(pg)
        w, h = round(geo["width"]), round(geo["height"])
        for other in ((None, None), (WINDOW[1], WINDOW[1] + 3 * DAY)):
            same, _ = compare(
                arr, reference(windowed(data, other), geo["xr"], geo["yr"], w, h, how="linear"), inked=True
            )
            assert same < 0.5
        assert geo["stats"]["uploads"] == 1
        for k in (1, 2):
            window = (T0 + (5 + 7 * k) * DAY, T0 + (9 + 7 * k) * DAY)
            n = pg.evaluate(FRAME_JS)["stats"]["frames"]
            pg.evaluate(f"(w) => {{ const s = ({SLIDER_JS})(); s.value = w }}", list(window))
            pg.wait_for_function(WAIT_FRAMES_GT, arg=n, timeout=30000)
            assert pg.evaluate("() => window.__ds().r.model.time_window") == list(window)
            geo = assert_window_frame(pg, data, window, f"window {k}")
            assert geo["stats"]["uploads"] == 1
    finally:
        pg.close()


def test_play_button_moves_the_window(browser, client_page):
    pg = open_page(browser, client_page["url"])
    try:
        n = pg.evaluate(FRAME_JS)["stats"]["frames"]
        toggle = "[...Bokeh.documents[0].all_models].find(m => m.type == 'Toggle')"
        pg.evaluate(f"() => {{ {toggle}.active = true }}")
        assert pg.evaluate(f"() => {toggle}.label").endswith("Pause")
        # Three steps of one day, 100 ms apart.
        pg.wait_for_function(f"(t) => ({SLIDER_JS})().value[0] >= t", arg=WINDOW[0] + 3 * DAY, timeout=10000)
        pg.evaluate(f"() => {{ {toggle}.active = false }}")
        start = pg.evaluate(f"() => ({SLIDER_JS})().value")
        assert start[1] - start[0] == WINDOW[1] - WINDOW[0]
        pg.wait_for_timeout(400)
        assert pg.evaluate(f"() => ({SLIDER_JS})().value") == start
        assert pg.evaluate(f"() => {toggle}.label").endswith("Play")
        pg.wait_for_function(WAIT_FRAMES_GT, arg=n, timeout=30000)
        assert pg.evaluate("() => window.__ds().r.model.time_window") == start
        assert pg.evaluate(FRAME_JS)["stats"]["uploads"] == 1
        assert_window_frame(pg, client_page["data"], tuple(start), "after play")
    finally:
        pg.close()


def test_missing_times_are_in_no_window(browser, server, pages_dir):
    # A plain list with None reaches the browser with nulls, which must not read as the epoch.
    t = [0, None, 0, None, None, 5 * DAY]
    source = ColumnDataSource({"x": [0.5] * 6, "y": [0.5] * 6, "t": t})
    fig = figure(width=200, height=200, x_range=(0, 1), y_range=(0, 1))
    r = DatashaderRenderer(source=source, x="x", y="y", time="t", time_window=(-DAY, DAY), backend="wasm")
    fig.renderers.append(r)
    (pages_dir / "time_missing.html").write_text(file_html(fig, INLINE, "missing times"))
    pg = open_page(browser, f"{server}/time_missing.html")
    try:
        total = pg.evaluate("() => window.__ds().r.aggregate.data.reduce((s, v) => s + v, 0)")
        assert not pg.errors, pg.errors
        assert total == 2
    finally:
        pg.close()


# ---------------------------------------------------------------- server mode

APP = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, {tests!r})
    from bokeh.io import curdoc
    from bokeh.layouts import column
    from bokeh.plotting import figure
    from datashader_rs import AggregationService

    from datashader_bokeh import DatashaderRenderer, time_slider
    from test_time_window import DAY, T0, WINDOW, events

    data = events()
    service = AggregationService(data["x"], data["y"], time=data["t"].astype("datetime64[ms]"))
    fig = figure(width=600, height=450, x_range=(-4, 4), y_range=(-3, 4), tools="pan,wheel_zoom")
    r = DatashaderRenderer(aggregation="server", x="x", y="y", how="linear", dynspread=False,
                           data_bounds=(-4, 4, -3, 4), backend="cpu")
    r.on_aggregate_request(service.handle, preview=service.preview)
    fig.renderers.append(r)
    ts = time_slider(r, T0, T0 + 30 * DAY, value=WINDOW, play_step=DAY, interval=100, loop=False)
    curdoc().add_root(column(fig, ts.layout))
    """
)


@pytest.mark.skipif(not HAS_RS, reason="needs datashader_rs")
def test_server_mode_sends_the_window(browser, tmp_path):
    import os

    (tmp_path / "main.py").write_text(APP.format(tests=os.path.dirname(os.path.abspath(__file__))))
    data = events()
    with bokeh_serve(tmp_path) as (url, _):
        pg = open_page(browser, url)
        try:
            pg.wait_for_function("() => window.__ds().r.model.aggregate_request?.time_window != null", timeout=30000)
            req = pg.evaluate("() => window.__ds().r.model.aggregate_request")
            assert req["time_window"] == list(WINDOW) and req["time_unit"] == "ms"
            pg.wait_for_function("() => window.__ds().r.has_finished()", timeout=30000)
            assert_window_frame(pg, data, WINDOW, "server initial")
            overview_window = "() => { const o = window.__ds().r.overview; return o && JSON.parse(o.key).at(-1) }"
            pg.wait_for_function(overview_window, timeout=30000)
            assert pg.evaluate(overview_window) == list(WINDOW)
            window = (T0 + 20 * DAY, T0 + 22 * DAY)
            n = pg.evaluate(FRAME_JS)["stats"]["frames"]
            pg.evaluate(f"(w) => {{ const s = ({SLIDER_JS})(); s.value = w }}", list(window))
            pg.wait_for_function(WAIT_FRAMES_GT, arg=n, timeout=30000)
            pg.wait_for_function("() => window.__ds().r.has_finished()", timeout=30000)
            req = pg.evaluate("() => window.__ds().r.model.aggregate_request")
            assert req["time_window"] == list(window)
            assert_window_frame(pg, data, window, "server moved")
            # The overview drawn around a zoomed-in frame is never an older window's.
            assert pg.evaluate(overview_window) in (None, list(window))
        finally:
            pg.close()
