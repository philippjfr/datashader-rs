"""The bokeh serve example: the server serves the extension and the app renders and round-trips."""

import os

import numpy as np
import pytest

from conftest import EXAMPLES
from helpers import FRAME_JS, WAIT_UPLOADS_GT, bokeh_serve, grab_frame, open_page


@pytest.fixture(scope="module")
def bokeh_server(tmp_path_factory):
    """Serves the example app; stops the server and checks its log afterwards."""
    port = int(os.environ.get("DSB_TEST_PORT", "0"))
    log = tmp_path_factory.mktemp("server") / "bokeh.log"
    with bokeh_serve(EXAMPLES / "server_app", port=port, log=log) as (url, _):
        yield url


def test_server_app_renders_and_round_trips(bokeh_server, browser):
    pg = open_page(browser, bokeh_server)
    try:
        ext = [
            u
            for u in pg.evaluate("() => performance.getEntriesByType('resource').map(e => e.name)")
            if "/static/extensions/datashader_bokeh/" in u
        ]
        assert ext, "the extension bundle was not loaded from the server's extension route"
        arr, geo = grab_frame(pg)
        assert (arr[..., :3].sum(axis=-1) < 3 * 240).mean() > 0.1
        assert geo["active_backend"] in ("webgpu", "wasm", "cpu")
        # active_backend syncs back to Python, whose callback writes it into the status Div.
        status = f"<b>backend:</b> {geo['active_backend']}"
        pg.wait_for_function(
            "(s) => [...Bokeh.documents[0].all_models].some(m => typeof m.text == 'string' && m.text.includes(s))",
            arg=status,
            timeout=30000,
        )
        # The capability report syncs to Python on connect and is parsed there.
        pg.wait_for_function(
            "() => [...Bokeh.documents[0].all_models].some(m => typeof m.text == 'string'"
            " && /client:<\\/b> (no WebGPU|WebGPU \\().*cores/.test(m.text))",
            timeout=30000,
        )
        # A widget change goes to the server, whose callback sets values and agg on the renderer.
        uploads = geo["stats"]["uploads"]
        pg.evaluate(
            "() => { const s = [...Bokeh.documents[0].all_models].find(m => m.title == 'agg'); s.value = 'mean' }"
        )
        pg.wait_for_function(WAIT_UPLOADS_GT, arg=uploads, timeout=30000)
        state = pg.evaluate(FRAME_JS)
        model = pg.evaluate("() => { const m = window.__ds().r.model; return [m.agg, m.values] }")
        assert model == ["mean", "v"]
        after, _ = grab_frame(pg)
        hh, ww = min(arr.shape[0], after.shape[0]), min(arr.shape[1], after.shape[1])
        assert np.abs(arr[:hh, :ww].astype(int) - after[:hh, :ww].astype(int)).mean() > 5
        assert state["stats"]["frames"] > geo["stats"]["frames"]
        # The app's DatashaderHoverTool shows the mean of the pixel under the cursor; data
        # (1.2, 0.8) is the centre of a blob.
        frame = state
        sx = frame["left"] + (1.2 - frame["xr"][0]) / (frame["xr"][1] - frame["xr"][0]) * frame["width"]
        sy = frame["top"] + (frame["yr"][1] - 0.8) / (frame["yr"][1] - frame["yr"][0]) * frame["height"]
        box = pg.locator(".bk-Figure").first.bounding_box()
        pg.mouse.move(box["x"] + sx, box["y"] + sy)
        pg.wait_for_function(
            """() => [...window.__ds().view.tool_views.values()].some(t => t.ttmodels != null
              && [...t.ttmodels.values()].some(tt => tt.position != null && tt.content.textContent.includes('mean(v)')))""",
            timeout=10000,
        )
        pg.mouse.click(box["x"] + sx, box["y"] + sy)
        pg.get_by_text("blob east").wait_for(timeout=5000)
        # Server-side streams reach the browser as ColumnsStreamed messages: the first one
        # re-uploads with room to grow, the second only writes the new rows.
        button = pg.get_by_text("Stream 100k points")
        for i in (0, 1):
            n = pg.evaluate("() => window.__ds().r.stats.frames")
            button.click()
            pg.wait_for_function(
                "([n, a]) => { const d = window.__ds(); return d.r.stats.frames > n && d.r.stats.appends == a && !d.r.busy }",
                arg=[n, i],
                timeout=30000,
            )
        streamed = pg.evaluate(FRAME_JS)["stats"]
        assert streamed["uploads"] == state["stats"]["uploads"] + 1
        assert streamed["appended_rows"] == 100_000
        assert pg.evaluate("() => window.__ds().r.model.source.get_length()") == 1_200_000
        assert not pg.errors, pg.errors
    finally:
        pg.close()


def _load_bench_transport(name="bench_transport_test"):
    import importlib.util

    from conftest import REPO

    path = REPO / "benchmarks" / "bokeh" / "bench_transport.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bench_transport_imports_without_posix_ioctl_modules(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "fcntl", None)
    monkeypatch.setitem(sys.modules, "termios", None)
    mod = _load_bench_transport("bench_transport_win_test")
    assert mod.fcntl is None
    assert mod.termios is None


def test_bench_transport_times_property_set_on_both_send_paths():
    import threading
    import weakref

    from bokeh.document import Document

    from datashader_bokeh import DatashaderRenderer
    from datashader_bokeh.wire import encode_aggregate

    mod = _load_bench_transport()
    recorded: dict[int, dict[str, float]] = {}
    trace_events: list[tuple[str, int]] = []
    tracked: weakref.WeakSet[DatashaderRenderer] = weakref.WeakSet()

    def record(rid, **kw):
        recorded.setdefault(rid, {}).update(kw)

    restore = mod.install_response_timing(
        DatashaderRenderer,
        tracked,
        record=record,
        on_before=lambda rid, _buf: trace_events.append(("before", rid)),
        on_after=lambda rid, _buf: trace_events.append(("after", rid)),
    )
    try:
        grid = np.ones((4, 4), dtype=np.uint32)

        def callback(req):
            return encode_aggregate(grid, "count", req["x_range"], req["y_range"], id=req["id"])

        # 1. Foreground path (background=False -> _send_answer -> _set_frame).
        fg = DatashaderRenderer(aggregation="server", x="x", y="y")
        tracked.add(fg)
        fg.on_aggregate_request(callback, background=False)
        fg._answer({"id": 11, "width": 4, "height": 4, "x_range": [0.0, 1.0], "y_range": [0.0, 1.0], "agg": "count"})
        assert 11 in recorded
        assert recorded[11]["s_prop_set_end"] >= recorded[11]["s_prop_set_start"] > 0
        assert trace_events == [("before", 11), ("after", 11)]

        # 2. Background path (background=True -> done() sets aggregate_timing, then send() sets aggregate_response).
        trace_events.clear()
        doc = Document()
        session_ctx = object()
        doc._session_context = lambda: session_ctx
        ticks = []
        tick_ready = threading.Event()

        def enqueue_tick(cb):
            ticks.append(cb)
            tick_ready.set()

        doc.add_next_tick_callback = enqueue_tick
        bg = DatashaderRenderer(aggregation="server", x="x", y="y")
        doc.add_root(bg)
        tracked.add(bg)
        bg.on_aggregate_request(callback, background=True)
        try:
            bg._answer(
                {"id": 22, "width": 4, "height": 4, "x_range": [0.0, 1.0], "y_range": [0.0, 1.0], "agg": "count"}
            )
            assert tick_ready.wait(5)
            # Tick 1 runs done(): sets aggregate_timing and queues send(); must not record s_prop_set_*.
            tick_ready.clear()
            ticks.pop(0)()
            assert bg.aggregate_timing["id"] == 22
            assert 22 not in recorded
            assert trace_events == []
            # Tick 2 runs send(): assigns aggregate_response and must record s_prop_set_* and trace hooks.
            assert ticks
            ticks.pop(0)()
            assert 22 in recorded
            assert recorded[22]["s_prop_set_end"] >= recorded[22]["s_prop_set_start"] > 0
            assert trace_events == [("before", 22), ("after", 22)]
        finally:
            bg.on_aggregate_request(None)
    finally:
        restore()


@pytest.mark.datashader_rs
def test_bench_transport_direct_render_smoke(tmp_path):
    import json
    import subprocess
    import sys

    from conftest import REPO

    out = tmp_path / "frames.json"
    cmd = [
        sys.executable,
        str(REPO / "benchmarks" / "bokeh" / "bench_transport.py"),
        "--sizes",
        "10000",
        "--frames",
        "200x150",
        "--reductions",
        "count",
        "--mbits",
        "0",
        "--repeats",
        "2",
        "--driver",
        "playwright",
        "--skip-wire",
        "--skip-server-costs",
        "--frames-out",
        str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    assert res.returncode == 0, res.stdout + "\n" + res.stderr
    data = json.loads(out.read_text())
    assert len(data["runs"]) == 1
    run = data["runs"][0]
    for key in ("bokeh", "bokeh_direct"):
        assert key in run
        frames = run[key]["frames"]
        assert len(frames) == 2
        for frame in frames:
            assert frame["prop_set_ms"] >= 0
            assert frame["total_ms"] > 0
            assert frame["shades"] == 1
    direct_frames = run["bokeh_direct"]["frames"]
    assert direct_frames[1]["frame_n"] - direct_frames[0]["frame_n"] == 1
