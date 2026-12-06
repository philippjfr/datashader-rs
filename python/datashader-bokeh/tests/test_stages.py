"""Preview then exact: the renderer's two-stage answer to aggregate requests."""

import socket
import subprocess
import sys
import textwrap
import time
import urllib.request

import numpy as np
import pytest
from test_server_aggregation import AGG_JS, STATE_JS, WAIT_SETTLED, open_raw, set_view

from datashader_bokeh import DatashaderRenderer
from datashader_bokeh.wire import decode_aggregate, encode_aggregate


def renderer():
    return DatashaderRenderer(x="x", y="y", agg="count", aggregation="server")


def request(rid):
    return {
        "id": rid,
        "x_range": [0, 1],
        "y_range": [0, 1],
        "width": 4,
        "height": 3,
        "agg": "count",
        "values": None,
        "category": None,
        "categories": None,
    }


def preview(req):
    return encode_aggregate(np.ones((2, 2), np.uint32), "count", (0, 1.5), (0, 1.5))


def exact(req):
    return np.full((3, 4), 7, np.uint32)


def test_preview_then_exact_with_the_request_id():
    r = renderer()
    sent = []
    r.on_change("aggregate_response", lambda attr, old, new: sent.append(decode_aggregate(new)[::-1]))
    r.on_aggregate_request(exact, preview=preview)
    r.set_from_json("aggregate_request", request(5))
    assert len(sent) == 2
    (first, h1), (second, h2) = sent
    assert h1["id"] == h2["id"] == 5
    assert first.shape == (2, 2) and tuple(h1["x_range"]) == (0, 1.5)
    assert (second == 7).all() and tuple(h2["x_range"]) == (0, 1)
    assert r.stage_counts == {"previews": 1, "answers": 1, "dropped": 0}


def test_no_preview_sends_only_the_exact_aggregate():
    r = renderer()
    r.on_aggregate_request(exact, preview=lambda req: None)
    r.set_from_json("aggregate_request", request(1))
    assert r.stage_counts == {"previews": 0, "answers": 1, "dropped": 0}


# ---------------------------------------------------------------- Bokeh server: preview, then exact

APP = textwrap.dedent(
    """
    import time
    import numpy as np
    from bokeh.io import curdoc
    from bokeh.plotting import figure

    from datashader_bokeh import DatashaderRenderer, ViewportHybrid

    rng = np.random.default_rng(3)
    pts = rng.normal(0, 1, (200_000, 2))
    fig = figure(width=500, height=400, x_range=(-4, 4), y_range=(-3, 3), tools="pan,wheel_zoom")
    r = DatashaderRenderer(x="x", y="y", agg="count", how="linear", backend="cpu")
    h = ViewportHybrid(r, {{"x": pts[:, 0], "y": pts[:, 1]}}, client_rows_allowed=False, preview_min_rows=0,
                       background=True)
    h.service.pyramid("count")
    exact = h._aggregate

    def slow(cols, request):
        time.sleep({delay})
        return exact(cols, request)

    h._aggregate = slow
    fig.renderers.append(r)
    curdoc().add_root(fig)
    """
)


@pytest.fixture(scope="module")
def app_url(tmp_path_factory):
    pytest.importorskip("datashader_rs")
    d = tmp_path_factory.mktemp("stages_app")
    (d / "main.py").write_text(APP.format(delay=0.4))
    log = d / "bokeh.log"
    with socket.socket() as s:
        s.bind(("localhost", 0))
        port = s.getsockname()[1]
    url = f"http://localhost:{port}/{d.name}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "bokeh", "serve", str(d), "--port", str(port)],
        stdout=log.open("w"),
        stderr=subprocess.STDOUT,
    )
    try:
        for _ in range(60):
            if proc.poll() is not None:
                pytest.fail(f"bokeh serve exited with {proc.returncode}: {log.read_text()}")
            try:
                urllib.request.urlopen(url, timeout=5).close()
                break
            except OSError:
                time.sleep(1)
        else:
            pytest.fail("bokeh server did not start")
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(10)
    assert "Traceback" not in log.read_text(), log.read_text()


def test_browser_draws_the_preview_then_the_exact_frame(browser, app_url):
    pg = open_raw(browser, app_url)
    try:
        pg.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        set_view(pg, (-2, 2), (-1.5, 1.5))
        state = pg.evaluate(STATE_JS)
        last = state["stats"]["stages"][-1]
        # Settled means the exact frame is drawn, not just the preview.
        assert last["exact_ms"] is not None
        assert state["stats"]["previews"] >= 1
        assert last["first_ms"] < 400 <= last["exact_ms"], last
        frame = pg.evaluate(AGG_JS)
        req = state["request"]
        assert frame["xRange"] == req["x_range"] and frame["yRange"] == req["y_range"]
        # A burst of views: every one gets a preview, only the last an exact frame.
        for i in range(5):
            pg.evaluate(
                """(k) => { const {view} = window.__ds()
                view.frame.x_range.setv({start: -2 + 0.1*k, end: 2 + 0.1*k}) }""",
                i,
            )
            pg.wait_for_timeout(120)
        pg.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        pg.wait_for_function("() => window.__ds().r.has_finished()", timeout=30000)
        stages = pg.evaluate(STATE_JS)["stats"]["stages"]
        assert stages[-1]["exact_ms"] is not None
        # The server skipped the exact aggregates of views that were already replaced.
        assert any(s["exact_ms"] is None and s["first_ms"] is not None for s in stages[2:-1]), stages
        # The widest frame stays as an underlay only while it shows the same data.
        assert pg.evaluate("() => window.__ds().r.overview != null")
        assert pg.evaluate("""() => { const {r} = window.__ds(); r.model.values = "y"; return r.overview == null }""")
        assert not pg.errors, pg.errors
    finally:
        pg.close()
