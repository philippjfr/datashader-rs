"""Progressive start: server aggregates first, points streamed in the background, then client mode.

The unit tests play the browser by setting ``capabilities`` and ``received_rows`` from JSON. The
Bokeh server test checks that the frame and aggregate drawn from the server before the switch are
identical to the ones the browser draws after it.
"""

import importlib.util
import os
import socket
import subprocess
import sys
import textwrap
import time
import urllib.request

import numpy as np
import pandas as pd
import pytest
from test_capabilities import REPORT
from test_server_aggregation import AGG_JS, STATE_JS, WAIT_SETTLED, open_raw, set_view

from datashader_bokeh import DatashaderRenderer, ProgressiveStart
from datashader_bokeh.resolver import Limits
from helpers import BACKENDS, grab_frame

TESTS = os.path.dirname(os.path.abspath(__file__))
N = 1000
# The app aggregates with the default AggregationService when datashader_rs is importable,
# otherwise with server_stub.
HAS_RS = importlib.util.find_spec("datashader_rs") is not None


def make(n=N, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "x": rng.normal(0, 1, n),
        "y": rng.normal(0, 1, n),
        "v": rng.normal(0, 1, n),
        "cat": pd.Categorical(rng.choice(["a", "b", "c"], n)),
        "other": np.zeros(n),
    }


def renderer(**kw):
    return DatashaderRenderer(x="x", y="y", values="v", category="cat", **kw)


def no_aggregate(columns, request):
    return None


def ack(r, rows=None):
    """The browser acknowledging the rows its source now holds."""
    r.set_from_json("received_rows", len(r.source.data["x"]) if rows is None else rows)


def test_starts_in_server_mode_with_quantized_columns():
    data = make()
    r = renderer(agg="mean")
    p = ProgressiveStart(r, data, aggregate=no_aggregate)
    assert r.aggregation == "server" and p.state == "server"
    assert r.categories == ["a", "b", "c"]
    assert set(p.columns) == {"x", "y", "v", "cat"}
    assert [p.columns[k].dtype for k in ("x", "y", "v", "cat")] == [np.float32] * 3 + [np.int8]
    np.testing.assert_array_equal(p.columns["cat"], data["cat"].codes)
    assert {k: len(v) for k, v in r.source.data.items()} == dict.fromkeys(p.columns, 0)
    x, y = p.columns["x"], p.columns["y"]
    assert r.data_bounds == (x.min(), x.max(), y.min(), y.max())
    # Nothing streams before the browser has reported what it can do.
    ack(r, 0)
    assert len(r.source.data["x"]) == 0


def test_streams_one_chunk_at_a_time_then_switches():
    r = renderer(agg="count_cat")
    p = ProgressiveStart(r, make(), aggregate=no_aggregate, chunk_rows=300)
    r.set_from_json("capabilities", REPORT)
    assert p.decision.client and p.decision.reason == "budget"
    assert p.state == "streaming" and len(r.source.data["x"]) == 300
    # A report that is not the acknowledgement of the chunk in flight changes nothing.
    ack(r, 0)
    assert len(r.source.data["x"]) == 300
    for expected in (600, 900, 1000):
        ack(r)
        assert len(r.source.data["x"]) == expected and r.aggregation == "server"
    ack(r)
    assert p.state == "client" and r.aggregation == "client"
    for k, col in p.columns.items():
        np.testing.assert_array_equal(r.source.data[k], col)
        assert r.source.data[k].dtype == col.dtype


def test_coordinates_far_from_zero_stay_float64():
    rng = np.random.default_rng(1)
    day = 1.7e12 + rng.random(N) * 8.64e7  # one day of epoch milliseconds
    r = DatashaderRenderer(x="x", y="y", agg="count")
    p = ProgressiveStart(r, {"x": day, "y": rng.random(N)}, aggregate=no_aggregate)
    assert p.columns["x"].dtype == np.float64 and p.columns["y"].dtype == np.float32
    np.testing.assert_array_equal(p.columns["x"], day)
    assert p.extra_bytes_per_row == 4


def test_stays_on_server_when_the_resolver_says_so():
    r = renderer()
    p = ProgressiveStart(r, make(), aggregate=no_aggregate, limits=Limits(webgpu_rows=999))
    r.set_from_json("capabilities", REPORT)
    assert p.decision.mode == "server" and p.decision.reason == "budget"
    assert p.state == "server" and len(r.source.data["x"]) == 0


def test_policy_keeps_rows_on_the_server():
    r = renderer()
    p = ProgressiveStart(r, make(), aggregate=no_aggregate, client_rows_allowed=False)
    r.set_from_json("capabilities", REPORT)
    ack(r, 0)
    assert p.decision.reason == "policy" and p.state == "server"
    assert len(r.source.data["x"]) == 0 and r.aggregation == "server"


def test_override_server_never_streams():
    r = renderer()
    p = ProgressiveStart(r, make(), aggregate=no_aggregate, aggregation="server")
    r.set_from_json("capabilities", REPORT)
    assert p.decision.reason == "override" and len(r.source.data["x"]) == 0


def test_unparseable_report_uses_the_unknown_client_budget():
    r = renderer()
    p = ProgressiveStart(r, make(), aggregate=no_aggregate, limits=Limits(unknown_client_rows=10))
    r.set_from_json("capabilities", {"version": "x"})
    assert p.decision.reason == "no-capabilities" and p.state == "server"


def test_close_hands_the_renderer_to_another_start():
    r = renderer(agg="count")
    seen = []
    first = ProgressiveStart(r, make(), aggregate=lambda cols, req: seen.append("first"), chunk_rows=300)
    first.close()
    assert first.state == "closed"
    second = ProgressiveStart(r, make(500, seed=1), aggregate=lambda cols, req: seen.append("second"))
    r.set_from_json("capabilities", REPORT)
    assert first.decision is None and second.state == "streaming"
    assert len(r.source.data["x"]) == 500
    ack(r)
    assert second.state == "client" and r.aggregation == "client"
    second.close()
    r.set_from_json(
        "aggregate_request",
        {
            "id": 1,
            "x_range": [0, 1],
            "y_range": [0, 1],
            "width": 4,
            "height": 4,
            "agg": "count",
            "values": "v",
            "category": "cat",
            "categories": ["a", "b", "c"],
        },
    )
    assert seen == []


def test_answers_requests_from_the_quantized_columns():
    seen = []
    r = renderer(agg="count")

    def aggregate(columns, request):
        seen.append((columns, request))
        return np.zeros((request["height"], request["width"]), np.uint32)

    p = ProgressiveStart(r, make(), aggregate=aggregate)
    r._answer(
        {
            "id": 0,
            "x_range": [0, 1],
            "y_range": [0, 1],
            "width": 4,
            "height": 3,
            "agg": "count",
            "values": "v",
            "category": "cat",
            "categories": ["a", "b", "c"],
        }
    )
    [(columns, request)] = seen
    assert columns is p.columns and request["width"] == 4
    assert request["origin"] == (p.columns["x"].min(), p.columns["y"].min()) == p.origin == r.origin
    assert r.aggregate_response is not None


def test_extra_columns_count_against_the_budget():
    r = renderer(agg="count")
    p = ProgressiveStart(r, make(), aggregate=no_aggregate)
    # count needs x and y; v (float32) and cat (int8) ride along.
    assert p.extra_bytes_per_row == 5


def test_empty_data_switches_on_the_first_acknowledgement():
    r = renderer()
    p = ProgressiveStart(r, make(0), aggregate=no_aggregate)
    assert r.data_bounds is None
    r.set_from_json("capabilities", REPORT)
    assert p.state == "streaming"
    ack(r, 0)
    assert p.state == "client" and r.aggregation == "client"


# ---------------------------------------------------------------- Bokeh server, switch is invisible

APP = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, {tests!r})
    import numpy as np
    from bokeh.io import curdoc
    from bokeh.plotting import figure

    from datashader_bokeh import DatashaderHoverTool, DatashaderRenderer, ProgressiveStart
    import server_stub

    try:
        import datashader_rs  # noqa: F401
        aggregate = None  # the default AggregationService
    except ImportError:
        aggregate = server_stub.aggregate

    N = 200_000
    rng = np.random.default_rng(5)
    centers = np.array([(-1.5, -1.0), (1.2, 0.8), (0.0, 1.8)])
    idx = rng.integers(0, 3, N)
    pts = centers[idx] + rng.normal(0, 1, (N, 2)) * np.array([0.5, 0.35, 0.25])[idx, None]
    data = {{"x": pts[:, 0], "y": pts[:, 1], "v": np.sin(pts[:, 0] * 1.5) + np.cos(pts[:, 1] * 2.0), "cat": idx}}

    args = curdoc().session_context.request.arguments
    agg = args["agg"][0].decode()
    backend = args["backend"][0].decode()
    fig = figure(width=500, height=400, x_range=(-4, 4), y_range=(-3, 4), tools="pan,wheel_zoom")
    r = DatashaderRenderer(x="x", y="y", values="v", category="cat", categories=["a", "b", "c"], agg=agg,
                           how="linear", backend=backend)
    p = ProgressiveStart(r, data, aggregate=aggregate, chunk_rows=40_000)
    # The test holds the hand-over back until it has read the server frame.
    decide = p._decide
    p._decide = lambda: decide() if r.tags == ["go"] else None
    r.on_change("tags", lambda attr, old, new: p._decide())
    fig.renderers.append(r)
    fig.add_tools(DatashaderHoverTool(tooltips=[("value", "@value{{%.9g}}")], formatters={{"@value": "printf"}}))
    curdoc().add_root(fig)
    """
)


@pytest.fixture(scope="module")
def app_url(tmp_path_factory):
    yield from serve_app(tmp_path_factory.mktemp("progressive_app"), APP.format(tests=TESTS), "?agg=count&backend=cpu")


def serve_app(d, source, probe):
    (d / "main.py").write_text(source)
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
                urllib.request.urlopen(f"{url}{probe}", timeout=5).close()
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


SWITCHED = """() => { const d = window.__ds()
  return d.r.model.aggregation == "client" && d.r.stats.uploads == 1 && !d.r.busy
    && d.r.stats.drawn == d.r.stats.frames && d.r.has_finished() }"""


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("agg", ["count", "mean", "count_cat"])
def test_switch_to_client_is_invisible(browser, app_url, agg, backend):
    pg = open_raw(browser, f"{app_url}?agg={agg}&backend={backend}")
    try:
        pg.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        first = pg.evaluate(STATE_JS)
        assert first["active_backend"] == "server" and first["stats"]["uploads"] == 0
        assert pg.evaluate("() => window.__ds().r.model.source.get_length()") == 0
        before_agg = pg.evaluate(AGG_JS)
        before_px, _ = grab_frame(pg)
        pg.wait_for_function("() => window.__ds().r.model.capabilities != null", timeout=30000)
        pg.evaluate('() => { window.__ds().r.model.tags = ["go"] }')
        pg.wait_for_function(SWITCHED, timeout=60000)
        state = pg.evaluate(STATE_JS)
        assert state["active_backend"] == backend
        assert pg.evaluate("() => window.__ds().r.model.received_rows") == 200_000
        after_px, _ = grab_frame(pg)
        diff = np.abs(before_px.astype(int) - after_px.astype(int)).max(axis=-1)
        print(f"{agg} {backend}: {int((diff > 0).sum())} of {diff.size} pixels differ, by at most {diff.max()}")
        if backend == "cpu" or (backend == "wasm" and HAS_RS):
            # The service bins with the browser's float32 rule from the renderer's origin, as the
            # JS CPU loop and WASM do (server_stub copies the JS CPU loop).
            assert before_agg == pg.evaluate(AGG_JS)
            assert (diff == 0).all()
        else:
            # WebGPU may move a point within rounding of a cell edge and shades count_cat on the
            # GPU, which rounds some colours 1/255 away from the CPU shading of the server aggregate.
            assert (diff > 1).mean() < 1e-3
        # Later views aggregate locally and send no more requests.
        requests = state["stats"]["requests"]
        set_view(pg, (-0.5, 2.5), (-0.4, 2.1))
        state = pg.evaluate(STATE_JS)
        assert state["stats"]["requests"] == requests and state["stats"]["aggregations"] >= 2
        assert not pg.errors, pg.errors
    finally:
        pg.close()


# ---------------------------------------------------------------- Bokeh server, hand-over to a successor

SUCCESSOR_APP = textwrap.dedent(
    """
    import numpy as np
    from bokeh.io import curdoc
    from bokeh.plotting import figure

    from datashader_bokeh import DatashaderRenderer, ProgressiveStart

    def points(seed):
        rng = np.random.default_rng(seed)
        return {{"x": rng.normal(0, 1, 5000), "y": rng.normal(0, 1, 5000)}}

    fig = figure(width=400, height=300, x_range=(-4, 4), y_range=(-4, 4))
    r = DatashaderRenderer(x="x", y="y", agg="count", backend="cpu")
    starts = [ProgressiveStart(r, points(0), aggregate=lambda cols, req: None)]

    def swap(attr, old, new):
        if new == ["swap"]:
            starts[-1].close()
            starts.append(ProgressiveStart(r, points(1), aggregate=lambda cols, req: None))

    def mark(attr, old, new):
        r.name = f"{{len(starts)}}:{{starts[-1].state}}"

    r.on_change("tags", swap)
    r.on_change("aggregation", mark)
    fig.renderers.append(r)
    curdoc().add_root(fig)
    """
)


@pytest.fixture(scope="module")
def successor_url(tmp_path_factory):
    yield from serve_app(tmp_path_factory.mktemp("successor_app"), SUCCESSOR_APP.format(), "")


def test_successor_with_the_same_rows_reaches_client(browser, successor_url):
    """A successor sends as many rows as its predecessor, so its acknowledgement repeats the last count."""
    pg = open_raw(browser, successor_url)
    try:
        pg.wait_for_function("() => window.__ds().r.model.name == '1:client'", timeout=30000)
        pg.evaluate('() => { window.__ds().r.model.tags = ["swap"] }')
        pg.wait_for_function("() => window.__ds().r.model.name == '2:client'", timeout=30000)
        assert pg.evaluate("() => window.__ds().r.model.received_rows") == 5000
        assert not pg.errors, pg.errors
    finally:
        pg.close()
