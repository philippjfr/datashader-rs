"""Viewport hybrid: server aggregates for wide views, rows of a resident region for small ones.

The unit tests play the browser by setting ``aggregate_request`` from JSON. The Bokeh server test
zooms into a region under the budget and checks that the frame the browser draws from the shipped
rows is identical to the server's for the same view, that views inside the region need no
requests and that views outside it go back to the server.
"""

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
from server_stub import ScanIndex
from test_capabilities import REPORT
from test_server_aggregation import AGG_JS, STATE_JS, WAIT_SETTLED, open_raw, set_view

from datashader_bokeh import DatashaderRenderer, ViewportHybrid
from datashader_bokeh.resolver import Limits
from helpers import BACKENDS, grab_frame

TESTS = os.path.dirname(os.path.abspath(__file__))
N = 2000


def make(n=N, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "x": rng.uniform(0, 10, n),
        "y": rng.uniform(0, 10, n),
        "v": rng.normal(0, 1, n),
        "cat": pd.Categorical(rng.choice(["a", "b", "c"], n)),
    }


def renderer(**kw):
    return DatashaderRenderer(x="x", y="y", values="v", category="cat", **kw)


class Recorder:
    def __init__(self):
        self.requests = []

    def __call__(self, columns, request):
        self.requests.append(request)
        ncat = (len(request["categories"]),) if request["agg"] == "count_cat" else ()
        return np.zeros((request["height"], request["width"], *ncat), np.uint32)


def hybrid(r, data=None, **kw):
    data = make() if data is None else data
    agg = Recorder()
    index = ScanIndex(np.asarray(data["x"], np.float32), np.asarray(data["y"], np.float32))
    return ViewportHybrid(r, data, aggregate=agg, index=index, **kw), agg, index


def ask(r, xr, yr, rid=0):
    r.set_from_json(
        "aggregate_request",
        {
            "id": rid,
            "x_range": list(xr),
            "y_range": list(yr),
            "width": 40,
            "height": 30,
            "agg": r.agg,
            "values": r.values,
            "category": r.category,
            "categories": r.categories,
        },
    )


def in_box(h, box):
    x, y = h.columns["x"], h.columns["y"]
    (x0, x1), (y0, y1) = box
    return np.flatnonzero((x0 <= x) & (x <= x1) & (y0 <= y) & (y <= y1))


def test_starts_in_server_mode_without_rows():
    r = renderer(agg="count")
    h, _, _ = hybrid(r, budget=100)
    assert r.aggregation == "server" and r.resident_region is None and h.region is None
    assert {k: len(v) for k, v in r.source.data.items()} == dict.fromkeys(h.columns, 0)
    x, y = h.columns["x"], h.columns["y"]
    assert r.data_bounds == (x.min(), x.max(), y.min(), y.max())


def test_wide_views_stay_on_the_server():
    r = renderer(agg="count")
    h, agg, index = hybrid(r, budget=100)
    ask(r, (0, 10), (0, 10))
    assert len(agg.requests) == 1 and agg.requests[0]["origin"] == h.origin
    assert r.aggregate_response is not None
    assert len(r.source.data["x"]) == 0 and r.resident_region is None and h.shipped == 0
    # One count, stopped at the budget rather than walking every row; the view alone is not tried.
    assert index.limits == [100]


def test_small_views_ship_their_rows_and_box():
    r = renderer(agg="mean")
    h, agg, _ = hybrid(r, budget=200, min_margin=0.5, max_margin=0.5)
    ask(r, (4, 5), (4, 5), rid=7)
    box = ((3.5, 5.5), (3.5, 5.5))
    rows = in_box(h, box)
    assert 0 < len(rows) <= 200
    assert r.resident_region == (3.5, 5.5, 3.5, 5.5) == h.region
    assert r.aggregation == "server" and h.shipped == 1 and h.shipped_rows == len(rows)
    for k, col in h.columns.items():
        np.testing.assert_array_equal(r.source.data[k], col[rows])
        assert r.source.data[k].dtype == col.dtype
    # The aggregate answering the same request bins like the browser will: from the renderer's origin.
    [request] = agg.requests
    assert request["id"] == 7
    assert request["origin"] == h.origin == tuple(r.origin) == (h.columns["x"].min(), h.columns["y"].min())


def test_a_hilbert_index_ships_the_same_rows():
    rs = pytest.importorskip("datashader_rs")
    data = make(20_000, seed=3)
    x, y = np.asarray(data["x"], np.float32), np.asarray(data["y"], np.float32)
    order = rs.RowOrder.hilbert(x, y)
    data = {k: (order.apply(np.asarray(v)) if k != "cat" else v.take(order.order)) for k, v in data.items()}
    r = renderer(agg="count")
    agg = Recorder()
    index = rs.HilbertIndex(order.apply(x), order.apply(y))
    h = ViewportHybrid(r, data, aggregate=agg, index=index, budget=2000, min_margin=0.5, max_margin=0.5)
    ask(r, (4, 5), (4, 5))
    rows = in_box(h, ((3.5, 5.5), (3.5, 5.5)))
    assert 0 < len(rows) <= 2000 and h.shipped_rows == len(rows)
    for k, col in h.columns.items():
        np.testing.assert_array_equal(r.source.data[k], col[rows])


def test_a_held_box_is_not_sent_again():
    r = renderer(agg="count")
    h, agg, _ = hybrid(r, budget=200, min_margin=0.5, max_margin=0.5)
    ask(r, (4, 5), (4, 5), rid=1)
    assert h.shipped == 1
    # The same view at another size (a full-resolution frame after a coarse one), or a view
    # inside the box asked for before its rows arrived: answered, nothing shipped again.
    ask(r, (4, 5), (4, 5), rid=2)
    ask(r, (4.2, 4.8), (3.6, 5.4), rid=3)
    assert len(agg.requests) == 3 and h.shipped == 1 and r.resident_region == (3.5, 5.5, 3.5, 5.5)
    ask(r, (6, 7), (6, 7), rid=4)
    assert h.shipped == 2 and r.resident_region == (5.5, 7.5, 5.5, 7.5)


def test_box_grows_to_a_share_of_the_budget():
    r = renderer(agg="count")
    h, _, index = hybrid(r, budget=400, box_fraction=0.5)
    view = ((4.5, 5), (4.5, 5))
    ask(r, *view)
    (x0, x1), (y0, y1) = view
    bx0, bx1, by0, by1 = r.resident_region
    margin = (x1 - bx1) / (x0 - x1)
    # The widest doubling of the margin from 0.25 that holds at most half the budget.
    assert margin in (0.25, 0.5, 1, 2, 4, 8, 16) and margin > 0.25
    assert len(r.source.data["x"]) == len(in_box(h, ((bx0, bx1), (by0, by1)))) <= 200
    wider = (np.array([x0, x1]) + np.array([-1, 1]) * 2 * margin * (x1 - x0),) * 2
    assert len(in_box(h, wider)) > 200
    # Every count stopped at the budget.
    assert set(index.limits) == {400}


def test_box_takes_the_smallest_margin_when_only_the_budget_fits():
    r = renderer(agg="count")
    data = make()
    h, _, _ = hybrid(r, data, budget=10**6)
    view, smallest = ((4, 5), (4, 5)), ((3.75, 5.25), (3.75, 5.25))
    h.budget = len(in_box(h, smallest))
    ask(r, *view)
    assert r.resident_region == (3.75, 5.25, 3.75, 5.25) and len(r.source.data["x"]) == h.budget


def test_a_box_no_wider_than_the_view_is_never_shipped():
    """The taxi preview shipped the view itself when its padded box was over the budget."""
    r = renderer(agg="count")
    h, agg, _ = hybrid(r, budget=10**6)
    view, smallest = ((4, 5), (4, 5)), ((3.75, 5.25), (3.75, 5.25))
    assert len(in_box(h, view)) < len(in_box(h, smallest))
    h.budget = len(in_box(h, smallest)) - 1
    ask(r, *view)
    assert len(agg.requests) == 1 and h.shipped == 0 and r.resident_region is None
    assert len(r.source.data["x"]) == 0


def pan_and_zoom(r, h, views):
    """Plays views as the browser would: inside the resident box they stay local, else they ask."""
    frames = 0
    for view in views:
        box = r.resident_region
        (x0, x1), (y0, y1) = view
        if (
            box is not None
            and r.aggregation == "server"
            and box[0] <= x0
            and x1 <= box[1]
            and box[2] <= y0
            and y1 <= box[3]
        ):
            continue
        if r.aggregation == "client":
            continue
        ask(r, *view, rid=frames)
        frames += 1
    return frames, h.shipped


def sweep(start, step, n):
    (x0, x1), (y0, y1) = start
    return [((x0 + i * step, x1 + i * step), (y0, y1)) for i in range(n)]


def test_pans_stay_inside_a_budget_sized_box():
    data = make(20_000, seed=3)
    # Pan right by a fifth of the view, 25 times: four view widths and a half in all.
    views = sweep(((2, 2.5), (5, 5.5)), 0.1, 25)
    fixed = ViewportHybrid(
        r1 := renderer(agg="count"),
        data,
        aggregate=Recorder(),
        index=ScanIndex(np.float32(data["x"]), np.float32(data["y"])),
        budget=5000,
        min_margin=0.5,
        max_margin=0.5,
    )
    grown = ViewportHybrid(
        r2 := renderer(agg="count"),
        data,
        aggregate=Recorder(),
        index=ScanIndex(np.float32(data["x"]), np.float32(data["y"])),
        budget=5000,
    )
    frames_fixed, shipped_fixed = pan_and_zoom(r1, fixed, views)
    frames_grown, shipped_grown = pan_and_zoom(r2, grown, views)
    # A fixed half-view margin is left every third pan; a box grown to a quarter of the budget
    # (five view widths across here) holds eight pans or more.
    assert (frames_fixed, shipped_fixed) == (9, 9)
    assert (frames_grown, shipped_grown) == (3, 3)


def test_rows_of_every_view_go_to_client_mode():
    r = renderer(agg="count_cat")
    h, _, _ = hybrid(r, budget=N)
    ask(r, (2, 8), (2, 8))
    # The widened box covers the data: the browser holds the dataset in its own row order.
    assert r.aggregation == "client" and r.resident_region is None and h.region is None
    for k, col in h.columns.items():
        np.testing.assert_array_equal(r.source.data[k], col)


def test_policy_keeps_rows_on_the_server():
    r = renderer(agg="count")
    h, agg, _ = hybrid(r, budget=N, client_rows_allowed=False)
    ask(r, (4, 5), (4, 5))
    assert len(agg.requests) == 1 and h.shipped == 0 and len(r.source.data["x"]) == 0


def test_leaving_the_region_ships_the_next_one():
    r = renderer(agg="count")
    h, _, _ = hybrid(r, budget=300, min_margin=0.5, max_margin=0.5)
    ask(r, (1, 2), (1, 2), rid=0)
    ask(r, (7, 8), (7, 8), rid=1)
    assert h.shipped == 2 and r.resident_region == (6.5, 8.5, 6.5, 8.5)
    np.testing.assert_array_equal(r.source.data["x"], h.columns["x"][in_box(h, ((6.5, 8.5), (6.5, 8.5)))])
    # A wide view after that answers with aggregates and keeps the last region.
    ask(r, (0, 10), (0, 10), rid=2)
    assert h.shipped == 2 and r.resident_region == (6.5, 8.5, 6.5, 8.5)


def test_default_budget_follows_the_capability_report():
    r = renderer(agg="count")
    h, _, index = hybrid(r, limits=Limits(unknown_client_rows=50, webgpu_rows=500, wasm_rows=500, cpu_rows=500))
    assert h.max_rows == 50
    r.set_from_json("capabilities", REPORT)
    assert h.max_rows == 500
    ask(r, (4, 6), (4, 6))
    assert index.limits[0] == 500 and h.shipped == 1


def test_rejects_bad_arguments():
    with pytest.raises(ValueError, match="margin"):
        hybrid(renderer(), min_margin=0)
    with pytest.raises(ValueError, match="margin"):
        hybrid(renderer(), min_margin=2, max_margin=1)
    with pytest.raises(ValueError, match="box_fraction"):
        hybrid(renderer(), box_fraction=1.5)
    with pytest.raises(ValueError, match="budget"):
        hybrid(renderer(), budget=-1)


# ---------------------------------------------------------------- Bokeh server, hand-over is invisible

APP = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, {tests!r})
    import numpy as np
    from bokeh.io import curdoc
    from bokeh.plotting import figure

    from datashader_bokeh import DatashaderRenderer, ViewportHybrid
    import server_stub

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
    index = server_stub.ScanIndex(pts[:, 0].astype(np.float32), pts[:, 1].astype(np.float32))
    h = ViewportHybrid(r, data, aggregate=server_stub.aggregate, index=index, budget=30_000,
                       min_margin=0.5, max_margin=0.5)
    # The test holds the rows back until it has read the server's frame of the same view.
    ship = h._ship
    h._ship = lambda: ship() if r.tags == ["go"] else None
    r.on_change("tags", lambda attr, old, new: ship())
    fig.renderers.append(r)
    curdoc().add_root(fig)
    """
)


@pytest.fixture(scope="module")
def app_url(tmp_path_factory):
    d = tmp_path_factory.mktemp("viewport_app")
    (d / "main.py").write_text(APP.format(tests=TESTS))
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
                urllib.request.urlopen(f"{url}?agg=count&backend=cpu", timeout=5).close()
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


LOCAL = """() => { const d = window.__ds()
  return d.r.model.resident_region != null && d.r.stats.uploads == 1 && !d.r.busy
    && d.r.stats.drawn == d.r.stats.frames && d.r.has_finished() }"""
SOURCE_ROWS = "() => window.__ds().r.model.source.get_length()"


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("agg", ["count", "mean", "count_cat"])
def test_zoom_into_region_is_invisible_and_local(browser, app_url, agg, backend):
    pg = open_raw(browser, f"{app_url}?agg={agg}&backend={backend}")
    try:
        pg.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        # The whole dataset is over the budget: server aggregates, no rows.
        assert pg.evaluate(STATE_JS)["active_backend"] == "server"
        assert pg.evaluate(SOURCE_ROWS) == 0
        # A view of the sparse upper right holds a few thousand points.
        view = ((1.5, 3.0), (1.5, 2.6))
        set_view(pg, *view)
        server_agg = pg.evaluate(AGG_JS)
        server_px, _ = grab_frame(pg)
        assert pg.evaluate(SOURCE_ROWS) == 0
        pg.evaluate('() => { window.__ds().r.model.tags = ["go"] }')
        pg.wait_for_function(LOCAL, timeout=60000)
        state = pg.evaluate(STATE_JS)
        assert state["active_backend"] == backend
        rows = pg.evaluate(SOURCE_ROWS)
        assert 0 < rows <= 30_000
        assert pg.evaluate("() => window.__ds().r.rows_resident") is False
        # The browser timed the answer: the server's aggregate and the rows shipped with it.
        transfer = pg.evaluate("() => window.__ds().r.model.transfer")
        assert transfer["id"] == state["stats"]["requests"] - 1
        assert transfer["bytes"] > rows * 8 and transfer["ms"] > 0
        local_px, _ = grab_frame(pg)
        diff = np.abs(server_px.astype(int) - local_px.astype(int)).max(axis=-1)
        print(f"{agg} {backend}: {rows} rows; {int((diff > 0).sum())} of {diff.size} pixels differ, by {diff.max()}")
        if backend == "cpu":
            # server_stub bins as the JS CPU loop, from the same float32 rows and origin.
            assert server_agg == pg.evaluate(AGG_JS)
            assert (diff == 0).all()
        else:
            # As for a progressive start: WASM bins with core's float64 rule until H9, WebGPU
            # shades count_cat on the GPU and rounds some colours 1/255 away.
            assert (diff > 1).mean() < 1e-3

        # Pans and zooms inside the region are aggregated here without a request.
        requests = state["stats"]["requests"]
        set_view(pg, (1.7, 2.7), (1.6, 2.4))
        set_view(pg, (1.2, 2.2), (1.1, 1.9))
        state = pg.evaluate(STATE_JS)
        assert state["stats"]["requests"] == requests and state["stats"]["uploads"] == 1
        assert state["active_backend"] == backend

        # Zooming out of it goes back to server aggregates; the rows stay for a return.
        set_view(pg, (-4, 4), (-3, 4))
        state = pg.evaluate(STATE_JS)
        assert state["stats"]["requests"] == requests + 1 and state["active_backend"] == "server"
        assert pg.evaluate(SOURCE_ROWS) == rows
        set_view(pg, (1.5, 3.0), (1.5, 2.6))
        state = pg.evaluate(STATE_JS)
        assert state["stats"]["requests"] == requests + 1 and state["stats"]["uploads"] == 1
        assert not pg.errors, pg.errors
    finally:
        pg.close()


def test_rows_are_timed_against_the_request_they_answer(browser, app_url):
    # The rows shipped after the aggregate of request n may arrive once request n + 1 is out;
    # timing them from n + 1 would make a slow link look fast.
    pg = open_raw(browser, f"{app_url}?agg=count&backend=cpu")
    try:
        pg.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        transfer = pg.evaluate(
            """async () => {
              const v = window.__ds().r, now = performance.now()
              v.transfer_samples.set(1000, {t0: now - 400, bytes: 0, last: 0})
              v.transfer_samples.set(1001, {t0: now - 10, bytes: 0, last: 0})
              v.rows_answer = 1000
              const data = new Map([["x", new Float32Array(50000)], ["y", new Float32Array(50000)]])
              v.model.source.setv({data}, {sync: false})
              await new Promise((resolve) => setTimeout(resolve, 20))
              return v.model.transfer
            }"""
        )
        assert transfer["id"] == 1000 and transfer["bytes"] == 400_000 and transfer["ms"] >= 400
        assert not pg.errors, pg.errors
    finally:
        pg.close()
