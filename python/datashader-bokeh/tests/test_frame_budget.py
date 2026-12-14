"""Server frames sized from the measured link: the server reports its answer time, the browser
times each frame's transfer with it and asks for frames that arrive in about
``server_move_transfer_ms`` while the view moves and ``server_rest_transfer_ms`` once it rests.

The estimator itself is unit-tested in tests/js/frame_budget.test.mjs, run here with Node.
"""

import base64
import importlib.util
import shutil
import subprocess
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest
from bokeh.embed import file_html
from bokeh.plotting import figure
from bokeh.resources import INLINE

from datashader_bokeh import DatashaderRenderer
from datashader_bokeh.renderer import capped_frame_size
from datashader_bokeh.wire import encode_aggregate
from helpers import HELPER_JS, ThrottledProxy, bokeh_serve, free_port
from test_server_aggregation import STATE_JS, TickDoc, open_raw, request

HERE = Path(__file__).resolve().parent


def test_estimator_units():
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs Node.js")
    out = subprocess.run(
        [node, "--test", str(HERE / "js" / "frame_budget.test.mjs")], capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stdout + out.stderr


# ---------------------------------------------------------------- the server's answer time (no browser)


def test_targets_default_to_150_ms_moving_and_1_s_at_rest():
    r = DatashaderRenderer()
    assert (r.server_move_transfer_ms, r.server_rest_transfer_ms) == (150, 1000)


def watch(r):
    events = []
    for attr in ("aggregate_timing", "aggregate_response"):
        r.on_change(attr, lambda attr, old, new: events.append((attr, new)))
    return events


def test_each_frame_follows_its_answer_time():
    r = DatashaderRenderer(aggregation="server", x="x", y="y")
    events = watch(r)
    req = request(id=7, agg="count", values=None, category=None, categories=None)

    def preview(q):
        return encode_aggregate(np.ones((2, 2), np.uint32), "count", (0, 8), (0, 6))

    def exact(q):
        time.sleep(0.05)
        return np.zeros((q["height"], q["width"]), np.uint32)

    r.on_aggregate_request(exact, preview=preview)
    r.set_from_json("aggregate_request", req)
    attrs = [attr for attr, _ in events]
    assert attrs == ["aggregate_timing", "aggregate_response"] * 2
    (_, t_preview), _, (_, t_exact), _ = events
    assert t_preview["id"] == t_exact["id"] == 7
    # The exact frame's time runs from the request's arrival, so it covers the preview and the aggregate.
    assert 0 <= t_preview["ms"] < 50 <= t_exact["ms"]


def test_background_answer_time_includes_the_wait():
    kw = dict(aggregation="server", x="x", y="y", values="v", category="cat", categories=["a", "b"])
    r = DatashaderRenderer(agg="count_cat", **kw)
    events = watch(r)

    def aggregate(q):
        time.sleep(0.03)
        return np.zeros((q["height"], q["width"], 2), np.uint32)

    r.on_aggregate_request(aggregate, background=True)
    doc = TickDoc()
    # Not answered at once: the time also covers the worker and the tick it is set in.
    r._request_times[3] = time.perf_counter() - 0.1
    r._queue_answer(doc, r._checked_request(request(id=3)), aggregate)
    doc.run_next()
    # The frame follows in the next tick, so that a session combining one callback's changes
    # into one message (Panel's) still sends the answer time in a message of its own.
    assert [attr for attr, _ in events] == ["aggregate_timing"]
    timing = events[0][1]
    assert timing["id"] == 3 and timing["ms"] >= 130
    doc.run_next()
    assert [attr for attr, _ in events] == ["aggregate_timing", "aggregate_response"]


def test_an_unchecked_request_gets_no_answer_time():
    r = DatashaderRenderer(aggregation="server", x="x", y="y")
    events = watch(r)
    r.on_aggregate_request(lambda q: np.zeros((q["height"], q["width"]), np.uint32))
    r.set_from_json("aggregate_request", request(id=1, agg="sum", values=None, category=None, categories=None))
    assert events == [] and r._request_times == {}


# ---------------------------------------------------------------- static page, injected frames

STAGE_JS = """(b64) => {
  const bin = atob(b64)
  const buf = new Uint8Array(bin.length)
  for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i)
  window.__frame = buf.buffer
}"""
# The answer time and the frame as separate messages, as Bokeh sends them...
TIMING_JS = """([id, ms]) => {
  window.__ds().r.model.aggregate_timing = {id, ms}
  return performance.now()
}"""
FRAME_JS = """() => { window.__ds().r.model.aggregate_response = window.__frame }"""
# ...or in one, as Panel's unlocked writes do.
TOGETHER_JS = """([id, ms]) => {
  const {r} = window.__ds()
  r.model.aggregate_timing = {id, ms}
  r.model.aggregate_response = window.__frame
}"""
PAN_JS = """(i) => window.__ds().view.frame.x_range.setv({start: i/10, end: 4 + i/10})"""


def noise(req, seed=0):
    """A mean frame of random float64s, which hardly compresses: about 8 bytes per pixel on the wire."""
    values = np.random.default_rng(seed).random((req["height"], req["width"]))
    return encode_aggregate(values, "mean", req["x_range"], req["y_range"], id=req["id"])


# Bytes per ms of the simulated slow link: 8 Mbit/s.
SLOW = 1000


def answer(pg, req, rate=None, buf=None, together=False, server_ms=5.0):
    """Answers `req` with `buf` (random floats by default) as a link of `rate` bytes per ms would
    deliver it after the server spent `server_ms` on it, or at once with the server's time being all of
    the time since the request was sent (rate None, a link too fast to measure). The answer time
    arrives as the frame starts to arrive, or with the frame if `together`."""
    buf = noise(req) if buf is None else buf
    pg.evaluate(STAGE_JS, base64.b64encode(buf).decode())
    sent, now = pg.evaluate(f"() => [window.__ds().r.sent.get({req['id']}).t, performance.now()]")
    if rate is None:
        server_ms = max(now - sent - 1, 0)
        pg.evaluate(TOGETHER_JS, [req["id"], server_ms])
    else:
        start = max(sent + server_ms, getattr(pg, "last_arrival", 0))
        if not together:
            if start > now:
                pg.wait_for_timeout(start - now)
            start = pg.evaluate(TIMING_JS, [req["id"], server_ms])
        now = pg.evaluate("() => performance.now()")
        due = start + len(buf) / rate
        if due > now:
            pg.wait_for_timeout(due - now)
        pg.evaluate(TOGETHER_JS if together else FRAME_JS, [req["id"], server_ms])
    pg.last_arrival = pg.evaluate("() => performance.now()")
    pg.wait_for_function(f"() => window.__ds().r.received_id >= {req['id']} && window.__ds().r.decoding == 0")
    return len(buf)


def wait_requests(pg, n):
    pg.wait_for_function(f"() => window.__ds().r.stats.requests >= {n}", timeout=10000)
    return pg.evaluate(STATE_JS)


def page(pages_dir, server, name, dpr_ratio=None, **kw):
    fig = figure(width=400, height=300, x_range=(0, 4), y_range=(0, 3), tools="pan,wheel_zoom")
    r = DatashaderRenderer(aggregation="server", x="x", y="y", values="v", agg="mean", data_bounds=(0, 4, 0, 3), **kw)
    if dpr_ratio is not None:
        r.server_pixel_ratio = dpr_ratio
    fig.renderers.append(r)
    (pages_dir / f"{name}.html").write_text(file_html(fig, INLINE, "test"))
    return f"{server}/{name}.html"


def css_size(pg):
    geo = pg.evaluate("() => { const fb = window.__ds().view.frame.bbox; return [fb.width, fb.height] }")
    return round(geo[0]), round(geo[1])


@pytest.mark.parametrize("rate,together", [(SLOW, False), (SLOW, True), (None, False)])
def test_a_slow_frame_caps_the_next_moving_request(browser, pages_dir, server, rate, together):
    pg = open_raw(browser, page(pages_dir, server, "budget_mean"))
    try:
        full = css_size(pg)
        req = wait_requests(pg, 1)["request"]
        assert (req["width"], req["height"]) == full
        if together:
            # Without a round trip a frame that comes with its answer time is no sample; a small
            # frame (a preview) measures it.
            small = encode_aggregate(np.zeros((8, 8)), "mean", (-1, 5), (-1, 4), id=req["id"])
            answer(pg, req, None, small)
            assert pg.evaluate("() => window.__ds().r.stats.link_mbps") is None
        nbytes = answer(pg, req, rate, together=together)
        pg.evaluate(PAN_JS, 1)
        moving = wait_requests(pg, 2)["request"]
        stats = pg.evaluate("() => window.__ds().r.stats")
        caps = stats["frame_caps"]
        if rate is None:
            # A link too fast to time: no estimate, no cap, the frame is asked for at full size, once.
            assert (moving["width"], moving["height"]) == full
            assert stats["link_mbps"] is None and caps == {"move": None, "rest": None}
            answer(pg, moving)
            pg.wait_for_timeout(500)
            assert pg.evaluate(STATE_JS)["stats"]["requests"] == 2
            return
        # About 1 MB at 8 Mbit/s: a frame of 8 bytes per pixel (twice frame_bytes_per_pixel's 4,
        # float64 on the wire) that arrives in 150 ms has a sixth of the pixels.
        assert stats["link_mbps"] == pytest.approx(rate * 8 / 1000, rel=0.15)
        ratio = nbytes / (full[0] * full[1] * 4)
        assert caps["move"] == pytest.approx(rate * 150 / (ratio * 4), rel=0.15)
        assert (moving["width"], moving["height"]) == capped_frame_size(*full, caps["move"], 64 * 2**20, 4)
        assert moving["width"] * moving["height"] < full[0] * full[1] / 3
        assert moving["x_range"] == [0.1, 4.1]
        # Once the view rests it is asked for at full size: a second fits in the resting cap.
        assert caps["rest"] > full[0] * full[1]
        rest = wait_requests(pg, 3)["request"]
        assert (rest["width"], rest["height"]) == full and rest["x_range"] == moving["x_range"]
        assert not pg.errors, pg.errors
    finally:
        pg.close()


def test_a_cap_that_barely_binds_is_not_applied(browser, pages_dir, server):
    # About 4 MB/s: the 150 ms cap is about three quarters of the frame. Cutting it that little
    # would cost a second request at rest, so the moving frame is asked for at full size.
    pg = open_raw(browser, page(pages_dir, server, "budget_barely"))
    try:
        full = css_size(pg)
        answer(pg, wait_requests(pg, 1)["request"], 4 * SLOW)
        pg.evaluate(PAN_JS, 1)
        moving = wait_requests(pg, 2)["request"]
        caps = pg.evaluate("() => window.__ds().r.stats.frame_caps")
        assert full[0] * full[1] / 1.5 < caps["move"] < full[0] * full[1]
        assert (moving["width"], moving["height"]) == full
        pg.wait_for_timeout(500)
        assert pg.evaluate(STATE_JS)["stats"]["requests"] == 2
        assert not pg.errors, pg.errors
    finally:
        pg.close()


def test_previews_do_not_count_and_an_aggregation_change_keeps_only_the_rate(browser, pages_dir, server):
    pg = open_raw(browser, page(pages_dir, server, "budget_preview"))
    try:
        full = css_size(pg)
        first = wait_requests(pg, 1)["request"]
        # A preview from the pyramid: half the size, wider ranges and all zeros, which compress to
        # almost nothing. It times the link but says nothing of the exact frames' bytes per pixel.
        w, h = first["width"] // 2, first["height"] // 2
        preview = encode_aggregate(np.zeros((h, w)), "mean", (-1, 5), (-1, 4), id=first["id"])
        answer(pg, first, SLOW, preview, server_ms=2.0)
        nbytes = answer(pg, first, SLOW)
        ratio = nbytes / (full[0] * full[1] * 4)
        pg.evaluate(PAN_JS, 1)
        moving = wait_requests(pg, 2)["request"]
        stats = pg.evaluate("() => window.__ds().r.stats")
        rate = stats["link_mbps"] * 1000 / 8
        assert stats["frame_caps"]["move"] == pytest.approx(rate * 150 / (ratio * 4), rel=0.02)
        assert moving["width"] * moving["height"] < full[0] * full[1] / 3
        answer(pg, moving, SLOW)
        answer(pg, wait_requests(pg, 3)["request"], SLOW)

        # Another reduction: its frames compress almost completely, and once one arrived the
        # moving frames are asked for at full size. The link's rate stays.
        pg.evaluate("() => { window.__ds().r.model.agg = 'max' }")
        changed = wait_requests(pg, 4)["request"]
        assert changed["agg"] == "max" and (changed["width"], changed["height"]) == full
        assert pg.evaluate("() => window.__ds().r.stats.link_mbps") == pytest.approx(stats["link_mbps"], rel=0.15)
        flat = encode_aggregate(
            np.ones((full[1], full[0])), "max", changed["x_range"], changed["y_range"], id=changed["id"]
        )
        answer(pg, changed, SLOW, flat)
        pg.evaluate(PAN_JS, 2)
        moving = wait_requests(pg, 5)["request"]
        assert (moving["width"], moving["height"]) == full
        assert pg.evaluate("() => window.__ds().r.stats.frame_caps")["move"] > full[0] * full[1]
        assert not pg.errors, pg.errors
    finally:
        pg.close()


def test_no_targets_no_cap(browser, pages_dir, server):
    url = page(pages_dir, server, "budget_off", server_move_transfer_ms=None, server_rest_transfer_ms=None)
    pg = open_raw(browser, url)
    try:
        full = css_size(pg)
        answer(pg, wait_requests(pg, 1)["request"], SLOW)
        pg.evaluate(PAN_JS, 1)
        moving = wait_requests(pg, 2)["request"]
        assert (moving["width"], moving["height"]) == full
        assert pg.evaluate("() => window.__ds().r.stats.frame_caps") == {"move": None, "rest": None}
        pg.wait_for_timeout(500)
        assert pg.evaluate(STATE_JS)["stats"]["requests"] == 2
    finally:
        pg.close()


def test_the_cap_joins_server_pixel_ratio_and_max_server_pixels(browser, pages_dir, server):
    # A 2x display moving at server_pixel_ratio=1 under a cap of 100,000 pixels: the moving frame
    # is the smallest of the three, and the resting one is under both caps.
    url = page(pages_dir, server, "budget_ratio", dpr_ratio=1, max_server_pixels=100_000)
    pg = open_raw(browser, url, dpr=2)
    try:
        css = css_size(pg)
        device = (2 * css[0], 2 * css[1])
        first = wait_requests(pg, 1)["request"]
        assert (first["width"], first["height"]) == css
        answer(pg, first, SLOW)
        rest = wait_requests(pg, 2)["request"]
        # Planned before the estimate: at rest under max_server_pixels only.
        assert (rest["width"], rest["height"]) == capped_frame_size(*device, 100_000, 64 * 2**20, 4)
        answer(pg, rest, SLOW)
        pg.evaluate(PAN_JS, 1)
        moving = wait_requests(pg, 3)["request"]
        caps = pg.evaluate("() => window.__ds().r.stats.frame_caps")
        assert caps["move"] < css[0] * css[1]
        assert (moving["width"], moving["height"]) == capped_frame_size(*css, caps["move"], 64 * 2**20, 4)
        rest = wait_requests(pg, 4)["request"]
        assert (rest["width"], rest["height"]) == capped_frame_size(*device, min(100_000, caps["rest"]), 64 * 2**20, 4)
        assert not pg.errors, pg.errors
    finally:
        pg.close()


def test_color_sum_frames_stay_color_sums_under_the_cap(browser, pages_dir, server):
    fig = figure(width=400, height=300, x_range=(0, 4), y_range=(0, 3), tools="pan,wheel_zoom")
    r = DatashaderRenderer(
        aggregation="server",
        x="x",
        y="y",
        category="cat",
        categories=list("abc"),
        agg="count_cat",
        server_color_sum_categories=1,
        data_bounds=(0, 4, 0, 3),
    )
    fig.renderers.append(r)
    (pages_dir / "budget_sums.html").write_text(file_html(fig, INLINE, "test"))
    pg = open_raw(browser, f"{server}/budget_sums.html")
    try:
        full = css_size(pg)
        first = wait_requests(pg, 1)["request"]
        assert first["summary"] == "color_sum"
        sums = np.random.default_rng(1).integers(0, 2**31, (4, first["height"], first["width"]), dtype=np.uint32)
        # Some empty pixels, as in real data: colour sums shade only where some pixel holds fewer
        # points than there are categories (datashader's default color_baseline).
        sums[:, ::10] = 0
        buf = encode_aggregate(sums, "color_sum", first["x_range"], first["y_range"], id=first["id"], ncat=3)
        answer(pg, first, 2 * SLOW, buf)
        pg.evaluate(PAN_JS, 1)
        moving = wait_requests(pg, 2)["request"]
        assert moving["summary"] == "color_sum" and moving["color_key"] == first["color_key"]
        assert moving["width"] * moving["height"] < full[0] * full[1] / 2
        rest = wait_requests(pg, 3)["request"]
        assert rest["summary"] == "color_sum"
        assert not pg.errors, pg.errors
    finally:
        pg.close()


# ---------------------------------------------------------------- a real server through a slow link

LINK_APP = textwrap.dedent(
    """
    import numpy as np
    from bokeh.io import curdoc
    from bokeh.plotting import figure

    from datashader_bokeh import DatashaderRenderer

    fig = figure(frame_width=500, frame_height=400, x_range=(0, 5), y_range=(0, 4), tools="pan,wheel_zoom")
    r = DatashaderRenderer(aggregation="server", x="x", y="y", values="v", agg="mean", data_bounds=(0, 5, 0, 4))

    def answer(request):
        # Random float64s hardly compress: about 1.6 MB for the 500x400 frame.
        return np.random.default_rng(request["id"]).random((request["height"], request["width"]))

    fig.renderers.append(r)
    if MODE == "bokeh":
        r.on_aggregate_request(answer, background=True)
        curdoc().add_root(fig)
    else:
        # Panel sends the changes of one callback as one message, with or without unlocked.
        import panel as pn

        from datashader_bokeh.holoviews import _panel_unlocked

        r.on_aggregate_request(answer, background=True, unlocked=_panel_unlocked() if MODE == "panel-unlocked" else None)
        pn.pane.Bokeh(fig).servable()
    """
)


@pytest.fixture(scope="module", params=["bokeh", "panel", "panel-unlocked"])
def link_app(request, tmp_path_factory):
    mode = request.param
    # Not imported here: Panel in the test process adds its resources to every page file_html
    # writes, which the static server does not serve.
    if mode != "bokeh" and importlib.util.find_spec("panel") is None:
        pytest.skip("needs Panel")
    d = tmp_path_factory.mktemp(f"link_app_{mode}")
    (d / "main.py").write_text(f"MODE = {mode!r}\n" + LINK_APP)
    port = free_port()
    with ThrottledProxy(port) as proxy:
        origins = [
            "--allow-websocket-origin",
            f"localhost:{port}",
            "--allow-websocket-origin",
            f"127.0.0.1:{proxy.port}",
        ]
        with bokeh_serve(d, port=port, args=origins, command="bokeh" if mode == "bokeh" else "panel") as (url, _):
            yield url, f"http://127.0.0.1:{proxy.port}/{d.name}", proxy


PANS = [(0.1, 5.1), (0.2, 5.2), (0.3, 5.3)]


def drive(browser, url):
    """Loads the app, pans three times waiting for each view to settle, and returns the requests."""
    pg = browser.new_page(viewport={"width": 1000, "height": 800})
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    try:
        pg.goto(url)
        pg.wait_for_function("window.Bokeh && Bokeh.index && Object.keys(Bokeh.index).length > 0", timeout=60000)
        pg.evaluate(HELPER_JS)
        pg.evaluate(
            """() => {
          window.__requests = []
          const {r} = window.__ds()
          r.model.properties.aggregate_request.change.connect(() => window.__requests.push(r.model.aggregate_request))
        }"""
        )
        settled = "() => { const {r} = window.__ds(); return r.stats.frames > 0 && r.has_finished() && !r.busy }"
        pg.wait_for_function(settled, timeout=60000)
        for xr in PANS:
            pg.evaluate("(xr) => window.__ds().view.frame.x_range.setv({start: xr[0], end: xr[1]})", list(xr))
            pg.wait_for_timeout(100)
            pg.wait_for_function(settled, timeout=60000)
        stats = pg.evaluate("() => window.__ds().r.stats")
        return pg.evaluate("() => window.__requests"), stats, errors
    finally:
        pg.close()


def test_the_cap_binds_on_a_slow_link_and_not_on_localhost(browser, link_app):
    local_url, slow_url, proxy = link_app
    requests, stats, errors = drive(browser, local_url)
    assert not errors, errors
    # Localhost: one full-size request per view and no refine.
    panned = [(q["width"], q["height"]) for q in requests if q["x_range"][0] != 0]
    assert panned == [(500, 400)] * len(PANS)
    assert stats["frame_caps"]["move"] is None or stats["frame_caps"]["move"] > 500 * 400

    proxy.mbits = 20
    try:
        requests, stats, errors = drive(browser, slow_url)
    finally:
        proxy.mbits = 0
    assert not errors, errors
    # 20 Mbit/s: a full 1.6 MB frame takes 0.65 s. After the first frame each pan is asked for
    # first at what arrives in 150 ms, then at full size once the view rests (a second's worth).
    assert 10 < stats["link_mbps"] < 22, stats
    sizes = [(q["x_range"][0], q["width"] * q["height"]) for q in requests]
    for x0, _ in PANS:
        mine = [px for x, px in sizes if x == x0]
        assert len(mine) == 2 and mine[0] < 500 * 400 / 3 and mine[1] == 500 * 400, sizes


def test_a_distant_fast_link_is_not_capped(browser, link_app):
    # An unpaced link 150 ms away each way: the round trip is not time on the link, so the 1.6 MB
    # frames, which cross it in a few ms, are asked for at full size, once per view.
    _, slow_url, proxy = link_app
    proxy.delay_ms = 150
    try:
        requests, stats, errors = drive(browser, slow_url)
    finally:
        proxy.delay_ms = 0
    assert not errors, errors
    panned = [(q["width"], q["height"]) for q in requests if q["x_range"][0] != 0]
    assert panned == [(500, 400)] * len(PANS), (panned, stats)
    assert stats["frame_caps"]["move"] is None or stats["frame_caps"]["move"] > 500 * 400, stats


def test_a_paced_distant_link_is_capped_as_a_near_one(browser, link_app):
    # 20 Mbit/s with the round trip set before the page loads, so the first frame measures this
    # link's round trip: the late-stamp bound must not make the moving frames smaller than on
    # the same link without a delay.
    _, slow_url, proxy = link_app

    def moving_pixels(delay_ms):
        proxy.mbits = 20
        proxy.delay_ms = delay_ms
        try:
            requests, stats, errors = drive(browser, slow_url)
        finally:
            proxy.mbits = 0
            proxy.delay_ms = 0
        assert not errors, errors
        return {x0: min(q["width"] * q["height"] for q in requests if q["x_range"][0] == x0) for x0, _ in PANS}, stats

    near, _ = moving_pixels(0)
    far, stats = moving_pixels(150)
    for x0, _ in PANS:
        assert near[x0] < 500 * 400 / 3 and far[x0] < 500 * 400 / 3, (near, far, stats)
        assert far[x0] > 0.75 * near[x0], (near, far, stats)
