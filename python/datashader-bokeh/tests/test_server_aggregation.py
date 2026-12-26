"""Server mode: the browser asks for each view's aggregate and shades what the server sends.

The static-page tests inject encoded aggregates from the page to check request debouncing,
stale responses and decoding. The Bokeh server test pans and zooms a server-mode plot whose
aggregates come from server_stub and checks that every frame and hover value equals client
mode on the same data.
"""

import base64
import os
import textwrap

import numpy as np
import pytest
from bokeh.document import Document
from bokeh.embed import file_html
from bokeh.plotting import figure
from bokeh.resources import INLINE

from datashader_bokeh import DatashaderHoverTool, DatashaderRenderer
from datashader_bokeh.renderer import capped_frame_size, frame_bytes_per_pixel, uses_color_sums
from datashader_bokeh.wire import color_sums, decode_aggregate, encode_aggregate
from helpers import AS_SUMS_JS, FRAME_JS, HELPER_JS, bokeh_serve, grab_frame

TESTS = os.path.dirname(os.path.abspath(__file__))

# Settled: no frame in flight, the last one drawn, and (server mode) no request outstanding.
WAIT_SETTLED = """(n) => {
  const d = window.__ds()
  return d != null && d.r.stats.frames > n && !d.r.busy && d.r.stats.drawn == d.r.stats.frames && d.r.has_finished()
}"""
INJECT_JS = """(b64) => {
  const bin = atob(b64)
  const buf = new Uint8Array(bin.length)
  for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i)
  window.__ds().r.model.aggregate_response = buf.buffer
}"""
STATE_JS = """() => {
  const {r} = window.__ds()
  return {stats: {...r.stats}, request: r.model.aggregate_request, active_backend: r.model.active_backend,
          finished: r.has_finished()}
}"""
# FNV-1a over the bytes of the drawn aggregate, its shape and ranges. count_cat counts are
# hashed as colour sums and colour sums reported as count_cat, so a server's counts and a
# client's colour sums compare equal.
AGG_JS = (
    """() => {
  const {r} = window.__ds()
  const a = r.aggregate
  const data = ("""
    + AS_SUMS_JS
    + """)(r, a)
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
  let h = 0x811c9dc5
  for (let i = 0; i < bytes.length; i++) { h ^= bytes[i]; h = Math.imul(h, 0x01000193) >>> 0 }
  const agg = a.agg === 'color_sum' ? 'count_cat' : a.agg
  return {hash: h, agg, width: a.width, height: a.height, ncat: a.ncat, xRange: a.xRange, yRange: a.yRange}
}"""
)


def open_raw(browser, url, dpr=1, sent=None):
    """Opens `url` without waiting for a frame; with a list `sent`, every websocket frame the page
    sends is appended to it."""
    pg = browser.new_page(viewport={"width": 1000, "height": 800}, device_scale_factor=dpr)
    if sent is not None:
        pg.on("websocket", lambda ws: ws.on("framesent", sent.append))
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.goto(url)
    pg.wait_for_function("window.Bokeh && Bokeh.index && Object.keys(Bokeh.index).length > 0", timeout=30000)
    pg.evaluate(HELPER_JS)
    pg.wait_for_function("() => window.__ds() != null", timeout=30000)
    pg.errors = errors
    return pg


def set_view(pg, xr, yr):
    n = pg.evaluate("() => window.__ds().r.stats.frames")
    pg.evaluate(
        """([xr, yr]) => {
      const {view} = window.__ds()
      view.frame.x_range.setv({start: xr[0], end: xr[1]})
      view.frame.y_range.setv({start: yr[0], end: yr[1]})
    }""",
        [list(xr), list(yr)],
    )
    pg.wait_for_function(WAIT_SETTLED, arg=n, timeout=30000)


# ---------------------------------------------------------------- request checks (no browser)


def request(**kw):
    req = {
        "id": 3,
        "x_range": [0, 4],
        "y_range": [0, 3],
        "width": 8,
        "height": 6,
        "agg": "count_cat",
        "values": "v",
        "category": "cat",
        "categories": ["a", "b"],
    }
    return {**req, **kw}


def answered(r, req):
    seen = []
    cat = req.get("agg") == "count_cat"
    shape = (req.get("height"), req.get("width")) + ((2,) if cat else ())
    r.on_aggregate_request(lambda q: seen.append(q) or np.zeros(shape, np.uint32 if cat else np.float64))
    r.aggregate_response = None
    r._answer(req)
    return seen


def test_request_gets_the_reduction_column():
    kw = dict(aggregation="server", x="x", y="y", values="v", category="cat", categories=["a", "b"])
    r = DatashaderRenderer(agg="count_cat", **kw)
    [seen] = answered(r, request())
    # count_cat reads the category column even when values is set, as AggregationService expects.
    assert seen["column"] == "cat" and seen["id"] == 3
    assert r.aggregate_response is not None
    [seen] = answered(DatashaderRenderer(agg="mean", **kw), request(agg="mean"))
    assert seen["column"] == "v"
    for agg in ("entropy", "purity"):
        [seen] = answered(DatashaderRenderer(agg=agg, **kw), request(agg=agg))
        assert seen["column"] == "cat"


def test_frame_size_cap():
    # 4K at pixel ratio 2 under the default 4M pixel cap keeps its aspect.
    w, h = capped_frame_size(7680, 4320, 4_000_000, None, 4)
    assert w * h <= 4_000_000 and w * h > 3_990_000 and abs(w / h - 16 / 9) < 1e-3
    # The byte cap binds first for a full count_cat of 5 categories: 64 MiB / 20 bytes.
    bpp = frame_bytes_per_pixel("count_cat", 5)
    w, h = capped_frame_size(7680, 4320, 4_000_000, 64 * 2**20, bpp)
    assert bpp == 20 and w * h <= 64 * 2**20 // 20
    assert frame_bytes_per_pixel("count_cat", 5, "predominance") == 12
    assert frame_bytes_per_pixel("count_cat", 5, "entropy") == 8
    assert frame_bytes_per_pixel("mean", 0) == 4
    # Under the caps, or without them, the size is unchanged.
    assert capped_frame_size(2000, 1500, 4_000_000, 64 * 2**20, 12) == (2000, 1500)
    assert capped_frame_size(7680, 4320, None, None, 12) == (7680, 4320)
    for w0, h0 in [(16384, 1), (1, 16384), (12345, 6789), (4001, 999)]:
        w, h = capped_frame_size(w0, h0, 1000, None, 4)
        assert 1 <= w <= w0 and 1 <= h <= h0 and (w * h <= 1000 or w == 1 or h == 1)


def test_requests_over_the_caps_are_scaled_down():
    kw = dict(aggregation="server", x="x", y="y", values="v", category="cat", categories=["a", "b"])
    r = DatashaderRenderer(agg="count_cat", max_server_pixels=1000, **kw)
    [seen] = answered(r, request(width=400, height=300))
    assert (seen["width"], seen["height"]) == capped_frame_size(400, 300, 1000, None, 8)
    assert seen["width"] * seen["height"] <= 1000 and seen["x_range"] == [0, 4]
    r = DatashaderRenderer(agg="count_cat", max_server_pixels=None, max_server_bytes=8 * 500, **kw)
    [seen] = answered(r, request(width=400, height=300))
    assert seen["width"] * seen["height"] <= 500
    r = DatashaderRenderer(agg="count_cat", max_server_pixels=None, max_server_bytes=None, **kw)
    [seen] = answered(r, request(width=4000, height=3000))
    assert (seen["width"], seen["height"]) == (4000, 3000)


CATS = [f"c{i}" for i in range(10)]
KEY = [[i * 20, 255 - i * 20, (i * 77) % 256] for i in range(10)]


def sums_renderer(**kw):
    return DatashaderRenderer(
        aggregation="server", x="x", y="y", agg="count_cat", category="cat", categories=CATS, **kw
    )


def sums_request(**kw):
    return request(
        **{"categories": CATS, "values": None, "summary": "color_sum", "color_key": KEY, "hover": False, **kw}
    )


def answered_sums(r, req):
    seen = []
    r.on_aggregate_request(lambda q: seen.append(q) or np.zeros((q["height"], q["width"], 10), np.uint32))
    r.aggregate_response = None
    r._answer(req)
    return seen


def test_color_sum_rule():
    assert frame_bytes_per_pixel("count_cat", 77, "color_sum") == 16
    # From min_categories on; fewer categories stay counts even where the byte cap bites.
    assert uses_color_sums(8, 10, 10, None, None, 8) and not uses_color_sums(7, 10, 10, None, None, 8)
    assert not uses_color_sums(5, 2930, 1780, 4_000_000, 64 * 2**20, 8)
    assert uses_color_sums(5, 2930, 1780, 4_000_000, 64 * 2**20, 5)
    assert not uses_color_sums(4, 2930, 1780, None, 2**20, 8)
    assert not uses_color_sums(77, 10, 10, None, None, None) and uses_color_sums(1, 10, 10, None, None, 1)
    # Sized for sums by the browser, the request still gets them from the server.
    w, h = capped_frame_size(2930, 1780, 4_000_000, 64 * 2**20, 16)
    assert uses_color_sums(8, w, h, 4_000_000, 64 * 2**20, 8)


def test_color_sums_are_sent_for_many_categories():
    r = sums_renderer()
    [seen] = answered_sums(r, sums_request(width=8, height=6))
    assert seen["summary"] == "color_sum" and seen["color_key"] == KEY
    header, sums = decode_aggregate(r.aggregate_response)
    # The callback's count_cat cube is turned into colour sums.
    assert header["agg"] == "color_sum" and header["ncat"] == 10 and sums.shape == (4, 6, 8)
    # Capped at 16 bytes per pixel, not 4 per category.
    r = sums_renderer(max_server_pixels=None, max_server_bytes=16 * 500)
    [seen] = answered_sums(r, sums_request(width=400, height=300))
    assert seen["summary"] == "color_sum" and 450 < seen["width"] * seen["height"] <= 500


@pytest.mark.parametrize(
    "renderer,req",
    [
        ({"server_color_sum_categories": None}, {}),
        ({"server_color_sum_categories": 11}, {}),
        ({"color_baseline": 1.0}, {}),
        ({"shading": "predominance"}, {}),
        ({}, {"color_key": KEY[:9]}),
        ({}, {"color_key": [[256, 0, 0]] + KEY[1:]}),
        ({}, {"color_key": [["#fff", 0, 0]] + KEY[1:]}),
        ({}, {"color_key": "#ff0000"}),
        # A hover tool will ask for counts and nobody answers it.
        ({}, {"hover": True}),
    ],
)
def test_counts_are_sent_where_sums_are_not_allowed(renderer, req):
    r = sums_renderer(**renderer)
    [seen] = answered_sums(r, sums_request(width=8, height=6, **req))
    assert seen.get("summary") != "color_sum" and "color_key" not in seen
    assert decode_aggregate(r.aggregate_response)[0]["agg"] == "count_cat"


def test_dense_frames_keep_the_counts():
    # Every pixel holds every category: datashader's default color_baseline may not be 0.
    r = sums_renderer()
    r.on_aggregate_request(lambda q: np.ones((q["height"], q["width"], 10), np.uint32))
    r._answer(sums_request(width=8, height=6))
    assert decode_aggregate(r.aggregate_response)[0]["agg"] == "count_cat"


def test_cell_requests_are_answered_with_counts():
    r = sums_renderer()
    asked = []
    r.on_hover_request(lambda q: None, cells=lambda q: asked.append(q) or np.arange(10))
    cell = {"x_range": [0, 4], "y_range": [0, 3], "width": 8, "height": 6, "col": 7, "row": 0}
    r._answer_hover({"id": 5, "cell": cell})
    assert asked == [{"id": 5, **cell, "column": "cat"}]
    assert r.hover_response == {"id": 5, "counts": list(range(10))}
    # A hover tool's sums frames are allowed once someone answers its cells.
    [seen] = answered_sums(r, sums_request(width=8, height=6, hover=True))
    assert seen["summary"] == "color_sum"
    for bad in ({**cell, "col": 8}, {**cell, "width": 0}, {**cell, "x_range": [1, 1]}, {**cell, "row": 1.5}):
        r.hover_response = None
        r._answer_hover({"id": 6, "cell": bad})
        assert r.hover_response is None
    # Without a cells callback the answer says so.
    r = sums_renderer()
    r.on_hover_request(lambda q: None)
    r._answer_hover({"id": 7, "cell": cell})
    assert r.hover_response == {"id": 7, "counts": None}


def test_color_sums_of_a_cube():
    rng = np.random.default_rng(1)
    counts = rng.integers(0, 50, (5, 7, 10)).astype(np.uint32)
    sums = color_sums(counts, KEY)
    key = np.array(KEY)
    assert sums.shape == (4, 5, 7) and sums.dtype == np.uint32
    np.testing.assert_array_equal(sums[0], counts.sum(-1))
    for c in range(3):
        np.testing.assert_array_equal(sums[c + 1], (counts * key[:, c]).sum(-1))
    header, back = decode_aggregate(encode_aggregate(sums, "color_sum", (0, 1), (0, 1), ncat=10))
    assert header["agg"] == "color_sum" and np.array_equal(back, sums)


class TickDoc:
    """A document stand-in: session callbacks are queued and run by the test."""

    session_context = object()

    def __init__(self):
        import queue

        self.ticks = queue.Queue()

    def add_next_tick_callback(self, callback):
        self.ticks.put(callback)

    def run_next(self):
        self.ticks.get(timeout=10)()


def test_legend_and_overlay_changes_reuse_the_base():
    r = DatashaderRenderer(
        aggregation="server", agg="count_cat", x="x", y="y", values="v", category="cat", categories=["a", "b"]
    )
    calls = []
    grid = np.ones((6, 8, 2), dtype=np.uint32)
    r.on_aggregate_request(
        lambda q: calls.append("base") or grid, overlay=lambda q: calls.append(q["predicates"]) or grid
    )
    r._answer(request())
    base = r.aggregate_response
    legend = dict(field="cat", op="in", values=["a"])
    brush = dict(field="v", op="range", values=[1, 2])
    r.highlight_predicates = [legend]
    r.highlight_predicates = [brush, legend]
    r.highlight_predicates = [brush]
    assert calls == ["base", [brush]]
    assert r.aggregate_response is base
    assert decode_aggregate(r.overlay_response)[0]["id"] == 3
    r._answer(request(id=4, x_range=[1, 3]))
    assert calls == ["base", [brush], "base", [brush]]
    assert decode_aggregate(r.overlay_response)[0]["id"] == 4
    r.highlight_predicates = []
    assert r.overlay_response is None
    assert len(calls) == 4


def test_sync_overlay_failure_clears_previous_brush_and_allows_retry(caplog):
    r = DatashaderRenderer(
        aggregation="server", agg="count_cat", x="x", y="y", values="v", category="cat", categories=["a", "b"]
    )
    grid = np.ones((6, 8, 2), dtype=np.uint32)
    calls = []

    def overlay(q):
        calls.append(q["predicates"])
        if len(calls) == 2:
            raise ValueError("bad brush")
        return grid

    r.on_aggregate_request(lambda q: grid, overlay=overlay)
    r._answer(request())
    r.highlight_predicates = [dict(field="v", op="in", values=[1])]
    assert r.overlay_response is not None
    brush = dict(field="v", op="in", values=[2])
    r.highlight_predicates = [brush]
    assert "bad brush" in caplog.text
    assert r.overlay_response is None
    r.highlight_predicates = [brush]
    assert calls[1:] == [[brush], [brush]]
    assert r.overlay_response is not None


@pytest.mark.parametrize(
    "predicate",
    [
        dict(op="in", values=[1]),
        dict(field="v", op="other", values=[]),
        dict(field="v", op="range", values=[1]),
        dict(field="v", op="range", closed="bad", values=[0, 1]),
        dict(field="x", y="y", op="within", values=[dict(type="Box", coordinates=[[0, 1]])]),
        dict(field="x", y="y", op="within", values=[dict(type="Circle", coordinates=[0, 1], radius=-1)]),
        dict(field="x", y="y", op="within", values=[dict(type="Polygon", coordinates=[[[0, 1]] * 65537])]),
    ],
    ids=["field", "op", "bounds", "closure", "box", "radius", "vertices"],
)
def test_invalid_highlight_predicate_rejected_before_assignment(predicate):
    r = DatashaderRenderer(highlight_predicates=[])
    with pytest.raises(ValueError, match="highlight"):
        r.highlight_predicates = [predicate]
    assert r.highlight_predicates == []


def test_overlay_joins_latest_wins_queue():
    import threading

    r = DatashaderRenderer(
        aggregation="server", agg="count_cat", x="x", y="y", values="v", category="cat", categories=["a", "b"]
    )
    ticks = TickDoc()
    doc = Document()
    doc._session_context = lambda: ticks
    doc.add_next_tick_callback = ticks.add_next_tick_callback
    doc.add_root(r)
    release = threading.Event()
    calls = []

    def aggregate(q):
        value = q["predicates"][0]["values"][0]
        calls.append(value)
        release.wait(10)
        return np.full((6, 8, 2), value, np.uint32)

    def brush(value):
        r.highlight_predicates = [dict(field="v", op="in", values=[value])]

    r.on_aggregate_request(lambda q: np.ones((6, 8, 2), np.uint32), overlay=aggregate, background=True)
    r._answer(request())
    brush(0)
    brush(1)
    ticks.run_next()
    ticks.run_next()
    base = r.aggregate_response
    assert base is not None
    brush(2)
    brush(3)
    release.set()
    ticks.run_next()
    assert r.overlay_response is None
    ticks.run_next()
    assert calls == [1, 3]
    assert r.stage_counts == {"answers": 1, "previews": 0, "dropped": 0}
    assert (decode_aggregate(r.overlay_response)[1] == 3).all()
    assert r.aggregate_response is base
    brush(4)
    r.highlight_predicates = []
    ticks.run_next()
    assert r.overlay_response is None


def test_background_answers_drop_overtaken_requests():
    import threading

    kw = dict(aggregation="server", x="x", y="y", values="v", category="cat", categories=["a", "b"])
    r = DatashaderRenderer(agg="count_cat", **kw)
    release, calls, answered = threading.Event(), [], []

    def aggregate(q):
        calls.append(q["id"])
        release.wait(10)
        return np.full((q["height"], q["width"], 2), q["id"], np.uint32)

    r.on_aggregate_request(aggregate, background=True)
    r.on_aggregate_answered(lambda q: answered.append(q["id"]))
    doc = TickDoc()
    for rid in (1, 2, 3):
        r._queue_answer(doc, r._checked_request(request(id=rid)), aggregate)
    # 1 runs; 2 was replaced by 3 while it waited. 1's answer is overtaken by 3 and not sent.
    release.set()
    doc.run_next()
    assert r.aggregate_response is None and answered == []
    doc.run_next()
    # 3's frame is set in the tick after its answer time.
    assert r.aggregate_response is None and answered == []
    doc.run_next()
    assert calls == [1, 3] and answered == [3]
    assert decode_aggregate(r.aggregate_response)[0]["id"] == 3
    # Idle again: the next request runs at once and is sent.
    r._queue_answer(doc, r._checked_request(request(id=4)), aggregate)
    doc.run_next()
    doc.run_next()
    assert calls == [1, 3, 4] and answered == [3, 4]


def test_background_answers_go_on_after_a_failed_send():
    kw = dict(aggregation="server", x="x", y="y", values="v", category="cat", categories=["a", "b"])
    r = DatashaderRenderer(agg="count_cat", **kw)
    calls = []

    def aggregate(q):
        calls.append(q["id"])
        # The first aggregate has the wrong shape, so encoding it fails on the session thread.
        shape = (2, 2) if q["id"] == 1 else (q["height"], q["width"], 2)
        return np.zeros(shape, np.uint32)

    r.on_aggregate_request(aggregate, background=True)
    doc = TickDoc()
    r._queue_answer(doc, r._checked_request(request(id=1)), aggregate)
    with pytest.raises(ValueError, match="shape"):
        doc.run_next()
    r._queue_answer(doc, r._checked_request(request(id=2)), aggregate)
    doc.run_next()
    doc.run_next()
    assert calls == [1, 2] and decode_aggregate(r.aggregate_response)[0]["id"] == 2


def test_unlocked_answers_go_on_after_a_failed_encode():
    from contextlib import nullcontext

    kw = dict(aggregation="server", x="x", y="y", values="v", category="cat", categories=["a", "b"])
    r = DatashaderRenderer(agg="count_cat", **kw)
    calls = []

    def aggregate(q):
        calls.append(q["id"])
        shape = (2, 2) if q["id"] == 1 else (q["height"], q["width"], 2)
        return np.zeros(shape, np.uint32)

    r.on_aggregate_request(aggregate, background=True, unlocked=nullcontext)
    doc = TickDoc()
    r._queue_answer(doc, r._checked_request(request(id=1)), aggregate)
    with pytest.raises(ValueError, match="shape"):
        doc.run_next()
    r._queue_answer(doc, r._checked_request(request(id=2)), aggregate)
    doc.run_next()
    doc.run_next()
    assert calls == [1, 2] and decode_aggregate(r.aggregate_response)[0]["id"] == 2


def test_unlocked_answers_wait_for_the_last_write():
    import threading
    from contextlib import contextmanager

    kw = dict(aggregation="server", x="x", y="y", values="v", category="cat", categories=["a", "b"])
    r = DatashaderRenderer(agg="count_cat", **kw)
    release, calls, sent, answered = threading.Event(), [], [], []

    @contextmanager
    def unlocked():
        before = r.aggregate_response
        yield
        # The answer time is set inside unlocked too; only record frames.
        if r.aggregate_response is not before:
            sent.append(decode_aggregate(r.aggregate_response)[0]["id"])

    def aggregate(q):
        calls.append(q["id"])
        release.wait(10)
        return np.full((q["height"], q["width"], 2), q["id"], np.uint32)

    r.on_aggregate_request(aggregate, background=True, unlocked=unlocked)
    r.on_aggregate_answered(lambda q: answered.append(q["id"]))
    doc = TickDoc()
    r._queue_answer(doc, r._checked_request(request(id=1)), aggregate)
    release.set()
    # The answer time is set in one tick, the frame in the next, both inside unlocked.
    doc.run_next()
    assert sent == []
    doc.run_next()
    # Answer 1 is set inside unlocked; its answered callbacks wait for it to be written.
    assert sent == [1] and answered == []
    # 2 and then 3 arrive meanwhile and wait, without an aggregate.
    for rid in (2, 3):
        r._queue_answer(doc, r._checked_request(request(id=rid)), aggregate)
    assert calls == [1] and r._background["busy"]
    # Written: only the latest request is aggregated, and sent unlocked in turn.
    doc.run_next()
    assert answered == [1]
    doc.run_next()
    doc.run_next()
    assert calls == [1, 3] and sent == [1, 3]
    doc.run_next()
    assert answered == [1, 3] and not r._background["busy"]


def test_python_response_listeners_turn_unlocked_off():
    from contextlib import contextmanager

    kw = dict(aggregation="server", x="x", y="y", values="v", category="cat", categories=["a", "b"])
    r = DatashaderRenderer(agg="count_cat", **kw)
    entered, seen = [], []

    @contextmanager
    def unlocked():
        entered.append(True)
        yield

    def aggregate(q):
        return np.full((q["height"], q["width"], 2), q["id"], np.uint32)

    r.on_aggregate_request(aggregate, background=True, unlocked=unlocked)
    # Only Bokeh's own dispatch runs Python property callbacks.
    r.on_change("aggregate_response", lambda attr, old, new: seen.append(decode_aggregate(new)[0]["id"]))
    doc = TickDoc()
    r._queue_answer(doc, r._checked_request(request(id=1)), aggregate)
    doc.run_next()
    doc.run_next()
    assert entered == [] and seen == [1] and not r._background["busy"]


def test_unlocked_dropped_and_empty_answers_do_not_wait():
    from contextlib import nullcontext

    kw = dict(aggregation="server", x="x", y="y", values="v", category="cat", categories=["a", "b"])
    r = DatashaderRenderer(agg="count_cat", **kw)
    calls = []

    def aggregate(q):
        calls.append(q["id"])
        return None

    r.on_aggregate_request(aggregate, background=True, unlocked=nullcontext)
    doc = TickDoc()
    r._queue_answer(doc, r._checked_request(request(id=1)), aggregate)
    doc.run_next()
    # Nothing was written, so the next request is aggregated at once.
    assert not r._background["busy"]
    r._queue_answer(doc, r._checked_request(request(id=2)), aggregate)
    doc.run_next()
    assert calls == [1, 2] and doc.ticks.empty()


def test_answers_without_a_session_stay_synchronous():
    kw = dict(aggregation="server", x="x", y="y", values="v", category="cat", categories=["a", "b"])
    r = DatashaderRenderer(agg="count_cat", **kw)
    answered = []
    r.on_aggregate_request(lambda q: np.zeros((q["height"], q["width"], 2), np.uint32), background=True)
    r.on_aggregate_answered(lambda q: answered.append(q["id"]))
    r._answer(request())
    assert r.aggregate_response is not None and answered == [3]


@pytest.mark.parametrize(
    "bad",
    [
        {"values": "secret"},
        {"category": "secret"},
        {"agg": "sum"},
        {"categories": ["a"]},
        {"width": 0},
        {"height": 10**6},
        {"width": 8.5},
        {"x_range": [0, float("inf")]},
        {"y_range": [3, 3]},
        {"x_range": [0]},
        {"id": -1},
        {"id": "3"},
        {"x_range": None},
    ],
)
def test_invalid_requests_are_ignored(bad):
    r = DatashaderRenderer(
        aggregation="server", x="x", y="y", agg="count_cat", values="v", category="cat", categories=["a", "b"]
    )
    assert answered(r, request(**bad)) == []
    assert r.aggregate_response is None


def report_transfer(r, rid, nbytes, ms):
    r.set_from_json("transfer", {"id": rid, "bytes": nbytes, "ms": ms})


def test_measured_bandwidth_from_transfer_reports():
    r = DatashaderRenderer(aggregation="server", x="x", y="y")
    assert r.measured_bandwidth is None
    answered(r, request(agg="count", values=None, category=None, categories=None, id=1))
    r._answer_seconds[1] = 0.010
    # 2 MB arrived 110 ms after the request, 10 ms of which the server spent answering it.
    report_transfer(r, 1, 2_000_000, 110.0)
    bw = r.measured_bandwidth
    assert (bw.source, bw.bytes) == ("received", 2_000_000)
    assert bw.ms == pytest.approx(100.0) and bw.mbps == pytest.approx(160.0)
    # A later report for the same request (its rows arrived) replaces the first.
    report_transfer(r, 1, 4_000_000, 210.0)
    assert r.measured_bandwidth.bytes == 4_000_000 and r.measured_bandwidth.ms == pytest.approx(200.0)
    # Reports for requests this server never answered, small ones and malformed ones do not count.
    report_transfer(r, 99, 10**9, 1.0)
    for bad in ({"id": 1, "bytes": -5, "ms": 3.0}, {"id": 1, "bytes": 10, "ms": float("nan")}, {"id": 1}):
        r.set_from_json("transfer", bad)
    assert r.measured_bandwidth.bytes == 4_000_000
    answered(r, request(agg="count", values=None, category=None, categories=None, id=2))
    report_transfer(r, 2, 1000, 50.0)
    assert r.measured_bandwidth.bytes == 4_000_000


def test_server_time_never_inflates_the_throughput_more_than_fivefold():
    r = DatashaderRenderer(aggregation="server", x="x", y="y")
    answered(r, request(agg="count", values=None, category=None, categories=None, id=4))
    r._answer_seconds[4] = 5.0
    report_transfer(r, 4, 1_000_000, 100.0)
    assert r.measured_bandwidth.ms == pytest.approx(20.0)


# ---------------------------------------------------------------- static page, injected responses


@pytest.fixture(scope="module")
def static_url(pages_dir, server):
    fig = figure(width=400, height=300, x_range=(0, 4), y_range=(0, 3), tools="pan,wheel_zoom")
    fig.renderers.append(DatashaderRenderer(aggregation="server", x="x", y="y", data_bounds=(0, 4, 0, 3)))
    fig.add_tools(DatashaderHoverTool(tooltips=[("value", "@value{%.9g}")], formatters={"@value": "printf"}))
    (pages_dir / "server_mode.html").write_text(file_html(fig, INLINE, "test"))
    return f"{server}/server_mode.html"


def counts(value, w=4, h=3):
    return np.full((h, w), value, np.uint32)


def inject(pg, buf):
    pg.evaluate(INJECT_JS, base64.b64encode(buf).decode())


def test_requests_are_debounced(browser, static_url):
    pg = open_raw(browser, static_url)
    try:
        pg.wait_for_function("() => window.__ds().r.stats.requests == 1", timeout=10000)
        state = pg.evaluate(STATE_JS)
        geo = pg.evaluate(FRAME_JS)
        req = state["request"]
        assert req["id"] == 0 and req["agg"] == "count"
        assert (req["width"], req["height"]) == (round(geo["width"]), round(geo["height"]))
        assert req["x_range"] == [0, 4] and req["y_range"] == [0, 3]
        assert state["active_backend"] == "server" and not state["finished"]
        assert state["stats"]["uploads"] == 0 and state["stats"]["frames"] == 0
        # Ten range changes in quick succession send one request, for the last view.
        pg.evaluate(
            """() => { const {view} = window.__ds()
            for (let i = 1; i <= 10; i++) view.frame.x_range.setv({start: i/10, end: 4 + i/10}) }"""
        )
        pg.wait_for_function("() => window.__ds().r.stats.requests == 2", timeout=10000)
        pg.wait_for_timeout(200)
        state = pg.evaluate(STATE_JS)
        assert state["stats"]["requests"] == 2
        assert state["request"]["id"] == 1 and state["request"]["x_range"] == [1, 5]
        assert not pg.errors, pg.errors
    finally:
        pg.close()


@pytest.fixture(scope="module")
def coarse_url(pages_dir, server):
    fig = figure(width=400, height=300, x_range=(0, 4), y_range=(0, 3), tools="pan,wheel_zoom")
    r = DatashaderRenderer(aggregation="server", x="x", y="y", data_bounds=(0, 4, 0, 3), server_pixel_ratio=1)
    fig.renderers.append(r)
    (pages_dir / "server_coarse.html").write_text(file_html(fig, INLINE, "test"))
    return f"{server}/server_coarse.html"


def test_moving_views_are_asked_for_at_server_pixel_ratio(browser, coarse_url):
    pg = open_raw(browser, coarse_url, dpr=2)
    try:
        geo = pg.evaluate(FRAME_JS)
        css = (round(geo["width"]), round(geo["height"]))
        # At the server's ratio first, then at the device's once the view has rested.
        pg.wait_for_function("() => window.__ds().r.stats.requests == 1", timeout=10000)
        first = pg.evaluate(STATE_JS)
        assert (first["request"]["width"], first["request"]["height"]) == css and not first["finished"]
        pg.wait_for_function("() => window.__ds().r.stats.requests == 2", timeout=10000)
        full = pg.evaluate(STATE_JS)["request"]
        assert (full["width"], full["height"]) == (2 * css[0], 2 * css[1])
        assert full["x_range"] == first["request"]["x_range"]
        # A new view starts coarse again, and a resting view is not asked for a third time.
        pg.evaluate("() => window.__ds().view.frame.x_range.setv({start: 1, end: 5})")
        pg.wait_for_function("() => window.__ds().r.stats.requests == 3", timeout=10000)
        moved = pg.evaluate(STATE_JS)["request"]
        assert (moved["width"], moved["height"]) == css and moved["x_range"] == [1, 5]
        pg.wait_for_function("() => window.__ds().r.stats.requests == 4", timeout=10000)
        pg.wait_for_timeout(600)
        assert pg.evaluate(STATE_JS)["stats"]["requests"] == 4
        assert not pg.errors, pg.errors
    finally:
        pg.close()


@pytest.fixture(scope="module")
def capped_url(pages_dir, server):
    fig = figure(width=400, height=300, x_range=(0, 4), y_range=(0, 3), tools="pan,wheel_zoom")
    kw = dict(category="cat", categories=["a", "b", "c"], agg="count_cat", shading="predominance")
    r = DatashaderRenderer(aggregation="server", x="x", y="y", data_bounds=(0, 4, 0, 3), max_server_pixels=40_000, **kw)
    fig.renderers.append(r)
    (pages_dir / "server_capped.html").write_text(file_html(fig, INLINE, "test"))
    return f"{server}/server_capped.html"


def test_requests_stay_under_max_server_pixels(browser, capped_url):
    pg = open_raw(browser, capped_url, dpr=2)
    try:
        geo = pg.evaluate(FRAME_JS)
        full = (round(2 * geo["width"]), round(2 * geo["height"]))
        assert full[0] * full[1] > 40_000
        pg.wait_for_function("() => window.__ds().r.stats.requests == 1", timeout=10000)
        req = pg.evaluate(STATE_JS)["request"]
        assert (req["width"], req["height"]) == capped_frame_size(*full, 40_000, 64 * 2**20, 12)
        assert req["summary"] == "predominance"
        # The smaller frame is drawn over the whole plot area.
        counts = np.zeros((req["height"], req["width"], 3), np.uint32)
        counts[..., 1] = 5
        inject(pg, encode_aggregate(counts, "count_cat", req["x_range"], req["y_range"], id=req["id"]))
        pg.wait_for_function(WAIT_SETTLED, arg=0, timeout=10000)
        frame, _ = grab_frame(pg)
        assert (frame[..., :3].min(axis=-1) < 250).mean() > 0.95
        assert not pg.errors, pg.errors
    finally:
        pg.close()


@pytest.fixture(scope="module")
def refine_urls(pages_dir, server):
    urls = {}
    for cap in (200_000, 50_000):
        fig = figure(width=400, height=300, x_range=(0, 4), y_range=(0, 3), tools="pan,wheel_zoom")
        r = DatashaderRenderer(
            aggregation="server",
            x="x",
            y="y",
            data_bounds=(0, 4, 0, 3),
            server_pixel_ratio=1,
            max_server_pixels=cap,
        )
        fig.renderers.append(r)
        (pages_dir / f"server_refine_{cap}.html").write_text(file_html(fig, INLINE, "test"))
        urls[cap] = f"{server}/server_refine_{cap}.html"
    return urls


def test_refine_at_the_device_ratio_stays_under_the_cap(browser, refine_urls):
    # server_pixel_ratio=1 on a 2x display: the view is asked for again at the device's ratio
    # once it rests, which used to ask for 4x the cells, past what AggregationService accepts.
    pg = open_raw(browser, refine_urls[200_000], dpr=2)
    try:
        geo = pg.evaluate(FRAME_JS)
        css = (round(geo["width"]), round(geo["height"]))
        assert css[0] * css[1] <= 200_000 < 4 * css[0] * css[1]
        pg.wait_for_function("() => window.__ds().r.stats.requests == 2", timeout=10000)
        full = pg.evaluate(STATE_JS)["request"]
        assert (full["width"], full["height"]) == capped_frame_size(2 * css[0], 2 * css[1], 200_000, 64 * 2**20, 4)
        assert css[0] < full["width"] < 2 * css[0]
        assert not pg.errors, pg.errors
    finally:
        pg.close()
    # Under a cap the coarse frame already reaches, the resting view is not asked for again.
    pg = open_raw(browser, refine_urls[50_000], dpr=2)
    try:
        pg.wait_for_function("() => window.__ds().r.stats.requests == 1", timeout=10000)
        first = pg.evaluate(STATE_JS)["request"]
        assert first["width"] * first["height"] <= 50_000
        pg.wait_for_timeout(800)
        assert pg.evaluate(STATE_JS)["stats"]["requests"] == 1
        assert not pg.errors, pg.errors
    finally:
        pg.close()


def test_stale_responses_are_dropped(browser, static_url):
    pg = open_raw(browser, static_url)
    try:
        pg.wait_for_function("() => window.__ds().r.stats.requests == 1", timeout=10000)
        # Ask for two more views so that request ids 1 and 2 are outstanding.
        for i in (1, 2):
            pg.evaluate(f"() => window.__ds().view.frame.x_range.setv({{start: {i}, end: {4 + i}}})")
            pg.wait_for_function(f"() => window.__ds().r.stats.requests == {i + 1}", timeout=10000)
        inject(pg, encode_aggregate(counts(5), "count", (2, 6), (0, 3), id=2))
        pg.wait_for_function("() => window.__ds().r.stats.frames == 1 && window.__ds().r.has_finished()", timeout=10000)
        drawn = pg.evaluate(AGG_JS)
        assert drawn["xRange"] == [2, 6]
        # The answer to request 1 arrives late and is dropped.
        inject(pg, encode_aggregate(counts(9), "count", (1, 5), (0, 3), id=1))
        pg.wait_for_function("() => window.__ds().r.stats.stale == 1", timeout=10000)
        pg.wait_for_timeout(100)
        state = pg.evaluate(STATE_JS)
        assert state["stats"]["frames"] == 1 and state["stats"]["responses"] == 1
        assert pg.evaluate(AGG_JS) == drawn
        # A second answer to the request drawn last replaces it (the server's data changed).
        inject(pg, encode_aggregate(counts(7), "count", (2, 6), (0, 3), id=2, codec="none"))
        pg.wait_for_function("() => window.__ds().r.stats.frames == 2", timeout=10000)
        assert pg.evaluate("() => window.__ds().r.aggregate.data[0]") == 7
        # A malformed response is reported and ignored.
        inject(pg, b"DSAG" + bytes(8))
        pg.wait_for_timeout(200)
        assert pg.evaluate("() => window.__ds().r.stats.frames") == 2
        assert any("invalid aggregate" in e for e in pg.errors)
    finally:
        pg.close()


def test_hover_reads_server_aggregate(browser, static_url):
    pg = open_raw(browser, static_url)
    try:
        pg.wait_for_function("() => window.__ds().r.stats.requests == 1", timeout=10000)
        arr = np.arange(12, dtype=np.uint32).reshape(3, 4) + 1
        inject(pg, encode_aggregate(arr, "count", (0, 4), (0, 3), id=0))
        pg.wait_for_function(WAIT_SETTLED, arg=0, timeout=10000)
        geo = pg.evaluate(FRAME_JS)
        box = pg.locator(".bk-Figure").first.bounding_box()
        # Data (2.5, 0.5) is cell col 2, row 0 (row 0 at the bottom).
        sx = geo["left"] + 2.5 / 4 * geo["width"]
        sy = geo["top"] + (3 - 0.5) / 3 * geo["height"]
        pg.mouse.move(box["x"] + sx, box["y"] + sy)
        pg.wait_for_function(
            """() => [...window.__ds().view.tool_views.values()].some(t => t.ttmodels != null
              && [...t.ttmodels.values()].some(tt => tt.position != null))""",
            timeout=10000,
        )
        text = pg.evaluate(
            """() => { const tv = [...window.__ds().view.tool_views.values()].find(t => t.ttmodels != null)
            return [...tv.ttmodels.values()][0].content.textContent }"""
        )
        assert f"value: {arr[0, 2]}" in text, text
    finally:
        pg.close()


# ---------------------------------------------------------------- Bokeh server, parity with client mode

APP = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, {tests!r})
    import numpy as np
    from bokeh.io import curdoc
    from bokeh.models import ColumnDataSource
    from bokeh.plotting import figure

    from datashader_bokeh import DatashaderHoverTool, DatashaderRenderer
    from datashader_bokeh.wire import encode_aggregate
    import server_stub

    N = 200_000
    rng = np.random.default_rng(5)
    centers = np.array([(-1.5, -1.0), (1.2, 0.8), (0.0, 1.8)])
    idx = rng.integers(0, 3, N)
    pts = centers[idx] + rng.normal(0, 1, (N, 2)) * np.array([0.5, 0.35, 0.25])[idx, None]
    data = {{
        "x": pts[:, 0],
        "y": pts[:, 1],
        "v": (np.sin(pts[:, 0] * 1.5) + np.cos(pts[:, 1] * 2.0)).astype(np.float32),
        "cat": idx.astype(np.int16),
    }}

    args = curdoc().session_context.request.arguments
    mode = args["mode"][0].decode()
    agg = args["agg"][0].decode()
    shading = args["shading"][0].decode() if "shading" in args else "mix"
    hover = args.get("hover", [b"1"])[0] == b"1"
    sums = args.get("sums", [b"0"])[0] == b"1"
    codec = args.get("codec", [b"deflate"])[0].decode()
    backend = args.get("backend", [b"auto" if mode == "server" else b"cpu"])[0].decode()
    fig = figure(width=500, height=400, x_range=(-4, 4), y_range=(-3, 4), tools="pan,wheel_zoom")
    kw = dict(x="x", y="y", values="v", category="cat", categories=["a", "b", "c"], agg=agg, how="linear",
              shading=shading, server_color_sum_categories=1 if sums else 8, server_codec=codec)
    def answer(request):
        counts = server_stub.aggregate(data, request)
        kind = request.get("summary")
        # The renderer turns the counts into the colour sums the request asks for.
        if kind is None or kind == "color_sum":
            return counts
        reduction = "predominance" if kind == "predominance" else "entropy_count"
        return encode_aggregate(server_stub.summary(counts, kind), reduction, request["x_range"], request["y_range"],
                                ncat=counts.shape[-1])

    if mode == "server":
        r = DatashaderRenderer(aggregation="server", data_bounds=(-4, 4, -3, 4), backend=backend, **kw)
        r.on_aggregate_request(lambda request: answer(request))
        cell_request = dict(agg="count_cat", category="cat", categories=["a", "b", "c"])
        r.on_hover_request(
            lambda request: None,
            cells=lambda q: server_stub.aggregate(data, {{**q, **cell_request}})[q["row"], q["col"]],
        )
    else:
        r = DatashaderRenderer(source=ColumnDataSource(data), backend=backend, **kw)
    fig.renderers.append(r)
    if hover:
        fig.add_tools(DatashaderHoverTool(tooltips=[("value", "@value{{%.9g}}")], formatters={{"@value": "printf"}}))
    curdoc().add_root(fig)
    """
)


@pytest.fixture(scope="module")
def agg_server(tmp_path_factory):
    d = tmp_path_factory.mktemp("agg_app")
    (d / "main.py").write_text(APP.format(tests=TESTS))
    with bokeh_serve(d, "?mode=client&agg=count") as server:
        yield server


VIEWS = [((-4, 4), (-3, 4)), ((-0.5, 2.5), (-0.4, 2.1)), ((0.3, 3.3), (0.1, 2.6)), ((-2.7, -0.9), (-2.2, -0.1))]


def hover_text(pg, sx, sy):
    """The tooltip text at frame point (sx, sy), once the tool has read the cell under it."""
    tool = "[...window.__ds().view.tool_views.values()].find(t => t.ttmodels != null)"
    n = pg.evaluate(f"() => {{ const tv = {tool}; return tv.stats.shown + tv.stats.hidden }}")
    box = pg.locator(".bk-Figure").first.bounding_box()
    pg.mouse.move(box["x"] + sx, box["y"] + sy)
    pg.wait_for_function(
        f"""(n) => {{ const tv = {tool}
        return !tv.reading && tv.pending == null && tv.stats.shown + tv.stats.hidden > n }}""",
        arg=n,
        timeout=10000,
    )
    return pg.evaluate(
        f"""() => {{ const tv = {tool}
        const [tt] = tv.ttmodels.values(); return tt.position == null ? null : tt.content.textContent }}"""
    )


@pytest.mark.parametrize(
    "agg,shading,hover",
    [
        ("count", "mix", True),
        ("mean", "mix", True),
        ("count_cat", "mix", True),
        # Colour sums from the server; the hover tool asks it for each pixel's counts.
        ("count_cat_sums", "mix", True),
        # With the hover tool showing per-category counts, the full aggregate is asked for.
        ("count_cat", "predominance", True),
        # Without it, the per-pixel summary.
        ("count_cat", "predominance", False),
        ("count_cat", "entropy", False),
        # shading only applies to count_cat; other aggregates ignore it.
        ("mean", "predominance", True),
        ("entropy", "mix", True),
        ("purity", "mix", True),
    ],
)
def test_server_mode_matches_client_mode(browser, agg_server, agg, shading, hover):
    url, _ = agg_server
    sums = agg == "count_cat_sums"
    agg = agg.removesuffix("_sums")
    query = f"agg={agg}&shading={shading}&hover={int(hover)}&sums={int(sums)}"
    client = open_raw(browser, f"{url}?mode=client&{query}")
    srv = open_raw(browser, f"{url}?mode=server&backend=cpu&{query}")
    # The client aggregates the summary its shading needs; the server sends it unless the
    # hover tool shows per-category counts.
    client_summary = agg == "count_cat" and shading != "mix"
    summary = client_summary and not hover
    name = "predominance" if shading == "predominance" else "entropy_count"
    # Both shade on the CPU. The entropy summary carries 12-bit entropies, which on a 256-stop
    # ramp can move a pixel on a stop boundary a few steps; predominance is exact.
    tolerance = 6 if client_summary and shading == "entropy" else 0
    try:
        client.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        srv.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        assert srv.evaluate(STATE_JS)["active_backend"] == "server"
        shown = 0
        for i, (xr, yr) in enumerate(VIEWS):
            if i:
                set_view(client, xr, yr)
                set_view(srv, xr, yr)
            a, b = client.evaluate(AGG_JS), srv.evaluate(AGG_JS)
            if client_summary:
                assert a.pop("agg") == name
                assert b.pop("agg") == (name if summary else "count_cat")
                # The client's entropy may round a 12-bit step the other way (float32 on WebGPU).
                if not summary or shading == "entropy":
                    a.pop("hash"), b.pop("hash")
            assert a == b, (i, a, b)
            if agg == "count_cat" and shading == "mix":
                assert srv.evaluate("() => window.__ds().r.aggregate.agg") == ("color_sum" if sums else "count_cat")
            pc, gc = grab_frame(client)
            ps, gs = grab_frame(srv)
            assert gc["xr"] == gs["xr"] and gc["yr"] == gs["yr"]
            assert pc.shape == ps.shape
            diff = np.abs(pc.astype(int) - ps.astype(int)).max(axis=-1)
            assert (diff <= tolerance).all(), (i, int((diff > tolerance).sum()))
            # Hover on the densest blob's centre and on one more point gives the same text.
            for dx, dy in ((1.2, 0.8), (-1.5, -1.0), (-1.4, -0.9)) if hover else ():
                if not (xr[0] < dx < xr[1] and yr[0] < dy < yr[1]):
                    continue
                sx = gs["left"] + (dx - xr[0]) / (xr[1] - xr[0]) * gs["width"]
                sy = gs["top"] + (yr[1] - dy) / (yr[1] - yr[0]) * gs["height"]
                tc, ts = hover_text(client, sx, sy), hover_text(srv, sx, sy)
                # None where the cell is empty, in both modes.
                assert tc == ts, (i, tc, ts)
                shown += tc is not None
                client.mouse.move(0, 0)
                srv.mouse.move(0, 0)
        assert shown >= 3 or not hover
        stats = srv.evaluate(STATE_JS)["stats"]
        assert stats["uploads"] == 0 and stats["aggregations"] == 0
        assert stats["responses"] >= len(VIEWS) and stats["requests"] == stats["responses"] + stats["stale"]
        assert not client.errors, client.errors
        assert not srv.errors, srv.errors
    finally:
        client.close()
        srv.close()


@pytest.mark.gpu
@pytest.mark.parametrize("shading", ["predominance", "entropy"])
def test_server_summary_shades_on_the_gpu(browser, agg_server, shading):
    """With WebGPU, a server summary shades on the device like the client's counts do."""
    url, _ = agg_server
    query = f"agg=count_cat&shading={shading}&hover=0&backend=webgpu"
    client = open_raw(browser, f"{url}?mode=client&{query}")
    srv = open_raw(browser, f"{url}?mode=server&{query}")
    gpu_js = "() => { const r = window.__ds().r; return [r.aggregate.isGpu, r.gpu_frame?.agg.isGpu ?? false] }"
    try:
        client.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        srv.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        for i, (xr, yr) in enumerate(VIEWS):
            if i:
                set_view(client, xr, yr)
                set_view(srv, xr, yr)
            assert client.evaluate(gpu_js)[0] and srv.evaluate(gpu_js)[1]
            pc, gc = grab_frame(client)
            ps, gs = grab_frame(srv)
            assert gc["xr"] == gs["xr"] and gc["yr"] == gs["yr"]
            diff = np.abs(pc.astype(int) - ps.astype(int)).max(axis=-1)
            assert diff.max() <= (0 if shading == "predominance" else 6), (i, diff.max())
    finally:
        client.close()
        srv.close()


@pytest.mark.gpu
@pytest.mark.parametrize(
    "agg,shading,tolerance",
    [
        ("count", "mix", 2),
        ("mean", "mix", 2),
        ("entropy", "mix", 2),
        ("count_cat", "mix", 3),
        ("count_cat", "entropy", 6),
    ],
)
def test_server_frames_shade_on_the_gpu(browser, agg_server, agg, shading, tolerance):
    """With WebGPU every server frame is shaded on the device, like the same frame on the CPU.

    GPU shading works in float32 and differs from the CPU shade by a few levels per channel
    (test_gpu_shade.py); the aggregates are the same server answer.
    """
    url, _ = agg_server
    query = f"agg={agg}&shading={shading}&hover=1"
    gpu = open_raw(browser, f"{url}?mode=server&backend=webgpu&{query}")
    cpu = open_raw(browser, f"{url}?mode=server&backend=cpu&{query}")
    gpu_js = "() => { const r = window.__ds().r; return [r.aggregate.isGpu, r.gpu_frame?.agg.isGpu ?? false] }"
    try:
        gpu.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        cpu.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        for i, (xr, yr) in enumerate(VIEWS):
            if i:
                set_view(gpu, xr, yr)
                set_view(cpu, xr, yr)
            # The decoded frame stays on the CPU for the hover tool; a device copy is shaded.
            assert gpu.evaluate(gpu_js) == [False, True], i
            assert cpu.evaluate(gpu_js) == [False, False], i
            assert gpu.evaluate(AGG_JS) == cpu.evaluate(AGG_JS), i
            pg, gg = grab_frame(gpu)
            pc, gc = grab_frame(cpu)
            assert gg["xr"] == gc["xr"] and gg["yr"] == gc["yr"]
            diff = np.abs(pg.astype(int) - pc.astype(int)).max(axis=-1)
            # The snapshot's edge pixels are filtered against what lies outside it, which differs
            # between the premultiplied WebGPU canvas and straight-alpha image data.
            diff = diff[1:-1, 1:-1]
            assert diff.max() <= tolerance, (i, int(diff.max()), int((diff > tolerance).sum()))
        assert not gpu.errors, gpu.errors
    finally:
        gpu.close()
        cpu.close()


@pytest.mark.parametrize("change", [{"shading": "predominance"}, {"color_baseline": 1.0}])
def test_style_changes_wait_for_the_counts_of_a_color_sum_frame(browser, agg_server, change):
    """A colour-sum frame is not shaded with a style it cannot reproduce; the counts asked for
    after the change replace it."""
    url, _ = agg_server
    srv = open_raw(browser, f"{url}?mode=server&backend=cpu&agg=count_cat&shading=mix&hover=1&sums=1")
    try:
        srv.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        assert srv.evaluate("() => window.__ds().r.aggregate.agg") == "color_sum"
        n = srv.evaluate("() => window.__ds().r.stats.frames")
        srv.evaluate("(change) => Object.assign(window.__ds().r.model, change)", change)
        srv.wait_for_function(WAIT_SETTLED, arg=n, timeout=30000)
        assert srv.evaluate("() => window.__ds().r.aggregate.agg") == "count_cat"
        assert not srv.errors, srv.errors
    finally:
        srv.close()


@pytest.fixture(scope="module")
def highlight_server(tmp_path_factory):
    app = tmp_path_factory.mktemp("highlight")
    (app / "main.py").write_text(
        textwrap.dedent("""
        from threading import Event

        import pandas as pd
        from bokeh.io import curdoc
        from bokeh.layouts import column, row
        from bokeh.models import Button, ColumnDataSource
        from bokeh.plotting import figure
        from datashader_bokeh import DatashaderRenderer
        from datashader_rs import AggregationService

        args = curdoc().session_context.request.arguments
        mode, backend, shading = [args[k][0].decode() for k in ("mode", "backend", "shading")]
        data = dict(x=[1, 2, 3, 4], y=[1, 1, 1, 1], kind=["a", "b", "a", "b"], vessel=[7, 7, 8, 7])
        fig = figure(x_range=(0, 5), y_range=(0, 2), width=400, height=200, tools="")
        r = DatashaderRenderer(x="x", y="y", category="kind", categories=["a", "b"], agg="count_cat",
            backend=backend, aggregation=mode, highlight_predicates=[], shading=shading, spread=2,
            color_key=["red", "blue"], min_alpha=255, nonselection_alpha=0.2)
        if mode == "server":
            service = AggregationService(data["x"], data["y"], {"kind": pd.Categorical(data["kind"])},
                                         predicate_columns={"vessel": data["vessel"]})
            release = Event()
            def overlay(q):
                if "hold" in args and q["x_range"][0] > 0:
                    release.wait(10)
                return service.handle_overlay(q)
            r.on_aggregate_request(service.handle, overlay=overlay, background=True)
        else:
            r.source = ColumnDataSource(data)
        fig.renderers.append(r)
        lasso = dict(field="x", y="y", op="within", values=[dict(type="Polygon",
            coordinates=[[[0, 0], [4, 0], [4, 2], [0, 2], [0, 0]]])])
        brush = [lasso, dict(field="vessel", op="in", values=[7]), dict(field="x", op="range", values=[1, 4])]
        legend = [dict(field="kind", op="in", values=["b"])]
        empty = [dict(field="vessel", op="in", values=[])]
        def button(label, predicates):
            b = Button(label=label, width=80)
            b.on_click(lambda: setattr(r, "highlight_predicates", predicates))
            return b
        box = dict(type="Box", coordinates=[[2, 1], [3, 2]])
        circle = dict(type="Circle", coordinates=[2, 1], radius=1)
        shapes = [button(s["type"], [dict(lasso, values=[s])]) for s in (box, circle)]
        dim = Button(label="Dim")
        dim.on_click(lambda: setattr(r, "nonselection_alpha", 0.1))
        shapes.append(dim)
        if "hold" in args:
            resume = Button(label="Release")
            resume.on_click(release.set)
            shapes.append(resume)
        curdoc().add_root(column(fig, row(button("Brush", brush), button("Both", brush + legend),
                                         button("Legend", legend), button("Empty", empty), button("Clear", [])),
                                 row(*shapes)))
    """)
    )
    with bokeh_serve(app, "?mode=client&backend=cpu&shading=mix") as (url, _):
        yield url


# Read the transparent renderer bitmap, before Bokeh draws it over the plot background.
HIGHLIGHT_PIXELS = """({bitmap, xr}) => {
    const {width:w, height:h} = bitmap
    const ctx = new OffscreenCanvas(w, h).getContext('2d')
    ctx.drawImage(bitmap, 0, 0)
    return [1, 2, 3, 4].map(v => {
        const x = Math.floor(w*(v-xr[0])/(xr[1]-xr[0]))
        return ctx.getImageData(x, Math.floor(h/2), 1, 1).data[3]
    })
}"""
HIGHLIGHT_ALPHA = (
    """(expected) => {
    const {r} = window.__ds()
    if (!r.result || r.busy || r.stats.drawn != r.stats.frames) return false
    const pixels = ("""
    + HIGHLIGHT_PIXELS
    + """)(r.result)
    return expected.every((alpha, i) => Math.abs(pixels[i] - alpha) <= 1)
}"""
)


@pytest.mark.datashader_rs
@pytest.mark.parametrize(
    "mode,backend",
    [
        ("server", "cpu"),
        ("client", "wasm"),
        ("client", "cpu"),
        pytest.param("client", "webgpu", marks=pytest.mark.gpu),
        pytest.param("server", "webgpu", marks=pytest.mark.gpu),
    ],
)
@pytest.mark.parametrize("shading", ["mix", "predominance"])
def test_highlight_pixels_and_base_reuse(browser, highlight_server, mode, backend, shading):
    pg = open_raw(browser, f"{highlight_server}?mode={mode}&backend={backend}&shading={shading}")
    try:

        def check(alpha):
            pg.wait_for_function(HIGHLIGHT_ALPHA, arg=alpha, timeout=8000)
            return pg.evaluate(STATE_JS)["stats"]

        before = check([255] * 4)
        pg.get_by_role("button", name="Brush").click()
        brush = check([255, 255, 51, 51])
        pg.get_by_role("button", name="Both").click()
        both = check([51, 255, 51, 51])
        assert both["aggregations"] == brush["aggregations"] == before["aggregations"] + (mode == "client")
        assert both["requests"] == before["requests"]
        assert both["uploads"] == before["uploads"]
        set_view(pg, (0.5, 4.5), (0, 2))
        zoomed = check([51, 255, 51, 51])
        pg.get_by_role("button", name="Legend").click()
        check([51, 255, 51, 255])
        pg.get_by_role("button", name="Clear").click()
        cleared = check([255] * 4)
        assert cleared["aggregations"] == zoomed["aggregations"]
        assert cleared["requests"] == zoomed["requests"]
        pg.get_by_role("button", name="Box").click()
        check([51, 255, 255, 51])
        pg.get_by_role("button", name="Circle").click()
        check([255, 255, 255, 51])
        pg.get_by_role("button", name="Empty").click()
        check([51] * 4)
        pg.get_by_role("button", name="Clear").click()
        check([255] * 4)
        assert not pg.errors
    finally:
        pg.close()


@pytest.mark.datashader_rs
def test_highlight_reuses_legend_counts_on_style_change(browser, highlight_server):
    pg = open_raw(browser, f"{highlight_server}?mode=client&backend=cpu&shading=mix")
    try:
        pg.wait_for_function(HIGHLIGHT_ALPHA, arg=[255] * 4)
        pg.evaluate("""() => {
            const {aggregate} = window.__ds().r
            const read = aggregate.read.bind(aggregate)
            window.reads = 0
            aggregate.read = () => { window.reads++; return read() }
        }""")
        pg.get_by_role("button", name="Legend").click()
        pg.wait_for_function(HIGHLIGHT_ALPHA, arg=[51, 255, 51, 255])
        pg.get_by_role("button", name="Dim").click()
        pg.wait_for_function(HIGHLIGHT_ALPHA, arg=[26, 255, 26, 255])
        assert pg.evaluate("window.reads") == 1
        assert not pg.errors
    finally:
        pg.close()


@pytest.mark.datashader_rs
def test_highlight_stays_dimmed_while_zoom_overlay_is_pending(browser, highlight_server):
    pg = open_raw(browser, f"{highlight_server}?mode=server&backend=cpu&shading=mix&hold=1")
    try:
        pg.wait_for_function(HIGHLIGHT_ALPHA, arg=[255] * 4)
        pg.get_by_role("button", name="Brush").click()
        pg.wait_for_function(HIGHLIGHT_ALPHA, arg=[255, 255, 51, 51])
        pg.evaluate(
            """() => {
            window.alphas = []
            let last = null
            function record() {
                const {result} = window.__ds().r
                if (result && result !== last) {
                    last = result
                    window.alphas.push(("""
            + HIGHLIGHT_PIXELS
            + """)(result)[3])
                }
                requestAnimationFrame(record)
            }
            record()
        }"""
        )
        set_view(pg, (0.5, 4.5), (0, 2))
        pg.wait_for_function("window.alphas.length >= 2")
        pending = pg.evaluate(HIGHLIGHT_ALPHA, [51] * 4)
        pg.get_by_role("button", name="Release").click()
        pg.wait_for_function(HIGHLIGHT_ALPHA, arg=[255, 255, 51, 51])
        alphas = pg.evaluate("window.alphas")
        assert pending and max(alphas) <= 52, alphas
        assert not pg.errors
    finally:
        pg.close()


def test_server_codec_zstd_negotiation(browser, agg_server):
    """With server_codec='zstd' the browser advertises zstd once WASM loads and gets codec 2
    frames, which decode in the Worker to the exact pixels of deflate."""
    from datashader_bokeh.wire import has_zstd

    if not has_zstd():
        pytest.skip("zstd encoder not available")
    url, _ = agg_server
    p_def = open_raw(browser, f"{url}?mode=server&backend=cpu&agg=count_cat&hover=0&codec=deflate")
    p_zst = open_raw(browser, f"{url}?mode=server&backend=cpu&agg=count_cat&hover=0&codec=zstd")
    info_js = "() => { const r = window.__ds().r; return {codecs: r.model.aggregate_request?.codecs, codec: r.aggregate?.wire?.codec}; }"
    try:
        p_def.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        p_zst.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        i_def, i_zst = p_def.evaluate(info_js), p_zst.evaluate(info_js)
        assert i_def["codecs"] == ["deflate"] and i_def["codec"] == "deflate"
        assert i_zst["codecs"] == ["zstd", "deflate"] and i_zst["codec"] == "zstd"
        assert p_def.evaluate(AGG_JS) == p_zst.evaluate(AGG_JS)
        px_def, _ = grab_frame(p_def)
        px_zst, _ = grab_frame(p_zst)
        np.testing.assert_array_equal(px_def, px_zst)
        assert not p_def.errors and not p_zst.errors
    finally:
        p_def.close()
        p_zst.close()


def test_an_answer_overtaken_before_it_is_sent_is_dropped():
    from contextlib import nullcontext

    kw = dict(aggregation="server", x="x", y="y", values="v", category="cat", categories=["a", "b"])
    r = DatashaderRenderer(agg="count_cat", **kw)
    calls = []

    def aggregate(q):
        calls.append(q["id"])
        return np.full((q["height"], q["width"], 2), q["id"], np.uint32)

    r.on_aggregate_request(aggregate, background=True, unlocked=nullcontext)
    doc = TickDoc()
    r._queue_answer(doc, r._checked_request(request(id=1)), aggregate)
    doc.run_next()
    # Request 2 arrives between the answer time and the frame: frame 1 is not sent.
    r._queue_answer(doc, r._checked_request(request(id=2)), aggregate)
    doc.run_next()
    assert r.aggregate_response is None and r.stage_counts["dropped"] == 1
    doc.run_next()
    doc.run_next()
    assert calls == [1, 2] and decode_aggregate(r.aggregate_response)[0]["id"] == 2


def test_deserialized_renderer_supports_callback_registration_and_refresh():
    from bokeh.document import Document

    def round_trip():
        doc = Document()
        r0 = DatashaderRenderer(aggregation="server", x="x", y="y")
        r0.set_from_json("aggregate_request", request(agg="count", values=None, category=None, categories=None))
        doc.add_root(r0)
        return Document.from_json(doc.to_json()).roots[0]

    r1, r2 = round_trip(), round_trip()
    seen1, seen2 = [], []
    r1.on_aggregate_answered(seen1.append)
    r2.on_aggregate_answered(seen2.append)
    assert r1._answered_callbacks is not r2._answered_callbacks
    # Without an aggregate callback registered yet, refresh() is a no-op.
    r1.refresh()
    assert r1.aggregate_response is None and seen1 == [] and seen2 == []
