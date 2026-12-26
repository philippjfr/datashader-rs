"""Page helpers, the Bokeh server runner and the datashader reference shared by the browser tests."""

import asyncio
import base64
import contextlib
import math
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import weakref
from pathlib import Path

import colorcet
import datashader as ds
import datashader.colors as dscolors
import datashader.transfer_functions as tf
import numpy as np
import pandas as pd
import pytest
from bokeh.document import Document
from bokeh.embed import file_html
from bokeh.models import ColumnDataSource, ResetTool
from bokeh.plotting import figure
from bokeh.resources import INLINE

from datashader_bokeh import DatashaderRenderer

_TESTS_ROOT = str(Path(__file__).resolve().parents[3] / "tests")
if _TESTS_ROOT not in sys.path:
    sys.path.insert(0, _TESTS_ROOT)

from browser_utils import free_port  # noqa: E402

BACKENDS = [pytest.param("webgpu", marks=pytest.mark.gpu), "wasm", "cpu"]

# window.__ds() finds the first DatashaderRenderer view in any root, including layouts.
HELPER_JS = """() => {
  window.__ds = () => {
    const walk = (v) => {
      if (v.renderer_views) {
        const r = [...v.renderer_views.values()].find(x => x.stats)
        if (r) return {view: v, r}
      }
      for (const c of (v.child_views ?? [])) { const f = walk(c); if (f) return f }
      return null
    }
    for (const v of [...Bokeh.index]) { const f = walk(v); if (f) return f }
    return null
  }
}"""

FRAME_JS = """() => {
  const {view, r} = window.__ds()
  const fb = view.frame.bbox
  return {left: fb.left, top: fb.top, width: fb.width, height: fb.height,
          dpr: view.canvas.pixel_ratio,
          xr: [view.frame.x_range.start, view.frame.x_range.end],
          yr: [view.frame.y_range.start, view.frame.y_range.end],
          active_backend: r.model.active_backend,
          stats: {...r.stats}}
}"""

# Each waits until no frame is in flight and the latest one has been drawn onto the canvas.
_IDLE = "!d.r.busy && d.r.stats.drawn == d.r.stats.frames"
WAIT_FRAME = (
    f"(n) => {{ const d = window.__ds && window.__ds(); return d != null && d.r.stats.frames >= n && {_IDLE} }}"
)
WAIT_FRAMES_GT = WAIT_FRAME.replace(">= n", "> n")
WAIT_UPLOADS_GT = (
    f"(n) => {{ const d = window.__ds(); return d.r.stats.uploads > n && d.r.stats.frames > 0 && {_IDLE} }}"
)
WAIT_HOVER = """(n) => {
  const {view} = window.__ds()
  const tv = [...view.tool_views.values()].find(t => t.ttmodels != null && t.stats != null)
  return tv.stats.shown + tv.stats.hidden > n && !tv.reading && tv.pending == null
}"""


def open_page(
    browser,
    url,
    dpr=1,
    requests=None,
    init_script=None,
    *,
    wait_frame=True,
    sent=None,
    timeout=30000,
    viewport=None,
):
    """Open `url`, collect console and page errors in page.errors, and wait for the renderer.

    Waits for the first frame when `wait_frame` is True, or just for `window.__ds()` otherwise.
    If `requests` is a list, every URL the page requests is appended to it. If `sent` is a list,
    every websocket frame the page sends is appended to it. `init_script` runs before page scripts.
    """
    pg = browser.new_page(viewport=viewport or {"width": 1000, "height": 800}, device_scale_factor=dpr)
    try:
        if init_script is not None:
            pg.add_init_script(init_script)
        if requests is not None:
            pg.on("request", lambda r: requests.append(r.url))
        if sent is not None:
            pg.on("websocket", lambda ws: ws.on("framesent", sent.append))
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        pg.goto(url)
        pg.wait_for_function("window.Bokeh && Bokeh.index && Object.keys(Bokeh.index).length > 0", timeout=timeout)
        pg.evaluate(HELPER_JS)
        if wait_frame:
            pg.wait_for_function(WAIT_FRAME, arg=1, timeout=timeout)
        else:
            pg.wait_for_function("() => window.__ds() != null", timeout=timeout)
        pg.errors = errors
        return pg
    except BaseException:
        pg.close()
        raise


def set_and_wait(page, script, arg=None, settle_ms=200):
    """Run `script` on `page`, wait for the next idle frame, and return the pre-change stats."""
    s0 = page.evaluate(FRAME_JS)["stats"]
    page.evaluate(script, arg)
    page.wait_for_function(WAIT_FRAMES_GT, arg=s0["frames"], timeout=30000)
    if settle_ms:
        page.wait_for_timeout(settle_ms)
    return s0


def ds_cmap(name):
    """The list a colormap name stands for in datashader and colorcet (cmaps.js holds the same)."""
    if not isinstance(name, str):
        return list(name)
    return list(getattr(dscolors, name, None) or getattr(colorcet, name))


def reference(
    data,
    xr,
    yr,
    w,
    h,
    cmap="viridis",
    how="eq_hist",
    agg="count",
    values="v",
    category="cat",
    categories=None,
    color_key=None,
    spread=None,
    **shade_kw,
):
    """Datashader RGBA for the frame, top row first.

    For count_cat, `data[category]` holds int codes named by `categories`. `spread` is the
    keyword dict of tf.spread, or of tf.dynspread when it has a `threshold` or `max_px`.
    """
    df = pd.DataFrame({k: np.asarray(v) for k, v in data.items()})
    cvs = ds.Canvas(plot_width=w, plot_height=h, x_range=xr, y_range=yr)
    if agg == "count_cat":
        df[category] = pd.Categorical.from_codes(df[category], categories=categories)
        if color_key is not None:
            shade_kw["color_key"] = color_key
        img = tf.shade(cvs.points(df, "x", "y", ds.by(category, ds.count())), how=how, **shade_kw)
    else:
        reduction = ds.count() if agg == "count" else getattr(ds, agg)(values)
        img = tf.shade(cvs.points(df, "x", "y", reduction), cmap=ds_cmap(cmap), how=how, **shade_kw)
    if spread is not None:
        dyn = "threshold" in spread or "max_px" in spread
        img = tf.dynspread(img, **spread) if dyn else tf.spread(img, **spread)
    return np.asarray(img.to_pil().convert("RGBA"))


def grab_frame(page):
    """RGBA of the frame region read from Bokeh's primary canvas, plus the frame geometry.

    Reading the canvas avoids sub-pixel offsets of a page screenshot; the 2D canvas is opaque
    white under the image only where Bokeh painted its background, so transparent cells read
    back as the plot background. Pixels are sent as base64 so high-DPR frames stay compact.
    """
    geo = page.evaluate(FRAME_JS)
    data = page.evaluate(
        """() => {
      const {view} = window.__ds()
      const fb = view.frame.bbox, dpr = view.canvas_view.pixel_ratio
      const ctx = view.canvas_view.primary.ctx
      const [x, y, w, h] = [fb.left, fb.top, fb.width, fb.height].map(v => Math.round(v*dpr))
      const bytes = new Uint8Array(ctx.getImageData(x, y, w, h).data.buffer)
      let s = ""
      for (let i = 0; i < bytes.length; i += 0x8000) {
        s += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
      }
      return {w, h, data: btoa(s)}
    }"""
    )
    arr = np.frombuffer(base64.b64decode(data["data"]), dtype=np.uint8).reshape(data["h"], data["w"], 4)
    return arr, geo


def assert_matches_reference(page, data, label=None, inked=False, **ref_kw):
    """Grab the current frame, compare it with datashader's reference and assert > 0.99 match."""
    arr, geo = grab_frame(page)
    assert not page.errors, page.errors
    w, h = round(geo["width"]), round(geo["height"])
    same, mae = compare(arr, reference(data, geo["xr"], geo["yr"], w, h, **ref_kw), inked=inked)
    if label is not None:
        print(f"{label}: {same:.4f} within 8/255, mean abs err {mae:.2f}")
    assert same > 0.99
    return arr, geo


def compare(actual, ref, inked=False):
    """Agreement of a frame read-back with datashader's image flattened on white.

    Grid lines show through where the image is transparent, so rows and columns within 1 px of
    a grid line are excluded (their positions are the pixels that differ most from the
    reference).
    Returns (fraction of remaining pixels within 8/255, mean abs error on them). With
    `inked`, only pixels the reference or the frame colours count, for sparse images that are
    mostly background.
    """
    a = ref[..., 3:4] / 255.0
    ref_rgb = ref[..., :3] * a + 255 * (1 - a)
    h = min(actual.shape[0], ref.shape[0])
    w = min(actual.shape[1], ref.shape[1])
    act = actual[:h, :w, :3].astype(float)
    r = ref_rgb[:h, :w]
    diff = np.abs(act - r).max(axis=-1)
    keep = np.ones((h, w), bool)
    # Grid lines are uniform light grey (~#e5e5e5) across the whole row/column.
    grey = np.abs(act - 229).max(axis=-1) < 12
    for y in np.where(grey.mean(axis=1) > 0.5)[0]:
        keep[max(0, y - 1) : y + 2] = False
    for x in np.where(grey.mean(axis=0) > 0.5)[0]:
        keep[:, max(0, x - 1) : x + 2] = False
    if inked:
        # Painted means coloured: grid lines, ticks and the frame outline are grey.
        keep &= (ref[:h, :w, 3] > 0) | (act.max(axis=-1) - act.min(axis=-1) > 24)
    return (diff[keep] <= 8).mean(), diff[keep].mean()


# Zoom-to-points: the rows in a view, and the state of the first DatashaderRenderer and its
# points renderer.


def in_view(x, y, view):
    (x0, x1), (y0, y1) = view
    return np.flatnonzero((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))


POINTS_STATE_JS = """() => {
  const {view, r} = window.__ds()
  const glyph = r.model.points_renderer
  const gv = view.views.find_one(glyph)
  return {
    points_mode: r.points_mode, busy: r.busy, stats: {...r.stats},
    shown: r.points_shown == null ? [] : Array.from(r.points_shown),
    drawn_rows: gv.all_indices.count,
    marker_x: Array.from(glyph.data_source.get_column(r.model.x) ?? []),
    selected: Array.from(glyph.data_source.selected.indices),
  }
}"""


def zoom(page, view, switches=None):
    """Sets the ranges and waits for the frame or markers of the new view."""
    before = page.evaluate(POINTS_STATE_JS)["stats"]
    (x0, x1), (y0, y1) = view
    page.evaluate(
        """([x0, x1, y0, y1]) => {
      const {view} = window.__ds()
      view.frame.x_range.setv({start: x0, end: x1})
      view.frame.y_range.setv({start: y0, end: y1})
    }""",
        [x0, x1, y0, y1],
    )
    key = json_view(view)
    page.wait_for_function(
        """([key, switches]) => {
      const {r} = window.__ds()
      return !r.busy && r.last_key != null && r.last_key.startsWith(key) &&
        (switches == null || r.stats.points_switches == switches)
    }""",
        arg=[key, switches],
        timeout=30000,
    )
    page.wait_for_timeout(150)
    state = page.evaluate(POINTS_STATE_JS)
    state["before"] = before
    return state


def json_view(view):
    (x0, x1), (y0, y1) = view
    return f'[{{"xr":[{_num(x0)},{_num(x1)}],"yr":[{_num(y0)},{_num(y1)}]'


def _num(v):
    return str(int(v)) if float(v).is_integer() else repr(float(v))


def pixel(page, x, y):
    """RGBA of Bokeh's canvas at data point (x, y)."""
    return page.evaluate(
        """([x, y]) => {
      const {view} = window.__ds()
      const dpr = view.canvas_view.pixel_ratio
      const sx = view.frame.x_scale.compute(x), sy = view.frame.y_scale.compute(y)
      const ctx = view.canvas_view.primary.ctx
      return Array.from(ctx.getImageData(Math.round(sx*dpr), Math.round(sy*dpr), 1, 1).data)
    }""",
        [x, y],
    )


# The order in which a Bokeh plot paints its render levels.
LEVELS = ["image", "underlay", "glyph", "guide", "annotation", "overlay"]


def draw_order(fig):
    """The plot's renderers in the order Bokeh paints them: by level, then as added."""
    return sorted(fig.renderers, key=lambda r: LEVELS.index(r.level))


def hex_rgb(c):
    return [int(c[i : i + 2], 16) for i in (1, 3, 5)]


def isolated_rows(data, rows, min_dist):
    """Rows of `rows` with no other row within `min_dist`, so a marker's centre shows its colour."""
    x, y = data["x"][rows], data["y"][rows]
    d = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    np.fill_diagonal(d, np.inf)
    return rows[d.min(axis=1) > min_dist]


def points_rows(x, y, view, threshold, hysteresis=False):
    """The rows a DatashaderRenderer draws as markers for `view`, as its points mode picks them:
    those of the view grown by 50% per side, else 25%, while that holds at most `threshold`
    rows, else the view's (up to 1.25 times the threshold with `hysteresis`); None for too many."""
    rows = in_view(x, y, view)
    if len(rows) > (math.floor(threshold * 1.25) if hysteresis else threshold):
        return None
    for pad in (0.5, 0.25):
        if len(rows) * (1 + 2 * pad) ** 2 > 2 * threshold:
            continue
        box = [(min(a, b) - (max(a, b) - min(a, b)) * pad, max(a, b) + (max(a, b) - min(a, b)) * pad) for a, b in view]
        padded = in_view(x, y, box)
        if len(padded) <= threshold:
            return padded
    return rows


@contextlib.contextmanager
def bokeh_serve(app_dir, probe="", port=0, log=None, command="bokeh", args=()):
    """Runs `bokeh serve app_dir` (`panel serve` with command="panel") and yields (url, log);
    fails if the log shows a server error.

    The server is stopped only after it has logged as many websocket closes as opens. Bokeh
    detaches every connection's session when it gets SIGTERM, and a websocket whose close it
    handles after that fails in `WSHandler.on_close` (bokeh/server/views/ws.py) with
    `assert self._session is not None` from `ServerConnection.session`. A page closed just before
    the fixture's teardown would otherwise race the shutdown.
    """
    log = log or app_dir / "bokeh.log"
    port = port or free_port()
    url = f"http://localhost:{port}/{app_dir.name}"
    proc = subprocess.Popen(
        [sys.executable, "-m", command, "serve", str(app_dir), "--port", str(port), *args],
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
        yield url, log
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and open_websockets(log.read_text()) > 0:
            time.sleep(0.05)
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(10)
    text = log.read_text()
    assert "Error running application handler" not in text, text
    assert "Traceback" not in text, text


class _Session:
    """Stands in for a Bokeh server session."""


def in_session(*roots):
    """A Document with a live weakref session context and optional roots, returning (doc, session)."""
    doc = Document()
    session = _Session()
    doc._session_context = weakref.ref(session)
    doc._test_session = session
    for root in roots:
        doc.add_root(root)
    return doc, session


def halves(frame):
    """Mean RGB of the left and right halves of a selection-styled frame."""
    _, w = frame.shape[:2]
    pad = w // 10
    left = frame[:, pad : w // 2 - pad, :3].reshape(-1, 3).mean(axis=0)
    right = frame[:, w // 2 + pad : w - pad, :3].reshape(-1, 3).mean(axis=0)
    return left, right


def styled_selection_page(pages_dir, server, name, backend, reset_policy=None, **kw):
    """Write a 500k-point page with x < 0.5 selected and optional ResetTool."""
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 1, 500_000)
    y = rng.uniform(0, 1, 500_000)
    fig_kw = {"reset_policy": reset_policy} if reset_policy is not None else {}
    fig = figure(width=400, height=300, x_range=(0, 1), y_range=(0, 1), tools="", **fig_kw)
    if reset_policy is not None:
        fig.add_tools(ResetTool())
    r = DatashaderRenderer(
        source=ColumnDataSource({"x": x, "y": y}), x="x", y="y", backend=backend, cmap=["green", "green"], **kw
    )
    r.set_selection(x < 0.5)
    fig.renderers.append(r)
    (pages_dir / f"{name}.html").write_text(file_html(fig, INLINE, "test"))
    return f"{server}/{name}.html"


def render_holoviews_page(dsh, el, backend, name, pages_dir):
    """Render a HoloViews element with datashader_bokeh registered and write standalone HTML."""
    import holoviews as hv

    dsh.register()
    try:
        fig = hv.render(el)
    finally:
        dsh.unregister()
    (renderer,) = [r for r in fig.renderers if isinstance(r, DatashaderRenderer)]
    renderer.backend = backend
    (pages_dir / name).write_text(file_html(fig, INLINE, "test"))
    return renderer


class ThrottledProxy:
    """A TCP proxy on 127.0.0.1 to a local server that paces what the server sends to ``mbits``
    Mbit/s (0: unpaced), as a slow link would, and delays everything by ``delay_ms`` each way, as
    a distant one would (without limiting the throughput). The browser's own traffic is only
    delayed."""

    CHUNK = 16384

    def __init__(self, target_port, mbits=0.0, delay_ms=0.0):
        self.target_port = target_port
        self.mbits = mbits
        self.delay_ms = delay_ms
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.listener.setblocking(False)
        self.port = self.listener.getsockname()[1]
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        asyncio.run_coroutine_threadsafe(self._serve(), self.loop)
        return self

    def __exit__(self, *exc):
        asyncio.run_coroutine_threadsafe(self._shutdown(), self.loop).result(10)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(10)
        self.loop.close()
        self.listener.close()

    async def _shutdown(self):
        tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _serve(self):
        loop = asyncio.get_running_loop()
        while True:
            client, _ = await loop.sock_accept(self.listener)
            client.setblocking(False)
            loop.create_task(self._connect(client))

    async def _connect(self, client):
        loop = asyncio.get_running_loop()
        upstream = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        upstream.setblocking(False)
        relays = []
        try:
            await loop.sock_connect(upstream, ("127.0.0.1", self.target_port))
            relays = [
                loop.create_task(self._relay(client, upstream, False)),
                loop.create_task(self._relay(upstream, client, True)),
            ]
            with contextlib.suppress(OSError):
                await asyncio.gather(*relays)
        finally:
            # Both directions stop before the sockets close: a relay still waiting on a closed
            # socket's fd leaves it registered with the loop, and a new socket given the same fd
            # then fails to register (ENOENT from epoll).
            for task in relays:
                task.cancel()
            await asyncio.gather(*relays, return_exceptions=True)
            client.close()
            upstream.close()

    async def _relay(self, src, dst, paced):
        loop = asyncio.get_running_loop()
        # Chunks in flight with the time they are due at the other end.
        queue = asyncio.Queue()

        async def deliver():
            while True:
                due, chunk = await queue.get()
                wait = due - loop.time()
                if wait > 0:
                    await asyncio.sleep(wait)
                if not chunk:
                    with contextlib.suppress(OSError):
                        dst.shutdown(socket.SHUT_WR)
                    return
                await loop.sock_sendall(dst, chunk)

        sender = loop.create_task(deliver())
        try:
            while True:
                chunk = await loop.sock_recv(src, self.CHUNK)
                if chunk and paced and self.mbits:
                    await asyncio.sleep(len(chunk) * 8 / (self.mbits * 1e6))
                queue.put_nowait((loop.time() + self.delay_ms / 1000, chunk))
                if not chunk:
                    break
            await sender
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)


def open_websockets(log_text):
    return log_text.count("WebSocket connection opened") - log_text.count("WebSocket connection closed")


# A JS function (r, a) => cells: the data of the renderer r's aggregate a, with a count_cat
# aggregate's counts turned into the colour sums a client keeps for the mix shading
# (datashader-js color_sum, planes of totals and r, g, b sums), in r's category colours. A
# server's count_cat frame and a client's colour sums compare with it.
AS_SUMS_JS = """(r, a) => {
  if (a.agg !== 'count_cat') return a.data
  const n = a.width * a.height, k = a.ncat
  const rgb = r.category_colors(k).map((c) => c.match(/\\d+/g).map(Number))
  const out = new Uint32Array(4 * n)
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < k; j++) {
      const v = a.data[i * k + j]
      out[i] += v
      for (let c = 0; c < 3; c++) out[(c + 1) * n + i] += v * rgb[j][c]
    }
  }
  return out
}"""
