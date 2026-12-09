"""Page helpers, the Bokeh server runner and the datashader reference shared by the browser tests."""

import contextlib
import socket
import subprocess
import sys
import time
import urllib.request

import datashader as ds
import numpy as np
import pandas as pd
import pytest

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


def open_page(browser, url, dpr=1, requests=None):
    """Open `url`, wait for the first frame and collect console and page errors in page.errors.

    If `requests` is a list, every URL the page requests is appended to it.
    """
    pg = browser.new_page(viewport={"width": 1000, "height": 800}, device_scale_factor=dpr)
    if requests is not None:
        pg.on("request", lambda r: requests.append(r.url))
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.goto(url)
    pg.wait_for_function("window.Bokeh && Bokeh.index", timeout=30000)
    pg.evaluate(HELPER_JS)
    pg.wait_for_function(WAIT_FRAME, arg=1, timeout=30000)
    pg.errors = errors
    return pg


def ds_cmap(name):
    """The list a colormap name stands for in datashader and colorcet (cmaps.js holds the same)."""
    import colorcet
    import datashader.colors as dscolors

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
    import datashader.transfer_functions as tf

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
    back as the plot background.
    """
    geo = page.evaluate(FRAME_JS)
    data = page.evaluate(
        """() => {
      const {view} = window.__ds()
      const fb = view.frame.bbox, dpr = view.canvas_view.pixel_ratio
      const ctx = view.canvas_view.primary.ctx
      const [x, y, w, h] = [fb.left, fb.top, fb.width, fb.height].map(v => Math.round(v*dpr))
      return {w, h, data: Array.from(ctx.getImageData(x, y, w, h).data)}
    }"""
    )
    arr = np.array(data["data"], dtype=np.uint8).reshape(data["h"], data["w"], 4)
    return arr, geo


def compare(actual, ref, inked=False):
    """Agreement of a frame read-back with datashader's image flattened on white.

    Bokeh draws grid lines over the image, so rows and columns within 1 px of a grid line
    are excluded (their positions are the pixels that differ most from the reference).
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


@contextlib.contextmanager
def bokeh_serve(app_dir, probe="", port=0, log=None):
    """Runs `bokeh serve app_dir` and yields (url, log); fails if the log shows a server error.

    The server is stopped only after it has logged as many websocket closes as opens. Bokeh
    detaches every connection's session when it gets SIGTERM, and a websocket whose close it
    handles after that fails in `WSHandler.on_close` (bokeh/server/views/ws.py) with
    `assert self._session is not None` from `ServerConnection.session`. A page closed just before
    the fixture's teardown would otherwise race the shutdown.
    """
    log = log or app_dir / "bokeh.log"
    if not port:
        with socket.socket() as s:
            s.bind(("localhost", 0))
            port = s.getsockname()[1]
    url = f"http://localhost:{port}/{app_dir.name}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "bokeh", "serve", str(app_dir), "--port", str(port)],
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
