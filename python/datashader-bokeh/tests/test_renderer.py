"""End-to-end checks of DatashaderRenderer against real datashader output."""

from pathlib import Path

import datashader as ds
import numpy as np
import pandas as pd
import pytest
from bokeh.embed import file_html
from bokeh.resources import INLINE

from demo import make_figure

N = 1_000_000
W, H = 800, 600
XR, YR = (-4.0, 4.0), (-3.0, 4.0)

HELPER_JS = """() => {
  window.__ds = () => {
    const view = Object.values(Bokeh.index.roots ?? {})[0] ?? [...Bokeh.index][0]
    if (view == null) return null
    const r = [...view.renderer_views.values()].find(v => v.stats)
    return r == null ? null : {view, r}
  }
}"""

FRAME_JS = """() => {
  const {view, r} = window.__ds()
  const fb = view.frame.bbox
  return {left: fb.left, top: fb.top, width: fb.width, height: fb.height,
          dpr: view.canvas.pixel_ratio,
          xr: [view.frame.x_range.start, view.frame.x_range.end],
          yr: [view.frame.y_range.start, view.frame.y_range.end],
          stats: {...r.stats}}
}"""

WAIT_FRAME = (
    """(n) => { const d = window.__ds && window.__ds(); return d != null && d.r.stats.frames >= n && !d.r.busy }"""
)
WAIT_FRAMES_GT = WAIT_FRAME.replace(">= n", "> n")
WAIT_UPLOADS_GT = (
    """(n) => { const d = window.__ds(); return d.r.stats.uploads > n && d.r.stats.frames > 0 && !d.r.busy }"""
)


@pytest.fixture(scope="module")
def built(server):
    fig, renderer, source = make_figure(N, W, H)
    path = Path(__file__).resolve().parent.parent / "manual_tests" / "_test_page.html"
    path.write_text(file_html(fig, INLINE, "test"))
    return {"url": f"{server}/manual_tests/_test_page.html", "source": source, "renderer": renderer}


@pytest.fixture
def page(browser, built):
    pg = browser.new_page(viewport={"width": 1000, "height": 800}, device_scale_factor=1)
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.add_init_script("window.__ds_init = true")
    pg.goto(built["url"])
    pg.wait_for_function("window.Bokeh && Bokeh.index", timeout=30000)
    pg.evaluate(HELPER_JS)
    pg.wait_for_function(WAIT_FRAME, arg=1, timeout=30000)
    pg.errors = errors
    yield pg
    pg.close()


def mpl_cmap(name):
    """The 256 hex stops cmaps.js was generated from (matplotlib), as datashader expects."""
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    return [to_hex(colormaps[name](i / 255)) for i in range(256)]


def reference(source, xr, yr, w, h, cmap="viridis", how="eq_hist"):
    """Datashader RGBA for the frame, top row first."""
    import datashader.transfer_functions as tf

    df = pd.DataFrame({"x": source.data["x"], "y": source.data["y"]})
    cvs = ds.Canvas(plot_width=w, plot_height=h, x_range=xr, y_range=yr)
    agg = cvs.points(df, "x", "y", ds.count())
    img = tf.shade(agg, cmap=mpl_cmap(cmap), how=how)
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


def compare(actual, ref, geo=None):
    """Agreement of a frame read-back with datashader's image flattened on white.

    Bokeh draws grid lines over the image, so rows and columns within 2 px of a grid line
    are excluded (their positions are the pixels that differ most from the reference).
    Returns (fraction of remaining pixels within 8/255, mean abs error on them).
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
    return (diff[keep] <= 8).mean(), diff[keep].mean()


def test_initial_render_matches_datashader(page, built):
    arr, geo = grab_frame(page)
    assert not page.errors, page.errors
    assert geo["dpr"] == 1
    w, h = round(geo["width"]), round(geo["height"])
    assert arr.shape[:2] == (h, w)
    assert (h, w) == (573, 743)
    # Plot area is not blank: many coloured (non-white, non-gridline) pixels.
    nonwhite = (arr[..., :3].sum(axis=-1) < 3 * 240).mean()
    assert nonwhite > 0.1
    ref = reference(built["source"], geo["xr"], geo["yr"], w, h)
    same, mae = compare(arr, ref)
    print(f"initial: {same:.4f} pixels within 8/255, mean abs err {mae:.2f}")
    assert same > 0.99


def test_range_change_reaggregates(page, built):
    before, _ = grab_frame(page)
    n0 = page.evaluate(FRAME_JS)["stats"]["frames"]
    page.evaluate("""() => {
      const {view} = window.__ds()
      view.frame.x_range.setv({start: -1, end: 2})
      view.frame.y_range.setv({start: -1.5, end: 2.5})
    }""")
    page.wait_for_function(WAIT_FRAMES_GT, arg=n0, timeout=30000)
    page.wait_for_timeout(300)
    after, geo = grab_frame(page)
    assert not page.errors, page.errors
    assert geo["xr"] == [-1, 2]
    # Frame size can change with the tick label width, so compare the shared corner only.
    hh, ww = min(before.shape[0], after.shape[0]), min(before.shape[1], after.shape[1])
    assert np.abs(before[:hh, :ww].astype(int) - after[:hh, :ww].astype(int)).mean() > 5
    w, h = round(geo["width"]), round(geo["height"])
    ref = reference(built["source"], geo["xr"], geo["yr"], w, h)
    same, mae = compare(after, ref)
    print(f"zoomed: {same:.4f} pixels within 8/255, mean abs err {mae:.2f}")
    assert same > 0.99


def test_style_change_reshades_without_upload(page, built):
    s0 = page.evaluate(FRAME_JS)["stats"]
    assert s0["uploads"] == 1
    page.evaluate("""() => {
      const m = window.__ds().r.model
      m.cmap = 'inferno'
    }""")
    page.wait_for_function(WAIT_FRAMES_GT, arg=s0["frames"], timeout=30000)
    s1 = page.evaluate(FRAME_JS)["stats"]
    assert s1["uploads"] == 1, s1
    assert s1["shades"] > s0["shades"]


def test_source_change_reuploads(page, built):
    s0 = page.evaluate(FRAME_JS)["stats"]
    page.evaluate("""() => {
      const m = window.__ds().r.model
      const d = m.source.data
      const x = new Float32Array(d.get ? d.get('x') : d.x)
      for (let i = 0; i < x.length; i++) x[i] += 0.5
      m.source.data = {x, y: d.get ? d.get('y') : d.y}
    }""")
    page.wait_for_function(WAIT_UPLOADS_GT, arg=s0["uploads"], timeout=30000)
    s1 = page.evaluate(FRAME_JS)["stats"]
    assert s1["uploads"] == s0["uploads"] + 1


def test_wheel_zoom_and_pan_reaggregate(page, built):
    """Real mouse wheel and drag events change the range and the image follows."""
    geo = page.evaluate(FRAME_JS)
    box = page.locator(".bk-Canvas, canvas").first.bounding_box()
    cx = box["x"] + geo["left"] + geo["width"] / 2
    cy = box["y"] + geo["top"] + geo["height"] / 2
    f0 = geo["stats"]["frames"]
    page.mouse.move(cx, cy)
    page.mouse.wheel(0, -400)
    page.wait_for_function(WAIT_FRAMES_GT, arg=f0, timeout=30000)
    page.wait_for_timeout(400)
    zoomed = page.evaluate(FRAME_JS)
    assert zoomed["xr"][1] - zoomed["xr"][0] < 8 - 1e-6
    f1 = zoomed["stats"]["frames"]
    page.mouse.down()
    page.mouse.move(cx + 120, cy + 60, steps=8)
    page.mouse.up()
    page.wait_for_function(WAIT_FRAMES_GT, arg=f1, timeout=30000)
    page.wait_for_timeout(400)
    arr, panned = grab_frame(page)
    assert panned["xr"][0] < zoomed["xr"][0]
    assert not page.errors, page.errors
    ref = reference(built["source"], panned["xr"], panned["yr"], arr.shape[1], arr.shape[0])
    same, mae = compare(arr, ref)
    print(f"after wheel+pan: {same:.4f} within 8/255, mean abs err {mae:.2f}; frames {panned['stats']['frames']}")
    assert same > 0.99


def test_has_finished_and_export(page, built):
    """The document reports idle after a range change, and canvas export returns pixels."""
    page.evaluate("""() => {
      const {view} = window.__ds()
      view.frame.x_range.setv({start: -2, end: 2})
    }""")
    page.wait_for_function(
        "() => { const {view, r} = window.__ds(); return view.has_finished() && !r.busy }", timeout=30000
    )
    size = page.evaluate(
        """async () => {
      const {view} = window.__ds()
      const blob = await view.export("png").to_blob()
      return blob.size
    }"""
    )
    assert size > 10_000


def test_hidpi_matches_datashader(browser, built):
    """At device_scale_factor 2 the aggregate is rendered at frame size * 2 and still matches."""
    pg = browser.new_page(viewport={"width": 1000, "height": 800}, device_scale_factor=2)
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    try:
        pg.goto(built["url"])
        pg.wait_for_function("window.Bokeh && Bokeh.index", timeout=30000)
        pg.evaluate(HELPER_JS)
        pg.wait_for_function(WAIT_FRAME, arg=1, timeout=30000)
        pg.wait_for_timeout(300)
        arr, geo = grab_frame(pg)
        assert geo["dpr"] == 2 and not errors, errors
        ref = reference(built["source"], geo["xr"], geo["yr"], arr.shape[1], arr.shape[0])
        same, mae = compare(arr, ref)
        print(f"dpr2: {same:.4f} within 8/255, mean abs err {mae:.2f}, frame {arr.shape[1]}x{arr.shape[0]} px")
        assert same > 0.99
    finally:
        pg.close()
