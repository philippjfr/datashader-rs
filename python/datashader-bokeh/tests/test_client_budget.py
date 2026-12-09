"""Client mode at a high device pixel ratio with many categories: a count_cat aggregate that would
not fit max_client_bytes is made smaller than the device pixels and drawn scaled up. Shaded with
colour mixing it aggregates colour sums, four words per pixel; the shadings that need every
category's count aggregate ncat words per pixel."""

import base64

import colorcet
import numpy as np
import pytest
from bokeh.embed import file_html
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure
from bokeh.resources import INLINE

from datashader_bokeh import DatashaderRenderer
from datashader_bokeh.renderer import capped_frame_size
from helpers import (
    BACKENDS,
    FRAME_JS,
    HELPER_JS,
    WAIT_FRAME,
    WAIT_FRAMES_GT,
    compare,
    open_page,
    reference,
)

N = 400_000
NCAT = 77
DPR = 3
HARD_LIMIT = 512 * 2**20
COLORS = colorcet.glasbey[:NCAT]
NAMES = [f"c{i:02d}" for i in range(NCAT)]
# Bytes per pixel of colour sums (count, red, green, blue), of building the predominance and
# entropy summaries (datashader-js SUMMARY_WORKING_WORDS) and of the per-category counts.
SUMS = 4 * 4
SUMMARIES = {"predominance": 5 * 4, "entropy": 6 * 4}
CUBE = NCAT * 4


def default_bytes(device_memory):
    """The renderer's default max_client_bytes for navigator.deviceMemory (None when absent)."""
    if device_memory is None or device_memory <= 0:
        return 192 * 2**20
    return int(min(192 * 2**20, device_memory * 24 * 2**20))


def make_data(n=N):
    rng = np.random.default_rng(3)
    k = rng.integers(0, NCAT, n)
    # One blob per category on a ring, so neighbouring pixels mostly hold a few categories.
    angle = 2 * np.pi * k / NCAT
    x = 2 * np.cos(angle) + rng.normal(0, 0.35, n)
    y = 2 * np.sin(angle) + rng.normal(0, 0.35, n)
    return x.astype(np.float32), y.astype(np.float32), k.astype(np.int16)


@pytest.fixture(scope="module", params=BACKENDS)
def built(request, server, pages_dir):
    backend = request.param
    x, y, codes = make_data()
    source = ColumnDataSource({"x": x, "y": y, "cat": codes})
    fig = figure(width=800, height=600, x_range=(-3.5, 3.5), y_range=(-3, 3))
    renderer = DatashaderRenderer(
        source=source,
        x="x",
        y="y",
        category="cat",
        categories=NAMES,
        color_key=COLORS,
        agg="count_cat",
        backend=backend,
    )
    fig.renderers.append(renderer)
    name = f"client_budget_{backend}.html"
    (pages_dir / name).write_text(file_html(fig, INLINE, "test"))
    return {"url": f"{server}/{name}", "data": {"x": x, "y": y, "cat": codes}, "backend": backend}


@pytest.fixture
def page(browser, built):
    pg = open_page(browser, built["url"], dpr=DPR)
    pg.wait_for_timeout(200)
    yield pg
    pg.close()


def grab_frame(page):
    """helpers.grab_frame, with the pixels sent as base64: at pixel ratio 3 a frame has 15M bytes."""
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


def device_size(geo):
    return round(geo["width"] * geo["dpr"]), round(geo["height"] * geo["dpr"])


def upscaled(img, h, w):
    """`img` drawn into h x w with nearest-neighbour sampling, as drawImage without smoothing."""
    rows = ((np.arange(h) + 0.5) * img.shape[0] / h).astype(int)
    cols = ((np.arange(w) + 0.5) * img.shape[1] / w).astype(int)
    return img[rows][:, cols]


def set_and_wait(page, script, arg=None):
    s0 = page.evaluate(FRAME_JS)["stats"]
    page.evaluate(script, arg)
    page.wait_for_function(WAIT_FRAMES_GT, arg=s0["frames"], timeout=30000)
    page.wait_for_timeout(200)


def check_drawn(page, built, budget, bpp=SUMS, shrunk=True, min_inked=0.05, mix=True):
    """The frame is drawn from an aggregate of the size the budget allows at `bpp` bytes per
    pixel, and matches datashader's when shaded with colour mixing."""
    arr, geo = grab_frame(page)
    assert not page.errors, page.errors
    assert geo["dpr"] == DPR
    full = device_size(geo)
    size = tuple(geo["stats"]["client_size"])
    assert size == capped_frame_size(*full, None, budget, bpp)
    assert (size[0] * size[1] < full[0] * full[1]) == shrunk
    inked = (arr[..., :3].max(axis=-1) - arr[..., :3].min(axis=-1) > 24).mean()
    line = f"{built['backend']}: {full[0]}x{full[1]} device px drawn from {size[0]}x{size[1]}, {inked:.3f} inked"
    if mix:
        ref = reference(built["data"], geo["xr"], geo["yr"], *size, agg="count_cat", categories=NAMES, color_key=COLORS)
        same, mae = compare(arr, upscaled(ref, *arr.shape[:2]), inked=True)
        line += f", {same:.4f} within 8/255, mean abs err {mae:.2f}"
        # Edges of upscaled cells can land a device pixel apart from the reference's.
        assert same > 0.95
    print(line)
    assert inked > min_inked
    return size, geo, arr


def test_colour_sums_draw_at_full_resolution(page, built):
    budget = default_bytes(page.evaluate("navigator.deviceMemory ?? null"))
    assert page.evaluate(FRAME_JS)["stats"]["client_limit"] == budget
    # At full resolution the points are sparse.
    size, geo, _ = check_drawn(page, built, budget, shrunk=False, min_inked=0.02)
    # Every category's count at this size would take more than datashader-js's 512 MB limit.
    assert size[0] * size[1] * CUBE > HARD_LIMIT
    assert size[0] * size[1] * SUMS <= budget


@pytest.mark.parametrize("shading", ["predominance", "entropy"])
def test_summaries_draw_at_full_resolution(page, built, shading):
    """Predominance and entropy aggregate their summaries one category at a time, a few words
    per pixel, so they fit the default budget where the counts would not."""
    budget = default_bytes(page.evaluate("navigator.deviceMemory ?? null"))
    set_and_wait(page, "(s) => { window.__ds().r.model.shading = s }", shading)
    want = "predominance" if shading == "predominance" else "entropy_count"
    assert page.evaluate("() => window.__ds().r.aggregate.agg") == want
    size, _, _ = check_drawn(page, built, budget, bpp=SUMMARIES[shading], shrunk=False, min_inked=0.02, mix=False)
    assert size[0] * size[1] * CUBE > HARD_LIMIT


def test_counts_fallback_fits_the_budget(page, built):
    """On the CPU, colour sums whose pixels may each hold every category are aggregated again as
    counts, at the smaller size those fit the budget in."""
    if built["backend"] == "webgpu":
        pytest.skip("WebGPU shades colour sums without the counts")
    budget = 1500
    page.evaluate("(b) => { window.__ds().r.model.max_client_bytes = b }", budget)
    # Close to the blob of category 0, where every pixel at this budget holds over NCAT points.
    set_and_wait(
        page,
        """() => {
      const {view} = window.__ds()
      const fb = view.frame.bbox, half = 0.45*fb.height/fb.width
      view.frame.x_range.setv({start: 1.55, end: 2.45})
      view.frame.y_range.setv({start: -half, end: half})
    }""",
    )
    assert page.evaluate("() => window.__ds().r.aggregate.agg") == "count_cat"
    # A pixel or two of mixed colours, where the colour sums took about 10 x 8.
    size, geo, _ = check_drawn(page, built, budget, bpp=CUBE, min_inked=-1)
    sums = capped_frame_size(*device_size(geo), None, budget, SUMS)
    assert size[0] * size[1] * CUBE <= budget
    assert size[0] * size[1] < sums[0] * sums[1]


def test_device_memory_lowers_the_default(browser, built):
    ctx = browser.new_context(viewport={"width": 1000, "height": 800}, device_scale_factor=DPR)
    ctx.add_init_script("Object.defineProperty(Navigator.prototype, 'deviceMemory', {get: () => 2})")
    try:
        pg = ctx.new_page()
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        pg.goto(built["url"])
        pg.wait_for_function("window.Bokeh && Bokeh.index", timeout=30000)
        pg.evaluate(HELPER_JS)
        pg.wait_for_function(WAIT_FRAME, arg=1, timeout=30000)
        pg.wait_for_timeout(200)
        pg.errors = errors
        assert pg.evaluate(FRAME_JS)["stats"]["client_limit"] == 48 * 2**20
        check_drawn(pg, built, 48 * 2**20, min_inked=0.02)
    finally:
        ctx.close()


def test_budget_below_one_pixel_per_css_pixel(page, built):
    budget = 4 * 2**20
    set_and_wait(page, "(b) => { window.__ds().r.model.max_client_bytes = b }", budget)
    size, geo, _ = check_drawn(page, built, budget)
    assert size[0] < geo["width"]


def test_hover_and_selection_at_reduced_resolution(page, built):
    geo = page.evaluate(FRAME_JS)
    size = geo["stats"]["client_size"]
    # Screen point of the blob of category 0, at data (2, 0).
    cell = page.evaluate(
        """() => {
      const {view, r} = window.__ds()
      const sx = view.frame.x_scale.compute(2), sy = view.frame.y_scale.compute(0)
      const c = r.hover_cell(sx, sy)
      return c == null ? null : {col: c.col, row: c.row, w: c.aggregate.width, h: c.aggregate.height}
    }"""
    )
    assert cell is not None and [cell["w"], cell["h"]] == size
    assert 0 <= cell["col"] < size[0] and 0 <= cell["row"] < size[1]

    s0 = geo["stats"]
    page.evaluate(
        """async () => {
      const {r} = window.__ds()
      await r.select_geometry({type: "rect", x0: 0, x1: 3.5, y0: -3, y1: 3})
    }"""
    )
    page.wait_for_function(WAIT_FRAMES_GT, arg=s0["frames"], timeout=30000)
    page.wait_for_timeout(200)
    after = page.evaluate(FRAME_JS)["stats"]
    assert not page.errors, page.errors
    assert after["local_selections"] > s0["local_selections"]
    # All rows, the selected and the unselected aggregate share the budget. The JS CPU backend
    # cannot draw a selection, so it keeps one aggregate.
    parts = 3 if page.evaluate("() => window.__ds().r.sel_aggs != null") else 1
    assert parts == (1 if built["backend"] == "cpu" else 3)
    budget = default_bytes(page.evaluate("navigator.deviceMemory ?? null"))
    assert after["client_limit"] == budget // parts
    sel_size = list(capped_frame_size(*device_size(geo), None, budget // parts, SUMS))
    assert after["client_size"] == sel_size
    assert parts * sel_size[0] * sel_size[1] * SUMS <= budget
    cell = page.evaluate(
        """() => {
      const {view, r} = window.__ds()
      const c = r.hover_cell(view.frame.x_scale.compute(2), view.frame.y_scale.compute(0))
      return c == null ? null : [c.aggregate.width, c.aggregate.height]
    }"""
    )
    assert cell == sel_size
    arr, _ = grab_frame(page)
    assert (arr[..., :3].max(axis=-1) - arr[..., :3].min(axis=-1) > 24).mean() > 0.02


# Reports a smaller storage buffer limit than the adapter's, as mobile GPUs often have, to
# datashader-js and the renderer alike.
SMALL_GPU_JS = """() => {
  const limit = %d
  for (const name of ["maxStorageBufferBindingSize", "maxBufferSize"]) {
    const d = Object.getOwnPropertyDescriptor(GPUSupportedLimits.prototype, name)
    Object.defineProperty(GPUSupportedLimits.prototype, name, {get() { return Math.min(d.get.call(this), limit) }})
  }
}"""


@pytest.mark.gpu
def test_webgpu_buffer_limit_caps_the_size(browser, server, built):
    if built["backend"] != "webgpu":
        pytest.skip("WebGPU only")
    limit = 32 * 2**20
    ctx = browser.new_context(viewport={"width": 1000, "height": 800}, device_scale_factor=DPR)
    ctx.add_init_script(f"({SMALL_GPU_JS % limit})()")
    try:
        pg = ctx.new_page()
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        pg.goto(built["url"])
        pg.wait_for_function("window.Bokeh && Bokeh.index", timeout=30000)
        pg.evaluate(HELPER_JS)
        pg.wait_for_function(WAIT_FRAME, arg=1, timeout=30000)
        pg.wait_for_timeout(200)
        assert pg.evaluate("async () => (await navigator.gpu.requestAdapter()).limits.maxBufferSize") == limit
        pg.errors = errors
        geo = pg.evaluate(FRAME_JS)
        assert geo["active_backend"] == "webgpu"
        assert geo["stats"]["client_limit"] == limit
        check_drawn(pg, built, limit)
    finally:
        ctx.close()
