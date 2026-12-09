"""Recovery from a lost WebGPU device: re-upload and the same picture, then a CPU fallback.

Also the fallback for a device that stays alive but cannot draw on a canvas.
"""

import numpy as np
import pytest
from bokeh.embed import file_html
from bokeh.resources import INLINE

from demo import make_figure
from helpers import FRAME_JS, WAIT_FRAME, compare, grab_frame, open_page, reference

pytestmark = pytest.mark.gpu

N = 1_000_000

# Idle, the latest frame drawn and the losses so far recovered (re-uploaded after the last loss).
WAIT_RECOVERED = """(n) => {
  const d = window.__ds()
  return d.r.stats.device_losses >= n && !d.r.busy && d.r.stats.drawn == d.r.stats.frames &&
    d.r.stats.uploads > n && d.r.points != null
}"""


@pytest.fixture(scope="module")
def built(server, pages_dir):
    fig, _, source = make_figure(N, backend="auto")
    (pages_dir / "device_loss.html").write_text(file_html(fig, INLINE, "test"))
    return {"url": f"{server}/device_loss.html", "data": source.data}


@pytest.fixture
def page(browser, built):
    pg = open_page(browser, built["url"])
    if pg.evaluate(FRAME_JS)["active_backend"] != "webgpu":
        pg.close()
        pytest.skip("no WebGPU adapter")
    yield pg
    pg.close()


def matches_datashader(page, built, label):
    page.wait_for_timeout(300)
    arr, geo = grab_frame(page)
    w, h = round(geo["width"]), round(geo["height"])
    same, mae = compare(arr, reference(built["data"], geo["xr"], geo["yr"], w, h))
    print(f"{label}: {same:.4f} within 8/255, mean abs err {mae:.2f}, backend {geo['active_backend']}")
    assert same > 0.99
    return arr, geo


def test_loss_while_idle_restores_the_same_picture(page, built):
    before, g0 = grab_frame(page)
    assert page.evaluate("() => window.__ds().r._force_device_loss()")
    page.wait_for_function(WAIT_RECOVERED, arg=1, timeout=30000)
    page.wait_for_timeout(300)
    after, geo = grab_frame(page)
    assert geo["stats"]["uploads"] == g0["stats"]["uploads"] + 1
    assert geo["stats"]["frames"] > g0["stats"]["frames"]
    assert geo["active_backend"] == "webgpu"
    assert np.array_equal(before, after)
    assert not page.errors, page.errors


def test_loss_during_a_render(page, built):
    """The device goes away while the frame for a new range is being aggregated and shaded."""
    page.evaluate("""() => {
      const {view, r} = window.__ds()
      view.frame.x_range.setv({start: -2, end: 1})
      view.frame.y_range.setv({start: -2, end: 1})
      // The repaint that starts the render runs on the next animation frame.
      requestAnimationFrame(() => setTimeout(() => r._force_device_loss(), 0))
    }""")
    page.wait_for_function(WAIT_RECOVERED, arg=1, timeout=30000)
    _, geo = matches_datashader(page, built, "loss during render")
    assert geo["xr"] == [-2, 1] and geo["active_backend"] == "webgpu"
    assert not page.errors, page.errors


def test_loss_during_a_pan(page, built):
    geo = page.evaluate(FRAME_JS)
    box = page.locator(".bk-Canvas, canvas").first.bounding_box()
    cx = box["x"] + geo["left"] + geo["width"] / 2
    cy = box["y"] + geo["top"] + geo["height"] / 2
    page.mouse.move(cx, cy)
    page.mouse.down()
    for i in range(1, 13):
        page.mouse.move(cx + 10 * i, cy + 5 * i)
        if i == 6:
            page.evaluate("() => { window.__ds().r._force_device_loss() }")
    page.mouse.up()
    page.wait_for_function(WAIT_RECOVERED, arg=1, timeout=30000)
    _, panned = matches_datashader(page, built, "loss during pan")
    assert panned["xr"][0] < -4
    assert not page.errors, page.errors


def test_repeated_losses_fall_back_off_the_gpu(page, built):
    for n in range(1, 5):
        page.evaluate("() => window.__ds().r._force_device_loss()")
        page.wait_for_function(WAIT_RECOVERED, arg=n, timeout=30000)
    geo = page.evaluate(FRAME_JS)
    assert geo["stats"]["device_losses"] == 4
    fallback = page.evaluate("() => window.__ds().r.points.backend")
    assert fallback != "webgpu"
    assert geo["active_backend"] == fallback
    # Model property: requested backend unchanged, active_backend reports the fallback.
    assert page.evaluate("() => window.__ds().r.model.backend") == "auto"
    matches_datashader(page, built, f"after 4 losses ({fallback})")
    # Range changes keep working on the fallback, and a further loss does not matter to it.
    page.evaluate("() => window.__ds().r._force_device_loss()")
    f0 = page.evaluate(FRAME_JS)["stats"]["frames"]
    page.evaluate("() => { window.__ds().view.frame.x_range.setv({start: -3, end: 3}) }")
    page.wait_for_function(
        "(f) => { const d = window.__ds(); return d.r.stats.frames > f && !d.r.busy && d.r.stats.drawn == d.r.stats.frames }",
        arg=f0,
        timeout=30000,
    )
    _, geo = matches_datashader(page, built, "fallback after zoom")
    assert geo["stats"]["device_losses"] == 4
    assert not page.errors, page.errors


# Every WebGPU canvas texture is invalid, as in headless Chromium on macOS without ANGLE on
# Metal; console.warn calls are counted.
BROKEN_CANVAS_JS = """
GPUCanvasContext.prototype.getCurrentTexture = function () {
  return this.getConfiguration().device.createTexture({size: [1, 1], format: 'rgba8unorm', usage: 0})
}
window.__warns = []
const warn = console.warn.bind(console)
console.warn = (...args) => { window.__warns.push(args.map(String).join(' ')); warn(...args) }
"""


def test_unusable_canvas_falls_back_off_the_gpu(browser, built, gpu_adapter):
    if gpu_adapter is None:
        pytest.skip("no WebGPU adapter")
    page = open_page(browser, built["url"], init_script=BROKEN_CANVAS_JS)
    try:
        geo = page.evaluate(FRAME_JS)
        assert geo["stats"]["gpu_errors"] == 1
        assert geo["stats"]["device_losses"] == 0
        fallback = page.evaluate("() => window.__ds().r.points.backend")
        assert fallback in ("wasm", "cpu")
        assert geo["active_backend"] == fallback
        matches_datashader(page, built, f"unusable canvas ({fallback})")
        f0 = geo["stats"]["frames"]
        page.evaluate("() => { window.__ds().view.frame.x_range.setv({start: -3, end: 3}) }")
        page.wait_for_function(WAIT_FRAME, arg=f0 + 1, timeout=30000)
        _, geo = matches_datashader(page, built, "unusable canvas after zoom")
        assert geo["xr"] == [-3, 3] and geo["stats"]["gpu_errors"] == 1
        warns = page.evaluate("() => window.__warns.filter((w) => w.includes('WebGPU cannot draw'))")
        assert len(warns) == 1, warns
        assert not page.errors, page.errors
    finally:
        page.close()
