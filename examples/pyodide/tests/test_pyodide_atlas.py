"""The fetal atlas Pyodide app: 4,062,980 cells read from Parquet in a Pyodide worker and drawn by
DatashaderPointPlot on the main thread.

Needs examples/pyodide/fetal_atlas/dist built with a local copy of the data
(`pixi run -e bokeh build-pyodide-atlas --data <fetal_atlas_umap.parq>`) and network access to
the Pyodide CDN, PyPI and the Panel and Bokeh CDNs; deselected unless `-m slow`. Prints the
time to each step and the memory in use, for the PR's numbers.
"""

import json
import time

import numpy as np
import pytest

from browser_utils import static_server
from conftest import REPO
from helpers import BACKENDS, FRAME_JS, HELPER_JS, WAIT_FRAME, WAIT_UPLOADS_GT, grab_frame

DIST = REPO / "examples" / "pyodide" / "fetal_atlas" / "dist"
N = 4_062_980
BOOT_TIMEOUT = 300_000

pytestmark = pytest.mark.slow

# Whether the plot drew its labels: smart labels (a renderer of its own) or the per-group text
# glyphs the app falls back to.
LABELS_JS = """() => {
  const {view} = window.__ds()
  const counts = []
  for (const rv of view.renderer_views.values()) {
    const m = rv.model
    if (!m.visible) continue
    if (m.glyph?.type == "Text") counts.push(m.data_source.get_length() ?? 0)
    else if (/Label/.test(m.type)) counts.push(1)
  }
  return counts.reduce((a, b) => a + b, 0)
}"""


TITLE_JS = "() => window.__ds().view.model.title.text"


@pytest.fixture(scope="module")
def site():
    if not (DIST / "index.html").exists():
        pytest.skip("examples/pyodide/fetal_atlas/dist not built (pixi run -e bokeh build-pyodide-atlas)")
    if not (DIST / "fetal_atlas_umap.parq").exists():
        pytest.skip("no local data: build with --data <fetal_atlas_umap.parq>")
    url, _, srv = static_server(DIST)
    yield url
    srv.shutdown()
    srv.server_close()


def open_app(browser, site, backend, **page_options):
    page = browser.new_page(**{"viewport": {"width": 1400, "height": 900}, **page_options})
    page.errors, page.timings = [], []

    def on_console(msg):
        if msg.text.startswith("fetal-atlas "):
            page.timings.append(json.loads(msg.text.split(" ", 1)[1]))
        elif msg.type == "error":
            page.errors.append(msg.text)

    page.on("console", on_console)
    page.on("pageerror", lambda e: page.errors.append(str(e)))
    page.goto(f"{site}/?data=fetal_atlas_umap.parq&backend={backend}")
    deadline = time.monotonic() + BOOT_TIMEOUT / 1000
    page.wait_for_function("window.Bokeh && Bokeh.index", timeout=BOOT_TIMEOUT)
    page.evaluate(HELPER_JS)
    while not page.evaluate(f"({WAIT_FRAME})(1)"):
        assert not page.errors, page.errors
        assert time.monotonic() < deadline, "no frame drawn"
        time.sleep(0.1)
    return page


def zoom_frame_ms(page, steps=6):
    """Wheel-zooms into the middle of the plot and back out, returning each aggregate frame's
    total ms (with zoom-to-points the deepest steps may show markers instead)."""
    geo = page.evaluate(FRAME_JS)
    page.mouse.move(geo["left"] + geo["width"] / 2, geo["top"] + geo["height"] / 2)
    times = []
    for dy in [-200] * steps + [200] * steps:
        frames = page.evaluate(FRAME_JS)["stats"]["frames"]
        page.mouse.wheel(0, dy)
        page.wait_for_function(
            f"(n) => ({WAIT_FRAME})(n) || (window.__ds().r.points_mode && !window.__ds().r.busy)",
            arg=frames + 1,
            timeout=30_000,
        )
        stats = page.evaluate(FRAME_JS)["stats"]
        if stats["frames"] > frames:
            times.append(stats["last_ms"]["total"])
    return times


def set_view(page, xr, yr):
    page.evaluate(
        """([x0, x1, y0, y1]) => {
          const {view} = window.__ds()
          view.frame.x_range.setv({start: x0, end: x1})
          view.frame.y_range.setv({start: y0, end: y1})
        }""",
        [*xr, *yr],
    )


def check_zoom_to_points(page):
    """With zoom-to-points, a small view around one cell shows markers and zooming out brings the
    aggregate back. Returns the number of markers, or None without the feature."""
    if not page.evaluate("() => window.__ds().r.model.points_threshold !== undefined"):
        return None
    geo = page.evaluate(FRAME_JS)
    x, y = page.evaluate(
        "() => { const {r} = window.__ds(), s = r.model.source;"
        " return [s.get_column(r.model.x)[0], s.get_column(r.model.y)[0]] }"
    )
    set_view(page, (x - 0.1, x + 0.1), (y - 0.1, y + 0.1))
    page.wait_for_function("() => { const {r} = window.__ds(); return r.points_mode && !r.busy }", timeout=30_000)
    shown = page.evaluate("() => window.__ds().r.points_shown.length")
    set_view(page, geo["xr"], geo["yr"])
    page.wait_for_function("() => { const {r} = window.__ds(); return !r.points_mode && !r.busy }", timeout=30_000)
    return shown


def frame_colors(page):
    arr, _ = grab_frame(page)
    pixels = arr[..., :3].reshape(-1, 3)
    return len(np.unique(pixels[arr[..., 3].reshape(-1) > 0], axis=0))


@pytest.mark.parametrize("backend", BACKENDS)
def test_atlas_draws_switches_colour_and_labels(browser, site, backend):
    page = open_app(browser, site, backend)
    try:
        first_frame = page.evaluate("performance.timeOrigin + performance.now()")
        origin = page.evaluate("performance.timeOrigin")
        t = {s["step"]: s for s in page.timings}["rendered"]
        print(
            f"\n{backend}: first frame {(first_frame - origin) / 1000:.1f} s after navigation: Pyodide and "
            f"packages {(t['started_ms'] - origin) / 1000:.1f} s, imports {(t['imported_ms'] - t['started_ms']) / 1000:.1f} s, "
            f"fetch {t['fetch_s']} s ({t['fetch_mb']} MB), read {t['parse_s']} s, plot {t['render_s']} s, "
            f"transfer and first frame {(first_frame - t['t_epoch_ms']) / 1000:.1f} s; WASM heap "
            f"{t['wasm_heap_mb']:.0f} MB, main-thread JS heap {page.evaluate('performance.memory.usedJSHeapSize') / 1e6:.0f} MB"
        )
        geo = page.evaluate(FRAME_JS)
        assert geo["active_backend"] == backend
        assert page.get_by_text(f"{N:,} cells:").count() == 1
        assert page.evaluate(TITLE_JS).endswith("coloured by cluster")
        assert frame_colors(page) > 20
        assert page.get_by_role("button", name="Close drawer").is_visible()

        ms = sorted(zoom_frame_ms(page))
        print(f"{backend}: zoom frames {ms[len(ms) // 2]:.0f} ms median, {ms[-1]:.0f} ms max over {len(ms)}")

        markers = check_zoom_to_points(page)
        if markers is not None:
            print(f"{backend}: {markers} markers around one cell")
            assert 0 < markers <= 50_000

        # Colour by tissue: 15 categories instead of 77 clusters.
        uploads = geo["stats"]["uploads"]
        t0 = time.monotonic()
        page.get_by_role("combobox").click()
        page.get_by_role("option", name="Tissue", exact=True).click()
        page.wait_for_function(WAIT_UPLOADS_GT, arg=uploads, timeout=120_000)
        print(f"{backend}: colour-by switch drawn after {time.monotonic() - t0:.1f} s")
        page.wait_for_function(f"() => ({TITLE_JS})().endsWith('coloured by tissue')", timeout=30_000)

        assert page.evaluate(LABELS_JS) > 0
        page.get_by_label("Labels").click()
        page.wait_for_function(f"() => ({LABELS_JS})() == 0", timeout=60_000)
        assert not page.errors, page.errors
    finally:
        page.close()


def test_sidebar_starts_closed_on_phones(browser, site):
    """On a phone-sized viewport the sidebar would cover the plot, so it starts closed and the menu
    button opens it. Pixel 7's viewport at device scale 1, which keeps the aggregate small."""
    page = open_app(browser, site, "cpu", viewport={"width": 412, "height": 839}, is_mobile=True, has_touch=True)
    try:
        page.wait_for_function(f"() => ({TITLE_JS})().startsWith('{N:,} cells')", timeout=60_000)
        assert page.get_by_role("button", name="Open drawer").is_visible()
        assert not page.get_by_role("combobox").is_visible()
        assert frame_colors(page) > 20
        page.get_by_role("button", name="Open drawer").click()
        page.get_by_role("combobox").wait_for(state="visible", timeout=10_000)
        assert not page.errors, page.errors
    finally:
        page.close()
