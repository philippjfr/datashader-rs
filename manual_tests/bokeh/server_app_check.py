"""Headless check of a running server example (start it with `pixi run serve`).

scripts/browser-lock.sh scripts/to.sh 300 pixi run python manual_tests/bokeh/server_app_check.py [url]
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5080/server_app"
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "python" / "datashader-bokeh" / "tests")]
from browser_utils import GPU_ARGS
from helpers import HELPER_JS, WAIT_FRAMES_GT

STATE = """() => {
  const {view, r} = window.__ds()
  const fb = view.frame.bbox, dpr = view.canvas.pixel_ratio
  const ctx = view.canvas_view.primary.ctx
  const w = Math.round(fb.width*dpr), h = Math.round(fb.height*dpr)
  const d = ctx.getImageData(Math.round(fb.left*dpr), Math.round(fb.top*dpr), w, h).data
  let sum = 0, nonwhite = 0, hash = 0
  for (let i = 0; i < d.length; i += 4) {
    if (d[i] < 250 || d[i+1] < 250 || d[i+2] < 250) nonwhite++
    sum += d[i] + d[i+1] + d[i+2]
    hash = (hash * 31 + d[i] + 3*d[i+1] + 7*d[i+2]) >>> 0
  }
  return {frames: r.stats.frames, uploads: r.stats.uploads, nonwhite, frac: nonwhite/(w*h), hash,
          n: r.model.source.get_column('x').length, agg: r.model.agg, values: r.model.values,
          backend: r.model.active_backend, xr: [view.frame.x_range.start, view.frame.x_range.end]}
}"""


def select(page, title, value):
    page.locator(f"label:has-text('{title}') select, .bk-input-group:has-text('{title}') select").first.select_option(
        value
    )


def main():
    errors = []
    with sync_playwright() as p:
        b = p.chromium.launch(args=GPU_ARGS)
        page = b.new_page(viewport={"width": 1250, "height": 760}, device_scale_factor=1)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.on(
            "console",
            lambda m: (
                errors.append(f"console: {m.text}")
                if m.type in ("error", "warning") and "willReadFrequently" not in m.text
                else None
            ),
        )
        page.on("requestfailed", lambda r: errors.append(f"requestfailed: {r.url}"))
        page.goto(URL)
        page.wait_for_function("window.Bokeh && Bokeh.index && [...Bokeh.index].length > 0", timeout=60000)
        page.evaluate(HELPER_JS)
        page.wait_for_function(WAIT_FRAMES_GT, arg=0, timeout=60000)
        page.wait_for_timeout(500)
        s0 = page.evaluate(STATE)
        print("initial", s0)
        assert s0["frac"] > 0.05, "blank render"
        page.screenshot(path="screenshots/server_app.png")

        results = {}

        def step(name, fn):
            f0 = page.evaluate(STATE)["frames"]
            fn()
            page.wait_for_function(WAIT_FRAMES_GT, arg=f0, timeout=60000)
            page.wait_for_timeout(400)
            s = page.evaluate(STATE)
            results[name] = s
            print(name, s)
            return s

        prev = s0
        for name, fn in [
            ("how=log", lambda: select(page, "how", "log")),
            ("cmap=fire", lambda: select(page, "cmap", "fire")),
            ("agg=mean", lambda: select(page, "agg", "mean")),
            ("agg=sum", lambda: select(page, "agg", "sum")),
            ("agg=max", lambda: select(page, "agg", "max")),
            ("agg=count", lambda: select(page, "agg", "count")),
        ]:
            s = step(name, fn)
            assert s["hash"] != prev["hash"], f"{name}: render unchanged"
            assert s["frac"] > 0.02, f"{name}: blank"
            prev = s
        assert results["agg=mean"]["values"] == "v" and results["agg=count"]["values"] is None

        # Points slider: set the value via the noUiSlider-free bokeh slider API in the model.
        f0 = page.evaluate(STATE)["frames"]
        page.evaluate(
            """() => { const d = window.__ds(); const doc = d.r.model.document
              const sl = [...doc.all_models].find(m => m.title === 'points (millions)'); sl.value_throttled = 3.0; sl.value = 3.0 }"""
        )
        page.wait_for_function("() => window.__ds().r.model.source.get_column('x').length >= 3000000", timeout=90000)
        page.wait_for_function(WAIT_FRAMES_GT, arg=f0, timeout=90000)
        page.wait_for_timeout(500)
        s = page.evaluate(STATE)
        print("points=3e6", s)
        assert s["n"] == 3_000_000 and s["uploads"] > prev["uploads"] and s["hash"] != prev["hash"]
        page.wait_for_function(
            "() => [...window.__ds().r.model.document.all_models].find(m => m.text && m.text.includes('backend')).text.includes('3,000,000')",
            timeout=15000,
        )
        status = page.evaluate(
            "() => [...window.__ds().r.model.document.all_models].find(m => m.text && m.text.includes('backend')).text"
        )
        print("status:", status.replace("\n", " | "))
        assert "3,000,000" in status

        # Real wheel zoom.
        prev = s
        box = page.evaluate(
            "() => { const fb = window.__ds().view.frame.bbox; const c = window.__ds().view.canvas_view.el.getBoundingClientRect();"
            " return {x: c.left + fb.left + fb.width/2, y: c.top + fb.top + fb.height/2} }"
        )
        f0 = prev["frames"]
        page.mouse.move(box["x"], box["y"])
        for _ in range(5):
            page.mouse.wheel(0, -200)
            page.wait_for_timeout(60)
        page.wait_for_function(WAIT_FRAMES_GT, arg=f0, timeout=30000)
        page.wait_for_timeout(500)
        s = page.evaluate(STATE)
        print("wheel", s)
        assert s["xr"] != prev["xr"] and s["hash"] != prev["hash"]
        page.screenshot(path="screenshots/server_app_zoomed.png")
        b.close()
    print("errors:", errors)
    assert not errors, errors
    print("OK")


if __name__ == "__main__":
    main()
