"""Cost of the companion-glyph approach to hover: an invisible scatter over the same source with
Bokeh's HoverTool, next to the DatashaderRenderer. Measures range change -> painted (median of
5) and the first and a later mouse move -> tooltip shown.

scripts/browser-lock.sh scripts/to.sh 900 pixi run python manual_tests/bokeh/hover_companion.py
"""

import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(REPO / "examples" / "bokeh"),
    str(REPO / "tests"),
    str(REPO / "python" / "datashader-bokeh" / "tests"),
]

from bokeh.embed import file_html
from bokeh.models import HoverTool
from bokeh.resources import INLINE
from playwright.sync_api import sync_playwright

from browser_utils import GPU_ARGS, static_server
from demo import make_figure
from helpers import open_page

TIMED_PAINT = """async () => {
  const {view, r} = window.__ds()
  const times = []
  const x = view.frame.x_range, y = view.frame.y_range
  for (let i = 0; i < 6; i++) {
    const t0 = performance.now()
    const k = 0.05 * (i + 1)
    x.setv({start: -4 + k, end: 4 - k}); y.setv({start: -3 + k, end: 4 - k})
    // Wait until both the datashader frame and Bokeh's own paint of the scatter are done.
    const f0 = r.stats.frames
    while (r.stats.frames === f0 || r.busy || r.stats.drawn !== r.stats.frames) {
      await new Promise(res => requestAnimationFrame(() => res()))
    }
    await new Promise(res => requestAnimationFrame(() => res()))
    times.push(performance.now() - t0)
  }
  const measured = times.slice(1).sort((p, q) => p - q)
  return measured[measured.length >> 1]
}"""

TOOLTIP_SHOWN = """() => [...window.__ds().view.tool_views.values()].some(t => t.ttmodels != null
  && [...t.ttmodels.values()].some(tt => tt.position != null))"""

out = Path(tempfile.mkdtemp())
url, _, srv = static_server(out)
with sync_playwright() as p:
    b = p.chromium.launch(args=GPU_ARGS)
    for n in [10**6, 5 * 10**6]:
        for companion in (False, True):
            fig, renderer, source = make_figure(n, 800, 600, backend="webgpu")
            if companion:
                glyph = fig.scatter("x", "y", source=source, alpha=0, size=4)
                fig.add_tools(HoverTool(renderers=[glyph], tooltips=[("v", "@v")]))
            (out / "c.html").write_text(file_html(fig, INLINE, "c"))
            pg = open_page(b, f"{url}/c.html")
            pg.wait_for_timeout(500)
            painted = pg.evaluate(TIMED_PAINT)
            res = {"n": n, "companion": companion, "range_change_painted_ms": round(painted, 1)}
            if companion:
                box = pg.locator(".bk-Figure").first.bounding_box()
                for label, (fx, fy) in [("first_hover_ms", (0.6, 0.35)), ("later_hover_ms", (0.62, 0.36))]:
                    pg.mouse.move(box["x"] + 30 + 740 * fx, box["y"] + 5 + 570 * fy)
                    t0 = pg.evaluate("() => performance.now()")
                    pg.wait_for_function(TOOLTIP_SHOWN, timeout=120000, polling=10)
                    res[label] = round(pg.evaluate("() => performance.now()") - t0, 1)
                    pg.mouse.move(1, 1)
                    pg.wait_for_timeout(300)
            print(json.dumps(res))
            pg.close()
    b.close()
srv.shutdown()
