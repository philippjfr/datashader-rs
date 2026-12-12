"""End-to-end renderer cost inside Bokeh: range change -> new frame drawn, median of 11.

Each case runs without a hover tool and with a DatashaderHoverTool whose cursor rests over the
plot, so every landed frame also reads the hovered cell back.

scripts/browser-lock.sh scripts/to.sh 600 pixi run -e bokeh python examples/bokeh/manual_tests/frametime.py
"""

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent),
    str(HERE.parents[2] / "tests"),
    str(HERE.parents[2] / "python" / "datashader-bokeh" / "tests"),
]

from bokeh.embed import file_html
from bokeh.resources import INLINE
from playwright.sync_api import sync_playwright

from browser_utils import GPU_ARGS, static_server
from datashader_bokeh import DatashaderHoverTool
from demo import make_figure
from helpers import open_page

out = Path(tempfile.mkdtemp())
url, _, srv = static_server(out)
with sync_playwright() as p:
    b = p.chromium.launch(args=GPU_ARGS)
    cases = [(10**6, 800, 600), (10**6, 1600, 1000), (5 * 10**6, 800, 600), (5 * 10**6, 1600, 1000)]
    for (n, w, h), hover in [(c, hover) for c in cases for hover in (False, True)]:
        fig, _, _ = make_figure(n, w, h)
        if hover:
            fig.add_tools(DatashaderHoverTool())
        (out / "ft.html").write_text(file_html(fig, INLINE, "ft"))
        pg = open_page(b, f"{url}/ft.html")
        pg.set_viewport_size({"width": w + 200, "height": h + 200})
        if hover:
            box = pg.locator(".bk-Figure").first.bounding_box()
            pg.mouse.move(box["x"] + w * 0.4, box["y"] + h * 0.6)
            pg.wait_for_timeout(200)
        res = pg.evaluate("""async () => {
          const {view, r} = window.__ds()
          const times = [], ms = []
          const x = view.frame.x_range, y = view.frame.y_range
          for (let i = 0; i < 12; i++) {
            const f0 = r.stats.frames
            const t0 = performance.now()
            const k = 0.05 * (i + 1)
            x.setv({start: -4 + k, end: 4 - k}); y.setv({start: -3 + k, end: 4 - k})
            while (r.stats.frames === f0 || r.busy || r.stats.drawn !== r.stats.frames) {
              await new Promise(res => requestAnimationFrame(() => res()))
            }
            times.push(performance.now() - t0); ms.push(r.stats.last_ms.total)
          }
          const med = (a) => { a = a.slice(1).sort((p, q) => p - q); return a[a.length >> 1] }
          const tv = [...view.tool_views.values()].find(t => t.ttmodels != null && t.stats != null)
          return {pipeline_median_ms: med(ms), painted_median_ms: med(times), stats: r.stats, hover: tv?.stats ?? null}
        }""")
        print(n, f"{w}x{h}", "hover" if hover else "no hover", json.dumps(res))
        pg.close()
    b.close()
srv.shutdown()
