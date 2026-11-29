"""End-to-end renderer cost inside Bokeh: range change -> new frame landed, median of 10."""

import http.server
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, "tests")
sys.path.insert(0, ".")
import conftest
import test_renderer as T
from bokeh.embed import file_html
from bokeh.resources import INLINE
from playwright.sync_api import sync_playwright

from demo import make_figure

srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), conftest._Handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
with sync_playwright() as p:
    b = p.chromium.launch(args=conftest.GPU_ARGS)
    for n, w, h in [(10**6, 800, 600), (10**6, 1600, 1000), (5 * 10**6, 800, 600), (5 * 10**6, 1600, 1000)]:
        fig, _, _ = make_figure(n, w, h)
        Path("manual_tests/_ft.html").write_text(file_html(fig, INLINE, "ft"))
        pg = b.new_page(viewport={"width": w + 200, "height": h + 200}, device_scale_factor=1)
        pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/manual_tests/_ft.html")
        pg.wait_for_function("window.Bokeh && Bokeh.index", timeout=60000)
        pg.evaluate(T.HELPER_JS)
        pg.wait_for_function(T.WAIT_FRAME, arg=1, timeout=60000)
        res = pg.evaluate("""async () => {
          const {view, r} = window.__ds()
          const times = []
          const x = view.frame.x_range, y = view.frame.y_range
          for (let i = 0; i < 12; i++) {
            const f0 = r.stats.frames
            const t0 = performance.now()
            const k = 0.05 * (i + 1)
            x.setv({start: -4 + k, end: 4 - k}); y.setv({start: -3 + k, end: 4 - k})
            while (r.stats.frames === f0 || r.busy) await new Promise(res => setTimeout(res, 0))
            // wait one animation frame so the paint that draws the result is included
            await new Promise(res => requestAnimationFrame(() => res()))
            times.push(performance.now() - t0); (window.__ms ??= []).push(r.stats.last_ms.total)
          }
          times.shift()
          times.sort((a, b) => a - b)
          const ms = window.__ms.slice(1).sort((a, b) => a - b); window.__ms = []
          return {pipeline_median_ms: ms[ms.length >> 1], median: times[times.length >> 1], min: times[0], max: times[times.length - 1], stats: r.stats}
        }""")
        print(n, f"{w}x{h}", json.dumps(res))
        pg.close()
    b.close()
srv.shutdown()
