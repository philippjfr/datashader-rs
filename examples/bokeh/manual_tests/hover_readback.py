"""Cost of reading a WebGPU-resident aggregate back for hover: one cell vs the whole aggregate.

Medians of 30 one-cell reads (Aggregate.readCell) and 5 full reads (Aggregate.read) of the
renderer's kept aggregate, for count and count_cat (4 categories).

scripts/browser-lock.sh scripts/to.sh 600 pixi run -e bokeh python examples/bokeh/manual_tests/hover_readback.py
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

import numpy as np
from bokeh.embed import file_html
from bokeh.resources import INLINE
from playwright.sync_api import sync_playwright

from browser_utils import GPU_ARGS, static_server
from demo import make_figure
from helpers import WAIT_FRAMES_GT, open_page

out = Path(tempfile.mkdtemp())
url, _, srv = static_server(out)
with sync_playwright() as p:
    b = p.chromium.launch(args=GPU_ARGS)
    for n, w, h in [(5 * 10**6, 800, 600), (5 * 10**6, 1600, 1000)]:
        fig, renderer, source = make_figure(n, w, h, backend="webgpu")
        source.data["cat"] = (np.asarray(source.data["x"]) > 0).astype(np.int16) + 2 * (
            np.asarray(source.data["y"]) > 1
        ).astype(np.int16)
        renderer.category = "cat"
        renderer.categories = ["a", "b", "c", "d"]
        (out / "rb.html").write_text(file_html(fig, INLINE, "rb"))
        pg = open_page(b, f"{url}/rb.html")
        pg.set_viewport_size({"width": w + 200, "height": h + 200})
        for agg in ["count", "count_cat"]:
            f0 = pg.evaluate("() => window.__ds().r.stats.frames")
            if agg != "count":
                pg.evaluate("(agg) => { window.__ds().r.model.agg = agg }", agg)
                pg.wait_for_function(WAIT_FRAMES_GT, arg=f0, timeout=30000)
            res = pg.evaluate("""async () => {
              const {r} = window.__ds()
              const a = r.aggregate
              const med = (t) => { t = t.slice().sort((p, q) => p - q); return t[t.length >> 1] }
              const cell = [], full = []
              for (let i = 0; i < 30; i++) {
                const t0 = performance.now()
                await a.readCell((i * 37) % a.width, (i * 53) % a.height)
                cell.push(performance.now() - t0)
              }
              for (let i = 0; i < 5; i++) {
                const copy = new a.constructor({...a, data: undefined})
                const t0 = performance.now()
                await copy.read()
                full.push(performance.now() - t0)
              }
              return {backend: a.backend, size: [a.width, a.height], ncat: a.ncat,
                      cell_ms: med(cell), full_ms: med(full),
                      full_mb: a.width * a.height * Math.max(a.ncat, 1) * 4 / 2 ** 20}
            }""")
            print(n, f"{w}x{h}", agg, json.dumps(res))
        pg.close()
    b.close()
srv.shutdown()
