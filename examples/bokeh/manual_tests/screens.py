"""Initial and zoomed screenshots of the demo at dpr 2 (one server, one browser).

scripts/browser-lock.sh scripts/to.sh 300 pixi run -e bokeh python examples/bokeh/manual_tests/screens.py OUTDIR
"""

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
from demo import make_figure
from helpers import FRAME_JS, open_page

shots = Path(sys.argv[1] if len(sys.argv) > 1 else "screenshots")
shots.mkdir(exist_ok=True)
pages = Path(tempfile.mkdtemp())
fig, _, _ = make_figure()
(pages / "demo.html").write_text(file_html(fig, INLINE, "demo"))
url, _, srv = static_server(pages)
with sync_playwright() as p:
    b = p.chromium.launch(args=GPU_ARGS)
    pg = open_page(b, f"{url}/demo.html", dpr=2)
    pg.wait_for_timeout(500)
    pg.screenshot(path=str(shots / "demo_initial.png"))
    geo = pg.evaluate(FRAME_JS)
    box = pg.locator("canvas").first.bounding_box()
    # Zoom on the top blob at about (0, 1.8).
    sx = box["x"] + geo["left"] + geo["width"] * (0 - geo["xr"][0]) / (geo["xr"][1] - geo["xr"][0])
    sy = box["y"] + geo["top"] + geo["height"] * (geo["yr"][1] - 1.8) / (geo["yr"][1] - geo["yr"][0])
    pg.mouse.move(sx, sy)
    for _ in range(4):
        pg.mouse.wheel(0, -300)
        pg.wait_for_timeout(120)
    pg.wait_for_timeout(1000)
    pg.wait_for_function("() => { const d = window.__ds(); return !d.r.busy }")
    pg.screenshot(path=str(shots / "demo_zoomed.png"))
    print(pg.evaluate(FRAME_JS), "dpr 2 errors:", pg.errors)
    b.close()
srv.shutdown()
