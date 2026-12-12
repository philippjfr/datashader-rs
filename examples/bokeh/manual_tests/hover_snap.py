"""Hover snapping on the server example: how often the tooltip appears near sparse points, and
the cost of the window read.

Starts examples/bokeh/server_app (1M points) on a free port, opens it at devicePixelRatio 2 on
WebGPU, finds lone points (non-empty cells with no other non-empty cell within 2 cells) in the
kept aggregate and hovers 1 to 4 CSS pixels away from each, with radius=0 and radius=5. Then
times Aggregate.readCell against Aggregate.readRect of the window the tool reads at radius 5.

scripts/browser-lock.sh --exclusive scripts/to.sh 600 pixi run -e bokeh python examples/bokeh/manual_tests/hover_snap.py
"""

import json
import socket
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "python" / "datashader-bokeh" / "tests")]
from browser_utils import GPU_ARGS  # noqa: E402
from helpers import HELPER_JS, WAIT_FRAME  # noqa: E402

DPR = 2
TOOL = "[...window.__ds().view.tool_views.values()].find(t => t.ttmodels != null && t.stats != null)"

with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
server = subprocess.Popen(
    ["bokeh", "serve", str(ROOT / "examples/bokeh/server_app"), "--port", str(port), "--allow-websocket-origin", "*",
     "--websocket-max-message-size", str(2**30)],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)  # fmt: skip
try:
    with sync_playwright() as p:
        for _ in range(60):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                time.sleep(0.5)
        b = p.chromium.launch(args=GPU_ARGS)
        page = b.new_page(viewport={"width": 1250, "height": 760}, device_scale_factor=DPR)
        page.goto(f"http://127.0.0.1:{port}/server_app")
        page.wait_for_function("window.Bokeh && Bokeh.index && [...Bokeh.index].length > 0", timeout=60000)
        page.evaluate(HELPER_JS)
        page.wait_for_function(WAIT_FRAME, arg=1, timeout=60000)
        page.wait_for_timeout(500)
        info = page.evaluate("""() => {
          const {view, r} = window.__ds()
          const a = r.aggregate
          return {backend: r.model.active_backend, n: r.model.source.get_column('x').length, width: a.width,
                  height: a.height, gpu: a.isGpu, dpr: view.canvas.pixel_ratio}
        }""")
        # Cursor offsets in CSS pixels from lone points, in screen coordinates of the page.
        targets = page.evaluate("""async () => {
          const {view, r} = window.__ds()
          const a = r.aggregate
          const copy = new a.constructor({...a, data: undefined})
          const d = await copy.read()
          const {width: w, height: h} = a
          const lone = []
          for (let row = 3; row < h - 3 && lone.length < 400; row += 1) {
            for (let col = 3; col < w - 3; col++) {
              if (!(d[row*w + col] > 0)) continue
              let alone = true
              for (let dr = -2; dr <= 2 && alone; dr++)
                for (let dc = -2; dc <= 2; dc++)
                  if ((dr || dc) && d[(row + dr)*w + col + dc] > 0) { alone = false; break }
              if (alone) lone.push([col, row])
            }
          }
          const step = Math.max(1, Math.floor(lone.length / 60))
          const fb = view.frame.bbox, dpr = view.canvas.pixel_ratio
          const out = []
          for (let i = 0; i < lone.length && out.length < 60; i += step) {
            const [col, row] = lone[i]
            const off = 1 + (out.length % 4)
            const ang = out.length * 2.4
            out.push({col, row, sx: fb.left + (col + 0.5)/dpr + off*Math.cos(ang), sy: fb.top + (h - row - 0.5)/dpr + off*Math.sin(ang)})
          }
          return out
        }""")
        box = page.locator(".bk-Figure").first.bounding_box()
        results = {}
        for radius in (0, 5):
            page.evaluate(f"() => {{ {TOOL}.model.radius = {radius} }}")
            shown = 0
            read_ms = []
            for t in targets:
                n0 = page.evaluate(f"() => {{ const s = {TOOL}.stats; return s.shown + s.hidden }}")
                page.mouse.move(box["x"] + t["sx"], box["y"] + t["sy"])
                page.wait_for_function(
                    f"(n) => {{ const t = {TOOL}; return t.stats.shown + t.stats.hidden > n && !t.reading }}",
                    arg=n0,
                    timeout=10000,
                )
                st = page.evaluate(
                    f"() => ({{...{TOOL}.stats, visible: [...{TOOL}.ttmodels.values()][0].position != null}})"
                )
                shown += st["visible"]
                read_ms.append(st["last_read_ms"])
                page.mouse.move(1, 1)
            results[radius] = {
                "hovers": len(targets),
                "shown": shown,
                "last_read_ms_median": sorted(read_ms)[len(read_ms) // 2],
            }
        timing = page.evaluate("""async () => {
          const {r} = window.__ds()
          const a = r.aggregate
          const med = (t) => { t = t.slice().sort((p, q) => p - q); return t[t.length >> 1] }
          const rc = 10, cell = [], rect = []
          for (let i = 0; i < 40; i++) {
            const col = (i * 37) % a.width, row = (i * 53) % a.height
            let t0 = performance.now()
            await a.readCell(col, row)
            cell.push(performance.now() - t0)
            t0 = performance.now()
            await a.readRect(col - 2*rc, row - 2*rc, 4*rc + 1, 4*rc + 1)
            rect.push(performance.now() - t0)
          }
          return {readCell_ms: med(cell), readRect_41x41_ms: med(rect)}
        }""")
        print(json.dumps({"info": info, "hover": results, "timing": timing}, indent=1))
        b.close()
finally:
    server.terminate()
    server.wait(10)
