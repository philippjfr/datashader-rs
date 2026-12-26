"""Serve one HTML file from localhost in headless Chromium (WebGPU flags) and screenshot it.

scripts/browser-lock.sh scripts/to.sh 120 pixi run python manual_tests/bokeh/shot.py PAGE.html OUT.png
"""

import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from browser_utils import GPU_ARGS, static_server

page = Path(sys.argv[1]).resolve()
out = sys.argv[2]

url, _, srv = static_server(page.parent)
with sync_playwright() as p:
    b = p.chromium.launch(args=GPU_ARGS)
    pg = b.new_page(viewport={"width": 900, "height": 700})
    logs = []
    pg.on("console", lambda m: logs.append(f"[{m.type}] {m.text}"))
    pg.on("pageerror", lambda e: logs.append(f"[pageerror] {e}"))
    pg.goto(f"{url}/{page.name}")
    time.sleep(3)
    pg.screenshot(path=out)
    print("\n".join(logs) or "no console output")
    b.close()
srv.shutdown()
