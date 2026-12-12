"""Scripted pan/zoom trace against a ViewportHybrid app: time to first pixel and to the exact frame.

    scripts/browser-lock.sh --exclusive scripts/to.sh 600 pixi run -e bokeh python \
        examples/bokeh/manual_tests/trace_stages.py [rows] [--no-preview]

Serves the NYC taxi drop-offs (first ``rows``, default 1e7, count_cat over a synthetic
5-category column) with ``ViewportHybrid`` (no boxes shipped, so every view is a server frame),
drives a zoom-in/zoom-out/pan sequence in headless Chromium at about 60 wheel steps per second
and prints per request the ms from sending it to the first and to the exact frame drawn, plus
the server's previews, exact aggregates and skipped requests.
"""

import json
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.request
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "python/datashader-bokeh/tests")]
from browser_utils import GPU_ARGS  # noqa: E402
from helpers import HELPER_JS  # noqa: E402

rows = next((a for a in sys.argv[1:] if not a.startswith("--")), "1e7")
preview = "--no-preview" not in sys.argv
APP = textwrap.dedent(
    f"""
    import json, os
    import numpy as np, pandas as pd
    from pathlib import Path
    from bokeh.io import curdoc
    from bokeh.models import Div
    from bokeh.plotting import figure
    from datashader_bokeh import DatashaderRenderer, ViewportHybrid

    n = int(float({rows!r}))
    d = Path.home() / "data" / "nyc_taxi"
    x = np.load(d / "dropoff_x.npy", mmap_mode="r")[:n].astype(np.float32)
    y = np.load(d / "dropoff_y.npy", mmap_mode="r")[:n].astype(np.float32)
    ok = np.isfinite(x) & np.isfinite(y) & (np.abs(x + 8.235e6) < 1e5) & (np.abs(y - 4.975e6) < 1e5)
    x, y = x[ok], y[ok]
    cat = (np.arange(len(x)) * 2654435761 % 5).astype(np.int8)
    fig = figure(width=1200, height=800, x_range=(-8_260_000, -8_210_000), y_range=(4_958_000, 4_992_000),
                 tools="pan,wheel_zoom", active_scroll="wheel_zoom", match_aspect=True)
    r = DatashaderRenderer(x="x", y="y", category="cat", categories=list("wbaho"), agg="count_cat", backend="cpu")
    h = ViewportHybrid(r, {{"x": x, "y": y, "cat": cat}}, client_rows_allowed=False,
                       preview_frames={preview!r}, preview_min_rows=0, background=True)
    if {preview!r}:
        h.service.pyramid("count_cat", "cat")
    stats = Div(name="stats")
    def report():
        stats.text = json.dumps(r.stage_counts)
    curdoc().add_periodic_callback(report, 200)
    fig.renderers.append(r)
    curdoc().add_root(fig)
    curdoc().add_root(stats)
    """
)


def main():
    d = Path(tempfile.mkdtemp()) / "trace_app"
    d.mkdir()
    (d / "main.py").write_text(APP)
    with socket.socket() as s:
        s.bind(("localhost", 0))
        port = s.getsockname()[1]
    url = f"http://localhost:{port}/trace_app"
    log = (d / "bokeh.log").open("w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "bokeh", "serve", str(d), "--port", str(port)], stdout=log, stderr=subprocess.STDOUT
    )
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(url, timeout=5).close()
                break
            except OSError:
                time.sleep(1)
        with sync_playwright() as p:
            b = p.chromium.launch(args=GPU_ARGS)
            pg = b.new_page(viewport={"width": 1300, "height": 900})
            t0 = time.perf_counter()
            pg.goto(url)
            pg.wait_for_function("window.Bokeh && Bokeh.index && Object.keys(Bokeh.index).length > 0", timeout=120000)
            pg.evaluate(HELPER_JS)
            pg.wait_for_function(
                "() => { const d = window.__ds(); return d && d.r.stats.frames > 0 && d.r.has_finished() }",
                timeout=120000,
            )
            print(f"first frame after {time.perf_counter() - t0:.1f} s (page load + server setup)")
            box = pg.locator(".bk-Canvas").first.bounding_box()
            pg.mouse.move(box["x"] + box["width"] * 0.55, box["y"] + box["height"] * 0.45)
            # Zoom in 30 wheel steps, out 30, then drag: 16 ms apart.
            for dy in [-120] * 30 + [120] * 30:
                pg.mouse.wheel(0, dy)
                pg.wait_for_timeout(16)
            pg.mouse.down()
            for i in range(30):
                pg.mouse.move(box["x"] + box["width"] * 0.55 + 8 * i, box["y"] + box["height"] * 0.45 + 3 * i)
                pg.wait_for_timeout(16)
            pg.mouse.up()
            pg.wait_for_function("() => window.__ds().r.has_finished()", timeout=120000)
            pg.wait_for_timeout(700)
            stats = pg.evaluate("() => ({...window.__ds().r.stats})")
            stages = stats["stages"]
            first = [s["first_ms"] for s in stages if s["first_ms"] is not None]
            exact = [s["exact_ms"] for s in stages if s["exact_ms"] is not None]
            unanswered = sum(s["first_ms"] is None for s in stages)
            pct = lambda a, q: f"{np.percentile(a, q):.0f}" if a else "-"  # noqa: E731
            print(
                json.dumps(
                    {
                        "preview": preview,
                        "rows": rows,
                        "requests": stats["requests"],
                        "responses": stats["responses"],
                        "previews_drawn": stats["previews"],
                        "stale": stats["stale"],
                        "never_drawn": unanswered,
                    }
                )
            )
            print(
                f"first pixel ms: median {pct(first, 50)}, p90 {pct(first, 90)}, max {pct(first, 100)} (n={len(first)})"
            )
            print(f"exact ms: median {pct(exact, 50)}, p90 {pct(exact, 90)}, max {pct(exact, 100)} (n={len(exact)})")
            print("server stage counts:", pg.evaluate("() => Bokeh.documents[0].get_model_by_name('stats').text"))
            b.close()
    finally:
        proc.terminate()
        proc.wait(10)
        log.close()


main()
