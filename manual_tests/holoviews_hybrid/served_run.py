"""A HoloViews Points plot in hybrid mode under ``panel serve``, timed in headless Chromium.

    scripts/check-mem.sh 4 && scripts/browser-lock.sh --exclusive ./to.sh 900 \
        pixi run -e bokeh python manual_tests/holoviews_hybrid/served_run.py --rows 10000000 [--budget 2000000]

Three Gaussian clusters with a categorical colour, ``server_threshold`` at half the rows and the
default ViewportHybrid options otherwise (the resolver's budget, previews, background answers).
Times are from the action to the settled frame: the first frame after navigation, a pan of the
whole view (a server aggregate), a zoom that gets a box of rows (until it is drawn in the
browser), a zoom to markers inside the box, and a box selection of the whole view until the
Selection1D stream has the rows. Also prints the rows of the box, the boxes sent and the server
process's peak RSS. ``--budget`` caps the rows sent to the browser at once (on localhost the
resolver's budget may hold every row, and the plot then ends in client mode).
"""

import argparse
import json
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[2]
TESTS = REPO / "python" / "datashader-bokeh" / "tests"
sys.path.insert(0, str(TESTS))

from conftest import GPU_ARGS  # noqa: E402
from helpers import HELPER_JS  # noqa: E402

APP = textwrap.dedent(
    """
    import json, resource, sys, time
    import holoviews as hv
    import numpy as np
    import pandas as pd
    import panel as pn
    from bokeh.models import Div
    import datashader_bokeh.holoviews as dsh

    pn.extension()
    hv.extension("bokeh")
    dsh.register()
    N = {rows}
    rng = np.random.default_rng(5)
    centers = np.array([(-1.5, -1.0), (1.2, 0.8), (0.0, 1.8)])
    idx = rng.integers(0, 3, N)
    pts = centers[idx] + rng.normal(0, 1, (N, 2)) * np.array([0.5, 0.35, 0.25])[idx, None]
    df = pd.DataFrame({{"x": pts[:, 0], "y": pts[:, 1], "cat": pd.Categorical.from_codes(idx, ["a", "b", "c"])}})
    del pts, idx
    el = hv.Points(df, ["x", "y"], ["cat"]).opts(
        color="cat", width=800, height=600, xlim=(-4, 4), ylim=(-3, 4), tools=["box_select"],
        server_threshold=N // 2, hybrid_options={hybrid},
    )
    sel = hv.streams.Selection1D(source=el)
    info = Div(name="info", text="{{}}")

    def report(index):
        info.text = json.dumps({{"n": len(index), "t": time.time()}})

    sel.add_subscriber(report)
    pane = pn.pane.HoloViews(el)

    def stats():
        plot = next(iter(pane._plots.values()))[0]
        h = plot._hybrid
        # Bytes on macOS, KiB on Linux.
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << (30 if sys.platform == "darwin" else 20))
        info.tags = [json.dumps({{"mode": plot._shown_mode(), "shipped_rows": h and h.shipped_rows,
                                 "shipped": h and h.shipped, "max_rows": h and h.max_rows, "box_rows": h and h.box_rows,
                                 "chunks": h and h.chunks, "peak_rss_gb": round(rss, 2)}})]

    btn = pn.widgets.Button(name="stats")
    btn.on_click(lambda e: stats())
    pn.Column(pane, pn.pane.Bokeh(info), btn).servable()
    """
)

SETTLED = """() => { const d = window.__ds && window.__ds(); return d != null && d.r.stats.frames > 0 && !d.r.busy
  && d.r.stats.drawn == d.r.stats.frames && d.r.has_finished() }"""
LOCAL = """() => { const r = window.__ds().r; return r.model.resident_region != null && r.model.active_backend != 'server'
  && !r.busy && r.has_finished() }"""
STATE = """() => { const r = window.__ds().r; return {aggregation: r.model.aggregation, active: r.model.active_backend,
  rows: r.model.source.get_length(), region: r.model.resident_region, points: r.points_mode, stats: {
  requests: r.stats.requests, previews: r.stats.previews, uploads: r.stats.uploads, appends: r.stats.appends}} }"""


def set_view(page, xr, yr):
    page.evaluate(
        """([xr, yr]) => { const {view} = window.__ds()
          view.frame.x_range.setv({start: xr[0], end: xr[1]}); view.frame.y_range.setv({start: yr[0], end: yr[1]}) }""",
        [list(xr), list(yr)],
    )


def timed(page, action, condition, timeout=120_000):
    t0 = time.perf_counter()
    action()
    page.wait_for_timeout(50)
    page.wait_for_function(condition, timeout=timeout)
    return round((time.perf_counter() - t0) * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=10_000_000)
    ap.add_argument(
        "--budget",
        type=int,
        default=0,
        help="ViewportHybrid budget; 0 for the resolver's",
    )
    args = ap.parse_args()
    if args.rows > 10_000_000:
        sys.exit("at most 1e7 rows on this machine")
    with socket.socket() as s:
        s.bind(("localhost", 0))
        port = s.getsockname()[1]
    work = Path(tempfile.mkdtemp(prefix="hv_hybrid_run"))
    app = work / "app.py"
    app.write_text(
        APP.format(
            rows=args.rows, hybrid=repr({"budget": args.budget} if args.budget else {})
        )
    )
    log = (work / "serve.log").open("w")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "panel",
            "serve",
            str(app),
            "--port",
            str(port),
            "--websocket-max-message-size",
            str(1 << 30),
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    results = {"rows": args.rows, "budget": args.budget or None}
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://localhost:{port}/", timeout=2).close()
                break
            except OSError:
                time.sleep(1)
        with sync_playwright() as p:
            browser = p.chromium.launch(args=GPU_ARGS)
            page = browser.new_page(viewport={"width": 1200, "height": 900})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            t0 = time.perf_counter()
            page.goto(f"http://localhost:{port}/app", timeout=300_000)
            page.wait_for_function(
                "() => window.Bokeh && Bokeh.index && Object.keys(Bokeh.index).length > 0",
                timeout=300_000,
            )
            page.evaluate(HELPER_JS)
            page.wait_for_function(SETTLED, timeout=300_000)
            results["first_frame_ms"] = round((time.perf_counter() - t0) * 1000)
            results["first"] = page.evaluate(STATE)
            results["pan_ms"] = timed(
                page, lambda: set_view(page, (-3.8, 4.2), (-3, 4)), SETTLED
            )
            results["box_ms"] = timed(
                page, lambda: set_view(page, (1.6, 2.4), (1.2, 1.8)), LOCAL
            )
            results["box"] = page.evaluate(STATE)
            results["markers_ms"] = timed(
                page,
                lambda: set_view(page, (1.8, 2.2), (1.3, 1.6)),
                "() => window.__ds().r.points_mode",
            )
            set_view(page, (-4, 4), (-3, 4))
            page.wait_for_function(SETTLED, timeout=120_000)
            results["select_ms"] = timed(
                page,
                lambda: page.evaluate(
                    "() => window.__ds().r.select_geometry({type: 'rect', x0: -4, x1: 4, y0: -3, y1: 4}, 'replace')"
                ),
                "() => JSON.parse(Bokeh.documents[0].get_model_by_name('info').text).n > 0",
            )
            results["selected"] = page.evaluate(
                "() => JSON.parse(Bokeh.documents[0].get_model_by_name('info').text).n"
            )
            page.get_by_role("button", name="stats").click()
            page.wait_for_function(
                "() => Bokeh.documents[0].get_model_by_name('info').tags.length > 0",
                timeout=30_000,
            )
            results["server"] = json.loads(
                page.evaluate(
                    "() => Bokeh.documents[0].get_model_by_name('info').tags[0]"
                )
            )
            results["page_errors"] = errors
            browser.close()
    finally:
        proc.terminate()
        proc.wait(10)
        log.close()
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
