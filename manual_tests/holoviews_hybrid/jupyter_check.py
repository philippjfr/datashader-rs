"""Hybrid mode of DatashaderPointPlot in JupyterLab, through Panel's comms.

    scripts/browser-lock.sh ./to.sh 600 pixi run -e bokeh python manual_tests/holoviews_hybrid/jupyter_check.py \
        --jupyter /path/to/venv/bin/jupyter [--rows 200000] [--budget 30000]

Needs a Jupyter whose kernel imports the bokeh environment's packages (a venv made with
``--system-site-packages`` from its Python, with jupyterlab and ipykernel installed), as the
pixi environment has no Jupyter. Starts JupyterLab on a free port, runs a notebook that shows
``pn.pane.HoloViews`` of a Points element above a lowered server_threshold, then in the page:
checks the first frame comes from the kernel, zooms into a view that gets a box of rows and
waits until it is drawn in the browser, zooms to markers, selects a box and reads the
Selection1D index back from the kernel. Prints the kernel's view of it and the largest comm
message the kernel sent (the bytes of its buffers plus its JSON).

``--first-frame`` stops after the first frame of the display cell, printing the time from
running that cell to the frame and the kernel's peak RSS; ``--src`` makes the kernel import
another checkout's ``datashader_bokeh`` (its ``python/datashader-bokeh/src``) for a comparison.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[2]
TESTS = REPO / "python" / "datashader-bokeh" / "tests"
RS_PYTHON = REPO / "crates" / "datashader-py" / "python"
sys.path.insert(0, str(TESTS))

from conftest import GPU_ARGS
from helpers import HELPER_JS

SETUP = """
import json, resource, sys
sys.path[:0] = [{src}{rs!r}, {tests!r}]
import pyviz_comms

SIZES = []

def _recording(send):
    def record(self, data=None, metadata=None, buffers=None):
        SIZES.append(sum(memoryview(b).nbytes for b in buffers or ()) + len(json.dumps(data, default=str)))
        return send(self, data=data, metadata=metadata, buffers=buffers or [])
    return record

for _cls in {{pyviz_comms.Comm, *pyviz_comms.Comm.__subclasses__()}}:
    if "send" in vars(_cls):
        _cls.send = _recording(vars(_cls)["send"])

import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import datashader_bokeh.holoviews as dsh

pn.extension()
hv.extension("bokeh")
dsh.register()
rng = np.random.default_rng(5)
N = {rows}
centers = np.array([(-1.5, -1.0), (1.2, 0.8), (0.0, 1.8)])
# Made in chunks, so that the kernel's peak RSS is the plot's rather than the data's temporaries.
idx = rng.integers(0, 3, N).astype(np.int8)
scale = np.array([0.5, 0.35, 0.25])
x, y = np.empty(N), np.empty(N)
for start in range(0, N, 1 << 20):
    i = idx[start : start + (1 << 20)]
    z = rng.normal(0, 1, (len(i), 2)) * scale[i, None] + centers[i]
    x[start : start + len(i)], y[start : start + len(i)] = z[:, 0], z[:, 1]
df = pd.DataFrame({{"x": x, "y": y, "cat": pd.Categorical.from_codes(idx, ["a", "b", "c"])}}, copy=False)
del x, y, z, idx
el = hv.Points(df, ["x", "y"], ["cat"]).opts(
    color="cat", width=500, height=400, xlim=(-4, 4), ylim=(-3, 4), tools=["box_select"],
    server_threshold=N // 4, datashade_threshold=10_000, points_threshold=300, hybrid_options={hybrid},
)
sel = hv.streams.Selection1D(source=el)
print("READY")
"""

SHOW = """
pane = pn.pane.HoloViews(el)
pane
"""

REPORT = """
plot = next(iter(pane._plots.values()))[0]
r = plot.handles["glyph_renderer"]
print("REPORT" + json.dumps({"mode": plot._shown_mode(), "request": r.aggregate_request, "answered": r.stage_counts,
    "capabilities": r.capabilities is not None, "selected": len(sel.index), "max_index": max(sel.index, default=-1),
    "messages": len(SIZES), "largest": max(SIZES, default=0), "shipped_rows": plot._hybrid.shipped_rows if plot._hybrid else None,
    "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (1 << (20 if sys.platform == "darwin" else 10))}))
"""

STATE = """() => { const d = window.__ds && window.__ds(); if (d == null) return null; const r = d.r
  return {aggregation: r.model.aggregation, active: r.model.active_backend, rows: r.model.source.get_length(),
          region: r.model.resident_region, frames: r.stats.frames, busy: r.busy, points: r.points_mode} }"""


def notebook(rows, budget, src=None):
    hybrid = repr(
        {"budget": budget, "min_margin": 0.5, "max_margin": 0.5} if budget else {}
    )
    cells = [
        SETUP.format(
            src=f"{str(src)!r}, " if src else "",
            rs=str(RS_PYTHON),
            tests=str(TESTS),
            rows=rows,
            hybrid=hybrid,
        ),
        SHOW,
        REPORT,
    ]
    return {
        "cells": [
            {
                "cell_type": "code",
                "metadata": {},
                "source": c.strip(),
                "outputs": [],
                "execution_count": None,
            }
            for c in cells
        ],
        "metadata": {
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
                "language": "python",
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def run_cell(page, i):
    cell = page.locator(".jp-Notebook .jp-Cell").nth(i)
    cell.locator(".jp-InputArea-editor").click()
    page.keyboard.press("Shift+Enter")


def set_view(page, xr, yr):
    page.evaluate(
        """([xr, yr]) => { const {view} = window.__ds()
          view.frame.x_range.setv({start: xr[0], end: xr[1]}); view.frame.y_range.setv({start: yr[0], end: yr[1]}) }""",
        [list(xr), list(yr)],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jupyter", required=True)
    ap.add_argument("--rows", type=int, default=200_000)
    ap.add_argument(
        "--budget",
        type=int,
        default=30_000,
        help="ViewportHybrid budget; 0 for the resolver's",
    )
    ap.add_argument(
        "--src", help="a datashader_bokeh source directory the kernel imports first"
    )
    ap.add_argument(
        "--first-frame",
        action="store_true",
        help="only time the first frame of the display cell and report the kernel's peak RSS",
    )
    args = ap.parse_args()
    if args.rows > 10_000_000:
        sys.exit("at most 1e7 rows on this machine")
    with socket.socket() as s:
        s.bind(("localhost", 0))
        port = s.getsockname()[1]
    work = Path(tempfile.mkdtemp(prefix="hv_hybrid_nb"))
    (work / "check.ipynb").write_text(
        json.dumps(notebook(args.rows, args.budget, args.src))
    )
    env = dict(os.environ, JUPYTER_PATH=str(Path(sys.prefix) / "share" / "jupyter"))
    log = (work / "jupyter.log").open("w")
    proc = subprocess.Popen(
        [
            args.jupyter,
            "lab",
            "--no-browser",
            f"--port={port}",
            "--ServerApp.token=",
            "--ServerApp.password=",
            f"--ServerApp.root_dir={work}",
            "--ServerApp.disable_check_xsrf=True",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        env=env,
    )
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(
                    f"http://localhost:{port}/lab", timeout=2
                ).close()
                break
            except OSError:
                time.sleep(1)
        with sync_playwright() as p:
            browser = p.chromium.launch(args=GPU_ARGS)
            page = browser.new_page(viewport={"width": 1400, "height": 1000})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(f"http://localhost:{port}/lab/tree/check.ipynb")
            page.wait_for_selector(".jp-Notebook .jp-Cell", timeout=60000)
            page.wait_for_function(
                "() => document.querySelector('.jp-Notebook-ExecutionIndicator, .jp-KernelStatus') != null",
                timeout=60000,
            )
            page.wait_for_timeout(3000)
            run_cell(page, 0)
            page.wait_for_function(
                "() => document.body.innerText.includes('READY')", timeout=300000
            )
            t0 = time.perf_counter()
            run_cell(page, 1)
            page.wait_for_function(
                "() => window.Bokeh && Bokeh.index && Object.keys(Bokeh.index).length > 0",
                timeout=300000,
                polling=20,
            )
            page.evaluate(HELPER_JS)
            try:
                page.wait_for_function(
                    "() => { const d = window.__ds(); return d != null && d.r.stats.frames > 0 && !d.r.busy }",
                    timeout=120000,
                    polling=20,
                )
                print("first frame ms:", round((time.perf_counter() - t0) * 1000))
            except PlaywrightTimeout:
                print(
                    "no first frame:",
                    page.evaluate(STATE),
                    page.evaluate("() => window.__ds().r.model.aggregate_request"),
                )
                print(
                    page.evaluate(
                        "() => [...document.querySelectorAll('.jp-OutputArea-output')].map(e => e.innerText).join('\\n')"
                    )[-3000:]
                )
                print("page errors:", errors)
                run_cell(page, 2)
                page.wait_for_function(
                    "() => document.body.innerText.includes('REPORT{')", timeout=60000
                )
                text = page.evaluate("() => document.body.innerText")
                print(text[text.index("REPORT{") :][:2000])
                raise
            if args.first_frame:
                run_cell(page, 2)
                page.wait_for_function(
                    "() => document.body.innerText.includes('REPORT{')", timeout=60000
                )
                text = page.evaluate("() => document.body.innerText")
                print("kernel:", text[text.index("REPORT{") + 6 :].split("\n")[0])
                print("page errors:", errors)
                browser.close()
                return
            first = page.evaluate(STATE)
            print("first frame:", first)
            set_view(page, (1.6, 2.4), (1.2, 1.8))
            try:
                page.wait_for_function(
                    "() => { const r = window.__ds().r; return r.model.resident_region != null && r.model.active_backend != 'server' && !r.busy }",
                    timeout=30000,
                )
                print("box drawn locally:", page.evaluate(STATE))
            except PlaywrightTimeout as e:
                print("no local box:", type(e).__name__, page.evaluate(STATE))
            set_view(page, (1.8, 2.2), (1.3, 1.6))
            page.wait_for_timeout(1500)
            print("markers:", page.evaluate(STATE))
            page.evaluate(
                "() => window.__ds().r.select_geometry({type: 'rect', x0: 1.85, x1: 2.1, y0: 1.35, y1: 1.5}, 'replace')"
            )
            page.wait_for_timeout(2000)
            run_cell(page, 2)
            page.wait_for_function(
                "() => document.body.innerText.includes('REPORT{')", timeout=60000
            )
            text = page.evaluate("() => document.body.innerText")
            report = json.loads(text[text.index("REPORT{") + 6 :].split("\n")[0])
            print("kernel:", report)
            print("page errors:", errors)
            browser.close()
    finally:
        proc.terminate()
        proc.wait(10)
        log.close()


if __name__ == "__main__":
    main()
