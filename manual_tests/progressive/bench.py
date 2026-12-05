"""Time to first frame of a Bokeh server plot: client mode against a progressive start.

    scripts/browser-lock.sh --exclusive ./to.sh 1800 pixi run -e bokeh python manual_tests/progressive/bench.py \
        --rows 1000000 5000000 --backends webgpu wasm cpu --mbits 100

Times are from navigation start. The network is throttled through the DevTools protocol as in the
load target of benchmarks/targets.py.

Client mode sends every point with the document and draws once they are uploaded. A progressive
start draws the server's aggregate first and switches to the browser once the points have
streamed in. Both send float32 coordinates. The server aggregates with datashader_rs when it is
importable, otherwise with the numpy stand-in from the datashader-bokeh tests.
"""

import argparse
import importlib.util
import json
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[2]
TESTS = REPO / "python" / "datashader-bokeh" / "tests"

APP = textwrap.dedent(
    """
    import hashlib, sys
    sys.path.insert(0, {tests!r})
    import numpy as np
    from bokeh.io import curdoc
    from bokeh.models import ColumnDataSource
    from bokeh.plotting import figure
    from datashader_bokeh import DatashaderRenderer, ProgressiveStart

    args = {{k: v[0].decode() for k, v in curdoc().session_context.request.arguments.items()}}
    n, mode, backend = int(args["rows"]), args["mode"], args["backend"]
    rng = np.random.default_rng(7)
    centers = np.array([(-1.5, -1.0), (1.2, 0.8), (0.0, 1.8)])
    idx = rng.integers(0, 3, n)
    pts = centers[idx] + rng.normal(0, 1, (n, 2)) * np.array([0.5, 0.35, 0.25])[idx, None]
    data = {{"x": pts[:, 0].astype(np.float32), "y": pts[:, 1].astype(np.float32)}}
    digest = hashlib.sha256(data["x"].tobytes() + data["y"].tobytes()).hexdigest()[:16]
    print(f"rows={{n}} sha256={{digest}}", flush=True)

    fig = figure(width=800, height=600, x_range=(-4, 4), y_range=(-3, 4))
    if mode == "client":
        r = DatashaderRenderer(source=ColumnDataSource(data), x="x", y="y", backend=backend)
    else:
        r = DatashaderRenderer(x="x", y="y", backend=backend)
        try:
            from datashader_rs.server import AggregationService
            svc = AggregationService(data["x"], data["y"])
            aggregate = lambda cols, request: svc.handle(request)
            print("server: datashader_rs", flush=True)
        except ImportError:
            import server_stub
            aggregate = server_stub.aggregate
            print("server: numpy stand-in", flush=True)
        p = ProgressiveStart(r, data, aggregate=aggregate)
        r.on_change(
            "capabilities",
            lambda attr, old, new: print(f"decision: {{p.decision.mode}} ({{p.decision.detail}})", flush=True),
        )
    fig.renderers.append(r)
    curdoc().add_root(fig)
    """
)

FIRST = """() => { const d = window.__ds && window.__ds()
  return d != null && d.r.stats.frames > 0 && d.r.stats.drawn == d.r.stats.frames ? performance.now() : null }"""
CLIENT = """() => { const d = window.__ds()
  return d.r.model.aggregation == "client" && d.r.stats.uploads > 0 && d.r.stats.frames > 0 && !d.r.busy
    && d.r.stats.drawn == d.r.stats.frames ? performance.now() : null }"""


def free_port():
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[1_000_000])
    ap.add_argument("--backends", nargs="+", default=["webgpu", "wasm", "cpu"])
    ap.add_argument("--repeat", type=int, default=3)
    # The load target of benchmarks/targets.py: 100 Mbit/s each way, 20 ms latency. 0 is unthrottled.
    ap.add_argument("--mbits", type=float, default=100)
    ap.add_argument("--latency-ms", type=float, default=20)
    ap.add_argument(
        "--wait-s",
        type=float,
        default=120,
        help="Longest wait for the switch to the client.",
    )
    opts = ap.parse_args()

    spec = importlib.util.spec_from_file_location(
        "js_conftest", REPO / "js" / "datashader-js" / "tests" / "conftest.py"
    )
    js = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(js)
    sys.path.insert(0, str(TESTS))
    from helpers import HELPER_JS

    d = Path(tempfile.mkdtemp(prefix="progressive_bench_")) / "app"
    d.mkdir()
    (d / "main.py").write_text(APP.format(tests=str(TESTS)))
    port = free_port()
    log = d.parent / "bokeh.log"
    proc = subprocess.Popen(
        [sys.executable, "-m", "bokeh", "serve", str(d), "--port", str(port)],
        stdout=log.open("w"),
        stderr=subprocess.STDOUT,
    )
    url = f"http://localhost:{port}/app"
    results = []
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(
                    f"{url}?rows=10&mode=client&backend=cpu", timeout=5
                ).close()
                break
            except OSError:
                time.sleep(1)
        with sync_playwright() as p:
            browser = p.chromium.launch(args=js.GPU_ARGS)
            for rows in opts.rows:
                for backend in opts.backends:
                    for mode in ("client", "progressive"):
                        for rep in range(opts.repeat):
                            pg = browser.new_page(
                                viewport={"width": 1000, "height": 800}
                            )
                            if opts.mbits:
                                cdp = pg.context.new_cdp_session(pg)
                                cdp.send("Network.enable")
                                rate = opts.mbits * 1e6 / 8
                                cdp.send(
                                    "Network.emulateNetworkConditions",
                                    {
                                        "offline": False,
                                        "latency": opts.latency_ms,
                                        "downloadThroughput": rate,
                                        "uploadThroughput": rate,
                                    },
                                )
                            pg.goto(f"{url}?rows={rows}&mode={mode}&backend={backend}")
                            pg.wait_for_function(
                                "window.Bokeh && Bokeh.index", timeout=300_000
                            )
                            pg.evaluate(HELPER_JS)
                            first = pg.wait_for_function(
                                FIRST, timeout=300_000, polling=5
                            ).json_value()
                            try:
                                done = round(
                                    pg.wait_for_function(
                                        CLIENT, timeout=opts.wait_s * 1000, polling=5
                                    ).json_value()
                                )
                            except PlaywrightTimeout:
                                # The resolver kept the plot on the server (see "decision:").
                                done = None
                            active = pg.evaluate(
                                "() => window.__ds().r.model.active_backend"
                            )
                            row = {
                                "rows": rows,
                                "backend": backend,
                                "active": active,
                                "mode": mode,
                                "rep": rep,
                                "mbits": opts.mbits,
                                "first_frame_ms": round(first),
                                "client_ms": done,
                            }
                            print(json.dumps(row), flush=True)
                            results.append(row)
                            pg.close()
            browser.close()
    finally:
        proc.terminate()
        proc.wait(10)
    print(log.read_text())


if __name__ == "__main__":
    main()
