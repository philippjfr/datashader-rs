"""Screenshots of the 2010 census (306.7M people) in a server-mode DatashaderRenderer with each
count_cat shading, at a few cities.

Two steps, as datashader_rs and playwright live in different pixi environments:

    pixi run -e rust python examples/bokeh/manual_tests/census_shading.py frames OUT
    scripts/browser-lock.sh scripts/to.sh 600 pixi run -e bokeh \\
        python examples/bokeh/manual_tests/census_shading.py shoot OUT

``frames`` aggregates every city by race from ``CENSUS_DATA`` (default ~/data/census/npy, the
x.npy, y.npy, race.npy and race_names.txt that examples/bokeh/census_hybrid/prepare.py writes)
and saves the wire-format frames the server would send. ``shoot`` draws each frame in a
server-mode renderer (the browser decodes and shades it, on WebGPU when there is one) and saves
OUT/<city>_<shading>.png.
"""

import base64
import json
import math
import os
import sys
import time
from pathlib import Path

CITIES = {
    "new_york": (-74.10, -73.75, 40.57, 40.92),
    "chicago": (-87.95, -87.52, 41.64, 42.03),
    "los_angeles": (-118.55, -117.95, 33.85, 34.25),
    "houston": (-95.65, -95.10, 29.55, 30.00),
    "usa": (-125.0, -66.0, 24.0, 50.0),
}
KEY = {"w": "aqua", "b": "lime", "a": "red", "h": "fuchsia", "o": "yellow"}
SHADINGS = [("mix", {}), ("predominance", {}), ("entropy", {"cmap": "bmy"})]
WIDTH = 900


def merc(lon, lat):
    return lon * 20037508.34 / 180, math.log(math.tan((90 + lat) * math.pi / 360)) * 6378137.0


def frames(out):
    import datashader_rs as ds
    import numpy as np

    src = Path(os.environ.get("CENSUS_DATA", Path.home() / "data" / "census" / "npy"))
    names = (src / "race_names.txt").read_text().split()
    x = np.load(src / "x.npy")
    y = np.load(src / "y.npy")
    codes = np.load(src / "race.npy").astype(np.int32)
    meta = {"names": names}
    for city, (lo0, lo1, la0, la1) in CITIES.items():
        (x0, y0), (x1, y1) = merc(lo0, la0), merc(lo1, la1)
        h = round(WIDTH * (y1 - y0) / (x1 - x0))
        t = time.perf_counter()
        counts = ds.points_count_cat(x, y, codes, len(names), (x0, x1), (y0, y1), WIDTH, h, parallel=True)
        ms = (time.perf_counter() - t) * 1e3
        buf = ds.encode_aggregate(counts, "count_cat", (x0, x1), (y0, y1), id=0)
        (out / f"{city}.dsag").write_bytes(buf)
        meta[city] = {"x_range": [x0, x1], "y_range": [y0, y1], "width": WIDTH, "height": h}
        print(f"{city}: {WIDTH}x{h}, {int(counts.sum()):,} people, count_cat in {ms:.0f} ms", flush=True)
    (out / "frames.json").write_text(json.dumps(meta))


def shoot(out):
    repo = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(repo / "tests"), str(repo / "python" / "datashader-bokeh" / "tests")]
    from bokeh.embed import file_html
    from bokeh.plotting import figure
    from bokeh.resources import INLINE
    from playwright.sync_api import sync_playwright

    from browser_utils import GPU_ARGS
    from datashader_bokeh import DatashaderRenderer
    from helpers import HELPER_JS

    meta = json.loads((out / "frames.json").read_text())
    names = meta.pop("names")
    import http.server
    import threading

    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(out), **k)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with sync_playwright() as p:
        browser = p.chromium.launch(args=GPU_ARGS)
        for city, m in meta.items():
            for shading, kw in SHADINGS:
                fig = figure(
                    width=m["width"],
                    height=m["height"],
                    x_range=m["x_range"],
                    y_range=m["y_range"],
                    min_border=0,
                    toolbar_location=None,
                    background_fill_color="black",
                )
                fig.axis.visible = fig.grid.visible = False
                fig.renderers.append(
                    DatashaderRenderer(
                        aggregation="server",
                        x="x",
                        y="y",
                        agg="count_cat",
                        category="race",
                        categories=names,
                        color_key=[KEY[n] for n in names],
                        shading=shading,
                        data_bounds=(*m["x_range"], *m["y_range"]),
                        **kw,
                    )
                )
                page = f"{city}_{shading}.html"
                (out / page).write_text(file_html(fig, INLINE, city))
                pg = browser.new_page(viewport={"width": m["width"] + 40, "height": m["height"] + 40})
                errors = []
                pg.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
                pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/{page}")
                pg.wait_for_function("window.Bokeh && Object.keys(Bokeh.index).length > 0", timeout=30000)
                pg.evaluate(HELPER_JS)
                pg.wait_for_function("() => window.__ds()?.r.model.aggregate_request != null", timeout=30000)
                req = pg.evaluate("() => window.__ds().r.model.aggregate_request")
                b64 = base64.b64encode((out / f"{city}.dsag").read_bytes()).decode()
                pg.evaluate(
                    """([b64, id]) => {
                      const bin = atob(b64), buf = new Uint8Array(bin.length)
                      for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i)
                      new DataView(buf.buffer).setBigUint64(24, BigInt(id), true)
                      window.__ds().r.model.aggregate_response = buf.buffer
                    }""",
                    [b64, req["id"]],
                )
                pg.wait_for_function("() => window.__ds().r.stats.frames > 0 && !window.__ds().r.busy", timeout=60000)
                pg.wait_for_timeout(300)
                pg.locator(".bk-Canvas").first.screenshot(path=str(out / f"{city}_{shading}.png"))
                backend = pg.evaluate("() => window.__ds().r.gpu ? 'webgpu' : 'cpu'")
                print(f"{city} {shading}: drawn ({backend})", errors or "", flush=True)
                pg.close()
        browser.close()
    srv.shutdown()


if __name__ == "__main__":
    step, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    {"frames": frames, "shoot": shoot}[step](out)
