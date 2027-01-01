"""Pan and zoom latency of DatashaderLayer with and without tile mode, and server tile costs.

    scripts/check-mem.sh 8 && scripts/browser-lock.sh --exclusive scripts/to.sh 1800 \\
        pixi run python benchmarks/browser/bench_tiles.py --n 1e7 --out bench_tiles_results.json

Points are the synthetic AIS feed of examples/ais/ais.py (ships on North Sea lanes, 2000 reports
per ship). Browser: a Deck of 800x600 CSS pixels at device-pixel ratio 1 over the Rotterdam
approaches at zoom 8, with one DatashaderLayer (count or count_cat by vessel type) on WebGPU or
WASM. A tour of view changes (pans of a third of the view, zooms by one level, and returns to
views seen before) is timed from setProps to the render that shows the whole new view: the
layer's new frame in view mode, every visible tile in tile mode. Each step is run after a
warm-up tour, so the first visit of a view and a return to it are reported separately.

Server: AggregationService on the same points, a 800x600 view aggregate against one 256-pixel
tile, and a grid level's normalization (computed once per level and cached).
"""

import argparse
import json
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "examples" / "ais"))

PAGE = (
    b"<!doctype html><html><head><script type='importmap'>"
    b'{"imports": {"@holoviz/datashader-wasm": "/_wasm/datashader_wasm.js",'
    b' "@deck.gl/core": "/tests/.deck/core.js", "@deck.gl/layers": "/tests/.deck/layers.js",'
    b' "@deck.gl/json": "/tests/.deck/json.js"}}'
    b"</script><style>body{margin:0} #map{position:absolute;left:0;top:0}</style>"
    b"</head><body><div id='map'></div></body></html>"
)

START = {"longitude": 3.6, "latitude": 52.0, "zoom": 8}
# Degrees of longitude a third of the 800-pixel view spans at zoom z.
PAN = lambda z: 800 / 3 / (512 * 2**z) * 360  # noqa: E731

TOUR = [
    ("pan east", {"dlng": 1}),
    ("pan back", {"dlng": 0}),
    ("zoom in", {"dz": 1}),
    ("zoom out", {"dz": 0}),
    ("pan north", {"dlat": 1}),
    ("pan back", {"dlat": 0}),
    ("zoom in", {"dz": 1}),
    ("zoom out", {"dz": 0}),
]

RUN_JS = """async ({backend, agg, tiles, views}) => {
  const raf = () => new Promise((r) => requestAnimationFrame(r));
  const props = {id: 'ds', data: {lng: D.lng, lat: D.lat, type: D.type}, x: 'lng', y: 'lat', backend, agg,
    category: 'type', categories: ['Cargo', 'Tanker', 'Passenger', 'Fishing', 'Service'], tileMode: tiles, tileSize: 256,
    dynspread: false};
  // The first render showing the whole target view: its tiles all drawn, or a new frame covering it.
  let watch = null;
  const complete = (target, frames, list) => {
    const vp = dk.getViewports()[0];
    if (vp == null || Math.abs(vp.longitude - target.longitude) > 1e-6 || Math.abs(vp.latitude - target.latitude) > 1e-6
        || Math.abs(vp.zoom - target.zoom) > 1e-9) return false;
    const layer = T.layerOf(dk);
    if (tiles) {
      const t = layer.state.tiles;
      return t != null && t.list !== list && t.list.length > 0 && t.list.every((x) => t.engine.cached(x));
    }
    return layer.getStats().frames > frames;
  };
  const t0 = performance.now();
  await T.createDeck({viewState: views[0], layers: [new T.DatashaderLayer(props)]});
  dk.setProps({onAfterRender: () => watch?.()});
  const done = tiles ? () => T.settleTiles(dk, {timeout: 120000}) : (n) => T.settle(dk, {n, timeout: 120000});
  await done(1);
  const first = performance.now() - t0;
  const out = [];
  for (const v of views.slice(1)) {
    const frames = T.layerOf(dk).getStats().frames;
    const list = T.layerOf(dk).state.tiles?.list;
    let at = null;
    watch = () => { if (at == null && complete(v, frames, list)) at = performance.now(); };
    const t = performance.now();
    dk.setProps({initialViewState: v});
    const t1 = performance.now();
    while (at == null) {
      if (performance.now() - t1 > 120000) throw new Error(`view ${JSON.stringify(v)} not drawn`);
      await raf();
    }
    watch = null;
    out.push(at - t);
    // Let the layer finish (a frame still in flight would delay the next step).
    if (tiles) await T.settleTiles(dk, {timeout: 120000});
    else await T.settle(dk, {timeout: 120000});
  }
  const s = T.layerOf(dk).getStats();
  dk.finalize();
  return {first, steps: out, tiles: s.tiles ?? null};
}"""


def tour_views():
    views, v = [dict(START)], dict(START)
    for _, step in TOUR:
        if "dlng" in step:
            v = {**v, "longitude": START["longitude"] + step["dlng"] * PAN(v["zoom"])}
        if "dlat" in step:
            v = {**v, "latitude": START["latitude"] + step["dlat"] * PAN(v["zoom"]) * 0.6}
        if "dz" in step:
            v = {**v, "zoom": START["zoom"] + step["dz"]}
        views.append(dict(v))
    return views


def browser_rows(cols, backends, aggs):
    from playwright.sync_api import sync_playwright

    from browser_utils import GPU_ARGS, JsHandler, serve

    lng = cols["lon"].astype(np.float64)
    lat = cols["lat"].astype(np.float64)
    kind = cols["type"].astype(np.uint8)
    views = tour_views()
    # Each run is a fresh layer taking the tour twice: the first pass visits each view for the
    # first time (in tile mode "pan back" and "zoom out" already find their tiles cached), the
    # second returns to views seen before. One discarded run first warms up the JIT.
    rows = []
    data = Path(tempfile.mkdtemp())
    for name, arr in (("lng", lng), ("lat", lat), ("type", kind)):
        arr.tofile(data / f"{name}.bin")

    class Handler(JsHandler):
        def translate_path(self, path):
            if path.startswith("/_data/"):
                return str(data / Path(path.split("?")[0]).name)
            return super().translate_path(path)

    url, srv = serve(Handler)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=GPU_ARGS)
            page = browser.new_page(viewport={"width": 1000, "height": 800})
            page.route("**/deck.html*", lambda r: r.fulfill(body=PAGE, content_type="text/html"))
            page.goto(f"{url}/deck.html")
            page.evaluate(
                "async () => { window.T = await import('/tests/deckgl_page.js'); await import('/src/wasm.js'); }"
            )
            page.evaluate(
                """async () => { window.D = {lng: await T.fetchArray('/_data/lng.bin'), lat: await T.fetchArray('/_data/lat.bin'),
                  type: await T.fetchArray('/_data/type.bin', Uint8Array)} }"""
            )
            for backend in backends:
                for agg in aggs:
                    for tiles in (False, True):
                        page.evaluate(RUN_JS, {"backend": backend, "agg": agg, "tiles": tiles, "views": views})
                        runs = [
                            page.evaluate(
                                RUN_JS, {"backend": backend, "agg": agg, "tiles": tiles, "views": views + views[1:]}
                            )
                            for _ in range(2)
                        ]
                        k = len(TOUR)
                        steps = np.array([r["steps"] for r in runs])
                        first_visit = steps[:, :k]
                        revisit = steps[:, k:]
                        rows.append(
                            {
                                "backend": backend,
                                "agg": agg,
                                "mode": "tiles" if tiles else "view",
                                "first_ms": statistics.median(r["first"] for r in runs),
                                "step_ms": {
                                    f"{i}:{name}": [
                                        float(np.median(first_visit[:, i])),
                                        float(np.median(revisit[:, i])),
                                    ]
                                    for i, (name, _) in enumerate(TOUR)
                                },
                                "tour_first_ms": float(np.median(first_visit.sum(axis=1))),
                                "tour_again_ms": float(np.median(revisit.sum(axis=1))),
                                "tiles": runs[-1]["tiles"],
                            }
                        )
                        print(json.dumps(rows[-1]), flush=True)
            browser.close()
    finally:
        srv.shutdown()
        shutil.rmtree(data, ignore_errors=True)
    return rows


def server_rows(cols):
    import datashader_rs as rs
    from datashader_rs.server import AggregationService

    x, y = rs.lnglat_to_meters(cols["lon"].astype(np.float64), cols["lat"].astype(np.float64))
    svc = AggregationService(x, y)
    cx, cy = rs.lnglat_to_meters(np.array([START["longitude"]]), np.array([START["latitude"]]))
    res = 2 * np.pi * 6378137 / (512 * 2 ** START["zoom"])
    view = {
        "id": 1,
        "x_range": [cx[0] - 400 * res, cx[0] + 400 * res],
        "y_range": [cy[0] - 300 * res, cy[0] + 300 * res],
        "width": 800,
        "height": 600,
        "agg": "count",
        "codecs": ["deflate"],
    }
    z = START["zoom"] + 1
    (tx,), (ty,) = (
        [int((cx[0] + np.pi * 6378137) / (2 * np.pi * 6378137) * 2**z)],
        [int((np.pi * 6378137 - cy[0]) / (2 * np.pi * 6378137) * 2**z)],
    )
    tile = {"tile": [z, tx, ty], "tile_size": 256, "agg": "count", "codecs": ["deflate"]}

    def timed(fn, reps=7):
        out = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            out.append((time.perf_counter() - t0) * 1000)
        return statistics.median(out)

    return {
        "view_800x600_ms": timed(lambda: svc.handle(view)),
        "tile_256_ms": timed(lambda: svc.handle(tile)),
        "normalization_ms": timed(lambda: svc.normalization({"tile_zoom": z, "tile_size": 256}), reps=3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=float, default=1e7)
    ap.add_argument("--backends", default="webgpu,wasm")
    ap.add_argument("--aggs", default="count,count_cat")
    ap.add_argument("--skip-browser", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()
    import ais

    ships = max(1, int(round(args.n / 2000)))
    cols = ais.generate(ships, 2000)
    out = {"n": len(cols["lon"]), "server": server_rows(cols)}
    print(json.dumps(out["server"]), flush=True)
    if not args.skip_browser:
        out["browser"] = browser_rows(cols, args.backends.split(","), args.aggs.split(","))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
