"""DatashaderLayer in deck.gl: view-change-to-frame time and the cost of the WebGPU-to-WebGL hop.

    scripts/check-mem.sh 8 && scripts/browser-lock.sh --exclusive scripts/to.sh 1800 \\
        pixi run python benchmarks/browser/bench_deckgl.py --out bench_deckgl_results.json

Needs the deck.gl test bundle (node js/datashader-js/scripts/build-deck-test.mjs) and the built
datashader-wasm package for the 'wasm' rows. Points are Gaussian clusters around New York in
longitude and latitude, generated in the page.

End to end: a Deck of 800x600 CSS pixels at device-pixel ratio 1 and 2 with one DatashaderLayer;
each of FRAMES view changes (alternating pans and zooms) is timed from setProps to the deck.gl
render that first draws the new frame, and split into the layer's aggregate, shade and present
(texture upload) times. Then a few lasso selections (five-vertex polygons, select() in the page)
are timed to the selection and to the first render of the frame that draws it; the first one,
which builds datashader-wasm's index when the WASM backend is loaded, is reported on its own.

GPU hop: one WebGPU aggregate shaded FRAMES times into a deck.gl texture in four ways, each
followed by a one-pixel readPixels of the texture so the GPU copy is included: shadeToCanvas
then texSubImage2D from the WebGPU canvas (what the layer does), the same through
createImageBitmap, shadeGpuToImageData (a readback) then texSubImage2D from the ImageData, and
the CPU path (shade() of a read-back aggregate, then texSubImage2D).
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "js" / "datashader-js" / "tests"))
from playwright.sync_api import sync_playwright  # noqa: E402

from browser_utils import GPU_ARGS, js_static_server  # noqa: E402

PAGE = (
    b"<!doctype html><html><head><script type='importmap'>"
    b'{"imports": {"@holoviz/datashader-wasm": "/_wasm/datashader_wasm.js",'
    b' "@deck.gl/core": "/tests/.deck/core.js", "@deck.gl/layers": "/tests/.deck/layers.js",'
    b' "@deck.gl/json": "/tests/.deck/json.js"}}'
    b"</script><style>body{margin:0} #map{position:absolute;left:0;top:0}</style>"
    b"</head><body><div id='map'></div></body></html>"
)

FRAMES = 15

DATA_JS = """async (n) => {
  const lng = new Float64Array(n), lat = new Float64Array(n);
  let s = 12345;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const c = [[-74.0, 40.70, 0.05, 0.04], [-73.9, 40.75, 0.02, 0.02], [-73.97, 40.78, 0.01, 0.03]];
  for (let i = 0; i < n; i++) {
    const k = c[i % 3];
    const u = Math.sqrt(-2 * Math.log(rnd() + 1e-12)), t = 2 * Math.PI * rnd();
    lng[i] = k[0] + k[2] * u * Math.cos(t); lat[i] = k[1] + k[3] * u * Math.sin(t);
  }
  window.D = {lng, lat};
}"""

E2E_JS = """async ({backend, dpr, frames}) => {
  const med = (a) => a.slice().sort((p, q) => p - q)[a.length >> 1];
  const until = async (cond, wait) => {
    const t = performance.now();
    while (!cond()) {
      if (performance.now() - t > 60000) throw new Error('no frame within 60 s');
      await wait();
    }
  };
  const tick = () => new Promise((r) => setTimeout(r, 1));
  const raf = () => new Promise((r) => requestAnimationFrame(r));
  window.renders = []; window.frameTimes = [];
  const t0 = performance.now();
  const layer = new T.DatashaderLayer({id: 'ds', data: {lng: D.lng, lat: D.lat}, x: 'lng', y: 'lat', backend,
    onFrame: (f) => frameTimes.push({t: performance.now(), ms: f.ms})});
  await new Promise((resolve) => {
    window.dk = new T.Deck({parent: document.getElementById('map'), width: 800, height: 600,
      views: new T.MapView({id: 'map', repeat: false}), initialViewState: {longitude: -73.95, latitude: 40.73, zoom: 10.5},
      layers: [layer], useDevicePixels: dpr, onLoad: resolve, onAfterRender: () => renders.push(performance.now())});
  });
  await T.settle(dk);
  const first = performance.now() - t0;
  const rows = {total: [], aggregate: [], shade: [], present: []};
  for (let f = 0; f < frames; f++) {
    const k = f + 1;
    const view = k % 2 ? {longitude: -73.95 + 0.004 * k, latitude: 40.73, zoom: 10.5}
                       : {longitude: -73.95, latitude: 40.73 + 0.003 * k, zoom: 10.5 + 0.05 * k};
    const n = frameTimes.length;
    const t = performance.now();
    dk.setProps({initialViewState: view});
    await until(() => frameTimes.length > n, tick);
    const ft = frameTimes.at(-1);
    await until(() => renders.some((r) => r >= ft.t), raf);
    const drawn = renders.find((r) => r >= ft.t);
    if (f < 2) continue;
    rows.total.push(drawn - t);
    for (const k of ['aggregate', 'shade', 'present']) rows[k].push(ft.ms[k] ?? 0);
  }
  const sel = {select: [], frame: [], first: null};
  for (let f = 0; f < 5; f++) {
    const d = 0.004 * f;
    const poly = {type: 'polygon', polygon: [[-74.02 + d, 40.68], [-73.9, 40.69 + d], [-73.88, 40.78], [-74.0, 40.77 - d], [-74.01, 40.73]]};
    const n = frameTimes.length;
    const t = performance.now();
    await T.layerOf(dk).select(poly);
    const s = performance.now();
    await until(() => frameTimes.length > n, tick);
    const ft = frameTimes.at(-1);
    await until(() => renders.some((r) => r >= ft.t), raf);
    if (f < 1) {
      sel.first = s - t;
      continue;
    }
    sel.select.push(s - t);
    sel.frame.push(renders.find((r) => r >= ft.t) - t);
  }
  const stats = T.layerOf(dk).getStats();
  dk.finalize();
  return {first_frame_ms: first, view_to_frame_ms: med(rows.total), aggregate_ms: med(rows.aggregate),
          shade_ms: med(rows.shade), present_ms: med(rows.present), first_select_ms: sel.first,
          select_ms: med(sel.select), select_to_frame_ms: med(sel.frame), size: stats.size, backend: stats.backend};
}"""

HOP_JS = """async ({frames}) => {
  const med = (a) => a.slice().sort((p, q) => p - q)[a.length >> 1];
  await new Promise((resolve) => {
    window.dk = new T.Deck({parent: document.getElementById('map'), width: 64, height: 64,
      initialViewState: {longitude: 0, latitude: 0, zoom: 1}, layers: [], onLoad: resolve});
  });
  const device = dk.device, gl = device.gl;
  const {x, y} = T.layerModule.projectLngLat(D.lng, D.lat);
  const pts = await T.ds.upload(x, y, null, {backend: 'webgpu'});
  const opts = {cmap: 'fire', spread: {mode: 'dynspread', threshold: 0.5, maxPx: 3}};
  const out = [];
  for (const [w, h] of [[800, 600], [1600, 1200]]) {
    const cvs = new T.ds.Canvas({width: w, height: h, xRange: [Math.min(...x.subarray(0, 1000)), Math.max(...x.subarray(0, 1000))],
                                 yRange: [Math.min(...y.subarray(0, 1000)), Math.max(...y.subarray(0, 1000))], backend: 'webgpu'});
    const agg = await cvs.points(pts, null, {keepOnGpu: true});
    const cpuAgg = new T.ds.Aggregate({...agg, gpu: null, data: await agg.read()});
    const canvas = document.createElement('canvas');
    const tex = device.createTexture({width: w, height: h, format: 'rgba8unorm', mipLevels: 1, usage: 6});
    // Reading a pixel of the texture waits for the copy into it (and the shade it reads from).
    const fb = gl.createFramebuffer();
    const px = new Uint8Array(4);
    const sync = () => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex.handle, 0);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    };
    const run = async (fn) => {
      const shade = [], hop = [];
      for (let f = -2; f < frames; f++) {
        const t0 = performance.now();
        const image = await fn.shade();
        const t1 = performance.now();
        tex.copyExternalImage({image, width: w, height: h});
        sync();
        const t2 = performance.now();
        fn.done?.(image);
        if (f >= 0) { shade.push(t1 - t0); hop.push(t2 - t1); }
      }
      return {shade_ms: med(shade), hop_ms: med(hop), total_ms: med(shade) + med(hop)};
    };
    const row = {w, h};
    row.webgpu_canvas = await run({shade: async () => { await T.ds.shadeToCanvas(agg, canvas, opts); return canvas; }});
    row.image_bitmap = await run({shade: async () => { await T.ds.shadeToCanvas(agg, canvas, opts); return createImageBitmap(canvas); },
                                  done: (b) => b.close()});
    row.readback = await run({shade: () => T.ds.shadeGpuToImageData(agg, opts)});
    row.cpu_shade = await run({shade: async () => T.ds.shade(cpuAgg, opts)});
    agg.destroy(); tex.destroy(); gl.deleteFramebuffer(fb);
    out.push(row);
  }
  pts.destroy();
  dk.finalize();
  return out;
}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=float, nargs="+", default=[1e6, 1e7])
    ap.add_argument("--backends", nargs="+", default=["webgpu", "wasm"])
    ap.add_argument("--dprs", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--frames", type=int, default=FRAMES)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    url, srv = js_static_server()
    results = {"e2e": [], "hop": []}
    with sync_playwright() as p:
        browser = p.chromium.launch(args=GPU_ARGS)
        for n in [int(v) for v in args.points]:
            page = browser.new_page(viewport={"width": 1000, "height": 800})
            page.route("**/deck.html*", lambda r: r.fulfill(body=PAGE, content_type="text/html"))
            page.goto(f"{url}/deck.html")
            page.evaluate("async () => { window.T = await import('/tests/deckgl_page.js'); }")
            if "wasm" in args.backends:
                page.evaluate("async () => { await import('/src/wasm.js'); }")
            page.evaluate(DATA_JS, n)
            for backend in args.backends:
                for dpr in args.dprs:
                    row = {
                        "points": n,
                        "requested": backend,
                        "dpr": dpr,
                        **page.evaluate(E2E_JS, {"backend": backend, "dpr": dpr, "frames": args.frames}),
                    }
                    print(json.dumps(row), flush=True)
                    results["e2e"].append(row)
            if "webgpu" in args.backends:
                for row in page.evaluate(HOP_JS, {"frames": args.frames}):
                    row = {"points": n, **row}
                    print(json.dumps(row), flush=True)
                    results["hop"].append(row)
            page.close()
        browser.close()
    srv.shutdown()
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
