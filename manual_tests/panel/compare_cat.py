"""Compare full-size demo 'classes' renders: real datashader vs datashader-js (GPU and CPU).

Uses the app's own generator (same seed), a 600x600 canvas and the app's x/y range. Saves
datashader PNGs (transparent, white and black background), datashader-js PNGs for the same
backgrounds, per-pixel RGBA differences after compositing over the same background, and
side-by-side montages in manual_tests/panel/compare_cat/. One browser at a time.
"""

import base64
import http.server
import json
import sys
import threading
from pathlib import Path

import datashader as ds
import datashader.transfer_functions as tf
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "examples" / "panel"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO / "tests"))
from app import CLASSES, make_classes  # noqa: E402
from browser_utils import GPU_ARGS, JsHandler  # noqa: E402
from datashader_panel import SETS1TO3  # noqa: E402

OUT = Path(__file__).resolve().parent / "compare_cat"
HOWS = ["eq_hist", "log", "linear", "cbrt"]
BACKGROUNDS = {"transparent": None, "white": "#ffffff", "black": "#000000"}
W = H = 600
RANGE = (-3.0, 3.0)  # the app's home range for the demo data
NAMES = [name for name, _ in CLASSES]
KEY = {name: SETS1TO3[i] for i, name in enumerate(NAMES)}

JS = """async ({x64, y64, c64, ncat, w, h, hows, bgs, colors, backend}) => {
  // Points arrive as base64 raw bytes; 1e6-element JSON arrays crash the evaluate channel.
  const bytes = (s) => Uint8Array.from(atob(s), (ch) => ch.charCodeAt(0));
  const x = new Float32Array(bytes(x64).buffer), y = new Float32Array(bytes(y64).buffer);
  const c = bytes(c64);
  const cv = new ds.Canvas({width: w, height: h, xRange: [-3, 3], yRange: [-3, 3], backend});
  const pts = await ds.upload(x, y, null, {backend, categories: c, ncat});
  const a = await cv.points(pts, null, {agg: 'count_cat', keepOnGpu: backend === 'webgpu'});
  const out = {};
  for (const how of hows) for (const [name, bg] of Object.entries(bgs)) {
    let img;
    if (backend === 'webgpu') img = await ds.shadeGpuToImageData(a, {how, colorKey: colors, background: bg});
    else img = ds.shade(a, {how, colorKey: colors, background: bg});
    let bin = ''; const d = img.data;
    for (let i = 0; i < d.length; i += 8192) bin += String.fromCharCode.apply(null, d.subarray(i, i + 8192));
    out[how + '|' + name] = btoa(bin);
  }
  if (backend === 'webgpu') a.destroy();
  pts.destroy();
  return out;
}"""


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def over(rgba, bg):
    """Composite straight-alpha RGBA (H, W, 4 uint8) over an opaque background colour."""
    rgba = rgba.astype(float)
    a = rgba[..., 3:4] / 255
    return rgba[..., :3] * a + np.array(bg, float) * (1 - a)


def ds_images(x, y, c):
    df = pd.DataFrame({"x": x, "y": y, "cat": pd.Categorical.from_codes(c, NAMES)})
    agg = ds.Canvas(W, H, x_range=RANGE, y_range=RANGE).points(df, "x", "y", agg=ds.by("cat", ds.count()))
    out = {}
    for how in HOWS:
        img = tf.shade(agg, color_key=KEY, how=how)  # datashader defaults (min_alpha=40)
        for name, bg in BACKGROUNDS.items():
            shown = img if bg is None else tf.set_background(img, bg)
            # Image.data is uint32 RGBA; row 0 is y_min, so flip to screen orientation.
            rgba = shown.values.view(np.uint8).reshape(H, W, 4)[::-1]
            out[(how, name)] = rgba.copy()
    return agg, out


def js_images(page, x, y, c, backend):
    colors = [KEY[n] for n in NAMES]
    res = page.evaluate(
        JS,
        dict(
            x64=b64(x.astype(np.float32)),
            y64=b64(y.astype(np.float32)),
            c64=b64(c),
            ncat=len(NAMES),
            w=W,
            h=H,
            hows=HOWS,
            bgs=BACKGROUNDS,
            colors=colors,
            backend=backend,
        ),
    )
    out = {}
    for key, flat in res.items():
        how, name = key.split("|")
        out[(how, name)] = np.frombuffer(base64.b64decode(flat), np.uint8).reshape(H, W, 4)
    return out


def flatten(rgba, name):
    """Visible colour: composite over white for the transparent case (page is white)."""
    return over(rgba, (255, 255, 255)) if name == "transparent" else rgba[..., :3].astype(float)


def montage(left, right, title_l, title_r, path):
    bgc = (255, 255, 255)
    a = Image.fromarray(np.clip(over(left, bgc), 0, 255).astype(np.uint8))
    b = Image.fromarray(np.clip(over(right, bgc), 0, 255).astype(np.uint8))
    canvas = Image.new("RGB", (W * 2 + 30, H + 30), (230, 230, 230))
    canvas.paste(a, (10, 24))
    canvas.paste(b, (W + 20, 24))
    d = ImageDraw.Draw(canvas)
    d.text((12, 6), title_l, fill=(0, 0, 0))
    d.text((W + 22, 6), title_r, fill=(0, 0, 0))
    canvas.save(path)


def main(n):
    OUT.mkdir(parents=True, exist_ok=True)
    x, y, c, _ = make_classes(n)
    agg, ref = ds_images(x, y, c)
    print(f"n={n}: datashader aggregate", agg.shape, "max total", int(agg.values.sum(-1).max()))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), JsHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    stats = {}
    with sync_playwright() as p:
        b = p.chromium.launch(args=GPU_ARGS)
        page = b.new_page()
        page.on("crash", lambda _: print("PAGE CRASHED"))
        page.on("console", lambda m: print("console:", m.text[:200]))
        page.on("pageerror", lambda e: print("pageerror:", e))
        page.goto(base + "/blank.html")
        page.evaluate(f"async () => {{ window.ds = await import('{base}/src/datashader.js'); }}")
        for backend in ("webgpu", "cpu"):
            got = js_images(page, x, y, c, backend)
            for (how, name), img in got.items():
                r = ref[(how, name)]
                # Compare over the same opaque white page; transparent pixels thus compare as white.
                ra, ga = over(r, (255, 255, 255)), over(img, (255, 255, 255))
                diff = np.abs(ra - ga)
                a_diff = np.abs(r[..., 3].astype(int) - img[..., 3].astype(int))
                rgb_on = r[..., 3] > 0
                raw_rgb = np.abs(r[..., :3].astype(int) - img[..., :3].astype(int))[rgb_on]
                stats[f"{n}|{backend}|{how}|{name}"] = {
                    "max": float(diff.max()),
                    "mean": float(diff.mean()),
                    "p99": float(np.percentile(diff, 99)),
                    "alpha_max": int(a_diff.max()),
                    "raw_rgb_max": int(raw_rgb.max()) if raw_rgb.size else 0,
                }
                if backend == "webgpu" and n == 1_000_000:
                    Image.fromarray(r).save(OUT / f"datashader_{how}_{name}.png")
                    Image.fromarray(img).save(OUT / f"js_{how}_{name}.png")
                    montage(
                        r,
                        img,
                        f"datashader  how={how} bg={name}",
                        f"datashader-js (gpu)  how={how} bg={name}",
                        OUT / f"montage_{how}_{name}.png",
                    )
        b.close()
    srv.shutdown()
    return stats


if __name__ == "__main__":
    allstats = {}
    for n in (1_000_000, 5_000_000):
        allstats.update(main(n))
    (OUT / "stats.json").write_text(json.dumps(allstats, indent=1))
    for k, v in allstats.items():
        print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()})
