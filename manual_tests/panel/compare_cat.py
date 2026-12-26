"""Compare full-size demo 'classes' renders: real datashader vs datashader-js (GPU and CPU).

Uses the app's own generator (same seed), a 600x600 canvas and the app's x/y range. Saves
datashader PNGs (transparent, white and black background), datashader-js PNGs for the same
backgrounds, per-pixel RGBA differences after compositing over the same background, and
side-by-side montages in manual_tests/panel/compare_cat/. One browser at a time.
"""

import base64
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "examples" / "panel"
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(REPO / "tests")]
from app import make_classes
from browser_utils import GPU_ARGS, js_static_server
from test_demo_render import BGS as BACKGROUNDS
from test_demo_render import HOWS, JS, KEY, NAMES, W, b64, ds_images, over_white

OUT = Path(__file__).resolve().parent / "compare_cat"
H = W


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


def montage(left, right, title_l, title_r, path):
    a = Image.fromarray(np.clip(over_white(left), 0, 255).astype(np.uint8))
    b = Image.fromarray(np.clip(over_white(right), 0, 255).astype(np.uint8))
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
    base, srv = js_static_server()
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
                ra, ga = over_white(r), over_white(img)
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
