"""Full-size render of the demo 'classes' data against real datashader.

Earlier categorical tests used tiny hand-built aggregates; this one renders 1e6 points at
600x600 through the same generator and colour key the app uses and compares the composited
images with tf.shade / tf.set_background.
"""

import base64

import datashader as ds
import datashader.transfer_functions as tf
import numpy as np
import pandas as pd
import pytest

from app import CLASSES, make_classes
from datashader_panel import SETS1TO3

N, W = 1_000_000, 600
NAMES = [name for name, _ in CLASSES]
KEY = {name: SETS1TO3[i] for i, name in enumerate(NAMES)}
HOWS = ["eq_hist", "log", "linear", "cbrt"]
BGS = {"transparent": None, "white": "#ffffff", "black": "#000000"}

JS = """async ({x64, y64, c64, ncat, w, h, hows, bgs, colors, backend}) => {
  const bytes = (s) => Uint8Array.from(atob(s), (ch) => ch.charCodeAt(0));
  const x = new Float32Array(bytes(x64).buffer), y = new Float32Array(bytes(y64).buffer);
  const pts = await ds.upload(x, y, null, {backend, categories: bytes(c64), ncat});
  const cv = new ds.Canvas({width: w, height: h, xRange: [-3, 3], yRange: [-3, 3], backend});
  const a = await cv.points(pts, null, {agg: 'count_cat', keepOnGpu: backend === 'webgpu'});
  const out = {};
  for (const how of hows) for (const [name, bg] of Object.entries(bgs)) {
    const o = {how, colorKey: colors, background: bg};
    const img = backend === 'webgpu' ? await ds.shadeGpuToImageData(a, o) : ds.shade(a, o);
    let s = ''; const d = img.data;
    for (let i = 0; i < d.length; i += 8192) s += String.fromCharCode.apply(null, d.subarray(i, i + 8192));
    out[how + '|' + name] = btoa(s);
  }
  if (backend === 'webgpu') a.destroy();
  pts.destroy();
  return out;
}"""


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def over_white(rgba):
    a = rgba[..., 3:4].astype(float) / 255
    return rgba[..., :3] * a + 255 * (1 - a)


def ds_images(x, y, c):
    df = pd.DataFrame({"x": x, "y": y, "cat": pd.Categorical.from_codes(c, NAMES)})
    agg = ds.Canvas(W, W, x_range=(-3, 3), y_range=(-3, 3)).points(df, "x", "y", agg=ds.by("cat", ds.count()))
    ref = {}
    for how in HOWS:
        img = tf.shade(agg, color_key=KEY, how=how)
        for name, bg in BGS.items():
            shown = img if bg is None else tf.set_background(img, bg)
            ref[(how, name)] = shown.values.view(np.uint8).reshape(W, W, 4)[::-1].copy()
    return agg, ref


@pytest.fixture(scope="module")
def demo_data():
    x, y, c, _ = make_classes(N)
    _, ref = ds_images(x, y, c)
    return x, y, c, ref


@pytest.mark.parametrize("backend", ["cpu", pytest.param("webgpu", marks=pytest.mark.gpu)])
def test_demo_classes_match_datashader(ds_page, webgpu_available, demo_data, backend):
    """Composited full-size renders match datashader for every how and background.

    A handful of cells (about 56 of 360000) differ by one count because of float32 pixel-edge
    moves; with eq_hist or log a one-count change in a sparse cell can shift that pixel's
    alpha a lot, so the tolerance is on the 99th percentile and the mean, with the maximum
    bounded by the effect of one moved point (about 30 levels at 1e6 points).
    """
    if backend == "webgpu" and not webgpu_available:
        pytest.skip("no WebGPU adapter")
    x, y, c, ref = demo_data
    res = ds_page.evaluate(
        JS,
        dict(
            x64=b64(x.astype(np.float32)),
            y64=b64(y.astype(np.float32)),
            c64=b64(c),
            ncat=len(NAMES),
            w=W,
            h=W,
            hows=HOWS,
            bgs=BGS,
            colors=[KEY[n] for n in NAMES],
            backend=backend,
        ),
    )
    for key, flat in res.items():
        how, name = key.split("|")
        got = np.frombuffer(base64.b64decode(flat), np.uint8).reshape(W, W, 4)
        r = ref[(how, name)]
        if name != "transparent":
            # With a background both images are opaque; compare the colours directly.
            assert (got[..., 3] == 255).all() and (r[..., 3] == 255).all(), (how, name)
        diff = np.abs(over_white(r) - over_white(got))
        assert diff.mean() < 0.5, (how, name, diff.mean())
        assert np.percentile(diff, 99) <= 2, (how, name, np.percentile(diff, 99))
        assert diff.max() <= 40, (how, name, diff.max())
