"""Server/client parity: the same plot aggregated by the server or in the browser looks the same.

A Bokeh server app draws each parity dataset (tests/fixtures/parity) twice: in client mode on
one browser backend, and in server mode with aggregates from `datashader_rs.AggregationService`
(the Rust core), both offsetting coordinates from the same origin. For every view the
aggregate the renderer drew and the frame's pixels must be identical on the WASM and JS CPU
backends, so switching between modes (progressive start, viewport hybrid, device-loss
fallback) never changes what the user sees. WebGPU keeps the count totals and may move a few
edge cells (WEBGPU_EDGE_CELLS).

Needs `datashader_rs`: an install, or the in-tree build of `pixi run -e rust build` (see
conftest.py). DATASHADER_RS_REQUIRED=1 (set in CI) turns the skip into an error.
"""

import base64
import os
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from test_server_aggregation import STATE_JS, WAIT_SETTLED, open_raw, set_view

from helpers import AS_SUMS_JS, BACKENDS, bokeh_serve, grab_frame

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parents[2]
FIXTURES = REPO / "tests" / "fixtures" / "parity"

sys.path.insert(0, str(FIXTURES))
import parity  # noqa: E402

try:
    import datashader_rs  # noqa: F401
except ImportError:
    if os.environ.get("DATASHADER_RS_REQUIRED") == "1":
        raise
    pytest.skip("datashader_rs is not built (pixi run -e rust build)", allow_module_level=True)

# count_cat_sums: count_cat with the server sending colour sums (server_color_sum_categories=1).
AGGS = ["count", "sum", "mean", "min", "max", "count_cat", "count_cat_sums"]
# WebGPU bins with the same float32 rule, but WGSL leaves the rounding of its arithmetic to the
# GPU, so a point within rounding of a pixel edge may land in the neighbouring cell: counts
# keep their totals and at most this many cells differ. In deep zooms where it reads the
# float32 residuals of the offsets (gpu_precise), it bins and clips at the view bounds more
# finely than the float32 rule, so there only the shape is held (on the edges dataset about
# 2900 cells and the count totals differ). Server frames shade on the backend the page asks
# for, so with WebGPU both modes shade on the GPU. Client count_cat is kept as colour sums and a
# server one as counts, whose pixels are held to WEBGPU_SHADE_LEVELS.
WEBGPU_EDGE_CELLS = 16
WEBGPU_SHADE_LEVELS = 2

# The drawn aggregate's cells as base64 bytes, with its dtype, shape and ranges; count_cat counts
# as colour sums, which is what a client keeps for the mix shading.
AGG_JS = (
    """async () => {
  const {r} = window.__ds()
  const a = r.aggregate
  await a.read()
  const sums = a.agg === 'count_cat' || a.agg === 'color_sum'
  const data = ("""
    + AS_SUMS_JS
    + """)(r, a)
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
  let s = ''
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
  return {b64: btoa(s), type: data.constructor.name, width: a.width, height: a.height, ncat: a.ncat,
          sums, xRange: a.xRange, yRange: a.yRange, backend: a.backend}
}"""
)

# FNV-1a over the frame's pixels as grab_frame reads them, without sending them to Python.
FRAME_HASH_JS = """() => {
  const {view} = window.__ds()
  const fb = view.frame.bbox, dpr = view.canvas_view.pixel_ratio
  const [x, y, w, h] = [fb.left, fb.top, fb.width, fb.height].map(v => Math.round(v*dpr))
  const data = view.canvas_view.primary.ctx.getImageData(x, y, w, h).data
  let hash = 0x811c9dc5
  for (let i = 0; i < data.length; i++) { hash ^= data[i]; hash = Math.imul(hash, 0x01000193) >>> 0 }
  return {hash, xr: [view.frame.x_range.start, view.frame.x_range.end],
          yr: [view.frame.y_range.start, view.frame.y_range.end]}
}"""

APP = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, {fixtures!r})
    import numpy as np
    import pandas as pd
    from bokeh.io import curdoc
    from bokeh.models import ColumnDataSource
    from bokeh.plotting import figure

    import parity
    from datashader_bokeh import DatashaderRenderer
    from datashader_rs.server import AggregationService, data_origin

    args = {{k: v[0].decode() for k, v in curdoc().session_context.request.arguments.items()}}
    name, agg, mode = args["dataset"], args["agg"], args["mode"]
    sums = agg.endswith("_sums")
    agg = agg.removesuffix("_sums")
    data = parity.dataset(name)
    x0, x1, y0, y1 = parity.bounds(name)
    w, h = parity.FRAME
    fig = figure(frame_width=w, frame_height=h, x_range=(x0, x1), y_range=(y0, y1), tools="pan,wheel_zoom")
    kw = dict(x="x", y="y", values="v", category="cat", categories=parity.CATEGORIES, agg=agg, how="linear",
              origin=data_origin(data["x"], data["y"]))
    if mode == "server":
        r = DatashaderRenderer(aggregation="server", data_bounds=(x0, x1, y0, y1), backend=args["backend"],
                               server_color_sum_categories=1 if sums else 8, **kw)
        ncat = len(parity.CATEGORIES)
        codes = np.where(data["cat"] < ncat, data["cat"], -1)
        cat = pd.Categorical.from_codes(codes, categories=parity.CATEGORIES)
        svc = AggregationService(data["x"], data["y"], {{"v": data["v"], "cat": cat}}, origin=kw["origin"])
        r.on_aggregate_request(svc.handle)
    else:
        r = DatashaderRenderer(source=ColumnDataSource(data), backend=args["backend"], **kw)
    fig.renderers.append(r)
    curdoc().add_root(fig)
    """
)


@pytest.fixture(scope="module")
def parity_server(tmp_path_factory):
    d = tmp_path_factory.mktemp("parity_app")
    (d / "main.py").write_text(APP.format(fixtures=str(FIXTURES)))
    with bokeh_serve(d, "?dataset=blobs&agg=count&mode=server&backend=cpu") as server:
        yield server


def drawn(pg):
    a = pg.evaluate(AGG_JS)
    dtype = {"Uint32Array": np.uint32, "Float32Array": np.float32}[a["type"]]
    arr = np.frombuffer(base64.b64decode(a["b64"]), dtype)
    if a["sums"]:
        # Planes of totals and r, g, b sums, as (height, width, 4) like a count_cat cube.
        return arr.reshape(4, a["height"], a["width"]).transpose(1, 2, 0), a
    shape = (a["height"], a["width"]) + ((a["ncat"],) if a["ncat"] else ())
    return arr.reshape(shape), a


def same(a, b):
    """Cell-for-cell equality, NaN equal to NaN and the sign of zero ignored."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind == "f":
        return bool(((a == b) | (np.isnan(a) & np.isnan(b))).all())
    return bool((a == b).all())


def gpu_precise(xr, yr, width, height, origin):
    """Whether datashader.js's WebGPU backend reads the residuals for this view (needsPrecise)."""

    def needs(lo, hi, n, o):
        mag = max(abs(lo - o), abs(hi - o))
        return mag * 2.0**-24 > (hi - lo) / n * 2.0**-12

    return needs(*xr, width, origin[0]) or needs(*yr, height, origin[1])


def near(a, b, agg, cells=WEBGPU_EDGE_CELLS):
    """WebGPU's tolerance: same shape, same count totals, at most `cells` cells apart.

    `cells=None` (a view where WebGPU reads residuals) only checks the shape.
    """
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if cells is None:
        return True
    if agg in ("count", "count_cat", "count_cat_sums") and a.sum(dtype=np.int64) != b.sum(dtype=np.int64):
        return False
    if a.dtype.kind == "f":
        diff = ~(np.isclose(a, b, rtol=1e-6, atol=0) | (np.isnan(a) & np.isnan(b)))
    else:
        diff = a != b
    if a.ndim == 3:
        diff = diff.any(axis=-1)
    return int(diff.sum()) <= cells


def describe(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return f"client {a.dtype}{a.shape} vs server {b.dtype}{b.shape}"
    diff = ~((a == b) | (np.isnan(a) & np.isnan(b))) if a.dtype.kind == "f" else a != b
    idx = np.argwhere(diff)[:3].tolist()
    return f"{int(diff.sum())} cells differ, first at {idx}: client {[a[tuple(i)] for i in idx]}, server {[b[tuple(i)] for i in idx]}"


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("agg", AGGS)
@pytest.mark.parametrize("name", parity.DATASETS)
def test_server_and_client_draw_the_same(browser, parity_server, name, agg, backend):
    url, _ = parity_server
    client = open_raw(browser, f"{url}?dataset={name}&agg={agg}&mode=client&backend={backend}")
    srv = open_raw(browser, f"{url}?dataset={name}&agg={agg}&mode=server&backend={backend}")
    try:
        client.wait_for_function(WAIT_SETTLED, arg=0, timeout=60000)
        srv.wait_for_function(WAIT_SETTLED, arg=0, timeout=60000)
        assert client.evaluate(STATE_JS)["active_backend"] == backend
        origin = client.evaluate(
            "() => { const {r} = window.__ds(); return [r.points.ox, r.points.oy, r.model.origin] }"
        )
        assert origin[:2] == list(origin[2]), origin
        assert srv.evaluate(STATE_JS)["active_backend"] == "server"
        failures = []
        sums_seen = 0
        for i, (xr, yr) in enumerate(parity.views(name)):
            if i:
                set_view(client, xr, yr)
                set_view(srv, xr, yr)
            (a, ma), (b, mb) = drawn(client), drawn(srv)
            if agg == "count_cat_sums":
                assert srv.evaluate("() => window.__ds().r.aggregate.agg") in ("color_sum", "count_cat")
                sums_seen += srv.evaluate("() => window.__ds().r.aggregate.agg") == "color_sum"
            assert ma["xRange"] == mb["xRange"] and ma["yRange"] == mb["yRange"], (i, ma, mb)
            if not same(a, b):
                precise = gpu_precise(xr, yr, a.shape[1], a.shape[0], origin[2])
                cells = None if precise else WEBGPU_EDGE_CELLS
                if backend != "webgpu" or not near(a, b, agg, cells):
                    failures.append(f"view {i}: {describe(a, b)}")
                # Pixels follow the aggregate; with a few cells moved the normalization can shift.
                continue
            fc, fs = client.evaluate(FRAME_HASH_JS), srv.evaluate(FRAME_HASH_JS)
            assert fc["xr"] == fs["xr"] and fc["yr"] == fs["yr"]
            if fc["hash"] != fs["hash"]:
                pc, ps = grab_frame(client)[0], grab_frame(srv)[0]
                levels = np.abs(pc.astype(int) - ps.astype(int)).max(axis=-1)
                allowed = WEBGPU_SHADE_LEVELS if backend == "webgpu" else 0
                if levels.max() > allowed:
                    failures.append(
                        f"view {i}: aggregates equal but {int((levels > 0).sum())} pixels differ, "
                        f"by up to {int(levels.max())} levels"
                    )
        assert not failures, failures
        # Dense views of every category get the counts (see server_color_sum_categories).
        assert agg != "count_cat_sums" or sums_seen > 0
        assert not client.errors, client.errors
        assert not srv.errors, srv.errors
    finally:
        client.close()
        srv.close()
