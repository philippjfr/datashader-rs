"""Server/client parity: the same plot aggregated by the server or in the browser looks the same.

A Bokeh server app draws each parity dataset (tests/fixtures/parity) twice: in client mode on
one browser backend, and in server mode with aggregates from `datashader_rs.AggregationService`
(the Rust core), both offsetting coordinates from the same origin. For every view the
aggregate the renderer drew and the frame's pixels must be identical on the WASM and JS CPU
backends, so switching between modes (progressive start, viewport hybrid, device-loss
fallback) never changes what the user sees. WebGPU keeps the count totals and may move a few
edge cells (WEBGPU_EDGE_CELLS).

Needs `datashader_rs`; it is imported from an install or from crates/datashader-py/python
after `pixi run -e rust build`. DATASHADER_RS_REQUIRED=1 (set in CI) turns the skip into an error.
"""

import base64
import os
import socket
import subprocess
import sys
import textwrap
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from test_server_aggregation import STATE_JS, WAIT_SETTLED, open_raw, set_view

from helpers import BACKENDS, grab_frame

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parents[2]
FIXTURES = REPO / "tests" / "fixtures" / "parity"
RS_PYTHON = REPO / "crates" / "datashader-py" / "python"

sys.path.insert(0, str(FIXTURES))
import parity  # noqa: E402

try:
    import datashader_rs  # noqa: F401
except ImportError:
    sys.path.insert(0, str(RS_PYTHON))
    try:
        import datashader_rs  # noqa: F401
    except ImportError:
        if os.environ.get("DATASHADER_RS_REQUIRED") == "1":
            raise
        pytest.skip("datashader_rs is not built (pixi run -e rust build)", allow_module_level=True)

AGGS = ["count", "sum", "mean", "min", "max", "count_cat"]
# WebGPU bins with the same float32 rule, but WGSL leaves the rounding of its arithmetic to the
# GPU and deep zooms read float32 residuals, so a point within rounding of a pixel edge may
# land in the neighbouring cell. Counts keep their totals and at most this many cells differ.
WEBGPU_EDGE_CELLS = 16

# The drawn aggregate's cells as base64 bytes, with its dtype, shape and ranges.
AGG_JS = """async () => {
  const a = window.__ds().r.aggregate
  const data = await a.read()
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
  let s = ''
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
  return {b64: btoa(s), type: data.constructor.name, width: a.width, height: a.height, ncat: a.ncat,
          xRange: a.xRange, yRange: a.yRange, backend: a.backend}
}"""

APP = textwrap.dedent(
    """
    import sys
    sys.path[:0] = [{fixtures!r}, {rs_python!r}]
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
    data = parity.dataset(name)
    x0, x1, y0, y1 = parity.bounds(name)
    w, h = parity.FRAME
    fig = figure(frame_width=w, frame_height=h, x_range=(x0, x1), y_range=(y0, y1), tools="pan,wheel_zoom")
    kw = dict(x="x", y="y", values="v", category="cat", categories=parity.CATEGORIES, agg=agg, how="linear",
              origin=data_origin(data["x"], data["y"]))
    if mode == "server":
        r = DatashaderRenderer(aggregation="server", data_bounds=(x0, x1, y0, y1), **kw)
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
    (d / "main.py").write_text(APP.format(fixtures=str(FIXTURES), rs_python=str(RS_PYTHON)))
    log = d / "bokeh.log"
    with socket.socket() as s:
        s.bind(("localhost", 0))
        port = s.getsockname()[1]
    url = f"http://localhost:{port}/{d.name}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "bokeh", "serve", str(d), "--port", str(port)],
        stdout=log.open("w"),
        stderr=subprocess.STDOUT,
    )
    try:
        for _ in range(60):
            if proc.poll() is not None:
                pytest.fail(f"bokeh serve exited with {proc.returncode}: {log.read_text()}")
            try:
                urllib.request.urlopen(f"{url}?dataset=blobs&agg=count&mode=server", timeout=5).close()
                break
            except OSError:
                time.sleep(1)
        else:
            pytest.fail("bokeh server did not start")
        yield url, log
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(10)
    text = log.read_text()
    assert "Error running application handler" not in text, text
    assert "Traceback" not in text, text


def drawn(pg):
    a = pg.evaluate(AGG_JS)
    dtype = {"Uint32Array": np.uint32, "Float32Array": np.float32}[a["type"]]
    arr = np.frombuffer(base64.b64decode(a["b64"]), dtype)
    shape = (a["height"], a["width"]) + ((a["ncat"],) if a["ncat"] else ())
    return arr.reshape(shape), a


def same(a, b):
    """Cell-for-cell equality, NaN equal to NaN and the sign of zero ignored."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind == "f":
        return bool(((a == b) | (np.isnan(a) & np.isnan(b))).all())
    return bool((a == b).all())


def near(a, b, agg):
    """WebGPU's tolerance: same shape, same count totals, at most WEBGPU_EDGE_CELLS cells apart."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if agg in ("count", "count_cat") and a.sum(dtype=np.int64) != b.sum(dtype=np.int64):
        return False
    if a.dtype.kind == "f":
        diff = ~(np.isclose(a, b, rtol=1e-6, atol=0) | (np.isnan(a) & np.isnan(b)))
    else:
        diff = a != b
    if a.ndim == 3:
        diff = diff.any(axis=-1)
    return int(diff.sum()) <= WEBGPU_EDGE_CELLS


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
    srv = open_raw(browser, f"{url}?dataset={name}&agg={agg}&mode=server")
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
        for i, (xr, yr) in enumerate(parity.views(name)):
            if i:
                set_view(client, xr, yr)
                set_view(srv, xr, yr)
            (a, ma), (b, mb) = drawn(client), drawn(srv)
            assert ma["xRange"] == mb["xRange"] and ma["yRange"] == mb["yRange"], (i, ma, mb)
            if not same(a, b):
                if backend != "webgpu" or not near(a, b, agg):
                    failures.append(f"view {i}: {describe(a, b)}")
                # Pixels follow the aggregate; with a few cells moved the normalization can shift.
                continue
            pc, gc = grab_frame(client)
            ps, gs = grab_frame(srv)
            assert gc["xr"] == gs["xr"] and gc["yr"] == gs["yr"]
            moved = int((np.abs(pc.astype(int) - ps.astype(int)).max(axis=-1) > 0).sum())
            if moved:
                failures.append(f"view {i}: aggregates equal but {moved} pixels differ")
        assert not failures, failures
        assert not client.errors, client.errors
        assert not srv.errors, srv.errors
    finally:
        client.close()
        srv.close()
