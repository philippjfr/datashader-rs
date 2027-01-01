"""DatashaderRenderer over a Web Mercator basemap: the view on the map's pixel grid
(align_to_map) and tile mode, in client mode on every backend and in server mode.

Tile aggregates are compared with the aligned view's aggregate over the same cells, server tiles
with client tiles (the service bins from the renderer's origin, as the browser does), and the
tile cache is checked through the tile engine's counters.
"""

import struct
import textwrap

import numpy as np
import pytest

from helpers import BACKENDS, bokeh_serve, open_page

rs = pytest.importorskip("datashader_rs")
rs_tiles = pytest.importorskip("datashader_rs.tiles")

WORLD = 2 * np.pi * 6378137
FRAME = (600, 400)
DAY = 86_400_000
T0 = 1.7e12

APP = textwrap.dedent(
    """
    import numpy as np
    import pandas as pd
    from bokeh.io import curdoc
    from bokeh.models import ColumnDataSource, WMTSTileSource
    from bokeh.plotting import figure
    from datashader_bokeh import DatashaderRenderer
    from datashader_rs.server import AggregationService, data_origin

    args = {k: v[0].decode() for k, v in curdoc().session_context.request.arguments.items()}
    rng = np.random.default_rng(3)
    n = 300_000
    k = rng.integers(0, 3, n)
    centres = np.array([[456_000.0, 6_787_000.0], [470_000.0, 6_795_000.0], [462_000.0, 6_780_000.0]])
    spread = np.array([[4_000.0, 3_000.0], [1_500.0, 1_500.0], [800.0, 2_500.0]])
    x = centres[k, 0] + rng.normal(0, 1, n) * spread[k, 0]
    y = centres[k, 1] + rng.normal(0, 1, n) * spread[k, 1]
    if args.get("global") == "1":
        # A few points across the world, so the server counts deep normalizations at level 18.
        x[:200] = rng.uniform(-1.9e7, 1.9e7, 200)
        y[:200] = rng.uniform(-1.5e7, 1.5e7, 200)
    data = {"x": x, "y": y, "v": rng.random(n), "cat": k.astype(np.int32),
            "t": np.floor(1.7e12 + rng.random(n) * 10 * 86_400_000)}
    w, h = 600, 400
    res = 2 * np.pi * 6378137 / (256 * 2**13)
    cx, cy = 462_000.0, 6_787_000.0
    fig = figure(frame_width=w, frame_height=h, x_range=(cx - w / 2 * res, cx + w / 2 * res),
                 y_range=(cy - h / 2 * res, cy + h / 2 * res), tools="pan,wheel_zoom", toolbar_location=None)
    fig.add_tile(WMTSTileSource(url="/" + args["app"] + "/static/tile.png?{Z}/{X}/{Y}"))
    kw = dict(x="x", y="y", values="v", category="cat", categories=["a", "b", "c"], time="t" if args.get("time") == "1" else None, agg=args.get("agg", "count"),
              how="eq_hist", cmap="fire", origin=data_origin(data["x"], data["y"]), backend=args["backend"],
              tile_mode=args.get("tile") == "1", tile_size=256, dynspread=False,
              align_to_map={"auto": "auto", "0": False, "1": True}[args.get("align", "auto")])
    if args["mode"] == "server":
        r = DatashaderRenderer(aggregation="server", data_bounds=(x.min(), x.max(), y.min(), y.max()), **kw)
        cat = pd.Categorical.from_codes(data["cat"], categories=["a", "b", "c"])
        svc = AggregationService(data["x"], data["y"], {"v": data["v"], "cat": cat}, origin=kw["origin"], time=data["t"] if kw["time"] else None)
        r.on_aggregate_request(svc.handle)
        r.on_tile_request(svc)
    else:
        r = DatashaderRenderer(source=ColumnDataSource(data), **kw)
    fig.renderers.append(r)
    curdoc().add_root(fig)
    """
)

TILES_DONE = """() => {
  const d = window.__ds()
  const l = d?.r.tile_layer
  return l != null && l.list.length > 0 && l.complete && d.r.stats.tiles != null && d.r.stats.tiles.drawn == l.list.length
}"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiles_app")
    (d / "main.py").write_text(APP)
    (d / "static").mkdir()
    from PIL import Image

    Image.new("RGB", (256, 256), (230, 230, 230)).save(d / "static" / "tile.png")
    with bokeh_serve(d, f"?app={d.name}&mode=client&backend=cpu") as (url, _log):
        yield url, d.name


def open_app(browser, app, backend="cpu", mode="client", **args):
    url, name = app
    query = "&".join(f"{k}={v}" for k, v in {"app": name, "mode": mode, "backend": backend, **args}.items())
    tiles = args.get("tile") == "1"
    page = open_page(browser, f"{url}?{query}", wait_frame=not tiles, timeout=60000)
    if tiles:
        page.wait_for_function(TILES_DONE, timeout=60000)
    return page


def set_ranges(page, xr, yr, tiles=False):
    page.evaluate(
        """([xr, yr]) => {
          const {view} = window.__ds()
          view.frame.x_range.setv({start: xr[0], end: xr[1]})
          view.frame.y_range.setv({start: yr[0], end: yr[1]})
        }""",
        [list(xr), list(yr)],
    )
    page.wait_for_timeout(50)
    if tiles:
        page.wait_for_function(TILES_DONE, timeout=60000)
    else:
        page.wait_for_function(
            """([xr, yr]) => {
              const {r} = window.__ds()
              const f = r.result
              return f != null && !r.busy && f.xr[0] <= xr[0] && f.xr[1] >= xr[1] && f.yr[0] <= yr[0] && f.yr[1] >= yr[1]
                && (f.xr[1] - f.xr[0]) < 2.5 * (xr[1] - xr[0])
            }""",
            arg=[list(xr), list(yr)],
            timeout=60000,
        )


def view_at(level, cx=462_000.0, cy=6_787_000.0, scale=1.0):
    """Ranges of the frame at `scale` times the resolution of grid `level`."""
    res = WORLD / (256 * 2**level) * scale
    w, h = FRAME
    return (cx - w / 2 * res, cx + w / 2 * res), (cy - h / 2 * res, cy + h / 2 * res)


def frame(page):
    return page.evaluate(
        """() => { const {r} = window.__ds(); const a = r.aggregate;
          return {xr: r.result.xr, yr: r.result.yr, w: a?.width, h: a?.height} }"""
    )


def on_grid(v, level):
    q = (v + WORLD / 2) / (WORLD / 2 ** (level + 8))
    return abs(q - round(q)) < 1e-6


def errors(page):
    return [e for e in page.errors if "Failed to load resource" not in e]


# ------------------------------------------------------------------------------- alignment


@pytest.mark.parametrize(("level", "scale"), [(13, 1.0), (13, 1.3), (14, 0.8), (10, 0.7), (18, 1.0), (19, 1.27)])
def test_view_is_aligned_to_the_map(browser, app, level, scale):
    page = open_app(browser, app)
    try:
        xr, yr = view_at(level, scale=scale)
        set_ranges(page, xr, yr)
        f = frame(page)
        cell = (f["xr"][1] - f["xr"][0]) / f["w"]
        got = np.log2(WORLD / (256 * cell))
        assert got == pytest.approx(round(got), abs=1e-9)
        assert round(got) == int(np.floor(level - np.log2(scale) + 0.5))
        assert all(on_grid(e, round(got)) for e in (*f["xr"], *f["yr"]))
        assert f["xr"][0] <= xr[0] and f["xr"][1] >= xr[1] and f["yr"][0] <= yr[0] and f["yr"][1] >= yr[1]
        if scale == 1.0:
            assert FRAME[0] <= f["w"] <= FRAME[0] + 1 and FRAME[1] <= f["h"] <= FRAME[1] + 1
        assert not errors(page)
    finally:
        page.close()


def test_align_to_map_off_keeps_the_view(browser, app):
    page = open_app(browser, app, align="0")
    try:
        xr, yr = view_at(13, scale=1.3)
        set_ranges(page, xr, yr)
        f = frame(page)
        np.testing.assert_allclose(f["xr"], xr, rtol=1e-12)
        assert (f["w"], f["h"]) == FRAME
    finally:
        page.close()


# ------------------------------------------------------------------------------- tile mode

TILE_AGGS_JS = """() => {
  const {r} = window.__ds()
  const l = r.tile_layer, e = l.engine, m = e.margin
  return l.list.map((t) => {
    const a = e.aggs.peek(`${e.key}|${e.tileKey(t)}|${m}`)
    return {...t, w: a.width, h: a.height, data: Array.from(a.data)}
  })
}"""


def tile_aggs(page):
    return page.evaluate(TILE_AGGS_JS)


def tile_stats(page):
    return page.evaluate("() => window.__ds().r.stats.tiles")


def mosaic(tiles):
    xs, ys = [t["x"] for t in tiles], [t["y"] for t in tiles]
    x0, y0 = min(xs), min(ys)
    out = np.full(((max(ys) - y0 + 1) * 256, (max(xs) - x0 + 1) * 256), -1, np.int64)
    for t in tiles:
        r, c = (t["y"] - y0) * 256, (t["x"] - x0) * 256
        # Aggregates have row 0 at the south; the mosaic's first row is the north.
        out[r : r + 256, c : c + 256] = np.asarray(t["data"]).reshape(256, 256)[::-1]
    return out, min(xs), min(ys)


@pytest.mark.parametrize("backend", BACKENDS)
def test_tiles_stitch_into_the_aligned_view(browser, app, backend):
    """The visible tiles' count aggregates, stitched, are the aligned view's over the same cells
    (up to points within float32 rounding of a cell edge, which the browser bins in float32
    offsets from the renderer's origin), and the tiles draw on the canvas."""
    page = open_app(browser, app, backend=backend, tile="1")
    try:
        s = tile_stats(page)
        assert s["zoom"] == 13 and s["visible"] >= 6 and s["size"] == 256
        tiles = tile_aggs(page)
        got, tx0, ty0 = mosaic(tiles)
        # The same view with tile mode off: aligned to level 13, its cells are cells of the mosaic.
        page.evaluate("() => { window.__ds().r.model.tile_mode = false }")
        page.wait_for_function(
            "() => { const {r} = window.__ds(); return r.aggregate != null && !r.busy }", timeout=60000
        )
        f = page.evaluate(
            """async () => { const {r} = window.__ds(); const a = r.aggregate;
              if (a.data == null) await a.read()
              return {xr: a.xRange, yr: a.yRange, w: a.width, h: a.height, data: Array.from(a.data)} }"""
        )
        cell = WORLD / 2 ** (13 + 8)
        c0 = (f["xr"][0] + WORLD / 2) / cell - tx0 * 256
        r0 = (WORLD / 2 - f["yr"][1]) / cell - ty0 * 256
        assert c0 == pytest.approx(round(c0), abs=1e-6) and r0 == pytest.approx(round(r0), abs=1e-6)
        c0, r0 = round(c0), round(r0)
        assert (f["xr"][1] - f["xr"][0]) / f["w"] == pytest.approx(cell, rel=1e-12)
        view = np.asarray(f["data"]).reshape(f["h"], f["w"])[::-1]
        got = got[r0 : r0 + f["h"], c0 : c0 + f["w"]]
        assert got.shape == view.shape
        present = got >= 0
        diff = (view != got) & present
        assert diff.mean() < 1e-4, diff.sum()
        assert got[present].sum() > 20_000
        assert not errors(page)
    finally:
        page.close()


def test_tile_cache(browser, app):
    """Panning renders only the newly visible tiles, zooming back and returning to a window
    finds them cached, and a colormap change shades without aggregating."""
    page = open_app(browser, app, backend="wasm", tile="1", time="1")
    try:
        first = tile_stats(page)
        xr, yr = view_at(13)
        step = WORLD / 2**13
        before = {(t["z"], t["x"], t["y"]) for t in page.evaluate("() => window.__ds().r.tile_layer.list")}
        set_ranges(page, (xr[0] + step, xr[1] + step), yr, tiles=True)
        after = {(t["z"], t["x"], t["y"]) for t in page.evaluate("() => window.__ds().r.tile_layer.list")}
        pan = tile_stats(page)
        assert pan["renders"] - first["renders"] == len(after - before) > 0
        zx, zy = view_at(14)
        set_ranges(page, zx, zy, tiles=True)
        zin = tile_stats(page)
        assert zin["zoom"] == 14 and zin["renders"] > pan["renders"]
        set_ranges(page, (xr[0] + step, xr[1] + step), yr, tiles=True)
        back = tile_stats(page)
        assert back["renders"] == zin["renders"]
        page.evaluate("() => { window.__ds().r.model.cmap = 'viridis' }")
        page.wait_for_function(TILES_DONE)
        page.wait_for_function("(n) => window.__ds().r.stats.tiles.shades > n", arg=back["shades"])
        page.wait_for_function(TILES_DONE)
        style = tile_stats(page)
        assert style["renders"] == back["renders"]
        window = [T0 + 2 * DAY, T0 + 5 * DAY]
        page.evaluate("(w) => { window.__ds().r.model.time_window = w }", window)
        page.wait_for_function("(n) => window.__ds().r.stats.tiles.renders > n", arg=style["renders"])
        page.wait_for_function(TILES_DONE)
        win = tile_stats(page)
        assert win["normalizations"] > style["normalizations"]
        page.evaluate("() => { window.__ds().r.model.time_window = null }")
        page.wait_for_function(TILES_DONE)
        page.evaluate("(w) => { window.__ds().r.model.time_window = w }", window)
        page.wait_for_timeout(200)
        page.wait_for_function(TILES_DONE)
        assert tile_stats(page)["renders"] == win["renders"]
        assert not errors(page)
    finally:
        page.close()


def test_shown_selection_draws_the_view_and_keeps_the_tiles(browser, app):
    """Tiles draw every row alike, so a highlight is drawn on the view; clearing it draws the
    cached tiles again without rendering any."""
    page = open_app(browser, app, backend="wasm", tile="1")
    try:
        before = tile_stats(page)
        assert page.evaluate("() => window.__ds().r.result") is None
        page.evaluate(
            "() => { window.__ds().r.model.highlight_predicates = [{field: 'v', op: 'range', values: [0, 0.5]}] }"
        )
        page.wait_for_function(
            "() => { const {r} = window.__ds(); return r.result != null && !r.busy && r.tiles_hidden && r.tile_layer != null }",
            timeout=60000,
        )
        page.evaluate("() => { window.__ds().r.model.highlight_predicates = [] }")
        page.wait_for_function("() => !window.__ds().r.tiles_hidden")
        page.wait_for_function(TILES_DONE, timeout=60000)
        assert tile_stats(page)["renders"] == before["renders"]
        assert not errors(page)
    finally:
        page.close()


@pytest.mark.parametrize("agg", ["count", "mean", "count_cat"])
def test_server_tiles_match_client_tiles(browser, app, agg):
    pages = {mode: open_app(browser, app, backend="cpu", mode=mode, tile="1", agg=agg) for mode in ("client", "server")}
    try:
        got = {mode: sorted(tile_aggs(p), key=lambda t: (t["x"], t["y"])) for mode, p in pages.items()}
        assert [(t["x"], t["y"]) for t in got["client"]] == [(t["x"], t["y"]) for t in got["server"]]
        for a, b in zip(got["client"], got["server"], strict=True):
            np.testing.assert_array_equal(np.asarray(a["data"]), np.asarray(b["data"]))
        norms = {
            mode: p.evaluate(
                "async () => { const {r} = window.__ds(); const e = r.tile_layer.engine; return await e.normalizationFor(13, e.key) }"
            )
            for mode, p in pages.items()
        }
        assert norms["client"]["span"] == pytest.approx(norms["server"]["span"], rel=1e-12)
        assert norms["client"]["cells"] == norms["server"]["cells"]
        s = pages["server"].evaluate("() => window.__ds().r.stats")
        assert s["tiles"]["requests"] >= 1 and s["responses"] == len(got["server"])
        for p in pages.values():
            assert not errors(p)
    finally:
        for p in pages.values():
            p.close()


def test_server_tiles_past_the_normalization_cap(browser, app):
    # Level 20 of a dataset spanning the world: the server answers the level-18 normalization.
    page = open_app(browser, app, backend="cpu", mode="server", tile="1", **{"global": "1"})
    try:
        set_ranges(page, *view_at(20), tiles=True)
        z, level, asked = page.evaluate(
            """async () => {
              const {r} = window.__ds()
              const e = r.tile_layer.engine
              const n = e.stats.normalizations
              const norm = await e.normalizationFor(r.tile_layer.z, e.key)
              return [r.tile_layer.z, norm.level, e.stats.normalizations - n]
            }"""
        )
        # The cached answer to the request the tiles waited for, not a new one.
        assert z == 20 and level == 18 and asked == 0
        assert tile_stats(page)["drawn"] == tile_stats(page)["visible"]
        assert not errors(page)
    finally:
        page.close()


def test_server_style_change_while_tiles_are_in_flight(browser, app):
    # The same tile is queued again under the new colormap's image key while its request is
    # held; both loads wait for one answer and every load settles. The whole world is one tile,
    # so the engine has free slots for the second load.
    page = open_app(browser, app, backend="cpu", mode="server", tile="1")
    try:
        xr, yr = view_at(0, cx=0.0, cy=0.0)
        inflight = page.evaluate(
            """async ([xr, yr]) => {
              const {r, view} = window.__ds()
              const e = r.tile_layer.engine, tr = r.tile_requests, send = tr.send, held = []
              const until = async (f) => {
                for (let i = 0; i < 500 && !f(); i++) await new Promise((resolve) => setTimeout(resolve, 10))
              }
              tr.send = (request) => held.push(request)
              view.frame.x_range.setv({start: xr[0], end: xr[1]})
              view.frame.y_range.setv({start: yr[0], end: yr[1]})
              await until(() => held.length > 0)
              r.model.cmap = 'viridis'
              await until(() => e.inflight.size >= 2)
              const n = e.inflight.size
              tr.send = send
              held.forEach(send)
              return n
            }""",
            [list(xr), list(yr)],
        )
        assert inflight == 2
        page.wait_for_function(TILES_DONE, timeout=30000)
        state = page.evaluate(
            """() => {
              const l = window.__ds().r.tile_layer
              return {inflight: l.engine.inflight.size, idle: l.engine.idle, complete: l.complete}
            }"""
        )
        assert state == {"inflight": 0, "idle": True, "complete": True}
        assert tile_stats(page)["drawn"] == tile_stats(page)["visible"]
        assert not errors(page)
    finally:
        page.close()


# ------------------------------------------------------------------------------- protocol


def test_tile_requests_are_answered_and_checked():
    from bokeh.models import ColumnDataSource
    from datashader_rs.server import AggregationService

    from datashader_bokeh import DatashaderRenderer

    rng = np.random.default_rng(1)
    x, y = rng.normal(462_000, 3_000, 10_000), rng.normal(6_787_000, 3_000, 10_000)
    svc = AggregationService(x, y)
    r = DatashaderRenderer(source=ColumnDataSource({"x": [], "y": []}), x="x", y="y", aggregation="server")
    r.on_tile_request(svc)
    assert r.tile_server
    tiles = [[13, 4193, 2735], [13, 4194, 2735]]
    request = {
        "id": 7,
        "agg": "count",
        "values": None,
        "category": None,
        "categories": None,
        "tile_size": 256,
        "tile_margin": 1,
        "tiles": tiles,
        "normalization": 13,
    }
    r._answer_tiles(request)
    norm = r.tile_normalization
    assert norm["id"] == 7 and norm["level"] == 13
    assert tuple(norm["span"]) == tuple(svc.normalization({"level": 13}).span)
    buf = r.tile_response
    assert struct.unpack_from("<Q", buf)[0] == 7
    at, ids = 8, []
    while at < len(buf):
        header = struct.unpack_from("<H", buf, at + 6)[0]
        length = header + struct.unpack_from("<Q", buf, at + 88)[0]
        frame = buf[at : at + length]
        (fid,) = struct.unpack_from("<Q", frame, 24)
        ids.append(fid)
        z, tx, ty = rs_tiles.tile_of_id(fid)
        want = svc.handle(
            {"id": fid, "tile": [z, tx, ty], "tile_size": 256, "tile_margin": 1, "agg": "count", "codecs": ["deflate"]}
        )
        assert frame == want
        at += length
    assert ids == [rs_tiles.tile_id(*t) for t in tiles]
    for bad in (
        {**request, "agg": "sum"},
        {**request, "tile_size": 300},
        {**request, "tiles": [[13, 2**13, 0]]},
        {**request, "tile_margin": -1},
        {**request, "normalization": 31},
    ):
        r._answer_tiles({**bad, "id": 8})
        assert r.tile_normalization["id"] == 8 and "error" in r.tile_normalization
