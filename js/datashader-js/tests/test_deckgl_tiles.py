"""DatashaderLayer on the map's pixel grid (alignToMap) and in tile mode, in headless Chromium.

Alignment: the frame's edges are edges of the tile pixels of the level closest to the view's
resolution, one cell per device pixel at integer zoom. Tile mode: every visible tile equals
datashader-js aggregating that tile and shading it with its zoom's normalization, tiles stitch
into the aligned view without seams, and pan, zoom and style changes reuse cached tiles.
"""

import base64
import json

import numpy as np
import pytest

import test_deckgl as base
from test_deckgl import VIEW, H, W, _import_datashader_rs, fake_source, load_wasm, make_deck, stats

# The deck.gl page and its fixtures.
page, backend, deck_bundle, points = base.page, base.backend, base.deck_bundle, base.points

WORLD = 2 * np.pi * 6378137
TILE_VIEW = {"longitude": -73.95, "latitude": 40.74, "zoom": 11}


def on_grid(v, level):
    q = (v + WORLD / 2) / (WORLD / 2 ** (level + 8))
    return abs(q - round(q)) < 1e-6


def frame_level(info):
    cell = (info["xRange"][1] - info["xRange"][0]) / info["width"]
    level = np.log2(WORLD / (256 * cell))
    assert abs(level - round(level)) < 1e-9, level
    return int(round(level)), cell


# ------------------------------------------------------------------------------- alignment


@pytest.mark.parametrize("zoom", [10, 10.3, 11.71, 17, 18.6, 20])
def test_aligned_frame_is_on_the_tile_pixel_grid(page, backend, zoom):
    view = {**VIEW, "longitude": -73.9713, "latitude": 40.7581, "zoom": zoom}
    make_deck(page, f"{{backend: '{backend}', alignToMap: true, dynspread: false}}", view)
    info = page.evaluate("() => T.frameInfo(dk)")
    bounds = page.evaluate("() => dk.getViewports()[0].getBounds()")
    vx = page.evaluate(
        "(b) => [T.layerModule.lngLatToMeters(b[0], b[1]), T.layerModule.lngLatToMeters(b[2], b[3])]", bounds
    )
    level, cell = frame_level(info)
    # deck.gl's zoom draws the world 512 * 2^zoom CSS pixels wide; the grid level counts 256.
    assert level == int(np.floor(zoom + 1 + 0.5))
    assert all(on_grid(e, level) for e in (*info["xRange"], *info["yRange"]))
    assert info["xRange"][0] <= vx[0][0] and info["xRange"][1] >= vx[1][0]
    assert info["yRange"][0] <= vx[0][1] and info["yRange"][1] >= vx[1][1]
    res = WORLD / (512 * 2**zoom)
    if zoom == int(zoom):
        assert cell == pytest.approx(res, rel=1e-9)
        assert W <= info["width"] <= W + 1 and H <= info["height"] <= H + 1
    else:
        assert 0.7 < cell / res < 1.42
    assert page.errors == []


def test_aligned_frame_fills_the_canvas_pixel_for_pixel(page):
    """At integer zoom, centred on a cell corner, the aligned frame is exactly the view and the
    canvas shows it pixel for pixel: cell edges are device pixel edges."""
    lng, lat = page.evaluate(
        """() => {
          const level = 12, cell = ds.cellSize(level);
          const [x, y] = T.layerModule.lngLatToMeters(-73.95, 40.72);
          const snap = (v) => Math.round((v + ds.HALF_WORLD) / cell) * cell - ds.HALF_WORLD;
          return T.layerModule.metersToLngLat(snap(x), snap(y));
        }"""
    )
    make_deck(
        page,
        "{backend: 'cpu', alignToMap: true, background: 'black', dynspread: false}",
        {**VIEW, "longitude": lng, "latitude": lat, "zoom": 11},
    )
    info = page.evaluate("() => T.frameInfo(dk)")
    assert [info["width"], info["height"]] == [W, H]
    canvas = np.asarray(page.evaluate("() => Array.from(T.readCanvas(dk).data)"), dtype=np.uint8)
    frame = np.asarray(page.evaluate("() => Array.from(T.readFrameImage(dk).data)"), dtype=np.uint8)
    diff = np.abs(canvas.astype(int) - frame.astype(int)).reshape(-1, 4).max(axis=1)
    assert (diff > 2).mean() < 0.001


def test_align_to_map_off_keeps_the_view(page):
    make_deck(page, "{backend: 'cpu', alignToMap: false}", {**VIEW, "zoom": 10.3})
    info = page.evaluate("() => T.frameInfo(dk)")
    assert [info["width"], info["height"]] == [W, H]


def test_pitched_view_is_not_aligned(page):
    make_deck(page, "{backend: 'cpu', alignToMap: true}", {**VIEW, "zoom": 10.3, "pitch": 40})
    info = page.evaluate("() => T.frameInfo(dk)")
    cell = (info["xRange"][1] - info["xRange"][0]) / info["width"]
    level = np.log2(WORLD / (256 * cell))
    assert abs(level - round(level)) > 1e-6


# ------------------------------------------------------------------------------- tile mode


def make_tiles(page, props="{}", view=TILE_VIEW):
    page.evaluate(
        f"""async () => {{
          window.layerProps = {{
            id: 'ds', data: {{lng: D.lng, lat: D.lat, v: D.v, cat: D.cat, t: D.t}}, x: 'lng', y: 'lat',
            tileMode: true, tileSize: 256, cmap: 'fire', ...{props}
          }};
          await T.createDeck({{viewState: {json.dumps(view)}, layers: [new T.DatashaderLayer(layerProps)]}});
          await T.settleTiles(dk);
        }}"""
    )


def set_tiles(page, props="{}", view=None):
    page.evaluate(
        f"""async () => {{
          layerProps = {{...layerProps, ...{props}}};
          const p = {{layers: [new T.DatashaderLayer(layerProps)]}};
          const v = {json.dumps(view)};
          if (v) p.initialViewState = v;
          dk.setProps(p);
          await T.settleTiles(dk);
        }}"""
    )


def reference_tiles(page, backend, tiles, agg="count", window=None):
    """Each tile as datashader-js makes it directly: aggregated on `backend` over the tile's
    grid and shaded (CPU) with the level's normalization and the layer's style."""
    return page.evaluate(
        """async ([backend, tiles, agg, window]) => {
          const {x, y} = T.layerModule.projectLngLat(D.lng, D.lat);
          const pts = await ds.upload(x, y, D.v, {backend, categories: D.cat, ncat: 3, coordinates: 'mercator', ...(window ? {times: D.t} : {})});
          const style = T.layerOf(dk).state.tiles.engine.style.opts;
          const red = agg === 'count_cat' ? 'count' : agg;
          let keep = null;
          if (window) keep = (i) => D.t[i] >= window[0] && D.t[i] < window[1];
          const out = [];
          for (const t of tiles) {
            const g = ds.tileGrid(t.z, t.x, t.y, 256);
            const norm = ds.tileNormalization(x, y, red === 'count' ? null : D.v, red, g.level, keep);
            const a = await new ds.Canvas({width: 256, height: 256, xRange: g.xRange, yRange: g.yRange, backend}).points(pts, null, {agg, timeWindow: window});
            if (a.data == null) await a.read();
            out.push(Array.from(ds.shade(a, {...style, normalization: norm}).data));
            a.destroy();
          }
          pts.destroy();
          return out;
        }""",
        [backend, tiles, agg, window],
    )


def load_times(page):
    page.evaluate("async () => { D.t = await T.fetchArray('/_data/t.bin'); }")


@pytest.mark.parametrize("agg", ["count", "mean", "count_cat"])
def test_tiles_match_datashader_js(page, backend, agg):
    load_times(page)
    extra = "values: 'v'" if agg == "mean" else "category: 'cat', color_key: ['#ff0000', 'lime', '#0088ff']"
    make_tiles(page, f"{{backend: '{backend}', agg: '{agg}', {extra}}}")
    tiles = page.evaluate("() => T.tileImages(dk)")
    s = stats(page)["tiles"]
    assert s["zoom"] == 12 and len(tiles) == s["visible"] >= 12
    want = reference_tiles(page, backend, [{k: t[k] for k in "zxy"} for t in tiles], agg)
    for t, w in zip(tiles, want, strict=True):
        assert t["width"] == t["height"] == 256
        np.testing.assert_array_equal(np.asarray(t["data"], np.uint8), np.asarray(w, np.uint8), f"tile {t}")
    assert sum(np.asarray(t["data"])[3::4].astype(bool).sum() for t in tiles) > 10_000
    assert page.errors == []


def test_tiles_stitch_without_seams(page, backend):
    """The visible tiles, stitched, are the aligned view over the same block of cells shaded
    with the same normalization: identical pixels on both sides of every seam."""
    load_times(page)
    make_tiles(page, f"{{backend: '{backend}', spread: 1}}")
    tiles = page.evaluate("() => T.tileImages(dk)")
    xs, ys = [t["x"] for t in tiles], [t["y"] for t in tiles]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    z = tiles[0]["z"]
    mosaic = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256, 4), np.uint8)
    for t in tiles:
        r, c = (t["y"] - y0) * 256, (t["x"] - x0) * 256
        mosaic[r : r + 256, c : c + 256] = np.asarray(t["data"], np.uint8).reshape(256, 256, 4)
    want = page.evaluate(
        """async ([backend, z, x0, x1, y0, y1]) => {
          const {x, y} = T.layerModule.projectLngLat(D.lng, D.lat);
          const pts = await ds.upload(x, y, null, {backend, coordinates: 'mercator'});
          const a0 = ds.tileGrid(z, x0, y1, 256, 1), a1 = ds.tileGrid(z, x1, y0, 256, 1);
          const g = ds.snapToLevel([a0.xRange[0], a1.xRange[1]], [a0.yRange[0], a1.yRange[1]], a0.level);
          const agg = await new ds.Canvas({width: g.width, height: g.height, xRange: g.xRange, yRange: g.yRange, backend}).points(pts);
          if (agg.data == null) await agg.read();
          const style = T.layerOf(dk).state.tiles.engine.style.opts;
          const img = ds.shade(agg, {...style, normalization: ds.tileNormalization(x, y, null, 'count', g.level)});
          // Crop the one-cell margin the spread draws into.
          const out = [];
          for (let r = 1; r < g.height - 1; r++) out.push(...img.data.subarray((r * g.width + 1) * 4, (r * g.width + g.width - 1) * 4));
          pts.destroy();
          return out;
        }""",
        [backend, z, x0, x1, y0, y1],
    )
    want = np.asarray(want, np.uint8).reshape(mosaic.shape)
    present = np.zeros(mosaic.shape[:2], bool)
    for t in tiles:
        present[(t["y"] - y0) * 256 : (t["y"] - y0 + 1) * 256, (t["x"] - x0) * 256 : (t["x"] - x0 + 1) * 256] = True
    if backend == "webgpu":
        # WebGPU bins in f32 from the canvas's left and bottom edges, so a point within f32
        # rounding of a cell edge can land in the neighbouring cell when the canvas origin
        # moves: a handful of pixels differ between a tile and the same cells of a larger view.
        moved = (mosaic[present] != want[present]).any(axis=1).mean()
        assert moved < 1e-4, moved
    else:
        np.testing.assert_array_equal(mosaic[present], want[present])
    # Data on both sides of the seams.
    inner = [(t["x"] - x0) * 256 for t in tiles if t["x"] > x0]
    assert any(mosaic[:, c - 1, 3].any() and mosaic[:, c, 3].any() for c in inner)


def test_pan_and_zoom_reuse_cached_tiles(page):
    load_wasm(page)
    load_times(page)
    make_tiles(page, "{backend: 'wasm', time: 't'}")
    first = stats(page)["tiles"]
    tiles0 = {(t["z"], t["x"], t["y"]) for t in page.evaluate("() => T.layerOf(dk).state.tiles.list")}
    # One zoom-12 tile east: only the newly visible column renders.
    set_tiles(page, view={**TILE_VIEW, "longitude": TILE_VIEW["longitude"] + 360 / 2**12})
    tiles1 = {(t["z"], t["x"], t["y"]) for t in page.evaluate("() => T.layerOf(dk).state.tiles.list")}
    pan = stats(page)["tiles"]
    assert pan["renders"] - first["renders"] == len(tiles1 - tiles0) > 0
    # Zoom in, then back: the zoom-12 tiles come from the cache.
    set_tiles(page, view={**TILE_VIEW, "zoom": 12})
    zin = stats(page)["tiles"]
    assert zin["zoom"] == 13 and zin["renders"] > pan["renders"]
    set_tiles(page, view=TILE_VIEW)
    back = stats(page)["tiles"]
    assert back["renders"] == zin["renders"]
    # A colormap change reshades without aggregating; a time window aggregates again, and
    # returning to the previous window finds its tiles cached.
    set_tiles(page, "{cmap: 'viridis'}")
    style = stats(page)["tiles"]
    assert style["renders"] == back["renders"] and style["shades"] > back["shades"]
    day = 86_400_000
    window = [1.7e12 + 3 * day, 1.7e12 + 6 * day]
    set_tiles(page, f"{{timeWindow: {json.dumps(window)}}}")
    win = stats(page)["tiles"]
    assert win["renders"] >= style["renders"] + len(tiles0)
    assert win["normalizations"] > style["normalizations"]
    # The windowed tiles are those datashader-js makes for the window.
    tiles = page.evaluate("() => T.tileImages(dk)")
    want = reference_tiles(page, "wasm", [{k: t[k] for k in "zxy"} for t in tiles[:3]], window=window)
    for t, w in zip(tiles[:3], want, strict=True):
        np.testing.assert_array_equal(np.asarray(t["data"], np.uint8), np.asarray(w, np.uint8))
    set_tiles(page, "{timeWindow: null}")
    set_tiles(page, f"{{timeWindow: {json.dumps(window)}}}")
    assert stats(page)["tiles"]["renders"] == win["renders"]
    assert page.errors == []


def test_selection_draws_the_view_and_keeps_the_tiles(page):
    """Tiles draw every row alike, so a shown selection is drawn on the view image; clearing it
    shows the cached tiles again without rendering any."""
    load_wasm(page)
    make_tiles(page, "{backend: 'wasm'}")
    before = stats(page)["tiles"]
    page.evaluate(
        """async () => {
          await T.layerOf(dk).select({type: 'box', x_range: [-74, -73.9], y_range: [40.7, 40.8]});
          await T.settle(dk);
        }"""
    )
    assert stats(page)["tiles"]["hidden"]
    info = page.evaluate("() => T.frameInfo(dk)")
    assert info["width"] >= W and [layer.get("alpha") for layer in info["layers"]] == [0.2, 1]
    assert page.evaluate("() => T.layerOf(dk).renderLayers().map((l) => l.id)") == ["ds-image-0", "ds-image-1"]
    page.evaluate("async () => { await T.layerOf(dk).clearSelection(); await T.settleTiles(dk); }")
    after = stats(page)["tiles"]
    assert not after["hidden"] and after["renders"] == before["renders"]
    assert all(i.startswith("ds-tile-") for i in page.evaluate("() => T.layerOf(dk).renderLayers().map((l) => l.id)"))
    assert page.errors == []


def test_tile_mode_off_draws_the_view_again(page):
    load_times(page)
    make_tiles(page, "{backend: 'cpu'}")
    assert page.evaluate("() => T.layerOf(dk).state.frame") is None
    page.evaluate(
        "async () => { dk.setProps({layers: [new T.DatashaderLayer({...layerProps, tileMode: false})]}); await T.settle(dk); }"
    )
    info = page.evaluate("() => T.frameInfo(dk)")
    assert info["width"] >= W and page.evaluate("() => T.layerOf(dk).state.tiles") is None


def test_tracks_fall_back_to_the_view(page):
    load_wasm(page)
    load_times(page)
    make_deck(
        page,
        "{tileMode: true, backend: 'wasm', data: {lng: D.lng, lat: D.lat, id: D.cat, t: D.t}, time: 't', track: 'id'}",
    )
    assert page.evaluate("() => T.layerOf(dk).state.tiles") is None
    assert page.evaluate("() => T.frameInfo(dk).width") >= W


@pytest.mark.parametrize(
    ("agg", "shading"), [("count_cat", "predominance"), ("count_cat", "entropy"), ("count", "predominance")]
)
def test_oklab_shadings_fall_back_to_the_view(page, agg, shading):
    make_deck(page, f"{{tileMode: true, backend: 'cpu', category: 'cat', agg: '{agg}', shading: '{shading}'}}")
    assert "tile mode" in page.evaluate("() => T.layerOf(dk).state.engine.tileProblem()")
    assert page.evaluate("() => T.layerOf(dk).state.tiles") is None
    assert page.evaluate("() => T.frameInfo(dk).width") >= W


def test_server_tiles_match_client_tiles(page):
    """With an aggregateSource, tiles are asked for as {tile, tile_size, tile_margin} and
    normalized by its normalization(); they equal the tiles made from the client's rows."""
    load_times(page)
    make_tiles(page, "{backend: 'cpu'}")
    client = page.evaluate("() => T.tileImages(dk)")
    fake_source(page)
    set_tiles(page, "{aggregateSource: src, data: null}")
    server = page.evaluate("() => T.tileImages(dk)")
    reqs = page.evaluate("() => src.log.requests")
    assert all(r["tile"][0] == 12 and r["tile_size"] == 256 and r["tile_margin"] == 0 for r in reqs)
    assert len(reqs) == len(server)
    assert page.evaluate("() => src.log.normalizations.map((n) => n.level)") == [12]
    for a, b in zip(
        sorted(client, key=lambda t: (t["x"], t["y"])), sorted(server, key=lambda t: (t["x"], t["y"])), strict=True
    ):
        np.testing.assert_array_equal(a["data"], b["data"])


def test_python_tile_server(page, points):
    """AggregationService answers the layer's tile requests and normalizations in this process."""
    _import_datashader_rs()
    from datashader_rs.server import AggregationService

    svc = AggregationService(points["lng"], points["lat"], coordinates="lnglat")

    def answer(kind, req):
        if kind == "normalization":
            return svc.normalization(req).to_dict()
        return base64.b64encode(svc.handle(req)).decode()

    page.expose_function("pyTiles", answer)
    page.evaluate(
        """() => {
          const bytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer;
          window.pysrc = {
            async request(req) { return bytes(await pyTiles('request', req)); },
            async normalization(req) { return pyTiles('normalization', req); },
          };
        }"""
    )
    load_times(page)
    make_tiles(page, "{backend: 'cpu'}")
    client = page.evaluate("() => T.tileImages(dk)")
    set_tiles(page, "{aggregateSource: pysrc, data: null}")
    server = page.evaluate("() => T.tileImages(dk)")
    key = lambda t: (t["x"], t["y"])  # noqa: E731
    for a, b in zip(sorted(client, key=key), sorted(server, key=key), strict=True):
        np.testing.assert_array_equal(a["data"], b["data"])
    assert page.errors == []
