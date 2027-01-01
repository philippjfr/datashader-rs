"""Basemap alignment: the tile pixel grid, tiles stitched against aligned views, the shared
normalization, seams between shaded tiles and the tile service's cache."""

import io
import json
import struct
import threading
import zlib
from pathlib import Path

import datashader as ds
import numpy as np
import pandas as pd
import pytest
from datashader_rs import lnglat_to_meters, tiles
from datashader_rs._native import server_aggregate
from datashader_rs.server import AggregationService, register_backend

FIXTURE = json.loads((Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "tiles" / "grid.json").read_text())
HALF = tiles.HALF_WORLD


def on_grid(v, level):
    q = (v + HALF) / (tiles.WORLD / 2 ** (level + 8))
    return abs(q - round(q)) < 1e-6


def test_fixture_is_current():
    for v in FIXTURE["views"]:
        level, xr, yr, w, h = tiles.map_grid(tuple(v["x_range"]), tuple(v["y_range"]), v["width"], v["height"])
        assert (level, list(xr), list(yr), w, h) == (
            v["level"],
            v["grid"]["x_range"],
            v["grid"]["y_range"],
            v["grid"]["width"],
            v["grid"]["height"],
        )
    for t in FIXTURE["tiles"]:
        level, xr, yr, w, h = tiles.tile_grid(t["z"], t["x"], t["y"], t["tile_size"], t["margin"])
        assert (level, list(xr), list(yr), w, h) == (t["level"], t["x_range"], t["y_range"], t["width"], t["height"])


@pytest.mark.parametrize("zoom", [3.0, 11.0, 15.37, 18.0, 18.6, 20.0, 21.8])
@pytest.mark.parametrize("dpr", [1.0, 2.0, 1.25])
def test_aligned_cells_are_tile_pixels(zoom, dpr):
    """Every cell edge of an aligned view is a pixel edge of the tiles of its level; at integer
    zoom and a power-of-two pixel ratio a cell is exactly one device pixel."""
    w, h = 937, 611
    res = tiles.WORLD / (256 * 2**zoom) / dpr
    (cx,), (cy,) = lnglat_to_meters(np.array([-73.98]), np.array([40.75]))
    xr, yr = (cx - w * res / 2, cx + w * res / 2), (cy - h * res / 2, cy + h * res / 2)
    level, gx, gy, gw, gh = tiles.map_grid(xr, yr, w, h)
    assert level == int(np.floor(zoom + np.log2(dpr) + 0.5))
    assert gx[0] <= xr[0] and gx[1] >= xr[1] and gy[0] <= yr[0] and gy[1] >= yr[1]
    cell = tiles.WORLD / 2 ** (level + 8)
    assert (gx[1] - gx[0]) / gw == pytest.approx(cell, rel=1e-9)
    assert all(on_grid(e, level) for e in (*gx, *gy))
    # Tile pixel edges of the tile zoom (and every coarser one) are cell edges.
    tz = min(level, 24)
    (c0, _), (_, r1) = tiles.tiles_covering(gx, gy, tz)
    txr, tyr = tiles.tile_bounds(tz, c0, r1)
    assert on_grid(txr[0], level) and on_grid(tyr[0], level)
    if zoom == round(zoom) and dpr in (1.0, 2.0):
        assert cell == pytest.approx(res, rel=1e-9)
    else:
        assert 0.7 < cell / res < 1.42


def _serial(x, y, x_range, y_range, width, height, reduction, values=None, codes=None, ncat=None, selection=None):
    """The CPU backend on one thread, so that sums add in row order in a view and in tiles."""
    return server_aggregate(
        x, y, x_range, y_range, width, height, reduction, values, codes, ncat, parallel=False, selection=selection
    )


register_backend("cpu-serial", _serial)


@pytest.fixture(scope="module", params=["cpu", "cpu-serial"])
def backend(request):
    return request.param


@pytest.fixture(scope="module")
def ships():
    rng = np.random.default_rng(12)
    n = 300_000
    # A cluster around the Europoort straddling tile seams at every zoom, plus a sparse field.
    k = rng.random(n) < 0.85
    lon = np.where(k, 4.05 + rng.normal(0, 0.08, n), rng.uniform(3, 6, n))
    lat = np.where(k, 51.95 + rng.normal(0, 0.05, n), rng.uniform(51, 53, n))
    t = pd.Timestamp("2026-06-01").value // 10**6 + rng.integers(0, 86_400_000, n)
    kind = pd.Categorical.from_codes(rng.integers(0, 3, n), ["cargo", "tanker", "fishing"])
    return AggregationService(
        lon,
        lat,
        {"speed": rng.gamma(4, 3, n), "kind": kind},
        coordinates="lnglat",
        time=t,
        time_unit="ms",
    )


def block(svc, z, size=256):
    """The tiles of zoom z covering the data's core, and the aligned view over them."""
    x, y = lnglat_to_meters(np.array([3.9, 4.2]), np.array([51.86, 52.04]))
    (c0, c1), (r0, r1) = tiles.tiles_covering(tuple(x), tuple(y), z)
    level = tiles.grid_level(tiles.WORLD / (size * 2**z))
    west = tiles.tile_bounds(z, c0, r1)
    east = tiles.tile_bounds(z, c1, r0)
    _, xr, yr, w, h = tiles.snap_to_level((west[0][0], east[0][1]), (west[1][0], east[1][1]), level)
    return (c0, c1, r0, r1), {"x_range": xr, "y_range": yr, "width": w, "height": h}


def stitch(svc, z, cover, req, size=256):
    c0, c1, r0, r1 = cover
    out = None
    for tx in range(c0, c1 + 1):
        for ty in range(r0, r1 + 1):
            a = np.asarray(svc.aggregate({**req, "tile": [z, tx, ty], "tile_size": size}))
            if out is None:
                out = np.zeros(((r1 - r0 + 1) * size, (c1 - c0 + 1) * size, *a.shape[2:]), a.dtype)
            row, col = (r1 - ty) * size, (tx - c0) * size
            out[row : row + size, col : col + size] = a
    return out


@pytest.mark.parametrize("z,size", [(9, 256), (12, 256), (12, 512), (18, 256)])
@pytest.mark.parametrize(
    "req",
    [
        {"reduction": "count"},
        {"reduction": "sum", "column": "speed"},
        {"reduction": "mean", "column": "speed"},
        {"reduction": "min", "column": "speed"},
        {"reduction": "max", "column": "speed"},
        {"reduction": "count_cat", "column": "kind"},
    ],
    ids=lambda r: r["reduction"],
)
def test_tiles_stitch_into_the_aligned_view(ships, backend, z, size, req):
    """Exact for every reduction on one thread. The parallel CPU backend adds each worker's
    rows first, so a view and its tiles can round sums and means differently (by an ulp)."""
    ships.backend = backend
    cover, view = block(ships, z, size)
    if z == 18:
        # Past zoom 16 the core is many tiles: stitch a 3 x 2 block at its centre.
        c = ((cover[0] + cover[1]) // 2, (cover[2] + cover[3]) // 2)
        cover = (c[0] - 1, c[0] + 1, c[1], c[1] + 1)
        west, east = tiles.tile_bounds(z, cover[0], cover[3]), tiles.tile_bounds(z, cover[1], cover[2])
        _, xr, yr, w, h = tiles.snap_to_level((west[0][0], east[0][1]), (west[1][0], east[1][1]), z)
        view = {"x_range": xr, "y_range": yr, "width": w, "height": h}
    whole = np.asarray(ships.aggregate({**view, **req}))
    stitched = stitch(ships, z, cover, req, size)
    ships.backend = "cpu"
    assert whole.shape == stitched.shape
    if backend == "cpu" and req["reduction"] in ("sum", "mean"):
        np.testing.assert_array_equal(np.isnan(stitched), np.isnan(whole))
        np.testing.assert_allclose(stitched, whole, rtol=1e-15, atol=0)
    else:
        np.testing.assert_array_equal(stitched, whole)
    assert np.nansum(whole) > 0


def test_normalization_is_a_whole_world_image(ships):
    """At a level small enough to draw the whole square, the normalization's cells and span
    are those of the aggregate of the whole square (datashader as the oracle); level 4 is a
    4096 pixel square."""
    level = 4
    side = 2 ** (level + 8)
    frame = pd.DataFrame({"x": ships.x, "y": ships.y, "v": ships._values["speed"]})
    cv = ds.Canvas(side, side, (-HALF, HALF), (-HALF, HALF))
    for red, agg in [("count", ds.count()), ("mean", ds.mean("v")), ("max", ds.max("v"))]:
        img = cv.points(frame, "x", "y", agg).values
        cells = img[img > 0] if red == "count" else img[~np.isnan(img)]
        norm = ships.normalization({"level": level, "reduction": red, "column": "speed"})
        assert norm.cells == cells.size
        assert norm.span == pytest.approx((cells.min(), cells.max()), rel=1e-12)
        t, lo, hi = norm.transform(cells, "eq_hist")
        if red == "count":
            ranks = np.searchsorted(np.sort(cells), cells, side="right") / cells.size
            np.testing.assert_array_equal(t, ranks)
        assert hi == 1.0 and 0 < lo <= 1.0
    # A time window and tile_zoom/tile_size address the same normalization.
    win = [pd.Timestamp("2026-06-01T06:00").value // 10**6, pd.Timestamp("2026-06-01T09:00").value // 10**6]
    a = ships.normalization({"level": 9, "time_window": win})
    b = ships.normalization({"tile_zoom": 8, "tile_size": 512, "time_window": win})
    assert a == b and a.cells < ships.normalization({"level": 9}).cells


def decode_png(buf):
    """An 8-bit RGBA PNG without filters (what encode_png writes) as an (h, w, 4) array, with
    its signature, header and chunk checksums checked."""
    assert buf[:8] == b"\x89PNG\r\n\x1a\n"
    pos, chunks = 8, {}
    while pos < len(buf):
        (size,) = struct.unpack(">I", buf[pos : pos + 4])
        kind, body = buf[pos + 4 : pos + 8], buf[pos + 8 : pos + 8 + size]
        assert struct.unpack(">I", buf[pos + 8 + size : pos + 12 + size])[0] == zlib.crc32(kind + body)
        chunks.setdefault(kind, []).append(body)
        pos += 12 + size
    assert list(chunks)[0] == b"IHDR" and list(chunks)[-1] == b"IEND"
    w, h, depth, color, *methods = struct.unpack(">IIBBBBB", chunks[b"IHDR"][0])
    assert (depth, color, methods) == (8, 6, [0, 0, 0])
    rows = np.frombuffer(zlib.decompress(b"".join(chunks[b"IDAT"])), np.uint8).reshape(h, w * 4 + 1)
    assert not rows[:, 0].any()
    return rows[:, 1:].reshape(h, w, 4)


def test_png_tiles_decode_with_pillow(ships):
    image = pytest.importorskip("PIL.Image")
    svc = tiles.TileService(ships, cmap="fire")
    c0, _, r0, _ = block(ships, 11)[0]
    png = svc.png(11, c0, r0)
    np.testing.assert_array_equal(np.asarray(image.open(io.BytesIO(png)).convert("RGBA")), decode_png(png))


@pytest.mark.parametrize("how", ["eq_hist", "log", "linear"])
@pytest.mark.parametrize("spread", [0, 1])
def test_shaded_tiles_have_no_seams(ships, how, spread):
    """PNG tiles stitched together equal the aligned view shaded with the same normalization:
    identical pixels on both sides of every seam."""
    svc = tiles.TileService(ships, cmap="fire", how=how, spread=spread)
    z = 11
    cover, view = block(ships, z)
    c0, c1, r0, r1 = cover
    stitched = np.zeros(((r1 - r0 + 1) * 256, (c1 - c0 + 1) * 256, 4), np.uint8)
    for tx in range(c0, c1 + 1):
        for ty in range(r0, r1 + 1):
            stitched[(ty - r0) * 256 : (ty - r0 + 1) * 256, (tx - c0) * 256 : (tx - c0 + 1) * 256] = decode_png(
                svc.png(z, tx, ty)
            )
    norm = svc.normalization(z)
    m = spread
    wide = dict(view)
    if m:
        level, xr, yr, w, h = tiles.snap_to_level(view["x_range"], view["y_range"], z)
        cell = tiles.WORLD / 2 ** (level + 8)
        wide = {"x_range": (xr[0] - m * cell, xr[1] + m * cell), "y_range": (yr[0] - m * cell, yr[1] + m * cell)}
        wide.update(width=w + 2 * m, height=h + 2 * m)
    agg = ships.aggregate({**wide, "reduction": "count"})
    img = tiles.shade_tile(agg, norm, how=how, cmap="fire", spread=spread, margin=m)
    want = np.ascontiguousarray(img[::-1]).view(np.uint8).reshape(*img.shape, 4)
    np.testing.assert_array_equal(stitched, want)
    # The seams carry data on both sides.
    seam = (c1 - c0) // 2 * 256 + 256 if c1 > c0 else None
    if seam is not None:
        assert stitched[:, seam - 1, 3].any() and stitched[:, seam, 3].any()


def test_tile_service_cache(ships):
    svc = tiles.TileService(ships, cache_bytes=200_000)
    (c0, _, r0, _), _ = block(ships, 10)
    a = svc.png(10, c0, r0)
    assert svc.png(10, c0, r0) is a
    assert svc.stats["hits"] == 1 and svc.stats["misses"] == 1
    # Another colormap, time window or aggregation has its own key.
    b = svc.png(10, c0, r0, style={"cmap": "viridis"})
    c = svc.png(10, c0, r0, spec={"time_window": [None, pd.Timestamp("2026-06-01T12:00").value // 10**6]})
    d = svc.png(10, c0, r0, spec={"reduction": "mean", "column": "speed"})
    assert len({a, b, c, d}) == 4 and svc.stats["misses"] == 4
    assert svc.stats["normalizations"] == 3
    w = svc.wire(10, c0, r0)
    assert tiles.tile_of_id(int.from_bytes(w[24:32], "little")) == (10, c0, r0)
    # The budget evicts the least recently used; invalidate drops everything.
    for dx in range(6):
        svc.png(10, c0 + dx, r0 + 1)
    assert svc.stats["evictions"] > 0 and svc._bytes <= 200_000
    svc.invalidate()
    misses = svc.stats["misses"]
    svc.png(10, c0, r0)
    assert svc.stats["misses"] == misses + 1
    with pytest.raises(ValueError):
        svc.png(25, 0, 0)
    with pytest.raises(ValueError):
        svc.png(3, 8, 0)


def test_parquet_services_have_no_tiles(tmp_path):
    from datashader_rs import write_parquet
    from datashader_rs.parquet import ParquetAggregationService

    write_parquet(tmp_path / "p.parquet", np.zeros(4), np.zeros(4), row_group_rows=2)
    svc = ParquetAggregationService(tmp_path / "p.parquet", coordinates="mercator")
    assert not svc.supports_tiles
    with pytest.raises(NotImplementedError):
        svc.normalization({"level": 3})
    with pytest.raises(ValueError, match="cannot render tiles"):
        tiles.TileService(svc)


def test_tile_requests_are_checked(ships):
    for bad in [{"tile": [1, 2]}, {"tile": [1, 0, 0], "tile_size": 300}, {"tile": [1, 0, 0], "tile_margin": 65}]:
        with pytest.raises(ValueError):
            ships.handle(bad)
    with pytest.raises(ValueError):
        ships.handle({"tile": [2, 4, 0]})
    plain = AggregationService(np.zeros(2), np.zeros(2))
    # Cartesian coordinates are taken as Web Mercator metres, as on a Bokeh map.
    assert plain.normalization({"level": 3}).span == (2.0, 2.0)
    with pytest.raises(ValueError, match="values column"):
        plain.normalization({"level": 3, "reduction": "mean", "column": "v"})
    with pytest.raises(ValueError, match="time column"):
        plain.normalization({"level": 3, "time_window": [0, 1]})


def test_tornado_handler(ships):
    tornado = pytest.importorskip("tornado")
    import asyncio
    import urllib.request

    from tornado.httpserver import HTTPServer
    from tornado.netutil import bind_sockets
    from tornado.web import Application

    svc = tiles.TileService(ships)
    (c0, _, r0, _), _ = block(ships, 10)
    sockets = bind_sockets(0, "127.0.0.1")
    port = sockets[0].getsockname()[1]
    loop = asyncio.new_event_loop()
    started = threading.Event()

    def run():
        asyncio.set_event_loop(loop)
        server = HTTPServer(Application([svc.handler("/tiles")]))
        server.add_sockets(sockets)
        started.set()
        loop.run_forever()

    threading.Thread(target=run, daemon=True).start()
    started.wait(5)
    base = f"http://127.0.0.1:{port}/tiles"
    try:
        with urllib.request.urlopen(f"{base}/10/{c0}/{r0}.png?cmap=viridis") as r:
            assert r.headers["Content-Type"] == "image/png"
            assert r.read() == svc.png(10, c0, r0, style={"cmap": "viridis"})
        with urllib.request.urlopen(f"{base}/normalization/10.json") as r:
            assert json.loads(r.read())["cells"] == svc.normalization(10).cells
        with urllib.request.urlopen(f"{base}/10/{c0}/{r0}.wire?margin=2") as r:
            assert r.read() == svc.wire(10, c0, r0, margin=2)
        for bad in (
            "10/{c0}/{r0}.gif",
            "normalization/-1.json",
            "normalization/23.json",
            "normalization/10.json?tile_size=128",
        ):
            with pytest.raises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(f"{base}/{bad.format(c0=c0, r0=r0)}")
            assert err.value.code == 400, bad
        # Window bounds as exact digit strings, numbers or ISO strings select the same rows.
        start, end = pd.Timestamp("2026-06-01T06:00"), pd.Timestamp("2026-06-01T12:00")
        ms = (start.value // 10**6, end.value // 10**6)
        want = svc.normalization(10, spec={"time_window": list(ms)}).cells
        for q in (
            f"time_start={ms[0]}&time_end={ms[1]}",
            f"time_start={float(ms[0])!r}&time_end={float(ms[1])!r}",
            f"time_start={start.isoformat()}&time_end={end.isoformat()}",
        ):
            with urllib.request.urlopen(f"{base}/normalization/10.json?{q}") as r:
                assert json.loads(r.read())["cells"] == want, q
    finally:
        loop.call_soon_threadsafe(loop.stop)
    assert tornado
