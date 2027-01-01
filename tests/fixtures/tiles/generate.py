"""Generate grid.json: map grids, tile grids and normalizations from datashader_rs.tiles.

The JS tests (js/datashader-js/tests/node/tiles.test.mjs) check datashader-js's tiles.js
against these numbers bit for bit. Run from the repository root with the default pixi
environment: `pixi run python tests/fixtures/tiles/generate.py`.
"""

import json
import math
from pathlib import Path

import numpy as np
from datashader_rs import lnglat_to_meters, tiles

OUT = Path(__file__).resolve().parent / "grid.json"
WORLD = tiles.WORLD


def views():
    rng = np.random.default_rng(3)
    out = []
    for zoom in [0.0, 1.3, 3.0, 7.5, 10.0, 10.49, 12.71, 16.2, 18.0, 18.6, 20.0, 21.4, 23.0]:
        for dpr in (1.0, 1.5, 2.0):
            w, h = int(rng.integers(200, 1600)), int(rng.integers(200, 1000))
            res = WORLD / (256 * 2**zoom) / dpr
            lon, lat = rng.uniform(-170, 170), rng.uniform(-70, 70)
            (cx,), (cy,) = lnglat_to_meters(np.array([lon]), np.array([lat]))
            xr = (float(cx - w * res / 2), float(cx + w * res / 2))
            yr = (float(cy - h * res / 2), float(cy + h * res / 2))
            level, gx, gy, gw, gh = tiles.map_grid(xr, yr, w, h)
            out.append(
                {
                    "zoom": zoom,
                    "dpr": dpr,
                    "x_range": xr,
                    "y_range": yr,
                    "width": w,
                    "height": h,
                    "level": level,
                    "grid": {"x_range": gx, "y_range": gy, "width": gw, "height": gh},
                }
            )
    return out


def tile_cases():
    rng = np.random.default_rng(4)
    out = []
    for z in [0, 1, 5, 11, 14, 18, 20, 22, 24]:
        n = 2**z
        for size, margin in [(256, 0), (512, 0), (256, 3)]:
            x, y = int(rng.integers(0, n)), int(rng.integers(0, n))
            level, xr, yr, w, h = tiles.tile_grid(z, x, y, size, margin)
            out.append(
                {
                    "z": z,
                    "x": x,
                    "y": y,
                    "tile_size": size,
                    "margin": margin,
                    "level": level,
                    "x_range": xr,
                    "y_range": yr,
                    "width": w,
                    "height": h,
                    "id": str(tiles.tile_id(z, x, y)),
                    "covering": tiles.tiles_covering(*tiles.tile_bounds(z, x, y), z),
                }
            )
    return out


def normalizations():
    rng = np.random.default_rng(5)
    n = 1200
    lon = np.concatenate([4.2 + rng.normal(0, 0.05, n - 200), rng.uniform(-179, 179, 200)])
    lat = np.concatenate([51.9 + rng.normal(0, 0.03, n - 200), rng.uniform(-80, 80, 200)])
    x, y = lnglat_to_meters(lon, lat)
    v = rng.normal(10, 3, n)
    v[::17] = np.nan
    cases = []
    for level in [0, 5, 13, 21]:
        for reduction in ("count", "mean", "max"):
            norm = tiles.normalization(x, y, None if reduction == "count" else v, reduction, level)
            cases.append({"level": level, "reduction": reduction, "result": norm.to_dict()})
    # A harbour a few hundred metres across, counted at levels deep enough that absolute cell
    # indices pass 2^32.
    m = 400
    hx, hy = lnglat_to_meters(4.05 + rng.normal(0, 0.002, m), 51.95 + rng.normal(0, 0.001, m))
    hx, hy = np.concatenate([hx, hx[:150]]), np.concatenate([hy, hy[:150]])
    hv = rng.normal(5, 2, m + 150)
    for level in [25, 30]:
        for reduction in ("count", "mean", "max"):
            norm = tiles.normalization(hx, hy, None if reduction == "count" else hv, reduction, level)
            cases.append({"level": level, "reduction": reduction, "points": "harbour", "result": norm.to_dict()})
    return {
        "x": [float(a) for a in x],
        "y": [float(a) for a in y],
        "values": [None if math.isnan(a) else float(a) for a in v],
        "harbour": {"x": [float(a) for a in hx], "y": [float(a) for a in hy], "values": [float(a) for a in hv]},
        "cases": cases,
    }


OUT.write_text(
    json.dumps({"views": views(), "tiles": tile_cases(), "normalization": normalizations()}, separators=(",", ":"))
)
print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
