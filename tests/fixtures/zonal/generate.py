"""Generate zonal.json: points per polygon with an exact shapely oracle.

Every zonal implementation (datashader-core, datashader_rs, datashader-wasm, datashader-js)
checks its counts, sums, minima, maxima, means, category counts and point locations against
these numbers exactly. Vertices and most points lie on a grid of quarters, so points fall
exactly on shared edges and vertices, and values are sixteenths, so every sum is exact in any
order. Run from the repository root: `pixi run python tests/fixtures/zonal/generate.py`
(needs shapely 2).

The oracle is shapely's ``contains``, with the edge rule for points on a boundary: such a
point belongs to a polygon when the point moved right by ``EPS`` and up by ``EPS**2`` is
inside it, so a point on an edge goes to the polygon to its right, or above a horizontal edge.
"""

import json
import math
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon, box

OUT = Path(__file__).resolve().parent / "zonal.json"
EPS = 1e-5


def star(cx, cy, r0, r1, n):
    pts = []
    for k in range(2 * n):
        r = r1 if k % 2 == 0 else r0
        a = math.pi * k / n
        pts.append((round((cx + r * math.cos(a)) * 8) / 8, round((cy + r * math.sin(a)) * 8) / 8))
    return Polygon(pts)


def planar():
    zones = []
    for j in range(3):
        for i in range(3):
            zones.append(box(2 * i, 2 * j, 2 * i + 2, 2 * j + 2))
    # Two triangles sharing the diagonal of [6, 10] x [0, 4].
    zones.append(Polygon([(6, 0), (10, 0), (10, 4)]))
    zones.append(Polygon([(6, 0), (10, 4), (6, 4)]))
    # A shell with a hole, and an island filling the hole exactly.
    zones.append(Polygon(box(0, 7, 8, 15).exterior.coords, [box(2, 9, 6, 13).exterior.coords]))
    zones.append(box(2, 9, 6, 13))
    # A multipolygon, one part with a hole.
    zones.append(
        MultiPolygon(
            [
                box(10, 7, 12, 9),
                Polygon(box(13, 11, 15, 13).exterior.coords, [box(13.5, 11.5, 14.5, 12.5).exterior.coords]),
            ]
        )
    )
    zones.append(Polygon())
    # A concave star overlapping the triangles, and a clockwise ring.
    zones.append(star(9, 3, 1.25, 3.0, 7))
    zones.append(Polygon([(12, 0), (12, 5), (16, 5), (16, 0)]))
    return zones


def ragged(zones):
    """GeoArrow multipolygon buffers: interleaved coords, ring, polygon and zone offsets."""
    coords, rings, parts, multi = [], [0], [0], [0]
    for z in zones:
        polys = list(z.geoms) if isinstance(z, MultiPolygon) else ([] if z.is_empty else [z])
        for p in polys:
            for ring in [p.exterior, *p.interiors]:
                cs = list(ring.coords)
                coords.extend(v for c in cs for v in c)
                rings.append(rings[-1] + len(cs))
            parts.append(parts[-1] + 1 + len(p.interiors))
        multi.append(multi[-1] + len(polys))
    return {"coords": coords, "rings": rings, "polygons": parts, "multipolygons": multi}


def oracle(zones, x, y):
    """Bool matrix (zones, points): the edge rule on top of shapely's contains."""
    pts = shapely.points(x, y)
    nudged = shapely.points(x + EPS, y + EPS * EPS)
    out = np.zeros((len(zones), len(x)), bool)
    for k, z in enumerate(zones):
        if z.is_empty:
            continue
        inside = shapely.contains(z, pts)
        edge = shapely.intersects(z.boundary, pts)
        out[k] = np.where(edge, shapely.contains(z, nudged), inside)
    return out & np.isfinite(x) & np.isfinite(y)


def expected(member, values, codes, ncat):
    def per_zone(fn, empty):
        return [fn(values[m & ~np.isnan(values)]) if (m & ~np.isnan(values)).any() else empty for m in member]

    finite = lambda v: None if v is None or not math.isfinite(v) else float(v)  # noqa: E731
    first = np.where(member.any(axis=0), member.argmax(axis=0), -1)
    cat = np.zeros((len(member), ncat), np.int64)
    for k, m in enumerate(member):
        c = codes[m]
        c = c[(c >= 0) & (c < ncat)]
        cat[k] = np.bincount(c, minlength=ncat)
    return {
        "count": member.sum(axis=1).tolist(),
        "count_values": [int((m & ~np.isnan(values)).sum()) for m in member],
        "sum": [finite(v) for v in per_zone(np.sum, None)],
        "min": [finite(v) for v in per_zone(np.min, None)],
        "max": [finite(v) for v in per_zone(np.max, None)],
        "mean": [finite(v) for v in per_zone(lambda v: v.sum() / len(v), None)],
        "count_cat": cat.ravel().tolist(),
        "locate": first.tolist(),
    }


def nulls(a):
    """A list with null for NaN, which JSON has no literal for."""
    return [None if math.isnan(v) else v for v in a.tolist()]


def case_planar():
    rng = np.random.default_rng(5)
    zones = planar()
    g = np.arange(-2, 67) / 4
    gx, gy = np.meshgrid(g, g)
    x = np.concatenate([gx.ravel(), rng.uniform(-1, 17, 3000), [np.nan, 1.0]])
    y = np.concatenate([gy.ravel(), rng.uniform(-1, 17, 3000), [1.0, np.nan]])
    values = rng.integers(-64, 65, len(x)) / 16
    values[rng.random(len(x)) < 0.05] = np.nan
    codes = rng.integers(-1, 3, len(x))
    member = oracle(zones, x, y)
    assert member.sum() > 0 and (member.sum(axis=0) > 1).any()
    return {
        "zones": ragged(zones),
        "zone_coordinates": "cartesian",
        "point_coordinates": "cartesian",
        "x": nulls(x),
        "y": nulls(y),
        "values": nulls(values),
        "codes": codes.tolist(),
        "ncat": 3,
        "expected": expected(member, values, codes, 3),
    }


def case_geo():
    """Zones in degrees, points in Web Mercator metres: points land where their longitude and
    latitude would. Points stay clear of edges, where the round trip through metres rounds."""
    from datashader_rs import lnglat_to_meters

    rng = np.random.default_rng(6)
    zones = []
    for j in range(4):
        for i in range(6):
            lon, lat = -120 + 10 * i, 25 + 10 * j
            zones.append(box(lon, lat, lon + 10, lat + 10))
    lon = np.round(rng.uniform(-125, -55, 4000), 3) + 0.0005
    lat = np.round(rng.uniform(20, 70, 4000), 3) + 0.0005
    x, y = lnglat_to_meters(lon, lat)
    values = rng.integers(-64, 65, len(x)) / 16
    codes = rng.integers(0, 2, len(x))
    member = oracle(zones, lon, lat)
    return {
        "zones": ragged(zones),
        "zone_coordinates": "lnglat",
        "point_coordinates": "mercator",
        "x": x.tolist(),
        "y": y.tolist(),
        "values": values.tolist(),
        "codes": codes.tolist(),
        "ncat": 2,
        "expected": expected(member, values, codes, 2),
    }


def main():
    cases = {"planar": case_planar(), "geo": case_geo()}
    OUT.write_text(json.dumps(cases, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
