"""Compare warmed Canvas.polygons and geometry Canvas.points calls before and after registration.

Each input is timed through datashader with a spatialpandas and a GeoPandas frame, both with
and without ``register()``, and through ``polygons_aggregate``/``multipoints_aggregate`` on
prebuilt buffers, serial and parallel. GeoPandas calls include datashader's spatial index
query, which runs before either pipeline.
"""

import argparse
from timeit import repeat

import datashader as ds
import datashader_rs as rs
import geopandas as gpd
import numpy as np
import pyarrow as pa
import shapely
import spatialpandas as sp
from datashader_rs.datashader import accelerated

SIZE = (800, 600)
RANGE = ((0.0, 1.0), (0.0, 1.0))


def stars(rng, centres, radius, vertices):
    """Closed counterclockwise star polygons, one per centre, as (coords, ring offsets)."""
    n = len(centres)
    counts = rng.integers(*vertices, n)
    offsets = np.r_[0, (counts + 1).cumsum()]
    row = np.repeat(np.arange(n), counts + 1)
    k = np.arange(offsets[-1]) - offsets[row]
    angle = 2 * np.pi * (k % np.repeat(counts, counts + 1)) / np.repeat(counts, counts + 1)
    r = radius[row] * rng.uniform(0.6, 1.0, len(row))
    closing = k == np.repeat(counts, counts + 1)
    first = offsets[:-1][row[closing]]
    xy = np.column_stack([centres[row, 0] + r * np.cos(angle), centres[row, 1] + r * np.sin(angle)])
    xy[closing] = xy[first]
    return xy, offsets


def frames(xy, rings, kind):
    """The same polygons (one ring each) or multipoints as spatialpandas and GeoPandas frames."""
    n = len(rings) - 1
    v = np.random.default_rng(7).normal(size=n)
    flat = pa.array(xy.ravel())
    if kind == "polygon":
        ring_lists = pa.ListArray.from_arrays(pa.array(2 * rings, pa.int32()), flat)
        spa = sp.geometry.PolygonArray(pa.ListArray.from_arrays(pa.array(np.arange(n + 1), pa.int32()), ring_lists))
        geoms = shapely.from_ragged_array(shapely.GeometryType.POLYGON, xy, (rings, np.arange(n + 1)))
    else:
        spa = sp.geometry.MultiPointArray(pa.ListArray.from_arrays(pa.array(2 * rings, pa.int32()), flat))
        geoms = shapely.from_ragged_array(shapely.GeometryType.MULTIPOINT, xy, (rings,))
    return (
        sp.GeoDataFrame(dict(geometry=spa, v=v)),
        gpd.GeoDataFrame(dict(v=v), geometry=geoms),
        v,
    )


def best(f):
    return min(repeat(f, number=1, repeat=3)) * 1000


def bench(label, xy, rings, kind, reduction):
    sdf, gdf, v = frames(xy, rings, kind)
    canvas = ds.Canvas(*SIZE, *RANGE)
    agg = ds.count() if reduction == "count" else getattr(ds, reduction)("v")
    values = None if reduction == "count" else v
    if kind == "polygon":
        offsets = [rings, np.arange(len(rings), dtype=rings.dtype)]

        def draw(df):
            return canvas.polygons(df, "geometry", agg).values

        aggregate = rs.polygons_aggregate
    else:
        offsets = [rings]

        def draw(df):
            return canvas.points(df, geometry="geometry", agg=agg).values

        aggregate = rs.multipoints_aggregate

    def direct(parallel=True):
        return aggregate((xy, offsets), *RANGE, *SIZE, reduction, values, parallel=parallel)

    def check(grid):
        if reduction == "count":
            np.testing.assert_array_equal(grid, expected)
        else:
            np.testing.assert_allclose(grid, expected, rtol=1e-12, atol=1e-12)

    expected = draw(sdf)
    row = dict(input=label, vertices=len(xy))
    row["datashader spatialpandas"] = best(lambda: draw(sdf))
    check(draw(gdf))
    row["datashader GeoPandas"] = best(lambda: draw(gdf))
    with accelerated():
        check(draw(sdf))
        row["registered spatialpandas"] = best(lambda: draw(sdf))
        check(draw(gdf))
        row["registered GeoPandas"] = best(lambda: draw(gdf))
    check(direct(False))
    row["direct serial"] = best(lambda: direct(False))
    check(direct())
    row["direct parallel"] = best(direct)
    print(
        f"{label} ({len(xy)} vertices): "
        + ", ".join(f"{k} {row[k]:.1f} ms" for k in list(row)[2:])
        + f"; spatialpandas {row['datashader spatialpandas'] / row['registered spatialpandas']:.1f}x,"
        f" GeoPandas {row['datashader GeoPandas'] / row['registered GeoPandas']:.1f}x",
        flush=True,
    )
    return row


def regions(rng, n):
    """n star-shaped regions of 16 to 48 vertices on a jittered grid over the canvas; neighbours
    can overlap or leave gaps."""
    side = int(np.ceil(np.sqrt(n)))
    i = np.arange(n)
    centres = (np.column_stack([i % side, i // side]) + 0.5 + rng.uniform(-0.2, 0.2, (n, 2))) / side
    return stars(rng, centres, np.full(n, 0.7 / side), (16, 49))


def small(rng, n):
    """n triangles to hexagons of 0.5 to 3 pixels radius, placed uniformly."""
    return stars(rng, rng.random((n, 2)), rng.uniform(0.5, 3.0, n) / SIZE[0], (3, 7))


def multipoints(rng, n):
    counts = rng.integers(1, 10, n)
    rings = np.r_[0, counts.cumsum()]
    return rng.random((rings[-1], 2)), rings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regions", type=int, default=100_000)
    parser.add_argument("--small", type=int, default=1_000_000)
    parser.add_argument("--multipoints", type=int, default=1_000_000)
    parser.add_argument("--reduction", choices=["count", "sum", "mean"], default="count")
    args = parser.parse_args()
    print(f"datashader {ds.__version__}, {args.reduction}, {SIZE[0]}x{SIZE[1]}, best of 3 after warmup")
    rows = [
        bench(f"{args.regions} regions", *regions(np.random.default_rng(1), args.regions), "polygon", args.reduction),
        bench(f"{args.small} small polygons", *small(np.random.default_rng(2), args.small), "polygon", args.reduction),
        bench(
            f"{args.multipoints} multipoints",
            *multipoints(np.random.default_rng(3), args.multipoints),
            "multipoint",
            args.reduction,
        ),
    ]
    keys = list(rows[0])
    print("| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for row in rows:
        print("| " + " | ".join(f"{row[k]:.1f}" if isinstance(row[k], float) else str(row[k]) for k in keys) + " |")
