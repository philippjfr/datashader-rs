"""Points in polygons: datashader_rs zonal aggregation against a GeoPandas spatial join.

Two synthetic region sets over a CONUS-sized box in longitude and latitude: 3,000
county-sized Voronoi regions with boundaries densified to about a hundred vertices per edge
chain, and 50,000 small Voronoi regions. Points are a mixture of dense "cities" and a uniform
background. Each run reports building the zones, then counting the points per region, the
mean of a value column, count_cat of 5 categories, a 3-day time window out of 30, and the
same count on points stored as Web Mercator metres (converted back to degrees per point).
The baseline is ``geopandas.sjoin(points, regions, predicate="within")`` plus a group-by,
at 1e6 points only.

Run ``scripts/check-mem.sh 8`` first, then:

    scripts/browser-lock.sh --exclusive scripts/to.sh 3600 pixi run python benchmarks/zonal.py

``--n`` takes a comma-separated list of point counts (default ``1e6,1e7``); 1e8 needs about
5 GB and is meant for machines with room for it. ``--json`` writes the results.
"""

import argparse
import json
import statistics
import time
from functools import partial

import datashader_rs as rs
import numpy as np

BOX = (-125.0, 24.0, -66.0, 50.0)
DAY = 86_400_000
T0 = 1_700_000_000_000


def regions(n, spacing, seed):
    """n Voronoi regions clipped to BOX, their edges densified to ``spacing`` degrees."""
    import shapely

    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = BOX
    seeds = shapely.multipoints(np.c_[rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)])
    box = shapely.box(*BOX)
    cells = shapely.get_parts(shapely.voronoi_polygons(seeds, extend_to=box))
    cells = shapely.intersection(cells, box)
    cells = cells[shapely.get_type_id(cells) == shapely.GeometryType.POLYGON]
    return shapely.segmentize(cells, spacing)


def points(n, seed=7):
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = BOX
    k = n // 2
    centres = np.c_[rng.uniform(x0 + 2, x1 - 2, 200), rng.uniform(y0 + 2, y1 - 2, 200)]
    which = rng.integers(0, 200, k)
    x = np.concatenate([centres[which, 0] + rng.normal(0, 0.4, k), rng.uniform(x0, x1, n - k)])
    y = np.concatenate([centres[which, 1] + rng.normal(0, 0.3, k), rng.uniform(y0, y1, n - k)])
    v = rng.standard_normal(n)
    c = rng.integers(0, 5, n).astype(np.int32)
    t = T0 + np.floor(rng.random(n) * 30 * DAY).astype(np.int64)
    return x, y, v, c, t


def best_ms(fn, reps=5):
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1e3)
    return min(out), statistics.median(out)


def sjoin_ms(polys, x, y):
    import geopandas as gpd

    frame = gpd.GeoDataFrame(geometry=polys, crs="EPSG:4326")
    t0 = time.perf_counter()
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(x, y), crs="EPSG:4326")
    joined = gpd.sjoin(pts, frame, predicate="within")
    counts = joined.groupby("index_right").size().reindex(range(len(frame)), fill_value=0).to_numpy()
    return (time.perf_counter() - t0) * 1e3, counts


def run(name, polys, ns, baseline):
    import shapely

    vertices = int(shapely.get_num_coordinates(polys).sum())
    t0 = time.perf_counter()
    zones = rs.Zones(polys, coordinates="lnglat")
    build = (time.perf_counter() - t0) * 1e3
    w, h = zones.grid_shape
    print(
        f"\n{name}: {len(zones)} regions, {vertices / len(zones):.0f} vertices each, raster {w}x{h} "
        f"({zones.mixed_cells / (w * h):.1%} mixed cells, {zones.nbytes / 2**20:.0f} MB), built in {build:.0f} ms"
    )
    result = {"regions": len(zones), "vertices": vertices, "raster": [w, h], "build_ms": build, "runs": []}
    for n in ns:
        x, y, v, c, t = points(n)
        mx, my = rs.lnglat_to_meters(x, y)
        window = rs.TimeColumn(t, "ms")
        sel = window.select(T0 + 10 * DAY, T0 + 13 * DAY)
        row = {"n": n}
        cases = {
            "count": ((x, y), {}),
            "count_serial": ((x, y), {"parallel": False}),
            "mean": ((x, y, "mean", v), {}),
            "count_cat": ((x, y, "count_cat", c), {}),
            "window": ((x, y), {"selection": sel}),
            "mercator": ((mx, my), {"coordinates": "mercator"}),
        }
        for key, (args, kwargs) in cases.items():
            row[key] = best_ms(partial(zones.aggregate, *args, **kwargs), reps=2 if key == "count_serial" else 5)
        counts = zones.aggregate(x, y)
        if baseline and n <= 1_000_000:
            ms, ref = sjoin_ms(polys, x, y)
            row["sjoin"] = ms
            # sjoin's "within" leaves out points on edges; random floats never land on one.
            row["sjoin_agrees"] = bool(np.array_equal(ref, counts))
        print(
            f"  n={n:.0e}: count {row['count'][0]:.1f} ms (serial {row['count_serial'][0]:.0f}), "
            f"mean {row['mean'][0]:.1f}, count_cat {row['count_cat'][0]:.1f}, window {row['window'][0]:.1f}, "
            f"mercator points {row['mercator'][0]:.1f}"
            + (f"; sjoin {row['sjoin']:.0f} ms (agrees: {row['sjoin_agrees']})" if "sjoin" in row else "")
        )
        result["runs"].append(row)
        del x, y, v, c, t, mx, my, sel
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--n", default="1e6,1e7")
    p.add_argument("--no-baseline", action="store_true")
    p.add_argument("--json")
    args = p.parse_args()
    ns = [int(float(s)) for s in args.n.split(",")]
    out = {
        "counties": run("3,000 county-sized regions", regions(3000, 0.004, 1), ns, not args.no_baseline),
        "small": run("50,000 small regions", regions(50_000, 0.01, 2), ns, not args.no_baseline),
    }
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
