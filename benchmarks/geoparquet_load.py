"""Open and first aggregation of GeoParquet points (native and WKB encodings) against the x/y
column path of `write_parquet`, at 1e7 points by default.

    scripts/check-mem.sh 8
    scripts/browser-lock.sh --exclusive scripts/to.sh 1800 \\
        pixi run -e rust python benchmarks/geoparquet_load.py [n]

Needs pyarrow, geopandas and shapely (pip-installed as in CI). Files go to a temporary
directory; each is timed in a fresh process so that opening it starts from a cold reader
(the OS page cache stays warm from writing it).
"""

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

VIEW = {"x_range": [-1.2e6, 3.4e6], "y_range": [4.2e6, 8.5e6], "width": 800, "height": 600, "reduction": "count"}
# VIEW moved by a tenth of its width, so that no reader answers it from the last request.
PANNED = {**VIEW, "x_range": [-0.74e6, 3.86e6]}
ZOOM = {"x_range": [2.5e5, 3.5e5], "y_range": [6.2e6, 6.3e6], "width": 800, "height": 600, "reduction": "count"}


def points(n, seed=0):
    """Clustered points over Europe: towns of different sizes, in degrees."""
    rng = np.random.default_rng(seed)
    centres = np.column_stack([rng.uniform(-8, 28, 200), rng.uniform(36, 58, 200)])
    town = rng.choice(200, n, p=rng.dirichlet(np.ones(200) * 0.5))
    spread = rng.uniform(0.05, 1.5, 200)[town]
    lon = centres[town, 0] + rng.normal(0, 1, n) * spread
    lat = centres[town, 1] + rng.normal(0, 1, n) * spread
    return lon, lat, rng.normal(size=n)


def write(n, tmp):
    import datashader_rs as rs
    import geopandas as gpd
    import pyarrow as pa
    import pyarrow.parquet as pq
    import shapely

    lon, lat, v = points(n)
    paths = {}
    t = time.perf_counter()
    paths["xy (write_parquet)"] = tmp / "xy.parquet"
    rs.write_parquet(paths["xy (write_parquet)"], lon, lat, {"v": v})
    geom = rs.Geometry("point", lon, lat, [], None, "lnglat")
    paths["GeoParquet native (write_geoparquet)"] = tmp / "native.parquet"
    rs.write_geoparquet(paths["GeoParquet native (write_geoparquet)"], geom, {"v": v})
    # Hilbert-sorted rows so that WKB files prune as well as the others.
    order = np.asarray(rs.RowOrder.hilbert(*rs.lnglat_to_meters(lon, lat)).order, dtype=np.int64)
    lon, lat, v = lon[order], lat[order], v[order]
    gdf = gpd.GeoDataFrame({"v": v}, geometry=shapely.points(lon, lat), crs="EPSG:4326")
    paths["GeoParquet WKB (GeoPandas, snappy)"] = tmp / "wkb.parquet"
    gdf.to_parquet(paths["GeoParquet WKB (GeoPandas, snappy)"], row_group_size=65536, write_covering_bbox=True)
    paths["GeoParquet geoarrow (GeoPandas, snappy)"] = tmp / "geoarrow.parquet"
    gdf.to_parquet(paths["GeoParquet geoarrow (GeoPandas, snappy)"], row_group_size=65536, geometry_encoding="geoarrow")
    # The same WKB uncompressed, PLAIN and version 1 pages: read without pyarrow.
    table = pq.read_table(paths["GeoParquet WKB (GeoPandas, snappy)"])
    paths["GeoParquet WKB (uncompressed)"] = tmp / "wkb_plain.parquet"
    pq.write_table(
        table,
        paths["GeoParquet WKB (uncompressed)"],
        row_group_size=65536,
        compression="none",
        use_dictionary=False,
        data_page_version="1.0",
        data_page_size=1 << 30,
    )
    del gdf, table, pa
    print(f"wrote {n:,} points to {len(paths)} files in {time.perf_counter() - t:.1f} s", file=sys.stderr)
    return paths


def run_one(path):
    import resource

    from datashader_rs import read_parquet
    from datashader_rs.geoparquet import is_geoparquet
    from datashader_rs.server import AggregationService

    t0 = time.perf_counter()
    # write_parquet records no CRS: its longitude and latitude are named here.
    svc = AggregationService.from_parquet(path if is_geoparquet(path) else read_parquet(path, coordinates="lnglat"))
    t1 = time.perf_counter()
    full = svc.aggregate(VIEW)
    t2 = time.perf_counter()
    svc.aggregate(PANNED)
    t3 = time.perf_counter()
    zoom = svc.aggregate(ZOOM)
    t4 = time.perf_counter()
    p = svc.points
    engine = getattr(getattr(p, "file", None), "engine", "native")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20 if sys.platform == "darwin" else 1 << 10)
    return {
        "open_s": t1 - t0,
        "first_s": t2 - t1,
        "panned_s": t3 - t2,
        "zoom_s": t4 - t3,
        "total": int(full.sum()),
        "zoom_total": int(zoom.sum()),
        "engine": engine,
        "rss_mb": rss,
        "size_mb": Path(path).stat().st_size / 1e6,
    }


def run_memory(n):
    import resource

    from datashader_rs.server import AggregationService

    lon, lat, v = points(n)
    t0 = time.perf_counter()
    svc = AggregationService(lon, lat, coordinates="lnglat")
    t1 = time.perf_counter()
    full = svc.aggregate(VIEW)
    t2 = time.perf_counter()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20 if sys.platform == "darwin" else 1 << 10)
    return {"open_s": t1 - t0, "first_s": t2 - t1, "total": int(full.sum()), "engine": "-", "rss_mb": rss}


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        print(json.dumps(run_one(sys.argv[2])))
        return
    if len(sys.argv) > 2 and sys.argv[1] == "--memory":
        print(json.dumps(run_memory(int(float(sys.argv[2])))))
        return
    n = int(float(sys.argv[1])) if len(sys.argv) > 1 else 10_000_000
    with tempfile.TemporaryDirectory() as tmp:
        paths = write(n, Path(tmp))
        rows = {}
        for name, path in paths.items():
            out = subprocess.run([sys.executable, __file__, "--one", str(path)], capture_output=True, text=True)
            if out.returncode:
                raise RuntimeError(out.stderr)
            rows[name] = json.loads(out.stdout)
    out = subprocess.run([sys.executable, __file__, "--memory", str(n)], capture_output=True, text=True, check=True)
    rows["x/y in memory (AggregationService)"] = json.loads(out.stdout)
    print(f"\n{n:,} points, {VIEW['width']}x{VIEW['height']} count of the whole extent\n")
    print("| source | engine | file MB | open s | first aggregate s | panned view s | zoomed view s | peak RSS MB |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for name, r in rows.items():
        size = f"{r['size_mb']:.0f}" if "size_mb" in r else "-"
        panned = f"{r['panned_s']:.3f}" if "panned_s" in r else "-"
        zoom = f"{r['zoom_s']:.3f}" if "zoom_s" in r else "-"
        print(
            f"| {name} | {r['engine']} | {size} | {r['open_s']:.3f} | {r['first_s']:.3f} | {panned} | {zoom} "
            f"| {r['rss_mb']:.0f} |"
        )
    totals = {r["total"] for r in rows.values()}
    print(f"\ncounts agree: {len(totals) == 1} ({sorted(totals)})")


if __name__ == "__main__":
    main()
