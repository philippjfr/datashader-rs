"""Pyramid preview against the exact aggregate, per zoom level, on the NYC taxi drop-offs.

    pixi run -e rust python crates/datashader-py/manual_tests/bench_preview.py [rows]

Uses the first ``rows`` (default 1e7) drop-offs from ~/data/nyc_taxi, plus a synthetic
5-category column (count_cat, the census case). Reports the pyramid build time and size, and per
view the encoded preview and exact aggregate (median of 5) with their bytes.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from datashader_rs import AggregationService

DATA = Path.home() / "data" / "nyc_taxi"
rows = int(float(sys.argv[1])) if len(sys.argv) > 1 else 10_000_000
x = np.load(DATA / "dropoff_x.npy", mmap_mode="r")[:rows].astype(np.float32)
y = np.load(DATA / "dropoff_y.npy", mmap_mode="r")[:rows].astype(np.float32)
ok = np.isfinite(x) & np.isfinite(y) & (np.abs(x + 8.235e6) < 1e5) & (np.abs(y - 4.975e6) < 1e5)
x, y = np.ascontiguousarray(x[ok]), np.ascontiguousarray(y[ok])
cat = pd.Categorical.from_codes(
    (np.arange(len(x)) * 2654435761 % 5).astype(np.int32), list("wbaho")
)
W, H = 1600, 1000
cx, cy = -8_235_000, 4_975_000
VIEWS = {
    "region (200 km)": 100_000,
    "city (40 km)": 20_000,
    "borough (10 km)": 5_000,
    "neighbourhood (2 km)": 1_000,
}


def median_ms(f, n=5):
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        out = f()
        ts.append((time.perf_counter() - t) * 1e3)
    return float(np.median(ts)), out


svc = AggregationService(x, y, {"cat": cat}, origin="min", pyramid_budget=512 << 20)
print(f"{len(x):,} points, view {W}x{H}")
for red, col in (("count", None), ("count_cat", "cat")):
    t = time.perf_counter()
    p = svc.pyramid(red, col)
    print(
        f"\n{red}: pyramid build {time.perf_counter() - t:.2f} s, "
        f"2^{p.bits} cells a side, {p.nbytes / 2**20:.0f} MB"
    )
    print("| view | preview ms | preview KB | exact ms | exact KB |")
    print("|---|---:|---:|---:|---:|")
    for name, half in VIEWS.items():
        req = {
            "id": 1,
            "x_range": [cx - half, cx + half],
            "y_range": [cy - half * H / W, cy + half * H / W],
            "width": W,
            "height": H,
            "reduction": red,
            "column": col,
        }
        pm, pb = median_ms(lambda req=req: svc.preview(req, min_rows=0))
        em, eb = median_ms(lambda req=req: svc.handle(req))
        pv = f"{pm:.1f} | {len(pb) / 1e3:.0f}" if pb is not None else "none | "
        print(f"| {name} | {pv} | {em:.1f} | {len(eb) / 1e3:.0f} |")
