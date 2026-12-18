"""Time selected-only frames over resident synthetic vessel tracks (CPU).

scripts/check-mem.sh 8 && scripts/browser-lock.sh --exclusive scripts/to.sh 180 \
    pixi run python benchmarks/bokeh/bench_highlight.py --rows 100000000
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from datashader_rs import AggregationService

POINTS_PER_VESSEL = 2000


def make_tracks(n):
    """Random-walk vessel tracks starting near a few 'ports', in lon/lat degrees."""
    rng = np.random.default_rng(42)
    vessels = n // POINTS_PER_VESSEL
    ports = np.array(
        [
            [4.0, 52.0],
            [103.8, 1.3],
            [121.5, 31.2],
            [-74.0, 40.7],
            [32.5, 30.0],
            [-79.6, 9.0],
            [-1.0, 50.5],
            [139.8, 35.6],
            [55.3, 25.3],
            [-118.2, 33.7],
            [18.4, -33.9],
            [151.2, -33.8],
        ]
    )
    start = ports[rng.integers(0, len(ports), vessels)] + rng.normal(0, 3, (vessels, 2))
    heading = rng.uniform(0, 2 * np.pi, vessels)
    speed = rng.uniform(0.005, 0.05, vessels)
    x = np.empty((vessels, POINTS_PER_VESSEL), dtype=np.float32)
    y = np.empty((vessels, POINTS_PER_VESSEL), dtype=np.float32)
    turn = rng.normal(0, 0.05, (vessels, POINTS_PER_VESSEL)).astype(np.float32)
    turn = np.cumsum(turn, axis=1) + heading.astype(np.float32)[:, None]
    np.multiply(np.cos(turn), speed[:, None], out=x)
    np.multiply(np.sin(turn), speed[:, None], out=y)
    np.cumsum(x, axis=1, out=x)
    np.cumsum(y, axis=1, out=y)
    x += start[:, 0:1]
    y += start[:, 1:2]
    x = ((x + 180) % 360) - 180
    np.clip(y, -85, 85, out=y)
    vtype = np.repeat(rng.integers(0, 10, vessels).astype(np.int8), POINTS_PER_VESSEL)
    return x.ravel(), y.ravel(), vtype


def lasso(cx, cy, r, vertices, seed=1):
    """A star-shaped, lasso-like polygon around (cx, cy)."""
    rng = np.random.default_rng(seed)
    ang = np.sort(rng.uniform(0, 2 * np.pi, vertices))
    rad = r * rng.uniform(0.6, 1.0, vertices)
    return np.column_stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)])


def measure(service, agg, output):
    req = dict(id=1, x_range=(-180, 180), y_range=(-90, 90), width=1200, height=600, reduction=agg)
    if agg == "count_cat":
        req["column"] = "kind"
    base = service.handle(req)
    print(agg, "base bytes", len(base))
    if output:
        (output / f"{agg}-base.bin").write_bytes(base)
    for name, args in [("small", (-1, 50.5, 2, 32)), ("large", (60, 20, 75, 32))]:
        ring = lasso(*args, seed=1 if name == "small" else 3).tolist()
        polygon = dict(type="Polygon", coordinates=[[*ring, ring[0]]])
        predicates = [dict(field="x", y="y", op="within", values=[polygon])]
        samples = []
        for _ in range(6):
            t0 = time.perf_counter()
            selection = service.select_predicates(predicates)
            t1 = time.perf_counter()
            overlay = service.aggregate(req, mask=selection)
            t2 = time.perf_counter()
            payload = service.encode(overlay, req)
            t3 = time.perf_counter()
            samples.append([t1 - t0, t2 - t1, t3 - t2, t3 - t0])
        times = np.median(samples[1:], axis=0) * 1000
        print(name, selection.count(), "rows", len(payload), "bytes; select, bin, encode, total ms:", times.round(2))
        if output:
            (output / f"{agg}-{name}.bin").write_bytes(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1_000_000, help="Rounded down to whole tracks of 2,000 points")
    parser.add_argument("--output", type=Path, help="Optional directory for replaying the encoded frames")
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    x, y, kind = make_tracks(args.rows)
    service = AggregationService(x, y, {"kind": pd.Categorical.from_codes(kind, range(10))})
    print(len(service), "rows; index bytes", service.index.nbytes)
    for agg in ("count", "count_cat"):
        measure(service, agg, args.output)


if __name__ == "__main__":
    main()
