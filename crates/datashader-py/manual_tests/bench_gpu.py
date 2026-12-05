"""Benchmark datashader_rs.gpu (wgpu) against the Rust core with rayon.

    python manual_tests/bench_gpu.py --sizes 1e6 5e6

Prints median milliseconds per call for resident points (`Points.aggregate`), the one-shot
upload + aggregate path and the core in parallel, and checks each GPU grid against core.
The data's checksum is printed so runs on different machines can be compared.
"""

import argparse
import hashlib
import statistics
import time
from functools import partial

import datashader_rs
import datashader_rs.gpu as dg
import numpy as np

WIDTH, HEIGHT = 800, 600
RANGE = (0.0, 1.0)
RUNS = 15


def median_ms(fn, runs=RUNS):
    fn()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1e3


def agree(got, want, n):
    """Values are float32 on the GPU, and points within float32 rounding of a bin edge may
    move, about 1 in 4e4 at this scale, each changing two cells."""
    differ = ~np.isclose(got.astype(np.float64), want, rtol=1e-6, equal_nan=True)
    return differ.sum() <= 1e-4 * n


def data(n):
    rng = np.random.default_rng(0)
    x = rng.normal(0.5, 0.15, n)
    y = rng.normal(0.5, 0.15, n)
    v = rng.uniform(0, 100, n)
    codes = rng.integers(0, 8, n).astype(np.int32)
    digest = hashlib.sha256(b"".join(a.tobytes() for a in (x, y, v, codes))).hexdigest()[:12]
    return x, y, v, codes, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=float, nargs="+", default=[1e6, 5e6])
    parser.add_argument("--runs", type=int, default=RUNS)
    args = parser.parse_args()
    info = dg.device_info()
    print(f"adapter: {info['name']} ({info['backend']}, {info['driver_info']})")
    print(f"canvas {WIDTH}x{HEIGHT}, median of {args.runs} runs, milliseconds")
    print("| points | reduction | gpu resident | gpu one-shot | core parallel | resident x |")
    print("|---|---|---|---|---|---|")
    view = (RANGE, RANGE, WIDTH, HEIGHT)
    for size in args.sizes:
        n = int(size)
        x, y, v, codes, digest = data(n)
        print(f"<!-- n={n:.0e} sha256 {digest} -->")
        pts = dg.Points(x, y, values=v, codes=codes)
        for red in ["count", "sum", "mean", "max", "count_cat"]:
            if red == "count_cat":
                gpu = partial(pts.count_cat, 8, *view)
                once = partial(dg.points_count_cat, x, y, codes, 8, *view)
                cpu = partial(datashader_rs.points_count_cat, x, y, codes, 8, *view, parallel=True)
            else:
                vals = None if red == "count" else v
                gpu = partial(pts.aggregate, *view, red)
                once = partial(dg.points_aggregate, x, y, *view, red, values=vals)
                cpu = partial(
                    datashader_rs.points_aggregate, x, y, *view, red, values=vals, parallel=True
                )
            ok = agree(gpu(), cpu(), n)
            t_gpu = median_ms(gpu, args.runs)
            t_once = median_ms(once, max(3, args.runs // 3))
            t_cpu = median_ms(cpu, args.runs)
            flag = "" if ok else " (MISMATCH)"
            print(
                f"| {n:.0e} | {red}{flag} | {t_gpu:.2f} | {t_once:.1f} | {t_cpu:.2f} "
                f"| {t_cpu / t_gpu:.1f}x |"
            )


if __name__ == "__main__":
    main()
