"""Compare accumulator layouts and partitioning strategies side by side.

One result per (points, distribution, canvas, reduction, mode) configuration, with one time
per strategy in milliseconds. Strategies are timed round-robin and the minimum over the
repeats is kept, so slow drift on a busy machine hits every strategy alike. `auto` is
recorded with the strategy it resolved to.

Results are appended to a JSONL file after every configuration and configurations already in
it are skipped, so an interrupted run resumes where it stopped. Data is generated in chunks
into preallocated arrays, and a run refuses to start if the estimated peak memory (input,
tiled partition buffers, outputs) does not fit in the available memory.

    pixi run python benchmarks/cpu/bench_layout.py --sizes 1e7 --canvases 600 --reductions count mean
    pixi run python benchmarks/cpu/bench_layout.py --report          # print the recorded results as a table
"""

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import datashader_rs
import numpy as np

PROC_MEMINFO = Path("/proc/meminfo")

RANGE = (0.0, 1.0)
RESULTS = Path(__file__).with_name("bench_layout_results.jsonl")
CHUNK = 1 << 22
# Sizes of 5e7 and above are only allowed for one count-only run when this much memory is free.
HUGE = 5e7
HUGE_FREE_BYTES = 8e9
# Leave this much of the available memory untouched.
HEADROOM = 0.5

STRATEGIES = {
    "count": ["grid", "grid_u8", "tiled", "auto"],
    "mean": ["grid", "grid_packed", "grid_u8", "tiled", "auto"],
    "sum": ["grid", "tiled", "auto"],
    "min": ["grid", "tiled", "auto"],
    "max": ["grid", "tiled", "auto"],
}
DISTS = ["uniform", "blobs", "hot", "sorted_x", "sorted_y"]


def available_bytes():
    """Available memory in bytes: MemAvailable on Linux, free + inactive + speculative on macOS."""
    if sys.platform.startswith("linux"):
        for line in PROC_MEMINFO.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
        raise RuntimeError(f"MemAvailable not found in {PROC_MEMINFO}")
    out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    page = int(out.split("page size of ")[1].split()[0])
    pages = {line.split(":")[0]: int(line.split(":")[1].strip(" .\n")) for line in out.splitlines()[1:] if ":" in line}
    return page * sum(pages[k] for k in ("Pages free", "Pages inactive", "Pages speculative"))


def estimate_peak(n, canvas, red, threads):
    """Upper bound in bytes: input arrays, tiled buffers (two sets, Vec slack), outputs."""
    inputs = n * 8 * (3 if red != "count" else 2)
    round_points = min(max(n // 10, 1 << 20), 4 << 20)
    buffers = 2 * 2 * round_points * 12
    grids = threads * canvas * canvas * 12
    return inputs + buffers + grids + 3 * canvas * canvas * 8


def fill_blobs(x, y, rng, sigma, background, centers=8):
    """Gaussian blobs at fixed centers plus a uniform background, clipped to the range."""
    mu = rng.uniform(0.2, 0.8, (centers, 2))
    sig = sigma * rng.uniform(0.5, 1.5, centers)
    for s in range(0, len(x), CHUNK):
        m = min(CHUNK, len(x) - s)
        k = rng.integers(0, centers, m)
        xs = rng.normal(mu[k, 0], sig[k])
        ys = rng.normal(mu[k, 1], sig[k])
        bg = rng.random(m) < background
        xs[bg], ys[bg] = rng.random((2, bg.sum()))
        np.clip(xs, 0, 1, out=x[s : s + m])
        np.clip(ys, 0, 1, out=y[s : s + m])


def sort_in_place(x, y, key):
    """Sort both arrays by `key` (x or y) with one temporary index array."""
    order = np.argsort(key, kind="stable")
    for a in (x, y):
        a[:] = a[order]


def make(dist, n, with_values, seed=0):
    rng = np.random.default_rng(seed)
    x, y = np.empty(n), np.empty(n)
    v = np.empty(n) if with_values else None
    if dist == "uniform":
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            x[s:e], y[s:e] = rng.random(e - s), rng.random(e - s)
    elif dist == "blobs":
        fill_blobs(x, y, rng, 0.05, 0.02)
    elif dist == "hot":
        fill_blobs(x, y, rng, 0.002, 0.01, centers=2)  # a few pixels get most points
    elif dist in ("sorted_x", "sorted_y"):
        fill_blobs(x, y, rng, 0.05, 0.02)
        sort_in_place(x, y, x if dist == "sorted_x" else y)
    else:
        raise SystemExit(f"unknown distribution {dist}")
    if with_values:
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            v[s:e] = rng.random(e - s)
    return x, y, v


def time_round_robin(calls, repeats):
    best = dict.fromkeys(calls, float("inf"))
    for _ in range(repeats):
        for name, fn in calls.items():
            start = time.perf_counter()
            fn()
            best[name] = min(best[name], time.perf_counter() - start)
    return best


def run_config(data, canvas, red, mode, names, repeats):
    x, y, v = data
    parallel = mode == "parallel"
    values = None if red == "count" else v

    def call(name, parallel=parallel):
        return datashader_rs.points_aggregate(
            x, y, RANGE, RANGE, canvas, canvas, red, values, parallel=parallel, strategy=name
        )

    ref = call("grid", parallel=False)
    for name in names:  # warm-up and correctness check
        np.testing.assert_allclose(call(name), ref, rtol=1e-9, equal_nan=True)
    del ref
    times = time_round_robin({name: lambda name=name: call(name) for name in names}, repeats)
    picked = datashader_rs.auto_strategy(x, y, RANGE, RANGE, canvas, canvas, red, parallel=parallel)
    return {k: round(t * 1e3, 3) for k, t in times.items()}, picked


def key_of(r):
    return (r["n"], r["dist"], r["canvas"], r["red"], r["mode"])


def load(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def fmt(r):
    cols = " ".join(f"{k}[{r['auto']}]={t:.1f}" if k == "auto" else f"{k}={t:.1f}" for k, t in r["ms"].items())
    base = r["ms"].get("grid") or next(iter(r["ms"].values()))
    best = min(r["ms"], key=r["ms"].get)
    return (
        f"{r['n']:.0e} {r['dist']:<8} {r['canvas']:>4}^2 {r['red']:<5} {r['mode']:<8} {cols} "
        f"| best={best} {base / r['ms'][best]:.2f}x"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", type=float, nargs="+", default=[5e6])
    p.add_argument("--canvases", type=int, nargs="+", default=[100, 600, 2000])
    p.add_argument("--dists", nargs="+", default=DISTS)
    p.add_argument("--reductions", nargs="+", default=["count", "mean"])
    p.add_argument("--modes", nargs="+", default=["parallel"], choices=["serial", "parallel"])
    p.add_argument("--strategies", nargs="+", help="override the per-reduction defaults")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--report", action="store_true", help="print recorded results and exit")
    args = p.parse_args()

    done = {key_of(r): r for r in load(args.results)}
    if args.report:
        for r in done.values():
            print(fmt(r))
        return

    threads = int(os.environ.get("RAYON_NUM_THREADS", os.cpu_count() or 1))
    for size in args.sizes:
        n = int(size)
        if n >= HUGE and (args.reductions != ["count"] or len(args.dists) != 1):
            raise SystemExit("sizes of 5e7 and above are limited to one count-only distribution")
        for dist in args.dists:
            todo = [
                (c, red, mode)
                for c in args.canvases
                for red in args.reductions
                for mode in args.modes
                if (n, dist, c, red, mode) not in done
            ]
            if not todo:
                continue
            with_values = any(red != "count" for _, red, _ in todo)
            peak = max(estimate_peak(n, c, red, threads) for c, red, _ in todo)
            free = available_bytes()
            if n >= HUGE and free < HUGE_FREE_BYTES:
                raise SystemExit(f"only {free / 1e9:.1f} GB available, need {HUGE_FREE_BYTES / 1e9:.0f} GB for {n:.0e}")
            if peak > HEADROOM * free:
                print(
                    f"skip {n:.0e} {dist}: peak {peak / 1e9:.1f} GB exceeds {HEADROOM:.0%} of {free / 1e9:.1f} GB free"
                )
                continue
            data = make(dist, n, with_values)
            for canvas, red, mode in todo:
                names = args.strategies or STRATEGIES[red]
                ms, picked = run_config(data, canvas, red, mode, names, args.repeats)
                r = {
                    "n": n, "dist": dist, "canvas": canvas, "red": red, "mode": mode,
                    "ms": ms, "auto": picked, "est_peak_gb": round(peak / 1e9, 2),
                }  # fmt: skip
                with args.results.open("a") as f:
                    f.write(json.dumps(r) + "\n")
                done[key_of(r)] = r
                print(fmt(r), flush=True)
            del data
            gc.collect()


if __name__ == "__main__":
    main()
