"""Python datashader (numba) on the 1e8-point dataset: count, mean and count_cat.

python bench_datashader.py [--n N] [--dask] [--mem]

Median of 5 after a warm-up, per canvas, on f64 and f32 coordinates. With --dask the same
frame is split into one partition per core and run on dask's threaded scheduler. With --mem
(run with MALLOC_MMAP_THRESHOLD_=65536) each call runs once and its extra peak RSS is printed.
"""

import argparse
import os
import statistics
import sys
import time

import datashader as ds
import numpy as np
import pandas as pd

CANVASES = [(800, 600), (1600, 1200)]
RANGE = (-8.0, 8.0)
DATA = os.path.expanduser(os.environ.get("BENCH_DATA", "~/scratch/bench-1e8"))


def status(key):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(key):
                return int(line.split()[1]) / 1024
    return float("nan")


def extra_peak_mb(fn):
    base = status("VmRSS:")
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")
    fn()
    return status("VmHWM:") - base


def median_ms(fn, reps=5):
    fn()
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1e3)
    return statistics.median(times)


def load(name, n):
    return np.load(os.path.join(DATA, f"{name}.npy"), mmap_mode="r")[:n].copy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=float, default=None)
    p.add_argument("--dask", action="store_true")
    p.add_argument("--mem", action="store_true")
    args = p.parse_args()
    n = int(args.n) if args.n else None
    print(
        f"datashader {ds.__version__}, pandas {pd.__version__}, numpy {np.__version__}, "
        f"python {sys.version.split()[0]}, {os.cpu_count()} CPUs"
    )
    v = load("v_f64", n)
    cat = pd.Categorical.from_codes(
        load("cat_i32", n), categories=[f"c{i}" for i in range(10)]
    )
    for dtype in ["f64", "f32"]:
        df = pd.DataFrame(
            {"x": load(f"x_{dtype}", n), "y": load(f"y_{dtype}", n), "v": v, "cat": cat}
        )
        label = f"{dtype}, {len(df)} points"
        if args.dask:
            import dask
            import dask.dataframe as dd

            dask.config.set(scheduler="threads")
            df = dd.from_pandas(df, npartitions=os.cpu_count()).persist()
            label += f", dask {dask.__version__} ({os.cpu_count()} partitions, threads)"
        print(f"\n### {label}\n")
        col = "extra peak MB" if args.mem else "ms"
        print(f"| canvas | reduction | {col} |\n|---|---|---:|")
        for w, h in CANVASES:
            cvs = ds.Canvas(w, h, x_range=RANGE, y_range=RANGE)
            for name, agg in [
                ("count", ds.count()),
                ("mean", ds.mean("v")),
                ("count_cat(10)", ds.count_cat("cat")),
            ]:

                def fn(agg=agg, cvs=cvs, df=df):
                    return cvs.points(df, "x", "y", agg=agg)

                try:
                    if args.mem:
                        fn()
                        val = f"{extra_peak_mb(fn):.0f}"
                    else:
                        val = f"{median_ms(fn):.0f}"
                except Exception as e:  # noqa: BLE001 (report the failure point instead of skipping)
                    val = f"fails: {type(e).__name__}: {e}"
                print(f"| {w}x{h} | {name} | {val} |", flush=True)
        del df
    print(f"\npeak RSS {status('VmHWM:'):.0f} MB")


if __name__ == "__main__":
    main()
