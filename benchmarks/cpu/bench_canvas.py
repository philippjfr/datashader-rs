"""ds.Canvas.points with and without datashader_rs.datashader.register(), end to end.

Both columns time the same ``cvs.points(df, "x", "y", agg)`` call, including datashader's
own per-call work (column selection, schema, ranges, finalize); datashader is warmed up first
so numba compilation is not counted.
"""

import argparse
import time
from functools import partial

import datashader as ds
import datashader_rs.datashader as dsr
import numpy as np
import pandas as pd
import xarray as xr

RANGE = (-4.0, 4.0)


def median_of(fn, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def frame(n):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "y": rng.normal(size=n),
            "v": rng.uniform(size=n),
            "c": pd.Categorical.from_codes(rng.integers(0, 8, n), list("abcdefgh")),
        }
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=float, nargs="+", default=[1e5, 1e6, 1e7])
    parser.add_argument("--canvases", nargs="+", default=["800x600", "2000x1500"])
    parser.add_argument("--repeats", type=int, default=21)
    args = parser.parse_args()

    aggs = {"count": ds.count, "mean": lambda: ds.mean("v"), "by(count)": lambda: ds.by("c")}
    header = f"{'points':>7} {'canvas':>10} {'agg':>10} {'datashader':>11} {'registered':>11}"
    print(f"{header} {'x':>6}")
    for size in args.sizes:
        df = frame(int(size))
        for canvas in args.canvases:
            w, h = map(int, canvas.split("x"))
            cvs = ds.Canvas(w, h, x_range=RANGE, y_range=RANGE)
            for name, agg in aggs.items():
                run = partial(cvs.points, df, "x", "y", agg())
                want = run()
                t_ds = median_of(run, args.repeats)
                with dsr.accelerated():
                    got = run()
                    t_rs = median_of(run, args.repeats)
                xr.testing.assert_allclose(got, want, rtol=1e-9)
                print(
                    f"{size:>7.0e} {canvas:>10} {name:>10} {t_ds * 1e3:>9.1f}ms "
                    f"{t_rs * 1e3:>9.1f}ms {t_ds / t_rs:>5.1f}x",
                    flush=True,
                )


if __name__ == "__main__":
    main()
