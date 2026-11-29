"""Compare datashader_rs (serial and rayon) against datashader's numba kernel."""

import argparse
import time
from functools import partial

import datashader as ds
import datashader_rs
import numpy as np
import pandas as pd

WIDTH = HEIGHT = 600
RANGE = (0.0, 1.0)
REPEATS = 3


def best_of(fn, repeats=REPEATS):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


def run(n):
    rng = np.random.default_rng(0)
    x, y, v = rng.random(n), rng.random(n), rng.random(n)
    df = pd.DataFrame({"x": x, "y": y, "v": v})
    cvs = ds.Canvas(WIDTH, HEIGHT, x_range=RANGE, y_range=RANGE)

    rows = []
    for name, agg, values in [("count", ds.count(), None), ("mean", ds.mean("v"), v)]:
        run_ds = partial(cvs.points, df, "x", "y", agg=agg)
        run_rs = partial(
            datashader_rs.points_aggregate, x, y, RANGE, RANGE, WIDTH, HEIGHT, name, values
        )

        run_ds()  # warm up numba compilation
        t_ds = best_of(run_ds)
        t_serial = best_of(partial(run_rs, parallel=False))
        t_par = best_of(partial(run_rs, parallel=True))
        np.testing.assert_allclose(run_rs(parallel=True), run_ds().values, rtol=1e-9)
        rows.append((n, name, t_ds, t_serial, t_par))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=float, nargs="+", default=[1e6, 1e7, 1e8])
    args = parser.parse_args()

    header = f"{'points':>8} {'reduction':>9} {'datashader':>11} {'rust serial':>12} "
    header += f"{'rust par':>9} {'serial x':>9} {'par x':>7}"
    print(header)
    for size in args.sizes:
        for n, name, t_ds, t_serial, t_par in run(int(size)):
            print(
                f"{n:>8.0e} {name:>9} {t_ds * 1e3:>9.1f}ms {t_serial * 1e3:>10.1f}ms "
                f"{t_par * 1e3:>7.1f}ms {t_ds / t_serial:>8.2f}x {t_ds / t_par:>6.2f}x"
            )


if __name__ == "__main__":
    main()
