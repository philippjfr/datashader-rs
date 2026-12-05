"""Times datashader_rs.tf against datashader.transfer_functions on synthetic aggregates.

Run with `pixi run -e rust python manual_tests/bench_shade.py` after `pixi run -e rust build`.
Prints the median of several runs per operation, after one warm-up call (numba compiles).
"""

import os
import time

import datashader.transfer_functions as dtf
import numpy as np
import xarray as xr
from datashader.colors import viridis
from datashader_rs import tf

SIZES = [(1000, 1000), (2000, 3000)]
NCAT = 5


def median_ms(f, reps=7):
    f()
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return 1e3 * float(np.median(times))


def da(a):
    dims = ["y", "x", "c"][: a.ndim]
    return xr.DataArray(
        a, dims=dims, coords={d: np.arange(n) for d, n in zip(dims, a.shape, strict=True)}
    )


def aggregates(h, w, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    density = 40 * np.exp(-(((xx - w / 2) / (w / 5)) ** 2 + ((yy - h / 2) / (h / 6)) ** 2))
    counts = rng.poisson(density).astype(np.uint32)
    mean = np.where(counts > 0, rng.normal(3, 1, (h, w)), np.nan)
    cat = rng.poisson(density[..., None] / NCAT * rng.uniform(0.2, 1.8, NCAT)).astype(np.uint32)
    sparse = np.where(rng.random((h, w)) < 0.003, counts + 1, 0).astype(np.uint32)
    return counts, mean, cat, sparse


def operations(counts, mean, cat, sparse):
    img = tf.shade(counts, cmap=viridis)
    sparse_img = tf.shade(sparse, cmap=viridis)
    dcounts, dmean, dcat, dsparse = map(da, (counts, mean, cat, sparse))
    dimg, dsparse_img = dtf.Image(da(img)), dtf.Image(da(sparse_img))
    return [
        (
            "shade count eq_hist",
            lambda: dtf.shade(dcounts, cmap=viridis),
            lambda: tf.shade(counts, cmap=viridis),
            lambda: tf.shade(counts, cmap=viridis, parallel=True),
        ),
        (
            "shade count log",
            lambda: dtf.shade(dcounts, cmap=viridis, how="log"),
            lambda: tf.shade(counts, cmap=viridis, how="log"),
            lambda: tf.shade(counts, cmap=viridis, how="log", parallel=True),
        ),
        (
            "shade mean eq_hist",
            lambda: dtf.shade(dmean, cmap=viridis),
            lambda: tf.shade(mean, cmap=viridis),
            lambda: tf.shade(mean, cmap=viridis, parallel=True),
        ),
        (
            "shade mean linear",
            lambda: dtf.shade(dmean, cmap=viridis, how="linear"),
            lambda: tf.shade(mean, cmap=viridis, how="linear"),
            lambda: tf.shade(mean, cmap=viridis, how="linear", parallel=True),
        ),
        (
            f"shade count_cat ({NCAT}) eq_hist",
            lambda: dtf.shade(dcat),
            lambda: tf.shade(cat),
            lambda: tf.shade(cat, parallel=True),
        ),
        (
            "set_background",
            lambda: dtf.set_background(dimg, "black"),
            lambda: tf.set_background(img, "black"),
            None,
        ),
        (
            "spread image px=2",
            lambda: dtf.spread(dimg, px=2),
            lambda: tf.spread(img, px=2, image=True),
            lambda: tf.spread(img, px=2, image=True, parallel=True),
        ),
        (
            "spread count px=2",
            lambda: dtf.spread(dcounts, px=2),
            lambda: tf.spread(counts, px=2),
            lambda: tf.spread(counts, px=2, parallel=True),
        ),
        (
            "dynspread sparse image",
            lambda: dtf.dynspread(dsparse_img),
            lambda: tf.dynspread(sparse_img, image=True),
            lambda: tf.dynspread(sparse_img, image=True, parallel=True),
        ),
    ]


def main():
    print(f"threads: {os.cpu_count()}")
    print(
        f"{'size':>10} {'operation':<34} {'datashader':>11} {'rs':>9} {'rs par':>9} {'speedup':>8}"
    )
    for h, w in SIZES:
        counts, mean, cat, sparse = aggregates(h, w)
        rows = operations(counts, mean, cat, sparse)
        for name, ref, ours, par in rows:
            t_ref, t_rs = median_ms(ref), median_ms(ours)
            t_par = median_ms(par) if par else None
            best = min(t_rs, t_par or t_rs)
            par_s = f"{t_par:9.1f}" if t_par else f"{'':>9}"
            print(f"{w}x{h:<5} {name:<34} {t_ref:11.1f} {t_rs:9.1f} {par_s} {t_ref / best:7.1f}x")


if __name__ == "__main__":
    main()
