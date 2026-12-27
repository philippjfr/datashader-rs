"""Compare warmed Canvas.line calls before and after registration and the NumPy API.

Use --series 100000 --segments 10000000 on a large benchmark host.
"""

import argparse
from timeit import repeat

import datashader as ds
import datashader_rs as rs
import numpy as np
import pandas as pd
from datashader.datatypes import RaggedArray
from datashader_rs.datashader import accelerated


def bench(reduction, label, df, x, y, xs, ys, offsets=None):
    canvas = ds.Canvas(800, 600, (0.0, 1.0), (0.0, 1.0))

    values = None
    agg = ds.count()
    if reduction != "count":
        values = np.random.default_rng(7).normal(size=len(df))
        df["v"] = values
        agg = getattr(ds, reduction)("v")

    def line():
        return canvas.line(df, x, y, agg, axis=1).values

    def direct(parallel=True):
        return rs.lines_aggregate(
            xs, ys, (0.0, 1.0), (0.0, 1.0), 800, 600, reduction, values, axis=1, offsets=offsets, parallel=parallel
        )

    def check(grid):
        if reduction == "count":
            np.testing.assert_array_equal(grid, expected)
        else:
            np.testing.assert_allclose(grid, expected, rtol=1e-12, atol=1e-12)

    def best(f):
        return min(repeat(f, number=1, repeat=3)) * 1000

    expected = line()
    reference = best(line)
    check(direct(False))
    serial = best(lambda: direct(False))
    check(direct())
    native = best(direct)
    with accelerated():
        check(line())
        registered = best(line)
    print(
        f"{label}: datashader {reference:.1f} ms, registered {registered:.1f} ms ({reference / registered:.1f}x), "
        f"NumPy serial {serial:.1f} ms, parallel {native:.1f} ms ({serial / native:.1f}x)",
        flush=True,
    )


def series(rng, n, reduction):
    x = np.linspace(0, 1, 1000)
    y = rng.normal(0, 0.004, (n, x.size)).cumsum(axis=1) + 0.5
    df = pd.DataFrame(y)
    bench(reduction, f"{n} x {x.size} series", df, x, list(df.columns), x, y)


def segments(rng, n, reduction):
    data = rng.random((n, 4))
    df = pd.DataFrame(data, columns=["x0", "x1", "y0", "y1"])
    bench(reduction, f"{n} segments", df, ["x0", "x1"], ["y0", "y1"], data[:, :2].copy(), data[:, 2:].copy())


def ragged(rng, n, reduction):
    offsets = np.r_[0, rng.integers(30, 151, n).cumsum()]

    def tracks():
        a = rng.normal(0, 0.005, offsets[-1]).cumsum()
        a += np.repeat(rng.random(n) - a[offsets[:-1]], np.diff(offsets))
        return RaggedArray(dict(flat_array=a, start_indices=offsets[:-1].astype(np.uint32)))

    x, y = tracks(), tracks()
    bench(
        reduction,
        f"{n} tracks ({offsets[-1]} vertices)",
        pd.DataFrame(dict(x=x, y=y)),
        "x",
        "y",
        x.flat_array,
        y.flat_array,
        offsets,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=int, default=10000)
    parser.add_argument("--segments", type=int, default=5000000)
    parser.add_argument("--tracks", type=int, default=100000)
    parser.add_argument("--reduction", choices=["count", "sum", "mean"], default="count")
    args = parser.parse_args()
    print(f"datashader {ds.__version__}, {args.reduction}, 800x600, best of 3 after warmup")
    series(np.random.default_rng(42), args.series, args.reduction)
    segments(np.random.default_rng(42), args.segments, args.reduction)
    ragged(np.random.default_rng(42), args.tracks, args.reduction)
