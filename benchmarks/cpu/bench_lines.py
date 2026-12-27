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


def bench(label, df, x, y, xs, ys, offsets=None):
    canvas = ds.Canvas(800, 600, (0.0, 1.0), (0.0, 1.0))

    def line():
        return canvas.line(df, x, y, ds.count(), axis=1).values

    def direct():
        return rs.lines_aggregate(xs, ys, (0.0, 1.0), (0.0, 1.0), 800, 600, axis=1, offsets=offsets, parallel=True)

    def best(f):
        return min(repeat(f, number=1, repeat=3)) * 1000

    expected = line()
    reference = best(line)
    np.testing.assert_array_equal(direct(), expected)
    native = best(direct)
    with accelerated():
        np.testing.assert_array_equal(line(), expected)
        registered = best(line)
    print(
        f"{label}: datashader {reference:.1f} ms, registered {registered:.1f} ms ({reference / registered:.1f}x), NumPy {native:.1f} ms",
        flush=True,
    )


def series(rng, n):
    x = np.linspace(0, 1, 1000)
    y = rng.normal(0, 0.004, (n, x.size)).cumsum(axis=1) + 0.5
    df = pd.DataFrame(y)
    bench(f"{n} x {x.size} series", df, x, list(df.columns), x, y)


def segments(rng, n):
    data = rng.random((n, 4))
    df = pd.DataFrame(data, columns=["x0", "x1", "y0", "y1"])
    bench(f"{n} segments", df, ["x0", "x1"], ["y0", "y1"], data[:, :2].copy(), data[:, 2:].copy())


def ragged(rng, n):
    offsets = np.r_[0, rng.integers(30, 151, n).cumsum()]

    def tracks():
        a = rng.normal(0, 0.005, offsets[-1]).cumsum()
        a += np.repeat(rng.random(n) - a[offsets[:-1]], np.diff(offsets))
        return RaggedArray(dict(flat_array=a, start_indices=offsets[:-1].astype(np.uint32)))

    x, y = tracks(), tracks()
    bench(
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
    args = parser.parse_args()
    print(f"datashader {ds.__version__}, count, 800x600, best of 3 after warmup")
    series(np.random.default_rng(42), args.series)
    segments(np.random.default_rng(42), args.segments)
    ragged(np.random.default_rng(42), args.tracks)
