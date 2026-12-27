"""Benchmark 1D downsampling kernels against HoloViews' NumPy _lttb and tsdownsample.

The NumPy baseline is a transcription of HoloViews' `_lttb` fallback (the code it runs when
tsdownsample is not installed), so it can be timed without HoloViews.

Usage:
    pixi run python benchmarks/cpu/bench_downsample.py --points 1e6 1e7
"""

from __future__ import annotations

import argparse
import time

import datashader_rs as dsr
import numpy as np


def _hv_numpy_lttb(x: np.ndarray, y: np.ndarray, n_out: int) -> np.ndarray:
    n = len(y)
    block_size = (n - 2) / (n_out - 2)
    offset = np.arange(start=1, stop=n, step=block_size).astype(np.int64)
    out = np.empty(n_out, dtype=np.int64)
    out[0] = 0
    out[-1] = n - 1
    a = 0
    for i in range(n_out - 3):
        o0, o1, o2 = offset[i], offset[i + 1], offset[i + 2]
        avg_x = x[o1:o2].mean()
        avg_y = y[o1:o2].mean()
        px, py = x[a], y[a]
        area = np.abs(x[o0:o1] * (py - avg_y) + y[o0:o1] * (avg_x - px) + (px * avg_y - avg_x * py))
        a = int(area.argmax()) + o0
        out[i + 1] = a
    o0, o1 = offset[-2], offset[-1]
    px, py = x[a], y[a]
    area = np.abs(x[o0:o1] * (py - y[-1]) + y[o0:o1] * (x[-1] - px) + (px * y[-1] - x[-1] * py))
    out[-2] = int(area.argmax()) + o0
    return out


def _best_ms(fn, reps: int = 5) -> float:
    fn()  # warmup
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, (time.perf_counter() - t0) * 1000.0)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", nargs="+", type=float, default=[1e6, 1e7])
    parser.add_argument("--n-out", type=int, default=1000)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    args = parser.parse_args()

    try:
        import tsdownsample as tsd
    except ImportError:
        tsd = None

    dtype = np.float64 if args.dtype == "float64" else np.float32
    print(f"dtype={args.dtype} n_out={args.n_out} reps={args.reps}")
    print(f"{'points':>10} | {'case':<34} | {'ms':>8}")
    print("-" * 60)

    for pts_f in args.points:
        n = int(pts_f)
        rng = np.random.default_rng(42)
        x = np.linspace(0.0, 1000.0, n, dtype=dtype)
        y = rng.normal(size=n).astype(dtype)
        # LTTB's bucket selection is inherently sequential (each bucket depends on the previous
        # bucket's chosen point); parallel=True on lttb only parallelizes sortedness validation.
        px_f64 = dsr.PreparedX(x, parallel=True)
        t0 = np.datetime64("2025-01-01T00:00:00", "ns")
        x_dt = t0 + np.arange(n, dtype=np.int64) * np.timedelta64(1_000_000, "ns")
        px_dt = dsr.PreparedX(x_dt, parallel=True)
        dt_range = (x_dt[int(n * 0.495)], x_dt[int(n * 0.505)])
        cases = [
            ("dsr.lttb (serial)", lambda x=x, y=y: dsr.lttb(x, y, args.n_out)),
            (
                "dsr.lttb (parallel validation)",
                lambda x=x, y=y: dsr.downsample(x, y, args.n_out, algorithm="lttb", parallel=True),
            ),
            ("dsr.minmax (serial)", lambda x=x, y=y: dsr.minmax(x, y, args.n_out, parallel=False)),
            ("dsr.minmax (parallel)", lambda x=x, y=y: dsr.minmax(x, y, args.n_out, parallel=True)),
            ("dsr.m4 (serial)", lambda x=x, y=y: dsr.m4(x, y, args.n_out, parallel=False)),
            ("dsr.m4 (parallel)", lambda x=x, y=y: dsr.m4(x, y, args.n_out, parallel=True)),
            ("dsr.minmax_lttb (serial)", lambda x=x, y=y: dsr.minmax_lttb(x, y, args.n_out, parallel=False)),
            ("dsr.minmax_lttb (parallel)", lambda x=x, y=y: dsr.minmax_lttb(x, y, args.n_out, parallel=True)),
            (
                "dsr.PreparedX lttb 100x zoom f64",
                lambda px=px_f64, y=y: px.downsample(y, args.n_out, algorithm="lttb", x_range=(495.0, 505.0)),
            ),
            (
                "dsr.PreparedX lttb 100x zoom dt64",
                lambda px=px_dt, y=y, r=dt_range: px.downsample(y, args.n_out, algorithm="lttb", x_range=r),
            ),
            ("numpy _lttb (HoloViews transcription)", lambda x=x, y=y: _hv_numpy_lttb(x, y, args.n_out)),
        ]
        if tsd is not None:
            cases.extend(
                [
                    ("tsd.LTTB", lambda x=x, y=y: tsd.LTTBDownsampler().downsample(x, y, n_out=args.n_out)),
                    (
                        "tsd.MinMax (serial)",
                        lambda x=x, y=y: tsd.MinMaxDownsampler().downsample(x, y, n_out=args.n_out, parallel=False),
                    ),
                    (
                        "tsd.MinMax (parallel)",
                        lambda x=x, y=y: tsd.MinMaxDownsampler().downsample(x, y, n_out=args.n_out, parallel=True),
                    ),
                    (
                        "tsd.MinMaxLTTB (serial)",
                        lambda x=x, y=y: tsd.MinMaxLTTBDownsampler().downsample(x, y, n_out=args.n_out, parallel=False),
                    ),
                    (
                        "tsd.MinMaxLTTB (parallel)",
                        lambda x=x, y=y: tsd.MinMaxLTTBDownsampler().downsample(x, y, n_out=args.n_out, parallel=True),
                    ),
                ]
            )
        for name, fn in cases:
            ms = _best_ms(fn, reps=args.reps)
            print(f"{n:>10,} | {name:<34} | {ms:>8.2f}")


if __name__ == "__main__":
    main()
