"""Compare ``datashader_rs.raster`` (serial and rayon) against ``datashader.Canvas.raster``.

Defaults match the target measurements: 4096x4096 and 16384x16384 float32 grids downsampled
to 800x600 and 1600x1200, plus a 512x512 upsample check and wire-format round-trip timing.
"""

from __future__ import annotations

import argparse
import gc
import time
from functools import partial

import datashader as ds
import datashader_rs
import numpy as np
import xarray as xr

REPEATS = 5


def best_of(fn, repeats=REPEATS):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        res = fn()
        times.append(time.perf_counter() - start)
    return min(times), res


def make_grid(side: int, seed: int = 0) -> xr.DataArray:
    # Fast deterministic synthetic terrain-like float32 grid (avoids multi-second RNG on 268M cells).
    x = np.linspace(0.0, 20.0, side, dtype=np.float32)
    y = np.linspace(0.0, 20.0, side, dtype=np.float32)
    # Broadcasted sin/cos + linear slope, plus a NaN strip.
    arr = np.sin(y[:, None]) * np.cos(x[None, :]) + 0.05 * x[None, :]
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    arr[side // 10 : side // 10 + 4, :] = np.nan
    xs = np.linspace(0.5, side - 0.5, side, dtype=np.float64)
    ys = np.linspace(0.5, side - 0.5, side, dtype=np.float64)
    return xr.DataArray(arr, dims=["y", "x"], coords={"y": ys, "x": xs})


def bench_downsample(sides, targets, methods, repeats):
    header = (
        f"{'src':>11} {'canvas':>9} {'method':>6} {'datashader':>11} "
        f"{'rust serial':>12} {'rust par':>10} {'serial x':>9} {'par x':>7}"
    )
    print(header)
    for side in sides:
        da = make_grid(side)
        x_range = (0.0, float(side))
        y_range = (0.0, float(side))
        for w, h in targets:
            cvs = ds.Canvas(plot_width=w, plot_height=h, x_range=x_range, y_range=y_range)
            for method in methods:
                run_ds = partial(cvs.raster, da, agg=method)
                run_ser = partial(
                    datashader_rs.raster,
                    da,
                    w,
                    h,
                    x_range,
                    y_range,
                    agg=method,
                    parallel=False,
                )
                run_par = partial(
                    datashader_rs.raster,
                    da,
                    w,
                    h,
                    x_range,
                    y_range,
                    agg=method,
                    parallel=True,
                )

                # Warm up numba JIT and verify parity once.
                want = run_ds().values
                got = run_par().values
                # Fractional-scale mode deliberately uses exact area weights (docs/notes/raster.md).
                if method != "mode":
                    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
                    valid = ~np.isnan(want)
                    tol = 2e-6 if method in ("std", "var") else 1e-6
                    np.testing.assert_allclose(got[valid], want[valid], rtol=0, atol=tol)

                t_ds, _ = best_of(run_ds, repeats=repeats)
                t_ser, _ = best_of(run_ser, repeats=repeats)
                t_par, _ = best_of(run_par, repeats=repeats)
                print(
                    f"{f'{side}x{side}':>11} {f'{w}x{h}':>9} {method:>6} "
                    f"{t_ds * 1e3:>9.2f}ms {t_ser * 1e3:>10.2f}ms {t_par * 1e3:>8.2f}ms "
                    f"{t_ds / t_ser:>8.2f}x {t_ds / t_par:>6.2f}x"
                )
        del da
        gc.collect()


def bench_upsample(targets, repeats):
    print("\nUpsample (512x512 f32):")
    da = make_grid(512)
    x_range = (0.0, 512.0)
    y_range = (0.0, 512.0)
    header = (
        f"{'src':>11} {'canvas':>9} {'interp':>7} {'datashader':>11} "
        f"{'rust serial':>12} {'rust par':>10} {'serial x':>9} {'par x':>7}"
    )
    print(header)
    for w, h in targets:
        cvs = ds.Canvas(plot_width=w, plot_height=h, x_range=x_range, y_range=y_range)
        for interp in ("nearest", "linear"):
            run_ds = partial(cvs.raster, da, interpolate=interp)
            run_ser = partial(
                datashader_rs.raster,
                da,
                w,
                h,
                x_range,
                y_range,
                interpolate=interp,
                parallel=False,
            )
            run_par = partial(
                datashader_rs.raster,
                da,
                w,
                h,
                x_range,
                y_range,
                interpolate=interp,
                parallel=True,
            )
            want = run_ds().values
            got = run_par().values
            np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
            valid = ~np.isnan(want)
            np.testing.assert_allclose(got[valid], want[valid], rtol=0, atol=2e-6)

            t_ds, _ = best_of(run_ds, repeats=repeats)
            t_ser, _ = best_of(run_ser, repeats=repeats)
            t_par, _ = best_of(run_par, repeats=repeats)
            print(
                f"{'512x512':>11} {f'{w}x{h}':>9} {interp:>7} "
                f"{t_ds * 1e3:>9.2f}ms {t_ser * 1e3:>10.2f}ms {t_par * 1e3:>8.2f}ms "
                f"{t_ds / t_ser:>8.2f}x {t_ds / t_par:>6.2f}x"
            )


def bench_wire(targets, repeats):
    print("\nWire format (mean f32 from 4096x4096, default shuffle + deflate level 2):")
    da = make_grid(4096)
    x_range = (0.0, 4096.0)
    y_range = (0.0, 4096.0)
    for w, h in targets:
        grid = datashader_rs.raster(da.values, w, h, x_range, y_range, agg="mean", parallel=True)
        t_enc, frame = best_of(
            partial(
                datashader_rs.encode_aggregate,
                grid,
                "mean",
                x_range=x_range,
                y_range=y_range,
            ),
            repeats=repeats,
        )
        t_dec, _ = best_of(partial(datashader_rs.decode_aggregate, frame), repeats=repeats)
        raw = grid.nbytes
        enc = len(frame)
        print(
            f"  {w}x{h}: encode {t_enc * 1e3:.2f}ms, decode {t_dec * 1e3:.2f}ms, "
            f"raw {raw / 1e6:.2f} MB -> wire {enc / 1e6:.2f} MB ({raw / enc:.2f}x)"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sides", type=int, nargs="+", default=[4096, 16384])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["mean", "min", "max", "first", "last", "std", "var"],
    )
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args()

    targets = [(800, 600), (1600, 1200)]
    bench_downsample(args.sides, targets, args.methods, args.repeats)
    bench_upsample(targets, args.repeats)
    bench_wire(targets, args.repeats)


if __name__ == "__main__":
    main()
