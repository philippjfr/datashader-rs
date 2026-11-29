"""Quantify float32 effects: pixel-assignment mismatches and sum/mean error against float64."""

import argparse

import datashader as ds
import datashader_rs.metal as dm
import numpy as np
import pandas as pd

DROPPED = np.uint32(0xFFFFFFFF)
MAPPINGS = ["f32", "gpu_offset", "offset"]


def reference_pixels(x, y, x_range, y_range, width, height):
    """datashader's float64 mapping: int(x * s + t) with inclusive bounds and a folded upper bin."""
    # float32 inputs would otherwise be mapped in float32 by numpy.
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    cell = np.full(len(x), DROPPED, dtype=np.uint32)
    ok = np.ones(len(x), dtype=bool)
    idx = []
    for v, (lo, hi), n in ((x, x_range, width), (y, y_range, height)):
        s = n / (hi - lo)
        t = -lo * s
        with np.errstate(invalid="ignore"):
            ok &= (lo <= v) & (v <= hi)
            idx.append(np.minimum(np.where(ok, v * s + t, 0).astype(np.int64), n - 1))
    cell[ok] = (idx[1] * width + idx[0])[ok]
    return cell


def mismatches(x, y, x_range, y_range, width, height, mapping):
    want = reference_pixels(x, y, x_range, y_range, width, height)
    got = dm.pixel_indices(x, y, x_range, y_range, width, height, mapping)
    bad = want != got
    both = bad & (want != DROPPED) & (got != DROPPED)
    dist = 0
    if both.any():
        w, g = want[both].astype(np.int64), got[both].astype(np.int64)
        dist = max(np.abs(w // width - g // width).max(), np.abs(w % width - g % width).max())
    return bad.sum(), (bad & ~both).sum(), dist, (want != DROPPED).sum()


def section_pixels(n, seed=0):
    print(f"\n## Pixel-assignment mismatches, {n:.0e} points (float64 input, float32 on the GPU)\n")
    print(
        "| data | canvas | mapping | mismatched points | rate | in/out flips | max pixel distance |"
    )
    print("|---|---|---|---:|---:|---:|---:|")
    rng = np.random.default_rng(seed)
    cases = {
        "uniform [0, 1]": (rng.random(n), rng.random(n), (0.0, 1.0), (0.0, 1.0)),
        "uniform, range [1e3, 1e3+1]": (
            1e3 + rng.random(n),
            1e3 + rng.random(n),
            (1e3, 1e3 + 1),
            (1e3, 1e3 + 1),
        ),
        "uniform, range [1e5, 1e5+1]": (
            1e5 + rng.random(n),
            1e5 + rng.random(n),
            (1e5, 1e5 + 1),
            (1e5, 1e5 + 1),
        ),
        "uniform, range [1e6, 1e6+1]": (
            1e6 + rng.random(n),
            1e6 + rng.random(n),
            (1e6, 1e6 + 1),
            (1e6, 1e6 + 1),
        ),
        "web mercator-like [-2e7, 2e7]": (
            rng.uniform(-2e7, 2e7, n),
            rng.uniform(-2e7, 2e7, n),
            (-2e7, 2e7),
            (-2e7, 2e7),
        ),
    }
    for name, (x, y, xr, yr) in cases.items():
        for size in (100, 600, 2000):
            for mapping in MAPPINGS:
                bad, flips, dist, inside = mismatches(x, y, xr, yr, size, size, mapping)
                print(
                    f"| {name} | {size}x{size} | {mapping} | {bad} | {bad / n:.2e} | {flips} "
                    f"| {dist} |"
                )
    # Float32 inputs: the data is already rounded, so only the mapping arithmetic differs.
    print("\nFloat32 inputs compared with datashader on the same (rounded) values:\n")
    print("| data | canvas | mapping | mismatched points | rate |")
    print("|---|---|---|---:|---:|")
    for name in ("uniform [0, 1]", "uniform, range [1e3, 1e3+1]"):
        x, y, xr, yr = cases[name]
        x32, y32 = x.astype(np.float32), y.astype(np.float32)
        for size in (600, 2000):
            for mapping in MAPPINGS:
                bad, _, _, _ = mismatches(x32, y32, xr, yr, size, size, mapping)
                print(f"| {name} | {size}x{size} | {mapping} | {bad} | {bad / n:.2e} |")


def section_sums(n, width, seed=1):
    rng = np.random.default_rng(seed)
    x, y = rng.random(n), rng.random(n)
    cases = {"positive": rng.random(n), "signed": rng.normal(size=n)}
    rows = []
    for name, v in cases.items():
        v32 = v.astype(np.float32).astype(np.float64)
        cell = dm.pixel_indices(x, y, (0, 1), (0, 1), width, width, "offset")
        ok = cell != DROPPED
        cells = width * width
        for red in ("sum", "mean"):
            got = dm.points_aggregate(x, y, (0, 1), (0, 1), width, width, red, v, "global")
            cnt = np.bincount(cell[ok], minlength=cells)
            s_exact = np.bincount(cell[ok], weights=v32[ok], minlength=cells)
            s_abs = np.bincount(cell[ok], weights=np.abs(v32[ok]), minlength=cells)
            # Same assignments and the same rounded inputs: only the float32 accumulation differs.
            want = s_exact / np.maximum(cnt, 1) if red == "mean" else s_exact
            scale = s_abs / np.maximum(cnt, 1) if red == "mean" else s_abs
            has = cnt > 0
            rel_signed = np.abs(got.ravel()[has] - want[has]) / scale[has]
            # End to end against datashader's float64 result on the original inputs.
            df = pd.DataFrame({"x": x, "y": y, "v": v})
            cvs = ds.Canvas(width, width, x_range=(0, 1), y_range=(0, 1))
            ref = cvs.points(df, "x", "y", agg=getattr(ds, red)("v")).values.ravel()
            cnt_ds = cvs.points(df, "x", "y", agg=ds.count()).values.ravel()
            same = (cnt_ds == cnt) & has
            e2e = np.abs(got.ravel()[same] - ref[same]) / scale[same]
            rel_plain = np.abs(got.ravel()[has] - want[has]) / np.abs(want[has])
            rows.append(
                (
                    n,
                    width,
                    name,
                    red,
                    np.median(cnt[has]),
                    np.median(rel_signed),
                    rel_signed.max(),
                    np.median(rel_plain),
                    rel_plain.max(),
                    e2e.max(),
                    int((has & ~same).sum()),
                )
            )
    return rows


def print_sums(sizes, widths):
    print("\n## Sum and mean error of float32 atomic accumulation vs float64\n")
    print(
        "Error is |gpu - exact| / sum(|v|) per cell (mean: / mean(|v|)). `acc` compares with "
        "float64 sums over the same cell assignments and the same float32-rounded inputs, so it "
        "isolates the accumulation. `plain` is |gpu - exact| / |exact| (unbounded under "
        "cancellation). `vs ds` is the maximum against datashader on the original float64 inputs, "
        "over cells where the counts agree (cells that differ are reported in the last column).\n"
    )
    print(
        "| points | canvas | values | reduction | median pts/cell | acc median | acc max "
        "| plain median | plain max | vs ds max | cells with differing count |"
    )
    print("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for n in sizes:
        for w in widths:
            for r in section_sums(n, w):
                print(
                    f"| {r[0]:.0e} | {r[1]}x{r[1]} | {r[2]} | {r[3]} | {r[4]:.0f} | {r[5]:.1e} "
                    f"| {r[6]:.1e} | {r[7]:.1e} | {r[8]:.1e} | {r[9]:.1e} | {r[10]} |"
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pixel-points", type=float, default=1e7)
    parser.add_argument("--sum-sizes", type=float, nargs="+", default=[1e6, 1e7, 1e8])
    parser.add_argument("--sum-widths", type=int, nargs="+", default=[100, 600])
    args = parser.parse_args()
    print(f"device: {dm.device_info()['name']}")
    section_pixels(int(args.pixel_points))
    print_sums([int(s) for s in args.sum_sizes], args.sum_widths)


if __name__ == "__main__":
    main()
