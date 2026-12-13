"""Aggregate and wire-format numbers for server-side aggregation.

For each point count, grid and reduction: aggregation time on the Rust core (rayon), encode
time, encoded size and decode time, for deflate, zstd and a few filter alternatives. Data is
a mixture of five Gaussians (like the datashader census-style examples) with 10 categories,
viewed at its full extent. Writes encoded samples to --out for the JS and browser decode
benchmarks.

    pixi run -e rust python benchmarks/cpu/bench_server.py --points 1e6 1e7 --grids 800x600 1600x1200
"""

import argparse
import time
from pathlib import Path

import numpy as np
from datashader_rs import decode_aggregate, encode_aggregate
from datashader_rs.server import CategorySummary, aggregate

GRIDS = [(800, 600), (1600, 1200), (3200, 2400)]
NCAT = 10
COLORS = [
    (228, 26, 28),
    (55, 126, 184),
    (77, 175, 74),
    (152, 78, 163),
    (255, 127, 0),
    (255, 255, 51),
    (166, 86, 40),
    (247, 129, 191),
    (153, 153, 153),
    (102, 194, 165),
]
VARIANTS = {
    "default": {},
    "float32": {},
    "zstd": {"codec": "zstd"},
    "zstd-float32": {"codec": "zstd"},
    "deflate-6": {"level": 6},
    "delta+shuffle": {"filters": 3},
    "no-filters": {"filters": 0},
    "raw": {"codec": "none", "filters": 0},
}
OUT_VARIANTS = ("default", "float32", "zstd", "zstd-float32")


def make_data(n, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0], [2, 1.5], [-2, 2], [1, -2.5], [-1.5, -1]])
    scales = np.array([0.4, 0.8, 0.25, 1.2, 0.6])
    k = rng.integers(0, len(centers), n)
    x = (centers[k, 0] + rng.standard_normal(n) * scales[k]).astype(np.float32)
    y = (centers[k, 1] + rng.standard_normal(n) * scales[k]).astype(np.float32)
    v = (rng.standard_normal(n) + k).astype(np.float32)
    cat = ((k * 2 + rng.integers(0, 2, n)) % NCAT).astype(np.int32)
    return x, y, v, cat


def best(fn, repeat):
    times, out = [], None
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return min(times) * 1e3, out


def parse_grid(spec):
    w, h = spec.lower().split("x")
    return int(w), int(h)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--points", nargs="+", type=float, default=[1e6, 1e7])
    p.add_argument("--grids", nargs="+", type=parse_grid, default=GRIDS)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)

    print("points,width,height,reduction,variant,agg_ms,encode_ms,decode_ms,raw_bytes,bytes,ratio")
    for n in map(int, args.points):
        x, y, v, cat = make_data(n)
        x_range = (float(x.min()), float(x.max()))
        y_range = (float(y.min()), float(y.max()))
        for w, h in args.grids:
            for red in ("count", "mean", "count_cat", "color_sum"):
                kw = dict(x_range=x_range, y_range=y_range, width=w, height=h, reduction=red)
                if red == "mean":
                    kw["values"] = v
                if red in ("count_cat", "color_sum"):
                    kw.update(codes=cat, ncat=NCAT)
                if red == "color_sum":
                    kw["colors"] = COLORS
                agg_ms, agg = best(lambda x=x, y=y, kw=kw: aggregate(x, y, **kw), args.repeat)
                if isinstance(agg, CategorySummary):
                    agg = agg.data
                for name, opts in VARIANTS.items():
                    counts = agg.dtype == np.uint32
                    is_f32_variant = name in ("float32", "zstd-float32")
                    if is_f32_variant and counts:
                        continue
                    if name == "delta+shuffle" and (not counts or red == "color_sum"):
                        continue
                    a = agg.astype(np.float32) if is_f32_variant else agg
                    enc_opts = dict(opts)
                    if red == "color_sum":
                        enc_opts["ncat"] = NCAT
                    enc_ms, data = best(
                        lambda a=a, o=enc_opts, r=red, xr=x_range, yr=y_range: encode_aggregate(a, r, xr, yr, **o),
                        args.repeat,
                    )
                    dec_ms, (back, _) = best(lambda d=data: decode_aggregate(d), args.repeat)
                    assert back.view(np.uint8).tobytes() == a.view(np.uint8).tobytes()
                    print(
                        f"{n},{w},{h},{red},{name},{agg_ms:.2f},{enc_ms:.2f},{dec_ms:.2f},"
                        f"{a.nbytes},{len(data)},{a.nbytes / len(data):.1f}",
                        flush=True,
                    )
                    if args.out and name in OUT_VARIANTS:
                        (args.out / f"{n}_{w}x{h}_{red}_{name}.dsag").write_bytes(data)


if __name__ == "__main__":
    main()
