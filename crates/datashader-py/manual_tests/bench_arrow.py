"""Arrow IPC input timings: read_ipc on bytes and on a mapped file, and aggregation of the
float32 columns it returns against converting them to float64 first.

The file is written once with pyarrow (`--generate`, needs pyarrow) as an IPC stream of
float32 x, y, v and a dictionary-encoded string column with 20 categories; a sha256 next to
it is checked before every run, because the desktop flips bits in RAM.

    python manual_tests/bench_arrow.py --generate --points 5e6 --path ~/scratch/arrow-5e6.arrows
    pixi run -e rust python manual_tests/bench_arrow.py --path ~/scratch/arrow-5e6.arrows
"""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np


def generate(path, n):
    import pyarrow as pa

    rng = np.random.default_rng(20261205)
    centers = rng.normal(size=(20, 2)) * 4
    cat = rng.integers(0, 20, n)
    xy = centers[cat] + rng.normal(size=(n, 2))
    names = pa.array([f"cell type {i}" for i in range(20)])
    tbl = pa.table(
        {
            "x": xy[:, 0].astype(np.float32),
            "y": xy[:, 1].astype(np.float32),
            "v": rng.random(n).astype(np.float32),
            "cat": pa.DictionaryArray.from_arrays(pa.array(cat.astype(np.int8)), names),
        }
    )
    with pa.ipc.new_stream(path, tbl.schema) as w:
        w.write_table(tbl, max_chunksize=n)
    Path(f"{path}.sha256").write_text(sha256(path))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def best(fn, repeat=7):
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return min(times) * 1e3, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--path", type=Path, required=True)
    p.add_argument("--points", type=float, default=5e6)
    p.add_argument("--generate", action="store_true")
    args = p.parse_args()
    path = args.path.expanduser()
    if args.generate:
        generate(path, int(args.points))
        return
    if sha256(path) != Path(f"{path}.sha256").read_text().strip():
        raise SystemExit(f"{path} does not match its sha256")

    from datashader_rs import points_aggregate, points_count_cat, read_ipc

    data = path.read_bytes()
    ms, table = best(lambda: read_ipc(data))
    print(f"rows {table.num_rows:.0e}, {len(data) / 2**20:.0f} MB")
    print(f"read_ipc(bytes) + x/y/v/codes: {best(lambda: cols(read_ipc(data)))[0]:.3f} ms")
    print(f"read_ipc(path, mmap) + x/y/v/codes: {best(lambda: cols(read_ipc(path)))[0]:.3f} ms")
    x, y, v, codes = cols(table)
    print(f"codes int8 -> int32: {best(lambda: table.codes('cat').copy())[0]:.1f} ms")
    rng = ((-12.0, 12.0), (-12.0, 12.0), 800, 600)
    for red in ["count", "mean"]:
        f32, a = best(lambda red=red: points_aggregate(x, y, *rng, red, values=v, parallel=True))
        f64, b = best(
            lambda red=red: points_aggregate(
                x.astype(np.float64),
                y.astype(np.float64),
                *rng,
                red,
                values=v.astype(np.float64),
                parallel=True,
            )
        )
        assert np.array_equal(a, b, equal_nan=True)
        print(
            f"points_aggregate {red}: float32 columns {f32:.1f} ms, "
            f"astype(float64) first {f64:.1f} ms"
        )
    ncat = len(table.categories("cat"))
    ms, _ = best(lambda: points_count_cat(x, y, codes, ncat, *rng, parallel=True))
    print(f"points_count_cat ({ncat} categories): {ms:.1f} ms")


def cols(table):
    return table["x"], table["y"], table["v"], table.codes("cat")


if __name__ == "__main__":
    main()
