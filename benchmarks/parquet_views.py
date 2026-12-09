"""Server frames from a Hilbert-ordered Parquet file against the in-memory Hilbert index.

    python benchmarks/parquet_views.py [--n 1e7] [--repeat 5] [--out parquet_views.json]

Generates census-like points (``server_frames/bench_data.census_like``: float32 Web Mercator,
five categories), writes them as ``.npy`` columns and with ``write_parquet`` at a few row group
sizes, then times count_cat frames (1200x800, from the data minimum as the browser bins) at zoom
levels from the whole extent to a block around the densest cluster:

- ``memory``: ``AggregationService(spatial_index="hilbert")`` over Hilbert-sorted columns, its
  index built, with ``index_share`` for 3M rows (the census example's setting);
- ``parquet``: ``AggregationService.from_parquet`` at the default ``memory_budget`` (1 GiB) and at
  64 MB, which aggregates wide views in batches of row groups.

Each mode runs in its own process so that its peak RSS is its own. Reads come from the page
cache (the file was just written); cold reads are not measured. Every Parquet frame must equal
the in-memory frame.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "server_frames"))

CENTRE = (-8_236_000.0, 4_975_000.0)
SPANS = {"US": 7_000e3, "state": 800e3, "metro": 80e3, "neighbourhood": 8e3, "block": 800.0}
WIDTH, HEIGHT = 1200, 800
GROUP_ROWS = (1 << 14, 1 << 16, 1 << 18)


def view(span):
    cx, cy = CENTRE
    h = span * HEIGHT / WIDTH
    return (cx - span / 2, cx + span / 2), (cy - h / 2, cy + h / 2)


def request(name):
    x_range, y_range = view(SPANS[name])
    return {
        "x_range": x_range,
        "y_range": y_range,
        "width": WIDTH,
        "height": HEIGHT,
        "reduction": "count_cat",
        "column": "race",
    }


def peak_rss_mb():
    import resource

    # Bytes on macOS, kilobytes on Linux.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1 << 20) if sys.platform == "darwin" else rss / 1024


def timed(fn, repeat):
    out, times = None, []
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return out, 1000 * float(np.median(times))


def prepare(n, tmp):
    from bench_data import census_like
    from datashader_rs import write_parquet

    x, y, cat, names, _ = census_like(n)
    x, y = x.astype(np.float32), y.astype(np.float32)
    for k, v in (("x", x), ("y", y), ("race", cat)):
        np.save(tmp / f"{k}.npy", v)
    (tmp / "names.json").write_text(json.dumps(names))
    out = {"npy_bytes": sum((tmp / f"{k}.npy").stat().st_size for k in ("x", "y", "race"))}
    import pandas as pd

    race = pd.Categorical.from_codes(cat, names)
    for g in GROUP_ROWS:
        t = time.perf_counter()
        write_parquet(tmp / f"g{g}.parquet", x, y, {"race": race}, row_group_rows=g)
        out[f"write_s_{g}"] = time.perf_counter() - t
        out[f"parquet_bytes_{g}"] = (tmp / f"g{g}.parquet").stat().st_size
    t = time.perf_counter()
    write_parquet(tmp / "noids.parquet", x, y, {"race": race}, row_ids=None)
    out["write_s_no_row_ids"] = time.perf_counter() - t
    out["parquet_bytes_no_row_ids"] = (tmp / "noids.parquet").stat().st_size
    return out


def run_memory(tmp, repeat):
    from datashader_rs import RowOrder
    from datashader_rs.server import AggregationService

    t0 = time.perf_counter()
    x, y, race = (np.load(tmp / f"{k}.npy") for k in ("x", "y", "race"))
    names = json.loads((tmp / "names.json").read_text())
    t1 = time.perf_counter()
    order = RowOrder.hilbert(x, y)
    x, y, race = order.apply(x), order.apply(y), order.apply(race)
    import pandas as pd

    svc = AggregationService(
        x,
        y,
        {"race": pd.Categorical.from_codes(race, names)},
        origin="min",
        index_share=min(1.0, 3e6 / len(x)),
        spatial_index="hilbert",
    )
    svc.index  # noqa: B018
    t2 = time.perf_counter()
    frames, out = {}, {"load_s": t1 - t0, "sort_and_index_s": t2 - t1}
    for name in SPANS:
        agg, ms = timed(lambda name=name: svc.aggregate(request(name)), repeat)
        frames[name] = agg
        out[name] = {"ms": ms, "rows": int(agg.sum())}
    out["frames_rss_mb"] = peak_rss_mb()
    t = time.perf_counter()
    svc.pyramid("count_cat", "race")
    out["pyramid_s"] = time.perf_counter() - t
    out["peak_rss_mb"] = peak_rss_mb()
    np.savez(tmp / "frames.npz", **frames)
    return out


def run_parquet(tmp, repeat, group_rows, memory_budget):
    from datashader_rs.server import AggregationService

    t = time.perf_counter()
    svc = AggregationService.from_parquet(
        tmp / f"g{group_rows}.parquet", origin="min", memory_budget=memory_budget
    )
    out = {"open_s": time.perf_counter() - t, "row_groups": svc.points.row_groups}
    expected = np.load(tmp / "frames.npz")
    p = svc.points
    for name in SPANS:
        before = (p.bytes_read, p.groups_read)
        agg = svc.aggregate(request(name))
        bytes_read, groups = p.bytes_read - before[0], p.groups_read - before[1]
        if not np.array_equal(agg, expected[name]):
            raise SystemExit(f"{name}: the Parquet frame differs from the in-memory frame")
        _, ms = timed(lambda name=name: svc.aggregate(request(name)), repeat)
        rows = int(p.group_rows[svc._view_groups(svc_request(name))].sum())
        out[name] = {"ms": ms, "bytes_read": bytes_read, "chunks_read": groups, "rows_read": rows}
    out["frames_rss_mb"] = peak_rss_mb()
    t = time.perf_counter()
    svc.pyramid("count_cat", "race")
    out["pyramid_s"] = time.perf_counter() - t
    out["peak_rss_mb"] = peak_rss_mb()
    return out


def svc_request(name):
    from datashader_rs.server import AggregateRequest

    return AggregateRequest.from_dict(request(name))


def child(args):
    import datashader_rs.server  # noqa: F401
    import pandas  # noqa: F401

    tmp = Path(args.tmp)
    imported = peak_rss_mb()
    if args.mode == "memory":
        out = run_memory(tmp, args.repeat)
    else:
        out = run_parquet(tmp, args.repeat, args.group_rows, args.memory_budget)
    out["import_rss_mb"] = imported
    print(json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=float, default=1e7)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--mode")
    ap.add_argument("--tmp")
    ap.add_argument("--group-rows", type=int, default=1 << 16)
    ap.add_argument("--memory-budget", type=int, default=1 << 30)
    args = ap.parse_args()
    if args.mode:
        return child(args)

    def sub(*extra):
        cmd = [sys.executable, __file__, "--tmp", str(tmp), "--repeat", str(args.repeat), *extra]
        return json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        result = {"n": int(args.n), "files": prepare(int(args.n), tmp)}
        result["memory"] = sub("--mode", "memory")
        for g in GROUP_ROWS:
            result[f"parquet_{g}"] = sub("--mode", "parquet", "--group-rows", str(g))
        result["parquet_65536_64MB"] = sub(
            "--mode", "parquet", "--group-rows", str(1 << 16), "--memory-budget", str(64 << 20)
        )
    text = json.dumps(result, indent=1)
    print(text)
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
