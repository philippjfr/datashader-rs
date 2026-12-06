"""Server aggregation and box extraction over the census in original, Morton and Hilbert order.

    python bench_order.py ~/data/census/npy [--repeat 5] [--out bench.json]

Loads the prepared columns (checked against SHA256SUMS), sorts them with RowOrder.morton and
RowOrder.hilbert, and for views around Manhattan at block, neighbourhood and city zoom times:
AggregationService.aggregate (count_cat, 1200x800, the browser's origin) on the index path,
the row ranges the view's rows form, and extracting the rows of a box three times the view's
width and height (what ViewportHybrid ships) with their bytes. Every variant's aggregate must
equal the original order's.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from datashader_rs import HilbertIndex, RowOrder, Selection
from datashader_rs.server import AggregationService

MANHATTAN = (-8_236_000.0, 4_975_000.0)
VIEWS = {"block": 1_000.0, "neighbourhood": 8_000.0, "city": 60_000.0}
WIDTH, HEIGHT = 1200, 800


def load(path):
    sums = dict(line.split()[::-1] for line in (path / "SHA256SUMS").read_text().splitlines())
    cols = {}
    for k in ("x", "y", "race"):
        cols[k] = np.load(path / f"{k}.npy")
        # prepare.py sums the arrays' bytes; a SHA256SUMS from sha256sum sums the files.
        expected = sums.get(k) or next(v for n, v in sums.items() if n.endswith(f"{k}.npy"))
        digest = hashlib.sha256(cols[k].tobytes()).hexdigest()
        if digest != expected and hashlib.sha256((path / f"{k}.npy").read_bytes()).hexdigest() != expected:
            raise SystemExit(f"{k}.npy does not match SHA256SUMS: memory or disk corruption")
    return cols, (path / "race_names.txt").read_text().split()


def timed(fn, repeat):
    out, times = None, []
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return out, 1000 * float(np.median(times))


def runs(rows):
    rows = np.asarray(rows, dtype=np.int64)
    return 0 if len(rows) == 0 else 1 + int(np.count_nonzero(np.diff(rows) != 1))


def view(span):
    cx, cy = MANHATTAN
    h = span * HEIGHT / WIDTH
    return (cx - span / 2, cx + span / 2), (cy - h / 2, cy + h / 2)


def variant(name, cols, names, kind, repeat, origin):
    t = time.perf_counter()
    svc = AggregationService(
        cols["x"],
        cols["y"],
        {"race": SimpleNamespace(codes=cols["race"], categories=names)},
        origin=origin,
        index_share=0.1,
        spatial_index=kind,
    )
    index = svc.index
    build_s = time.perf_counter() - t
    res = {"variant": name, "index_build_s": round(build_s, 2), "index_mb": round(index.nbytes / 1e6, 1)}
    res["views"] = {}
    aggs = {}
    for vname, span in VIEWS.items():
        xr, yr = view(span)
        req = {
            "x_range": xr,
            "y_range": yr,
            "width": WIDTH,
            "height": HEIGHT,
            "reduction": "count_cat",
            "column": "race",
        }
        agg, agg_ms = timed(lambda req=req: svc.aggregate(req), repeat)
        aggs[vname] = agg
        rows = np.sort(index.rows_box(xr, yr))
        v = {"rows": len(rows), "aggregate_ms": round(agg_ms, 1), "row_runs": runs(rows)}
        if isinstance(index, HilbertIndex):
            v["cover_ranges"] = len(index.cover_box(xr, yr))
            v["ranges"] = len(index.ranges_box(xr, yr)[0])
        # The box ViewportHybrid would ship: the view widened by its size on every side.
        bx = (xr[0] - span, xr[1] + span)
        by = (yr[0] - (yr[1] - yr[0]), yr[1] + (yr[1] - yr[0]))
        if isinstance(index, HilbertIndex):
            extract = lambda bx=bx, by=by: index.rows_box(bx, by)  # noqa: E731
        else:
            extract = lambda bx=bx, by=by: np.asarray(  # noqa: E731
                Selection.from_words(len(cols["x"]), index.select_box(bx, by)).to_indices()
            )
        box_rows, rows_ms = timed(extract, repeat)
        _, take_ms = timed(lambda r=box_rows: {k: c[r] for k, c in cols.items()}, repeat)
        v["box"] = {
            "rows": len(box_rows),
            "row_runs": runs(box_rows),
            "rows_ms": round(rows_ms, 1),
            "take_ms": round(take_ms, 1),
            "bytes": int(sum(c.itemsize for c in cols.values()) * len(box_rows)),
        }
        res["views"][vname] = v
    return res, aggs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    t = time.perf_counter()
    cols, names = load(a.data.expanduser())
    print(f"loaded {len(cols['x']):,} rows in {time.perf_counter() - t:.1f} s")
    origin = (float(np.nanmin(cols["x"])), float(np.nanmin(cols["y"])))
    results, reference = [], None
    sorts = {}
    for name, kind in [("original", "grid"), ("morton", "grid"), ("hilbert", "hilbert")]:
        data = cols
        if name != "original":
            t = time.perf_counter()
            order = getattr(RowOrder, name)(cols["x"], cols["y"])
            t1 = time.perf_counter()
            data = {k: order.apply(v) for k, v in cols.items()}
            sorts[name] = {"order_s": round(t1 - t, 2), "apply_s": round(time.perf_counter() - t1, 2)}
            del order
        res, aggs = variant(name, data, names, kind, a.repeat, origin)
        res.update(sorts.get(name, {}))
        if reference is None:
            reference = aggs
        else:
            for vname, agg in aggs.items():
                if not np.array_equal(agg, reference[vname]):
                    raise SystemExit(f"{name} {vname}: aggregate differs from the original order's")
        results.append(res)
        print(json.dumps(res, indent=1))
        del data
    if a.out:
        a.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
