"""Benchmark the Metal kernels against datashader and the Rust CPU kernel (datashader_rs).

Every configuration appends one JSON line to `bench_results.jsonl` as soon as it finishes, and
configurations already recorded are skipped, so an interrupted run resumes. `--report` prints
markdown tables from the file. `e2e` is the wall time of the call from numpy arrays including
float64 to float32 conversion, upload, launch, kernel and readback; `gpu` is the command buffers'
GPUEndTime - GPUStartTime (output fill plus kernels, no upload or readback).

Memory: unified memory is shared with the GPU, so each configuration's estimated peak (host
float64 arrays, the datashader DataFrame, float32 device copies, tile buffers, outputs) must stay
below a fraction of RAM or it is skipped.
"""

import argparse
import gc
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import datashader as ds
import datashader_rs.metal as dm
import numpy as np
import pandas as pd

try:
    import datashader_rs
except ImportError:
    datashader_rs = None

RESULTS = Path(__file__).with_name("bench_results.jsonl")
RANGE = (0.0, 1.0)
BLOB_SIGMAS = np.array([0.02, 0.05, 0.01, 0.08, 0.03, 0.04, 0.005, 0.06])
RAM = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]))
PEAK_FRACTION = 0.40
STRATEGIES = ("global", "tg", "tiled")


def free_bytes():
    """Free plus inactive plus speculative memory, from vm_stat."""
    out = subprocess.check_output(["vm_stat"], text=True)
    page = int(re.search(r"page size of (\d+)", out).group(1))
    pages = sum(
        int(re.search(rf"Pages {k}:\s+(\d+)", out).group(1))
        for k in ("free", "inactive", "speculative")
    )
    return pages * page


def estimate_peak(n, w, red, resident=True):
    """Bytes held at once for one configuration: arrays, DataFrame copy, device copies, scratch."""
    cols = 3 if red != "count" else 2
    host = 3 * n * 8  # x, y, v float64 generated even for count
    frame = 3 * n * 8  # DataFrame copy for datashader
    device = cols * n * 4 * (2 if resident else 1)  # stateless call plus a resident GpuPoints
    tiled = n * 2 + 64 * 1024  # bucket buffer
    out = w * w * 8 * 4  # output grids on both sides, with margin
    return host + frame + device + tiled + out


def load_done():
    done = set()
    if RESULTS.exists():
        for line in RESULTS.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["key"])
    return done


def record(key, **fields):
    with RESULTS.open("a") as f:
        f.write(json.dumps({"key": key, **fields}) + "\n")


def best(fn, repeats):
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        r = fn()
        dt = time.perf_counter() - t0
        if out is None or dt < out[0]:
            out = (dt, r)
    return out


def make_data(kind, n, seed=0):
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        x, y = rng.random(n), rng.random(n)
    else:
        centers = rng.random((len(BLOB_SIGMAS), 2)) * 0.6 + 0.2
        idx = rng.integers(0, len(BLOB_SIGMAS), n)
        s = BLOB_SIGMAS[idx]
        x = centers[idx, 0] + rng.normal(size=n) * s
        y = centers[idx, 1] + rng.normal(size=n) * s
    return x, y, rng.random(n)


def reps(n):
    return 7 if n <= 10**6 else 5 if n <= 10**7 else 3


def metal_call(x, y, v, red, w, strategy, **kw):
    return dm.points_aggregate(
        x, y, RANGE, RANGE, w, w, red, None if red == "count" else v,
        strategy=strategy, timings=True, **kw,
    )  # fmt: skip


def moved(got, want):
    """Points that changed cell: half the L1 distance between count grids."""
    return int(np.abs(got.astype(np.int64) - want.astype(np.int64)).sum() // 2)


def admit(label, n, w, red):
    peak = estimate_peak(n, w, red)
    free = free_bytes()
    print(f"[{label}] est. peak {peak / 1e9:.2f} GB, free+inactive {free / 1e9:.1f} GB", flush=True)
    if peak > PEAK_FRACTION * RAM:
        print(f"[{label}] SKIP: estimate above {PEAK_FRACTION:.0%} of RAM", flush=True)
        return False
    if peak > 0.5 * free or (n >= 10**8 and free < 8e9):
        print(f"[{label}] SKIP: not enough free memory", flush=True)
        return False
    return True


def bench_config(n, kind, w, red, data, df, pts):
    """Time every implementation for one data set, canvas and reduction."""
    x, y, v = data
    row = {"n": n, "kind": kind, "canvas": w, "red": red}
    values = None if red == "count" else v
    cvs = ds.Canvas(w, w, x_range=RANGE, y_range=RANGE)
    agg = ds.count() if red == "count" else ds.mean("v")

    def run_ds():
        return cvs.points(df, "x", "y", agg=agg)

    run_ds()
    row["datashader"], ref = best(run_ds, reps(n))
    ref = ref.values
    if datashader_rs is not None:
        row["rust_par"], _ = best(
            lambda: datashader_rs.points_aggregate(
                x, y, RANGE, RANGE, w, w, red, values, parallel=True
            ),
            reps(n),
        )
    for strat in STRATEGIES:
        if red != "count" and strat != "global":
            continue
        calls = [metal_call(x, y, v, red, w, strat) for _ in range(reps(n))]
        e2e = min((tm for _, tm in calls), key=lambda tm: tm["total"])
        row[f"{strat}_e2e"] = e2e["total"]
        row[f"{strat}_gpu"] = min(tm["gpu"] for _, tm in calls)
        row[f"{strat}_upload"] = e2e["upload"]
        row[f"{strat}_readback"] = e2e["readback"]
        if strat == "global":
            got = calls[0][0]
            if red == "count":
                row["moved"] = moved(got, ref)
            else:
                ok = ~np.isnan(ref) & ~np.isnan(got)
                row["max_abs_err"] = float(np.max(np.abs(got[ok] - ref[ok])))
    calls = [pts.aggregate(RANGE, RANGE, w, w, red, "auto", True) for _ in range(reps(n))]
    row["resident_e2e"] = min(tm["total"] for _, tm in calls)
    row["resident_gpu"] = min(tm["gpu"] for _, tm in calls)
    # Wall time as Python sees it, including the numpy wrap.
    row["resident_call"], _ = best(lambda: pts.aggregate(RANGE, RANGE, w, w, red), reps(n))
    return row


def run_main(sizes, canvases, kinds, done):
    for n in sizes:
        for kind in kinds:
            todo = [
                (w, red)
                for w in canvases
                for red in (("count",) if n >= 10**8 else ("count", "mean"))
                if f"main/{n}/{kind}/{w}/{red}" not in done
            ]
            if not todo:
                continue
            if not admit(
                f"main {n:.0e} {kind}", n, max(canvases), "mean" if n < 10**8 else "count"
            ):
                for w, red in todo:
                    record(f"main/{n}/{kind}/{w}/{red}", skipped="memory")
                continue
            x, y, v = make_data(kind, n)
            df = pd.DataFrame({"x": x, "y": y, "v": v})
            resident = {"count": dm.GpuPoints(x, y, None), "mean": dm.GpuPoints(x, y, v)}
            for w, red in todo:
                row = bench_config(n, kind, w, red, (x, y, v), df, resident[red])
                record(f"main/{n}/{kind}/{w}/{red}", **row)
                print(f"  done {n:.0e} {kind} {w} {red}", flush=True)
            del df, x, y, v, resident
            gc.collect()


def run_strategies(sizes, kinds, done):
    for n in sizes:
        if n < 10**6 or n > 2 * 10**7:
            continue
        for kind in kinds:
            if all(f"strat/{n}/{kind}/{w}" in done for w in (64, 90, 100, 600, 2000)):
                continue
            if not admit(f"strat {n:.0e} {kind}", n, 2000, "count"):
                continue
            x, y, _ = make_data(kind, n)
            pts = dm.GpuPoints(x, y)
            for w in (64, 90, 100, 600, 2000):
                key = f"strat/{n}/{kind}/{w}"
                if key in done:
                    continue
                row = {"n": n, "kind": kind, "canvas": w}
                for strat in ("global", "private", "tiled", "auto"):
                    row[strat] = min(
                        pts.aggregate(RANGE, RANGE, w, w, "count", strat, True)[1]["gpu"]
                        for _ in range(reps(n))
                    )
                row["private_fits"] = w * w * 4 <= 32768
                record(key, **row)
                print(f"  done strategies {n:.0e} {kind} {w}", flush=True)
            del pts, x, y
            gc.collect()


def run_alignment(done):
    if "alignment" in done:
        return
    rng = np.random.default_rng(0)
    rows = []
    for n in (10**3, 10**4, 10**5, 10**6, 2**20, 2**22):
        a64 = [rng.random(n) for _ in range(20)]
        a32 = [rng.random(n, dtype=np.float32) for _ in range(20)]
        rows.append(
            {
                "n": n,
                "f64_aligned": sum(a.ctypes.data % dm.PAGE == 0 for a in a64),
                "f32_aligned": sum(a.ctypes.data % dm.PAGE == 0 for a in a32),
                "page_multiple": int(a32[0].nbytes % dm.PAGE == 0),
            }
        )
    record("alignment", page=dm.PAGE, rows=rows)
    print("  done alignment", flush=True)


def run_memory(sizes, done):
    w = 600
    for n in sizes:
        if n > 2 * 10**7 or f"memory/{n}" in done:
            continue
        if not admit(f"memory {n:.0e}", n, w, "count"):
            continue
        x, y, _ = make_data("uniform", n)
        x32, y32 = x.astype(np.float32), y.astype(np.float32)
        ax, ay = dm.aligned_empty(n), dm.aligned_empty(n)
        ax[:], ay[:] = x32, y32
        paths = {
            "f64 in, convert (offset)": (x, y, {"mapping": "offset"}),
            "f64 in, convert (f32)": (x, y, {"mapping": "f32"}),
            "f32 in, copy (offset)": (x32, y32, {"mapping": "offset"}),
            "f32 in, copy (f32)": (x32, y32, {"mapping": "f32"}),
            "f32 in, page aligned, zero copy": (ax, ay, {"mapping": "f32"}),
        }
        rows = {}
        for name, (a, b, kw) in paths.items():
            calls = [metal_call(a, b, None, "count", w, "global", **kw) for _ in range(reps(n))]
            tm = min((c[1] for c in calls), key=lambda t: t["total"])
            rows[name] = {**tm, "gpu": min(c[1]["gpu"] for c in calls)}
        for name, pts in (
            ("resident (f64 shifted to f32)", dm.GpuPoints(x, y)),
            ("resident, zero copy", dm.GpuPoints(ax, ay, mapping="f32", zero_copy=True)),
        ):
            calls = [
                pts.aggregate(RANGE, RANGE, w, w, "count", "auto", True) for _ in range(reps(n))
            ]
            tm = min((c[1] for c in calls), key=lambda t: t["total"])
            rows[name] = {**tm, "gpu": min(c[1]["gpu"] for c in calls), "build": pts.upload_seconds}
        record(f"memory/{n}", n=n, rows=rows)
        print(f"  done memory {n:.0e}", flush=True)
        del x, y, x32, y32, ax, ay
        gc.collect()


def run_zoom(n, done, frames=20):
    if f"zoom/{n}" in done or not admit(f"zoom {n:.0e}", n, 600, "mean"):
        return
    x, y, v = make_data("clustered", n)
    df = pd.DataFrame({"x": x, "y": y, "v": v})
    c = (float(np.median(x)), float(np.median(y)))
    views = []
    for i in range(frames):
        h = 0.5 * 0.85**i
        views.append(((c[0] - h, c[0] + h), (c[1] - h, c[1] + h)))
    w = 600

    def per_frame(fn):
        fn(views[0])
        t0 = time.perf_counter()
        for vw in views:
            fn(vw)
        return (time.perf_counter() - t0) / len(views)

    def run_ds(vw):
        cvs = ds.Canvas(w, w, x_range=vw[0], y_range=vw[1])
        return cvs.points(df, "x", "y", agg=ds.mean("v"))

    rows = {"datashader": per_frame(run_ds)}
    if datashader_rs is not None:
        rows["rust parallel"] = per_frame(
            lambda vw: datashader_rs.points_aggregate(
                x, y, vw[0], vw[1], w, w, "mean", v, parallel=True
            )
        )
    rows["metal stateless (f64 in)"] = per_frame(
        lambda vw: dm.points_aggregate(x, y, vw[0], vw[1], w, w, "mean", v)
    )
    pts = dm.GpuPoints(x, y, v)
    rows["metal resident"] = per_frame(lambda vw: pts.aggregate(vw[0], vw[1], w, w, "mean"))
    record(f"zoom/{n}", n=n, frames=frames, rows=rows)
    print("  done zoom", flush=True)


# ------------------------------------------------------------------------------ report


def ms(t):
    return "-" if t is None else f"{t * 1e3:.2f}"


def report():
    recs = [json.loads(line) for line in RESULTS.read_text().splitlines() if line.strip()]
    main = sorted(
        (r for r in recs if r["key"].startswith("main/") and "skipped" not in r),
        key=lambda r: (r["n"], r["kind"], r["red"], r["canvas"]),
    )
    print(f"device: {dm.device_info()['name']}\n")
    print("## Main comparison (float64 numpy input; ms, best of repeats)\n")
    print(
        "| points | data | canvas | red | datashader | rust par | metal global e2e | gpu "
        "| metal tg e2e | gpu | metal tiled e2e | gpu | resident e2e | gpu | moved / max abs err |"
    )
    print("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in main:
        chk = r.get("moved", None)
        chk = f"{chk} pts" if chk is not None else f"{r.get('max_abs_err', float('nan')):.1e}"
        cells = [
            f"{r['n']:.0e}", r["kind"], f"{r['canvas']}x{r['canvas']}", r["red"],
            ms(r["datashader"]), ms(r.get("rust_par")),
            ms(r["global_e2e"]), ms(r["global_gpu"]),
            ms(r.get("tg_e2e")), ms(r.get("tg_gpu")),
            ms(r.get("tiled_e2e")), ms(r.get("tiled_gpu")),
            ms(r["resident_e2e"]), ms(r["resident_gpu"]), chk,
        ]  # fmt: skip
        print("| " + " | ".join(cells) + " |")

    print("\n## Count strategies, kernel only, data resident (gpu ms)\n")
    print("`=tiled` marks canvases too large for `private`, which then falls back to tiled.\n")
    print("| points | data | canvas | global | private | tiled | auto |")
    print("|---|---|---|---:|---:|---:|---:|")
    for r in sorted(
        (r for r in recs if r["key"].startswith("strat/")),
        key=lambda r: (r["n"], r["kind"], r["canvas"]),
    ):
        priv = ms(r["private"]) if r["private_fits"] else f"={ms(r['private'])}"
        print(
            f"| {r['n']:.0e} | {r['kind']} | {r['canvas']}x{r['canvas']} | {ms(r['global'])} "
            f"| {priv} | {ms(r['tiled'])} | {ms(r['auto'])} |"
        )

    for r in recs:
        if r["key"] == "alignment":
            print(f"\n## Page alignment of fresh numpy arrays (page {r['page']} bytes)\n")
            print(
                "| elements | float64 aligned of 20 | float32 aligned of 20 "
                "| nbytes multiple of page |"
            )
            print("|---|---:|---:|---:|")
            for a in r["rows"]:
                print(
                    f"| {a['n']} | {a['f64_aligned']} | {a['f32_aligned']} "
                    f"| {bool(a['page_multiple'])} |"
                )

    print("\n## Upload paths, uniform data, 600x600 count (ms)\n")
    print("`rest` is output allocation, encoding and launch latency.\n")
    print("| points | path | upload | gpu | readback | rest | total |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for r in sorted((r for r in recs if r["key"].startswith("memory/")), key=lambda r: r["n"]):
        for name, t in r["rows"].items():
            rest = t["total"] - t["upload"] - t["gpu"] - t["readback"]
            label = name + (f" (one-time build {ms(t['build'])} ms)" if "build" in t else "")
            print(
                f"| {r['n']:.0e} | {label} | {ms(t['upload'])} | {ms(t['gpu'])} "
                f"| {ms(t['readback'])} | {ms(rest)} | {ms(t['total'])} |"
            )

    for r in recs:
        if r["key"].startswith("zoom/"):
            print(f"\n## Interactive zoom, {r['n']:.0e} clustered points, 600x600 mean\n")
            print(f"Mean per frame over {r['frames']} successively tighter views (ms).\n")
            print("| path | ms per frame |")
            print("|---|---:|")
            for name, t in r["rows"].items():
                print(f"| {name} | {ms(t)} |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=float, nargs="+", default=[1e6, 1e7, 2e7])
    parser.add_argument("--canvases", type=int, nargs="+", default=[100, 600, 2000])
    parser.add_argument("--kinds", nargs="+", default=["uniform", "clustered"])
    parser.add_argument(
        "--sections", nargs="+", default=["main", "strategies", "alignment", "memory", "zoom"]
    )
    parser.add_argument("--report", action="store_true", help="print tables from the results file")
    args = parser.parse_args()
    if args.report:
        report()
        return
    sizes = [int(s) for s in args.sizes]
    if max(sizes) > 2 * 10**7:
        print("sizes above 2e7 run count only and need >8 GB free; at most one such size")
        sizes = [s for s in sizes if s <= 2 * 10**7] + [max(sizes)]
    done = load_done()
    print(
        f"device: {dm.device_info()['name']}, rust baseline: {datashader_rs is not None}",
        flush=True,
    )
    if "main" in args.sections:
        run_main(sizes, args.canvases, args.kinds, done)
    if "strategies" in args.sections:
        run_strategies(sizes, args.kinds, done)
    if "alignment" in args.sections:
        run_alignment(done)
    if "memory" in args.sections:
        run_memory(sizes, done)
    if "zoom" in args.sections:
        run_zoom(min(10**7, max(sizes)), done)


if __name__ == "__main__":
    sys.exit(main())
