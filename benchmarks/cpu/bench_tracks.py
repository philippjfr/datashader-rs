"""Build, aggregate and select tracks (datashader_rs.Tracks) at 1e7 points and 1e4 tracks.

    scripts/check-mem.sh 8 && scripts/browser-lock.sh --exclusive \\
        pixi run python benchmarks/cpu/bench_tracks.py [--tracks 10000 --points 1000] [--datashader]

Each track is a random walk of ``--points`` reports about 30 s apart at ship speeds in Web
Mercator metres over a North Sea sized box; one track in ten goes quiet for two hours (broken at
``max_gap``). Rows come in the fleet's time order (as a feed delivers them, so the index sorts
them per track) or already grouped by track and sorted (no reorder). ``--datashader`` also times
datashader's Canvas.line over the same paths with NaN separators at the breaks, after the
per-track sort it needs.
"""

import argparse
import time

import datashader_rs as rs
import numpy as np

SIZE = 1_000_000.0
WIDTH, HEIGHT = 1920, 1080


def make(tracks, points, seed=0):
    rng = np.random.default_rng(seed)
    dt = rng.exponential(30.0, (tracks, points)) + 2.0
    t = np.cumsum(dt, axis=1) + rng.uniform(0, 3600, (tracks, 1))
    heading = np.cumsum(rng.normal(0, 0.05, (tracks, points)), axis=1) + rng.uniform(0, 2 * np.pi, (tracks, 1))
    speed = rng.uniform(2, 10, (tracks, 1))
    x = rng.uniform(0, SIZE, (tracks, 1)) + np.cumsum(speed * dt * np.cos(heading), axis=1)
    y = rng.uniform(0, SIZE, (tracks, 1)) + np.cumsum(speed * dt * np.sin(heading), axis=1)
    quiet = rng.random(tracks) < 0.1
    t[quiet, points // 2 :] += 7200
    ids = np.repeat(np.arange(tracks, dtype=np.int64) * 7 + 200_000_000, points)
    ns = (t.ravel() * 1e9).astype(np.int64)
    grouped = dict(x=x.ravel(), y=y.ravel(), ids=ids, time=ns)
    order = np.argsort(ns, kind="stable")
    feed = {k: v[order] for k, v in grouped.items()}
    return grouped, feed


def best(fn, repeat):
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return min(times) * 1000, out


def lasso(cx, cy, r, n=64):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = r * (1 + 0.3 * np.sin(5 * a))
    return np.column_stack([cx + rr * np.cos(a), cy + rr * np.sin(a)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tracks", type=int, default=10_000)
    p.add_argument("--points", type=int, default=1_000)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--datashader", action="store_true")
    args = p.parse_args()
    grouped, feed = make(args.tracks, args.points)
    n = len(feed["x"])
    opts = dict(max_gap=30 * 60 * 10**9, max_jump=50_000.0, coordinates="mercator")
    ranges = ((grouped["x"].min(), grouped["x"].max()), (grouped["y"].min(), grouped["y"].max()))
    print(f"{n:,} points, {args.tracks:,} tracks, {WIDTH}x{HEIGHT}")
    rows = []

    def row(name, ms, note=""):
        rows.append((name, ms, note))
        print(f"{name:<52} {ms:9.1f} ms  {note}")

    built = {}
    for label, cols in (("grouped, sorted", grouped), ("feed order", feed)):
        for parallel in (True, False):
            ms, tracks = best(
                lambda cols=cols, parallel=parallel: rs.Tracks(
                    cols["x"], cols["y"], cols["ids"], cols["time"], parallel=parallel, **opts
                ),
                args.repeat,
            )
            row(
                f"build ({label}, {'parallel' if parallel else 'serial'})",
                ms,
                f"{tracks.num_parts:,} parts, index {tracks.nbytes / 2**20:.1f} MB",
            )
        built[label] = tracks
    for label, tracks in built.items():
        for parallel in (True, False):
            kind = "parallel" if parallel else "serial"
            for reduction in ("count", "count_tracks"):
                ms, _ = best(
                    lambda t=tracks, r=reduction, p=parallel: t.aggregate(*ranges, WIDTH, HEIGHT, r, parallel=p),
                    args.repeat,
                )
                row(f"aggregate {reduction} ({label}, {kind})", ms)
    polygon = lasso(SIZE * 0.5, SIZE * 0.5, SIZE * 0.08)
    for parallel in (True, False):
        kind = "parallel" if parallel else "serial"
        ms, sel = best(lambda p=parallel: tracks.select_polygon(polygon, parallel=p), args.repeat)
        row(f"select lasso ({kind})", ms, f"{len(sel.ids):,} tracks, {sel.rows.count():,} rows")
        ms, box = best(
            lambda p=parallel: tracks.select_box((SIZE * 0.2, SIZE * 0.3), (SIZE * 0.2, SIZE * 0.3), parallel=p),
            args.repeat,
        )
        row(f"select box ({kind})", ms, f"{len(box.ids):,} tracks")
    ms, _ = best(lambda: tracks.aggregate(*ranges, WIDTH, HEIGHT, "count", tracks=sel), args.repeat)
    row("highlight: aggregate selected tracks", ms)
    ms, _ = best(lambda: tracks.nearest(SIZE * 0.5, SIZE * 0.5, 2000.0), args.repeat)
    row("nearest track (hover)", ms)

    if args.datashader:
        import datashader as ds
        import pandas as pd

        def separated():
            order = np.lexsort((feed["time"], feed["ids"]))
            t = feed["time"][order]
            ids = feed["ids"][order]
            x, y = feed["x"][order], feed["y"][order]
            brk = (
                (ids[1:] != ids[:-1])
                | (np.diff(t) > opts["max_gap"])
                | (np.hypot(np.diff(x), np.diff(y)) > opts["max_jump"])
            )
            at = np.flatnonzero(brk) + 1
            return pd.DataFrame({"x": np.insert(x, at, np.nan), "y": np.insert(y, at, np.nan)})

        ms, df = best(separated, 1)
        row("datashader: sort feed order, NaN separators", ms)
        canvas = ds.Canvas(WIDTH, HEIGHT, *ranges)
        ms, _ = best(lambda: canvas.line(df, "x", "y", ds.count()), args.repeat)
        row("datashader: Canvas.line count", ms)


if __name__ == "__main__":
    main()
