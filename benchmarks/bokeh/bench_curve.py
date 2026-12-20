"""Measure zoom-to-redraw latency of DatashaderCurvePlot in a live Bokeh server.

Usage:
    scripts/browser-lock.sh --exclusive scripts/to.sh 180 pixi run python benchmarks/bokeh/bench_curve.py
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import tempfile
import textwrap
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "python/datashader-bokeh/tests"))

from playwright.sync_api import sync_playwright  # noqa: E402

from helpers import bokeh_serve  # noqa: E402
from test_server_aggregation import open_raw  # noqa: E402


def measure_curve(n: int, algorithm: str, n_out: int) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        app = pathlib.Path(tmp) / "curve_bench"
        app.mkdir()
        (app / "main.py").write_text(
            textwrap.dedent(f"""
            import holoviews as hv
            import numpy as np
            from bokeh.plotting import curdoc
            import datashader_bokeh.holoviews as dsh

            hv.extension("bokeh")
            dsh.register()

            rng = np.random.default_rng(42)
            x = np.linspace(0.0, 1000.0, {n}, dtype=np.float64)
            y = np.sin(x * 0.05) + 0.3 * rng.normal(size={n})
            curve = hv.Curve((x, y), "x", "y").opts(
                width=1000, height=400, downsample_threshold=0,
                algorithm={algorithm!r}, n_out={n_out},
            )
            p = hv.renderer("bokeh").instance(mode="server").get_plot(curve, doc=curdoc()).state
            curdoc().add_root(p)
            """)
        )
        views = [
            ("10x zoom", 450.0, 550.0),
            ("100x zoom", 495.0, 505.0),
            ("1000x zoom", 499.5, 500.5),
            ("reset (1x)", 0.0, 1000.0),
        ]
        results = []
        with bokeh_serve(app) as (url, _):
            with sync_playwright() as pw:
                browser = pw.chromium.launch()
                page = open_raw(browser, url)
                try:
                    # Wait for the initial debounced request to settle so timing starts clean.
                    page.wait_for_function(
                        """() => {
                            const pv = Object.values(window.Bokeh.index.roots)[0]
                            if (!pv?.renderer_views) return false
                            const cv = Array.from(pv.renderer_views.values()).find(v => v.model.type.endsWith('DatashaderCurve'))
                            return cv != null && cv.stats.responses >= 1
                        }""",
                        timeout=20000,
                    )
                    for label, lo, hi in views:
                        prev_resp = page.evaluate("""() => {
                            const pv = Object.values(window.Bokeh.index.roots)[0]
                            const cv = Array.from(pv.renderer_views.values()).find(v => v.model.type.endsWith('DatashaderCurve'))
                            return cv.stats.responses
                        }""")
                        t0 = time.perf_counter()
                        page.evaluate(
                            "([a, b]) => Object.values(window.Bokeh.index.roots)[0].model.x_range.setv({start: a, end: b})",
                            [lo, hi],
                        )
                        page.wait_for_function(
                            """(prev) => {
                                const pv = Object.values(window.Bokeh.index.roots)[0]
                                const cv = Array.from(pv.renderer_views.values()).find(v => v.model.type.endsWith('DatashaderCurve'))
                                return cv.stats.responses > prev
                            }""",
                            arg=prev_resp,
                            timeout=20000,
                        )
                        total_ms = (time.perf_counter() - t0) * 1000.0
                        info = page.evaluate("""() => {
                            const pv = Object.values(window.Bokeh.index.roots)[0]
                            const cv = Array.from(pv.renderer_views.values()).find(v => v.model.type.endsWith('DatashaderCurve'))
                            return {rpc_ms: cv.stats.last_ms, pts: cv.model.source.data.x.length}
                        }""")
                        results.append(
                            {
                                "n": n,
                                "algorithm": algorithm,
                                "view": label,
                                "rpc_ms": info["rpc_ms"],
                                "total_ms": total_ms,
                                "pts": info["pts"],
                            }
                        )
                finally:
                    page.close()
                    browser.close()
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", nargs="+", type=float, default=[1e6, 5e6, 1e7])
    parser.add_argument("--n-out", type=int, default=1000)
    args = parser.parse_args()

    print(
        f"{'points':>10} | {'algorithm':<12} | {'view':<12} | {'rpc ms':>8} | {'total ms (w/ 50ms debounce)':>27} | {'pts':>5}"
    )
    print("-" * 88)
    for pts_f in args.points:
        n = int(pts_f)
        for alg in ("lttb", "minmax-lttb"):
            for r in measure_curve(n, alg, args.n_out):
                print(
                    f"{r['n']:>10,} | {r['algorithm']:<12} | {r['view']:<12} | "
                    f"{r['rpc_ms']:>8.2f} | {r['total_ms']:>27.2f} | {r['pts']:>5}"
                )


if __name__ == "__main__":
    main()
