"""Measure response and zoom-to-redraw latency of DatashaderCurvePlot in a live Bokeh server.

Usage:
    scripts/browser-lock.sh --exclusive scripts/to.sh 180 pixi run python benchmarks/bokeh/bench_curve.py
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import tempfile
import textwrap

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "python/datashader-bokeh/tests"))

from playwright.sync_api import sync_playwright  # noqa: E402

from helpers import bokeh_serve  # noqa: E402
from test_server_aggregation import open_raw  # noqa: E402


def measure_curve(n: int, algorithm: str, n_out: int, axis: str = "float64") -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        app = pathlib.Path(tmp) / "curve_bench"
        app.mkdir()
        if axis == "datetime64":
            t0_ns = int(np.datetime64("2025-01-01T00:00:00", "ns").view(np.int64))
            step_ns = 1_000_000  # 1 ms per sample
            t0_ms = t0_ns / 1e6
            t1_ms = (t0_ns + (n - 1) * step_ns) / 1e6
            span_ms = t1_ms - t0_ms
            mid_ms = t0_ms + 0.5 * span_ms
            views = [
                ("10x zoom", mid_ms - 0.05 * span_ms, mid_ms + 0.05 * span_ms),
                ("100x zoom", mid_ms - 0.005 * span_ms, mid_ms + 0.005 * span_ms),
                ("1000x zoom", mid_ms - 0.0005 * span_ms, mid_ms + 0.0005 * span_ms),
                ("reset (1x)", t0_ms, t1_ms),
            ]
            data_code = (
                f't0 = np.datetime64("2025-01-01T00:00:00", "ns")\n'
                f'x = t0 + np.arange({n}, dtype=np.int64) * np.timedelta64({step_ns}, "ns")\n'
                f"y = np.sin(np.linspace(0.0, 50.0, {n})) + 0.3 * rng.normal(size={n})\n"
            )
        else:
            views = [
                ("10x zoom", 450.0, 550.0),
                ("100x zoom", 495.0, 505.0),
                ("1000x zoom", 499.5, 500.5),
                ("reset (1x)", 0.0, 1000.0),
            ]
            data_code = (
                f"x = np.linspace(0.0, 1000.0, {n}, dtype=np.float64)\n"
                f"y = np.sin(x * 0.05) + 0.3 * rng.normal(size={n})\n"
            )

        (app / "main.py").write_text(
            textwrap.dedent(f"""
            import holoviews as hv
            import numpy as np
            from bokeh.plotting import curdoc
            import datashader_bokeh.holoviews as dsh

            hv.extension("bokeh")
            dsh.register()

            rng = np.random.default_rng(42)
            {textwrap.indent(data_code, " " * 12).lstrip()}
            curve = hv.Curve((x, y), "x", "y").opts(
                width=1000, height=400, downsample_threshold=0,
                algorithm={algorithm!r}, n_out={n_out},
            )
            p = hv.renderer("bokeh").instance(mode="server").get_plot(curve, doc=curdoc()).state
            curdoc().add_root(p)
            """)
        )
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
                        # Measure inside the browser:
                        # - rpc_ms: request sent -> response received (DatashaderCurveView.stats.last_ms)
                        # - resp_ms: x_range.setv -> matching response received (includes 50 ms debounce)
                        # - redraw_ms: x_range.setv -> Bokeh PlotView.repainted after source.data updates + rAF
                        info = page.evaluate(
                            """([a, b]) => new Promise((resolve, reject) => {
                                const pv = Object.values(window.Bokeh.index.roots)[0]
                                const cv = Array.from(pv.renderer_views.values()).find(v => v.model.type.endsWith('DatashaderCurve'))
                                const gen = cv.model.generation
                                let target_id = null
                                let settled = false
                                const deadline = setTimeout(() => {
                                    if (!settled) {
                                        settled = true
                                        reject(new Error('timed out waiting for matching curve repaint'))
                                    }
                                }, 20000)
                                const on_req = () => {
                                    const req = cv.model.downsample_request
                                    if (req != null && req.generation === gen
                                        && Math.abs(req.x_range[0] - Math.min(a, b)) <= 1e-6 * Math.max(1, Math.abs(a))
                                        && Math.abs(req.x_range[1] - Math.max(a, b)) <= 1e-6 * Math.max(1, Math.abs(b))) {
                                        target_id = req.id
                                    }
                                }
                                let resp_ms = null
                                let rpc_ms = null
                                const on_repaint = () => {
                                    if (settled || resp_ms == null) return
                                    settled = true
                                    clearTimeout(deadline)
                                    pv.repainted.disconnect(on_repaint)
                                    cv.model.properties.downsample_request.change.disconnect(on_req)
                                    cv.model.properties.downsample_response.change.disconnect(on_resp)
                                    requestAnimationFrame(() => {
                                        resolve({
                                            rpc_ms,
                                            resp_ms,
                                            redraw_ms: performance.now() - t0,
                                            pts: cv.model.source.data.x.length,
                                        })
                                    })
                                }
                                const on_resp = () => {
                                    if (settled || target_id == null) return
                                    if (cv.stats.last_response_id === target_id) {
                                        resp_ms = performance.now() - t0
                                        rpc_ms = cv.stats.last_ms
                                        pv.repainted.connect(on_repaint)
                                    }
                                }
                                cv.model.properties.downsample_request.change.connect(on_req)
                                cv.model.properties.downsample_response.change.connect(on_resp)
                                const t0 = performance.now()
                                pv.model.x_range.setv({start: a, end: b})
                            })""",
                            [lo, hi],
                        )
                        results.append(
                            {
                                "n": n,
                                "axis": axis,
                                "algorithm": algorithm,
                                "view": label,
                                "rpc_ms": info["rpc_ms"],
                                "resp_ms": info["resp_ms"],
                                "redraw_ms": info["redraw_ms"],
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
    parser.add_argument("--axes", nargs="+", choices=("float64", "datetime64"), default=["float64", "datetime64"])
    parser.add_argument("--n-out", type=int, default=1000)
    args = parser.parse_args()

    print(
        f"{'points':>10} | {'axis':<10} | {'algorithm':<11} | {'view':<10} | "
        f"{'rpc ms':>7} | {'resp ms':>8} | {'redraw ms':>9} | {'pts':>5}"
    )
    print("-" * 89)
    for pts_f in args.points:
        n = int(pts_f)
        for axis in args.axes:
            if axis == "datetime64" and n != int(args.points[-1]) and len(args.axes) > 1:
                continue
            for alg in ("lttb", "minmax-lttb"):
                for r in measure_curve(n, alg, args.n_out, axis=axis):
                    print(
                        f"{r['n']:>10,} | {r['axis']:<10} | {r['algorithm']:<11} | {r['view']:<10} | "
                        f"{r['rpc_ms']:>7.2f} | {r['resp_ms']:>8.2f} | {r['redraw_ms']:>9.2f} | {r['pts']:>5}"
                    )


if __name__ == "__main__":
    main()
