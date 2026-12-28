"""Range change to matching Bokeh repaint, including debounce and localhost transport.

scripts/check-mem.sh 8 && scripts/browser-lock.sh --exclusive scripts/to.sh 600 \
    pixi run python benchmarks/bokeh/bench_glyphs.py --vertices 10000000
"""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np


def build(doc, kind, n, stock):
    import datashader as ds
    import holoviews as hv

    hv.extension("bokeh")
    rng = np.random.default_rng(42)
    # The same vertices, paired into independent segments or joined into ragged tracks.
    tracks = []
    for _ in range(n // 2000):
        for size in (750, 1250):
            steps = rng.normal(0, 0.002, (size, 2))
            steps[0] = rng.random(2)
            tracks.append(steps.cumsum(axis=0))
    if kind == "paths":
        el = hv.Path(tracks)
    else:
        start = np.concatenate(tracks)
        end = np.concatenate([np.roll(track, -1, axis=0) for track in tracks])
        el = hv.Segments((*start.T, *end.T))
    if stock:
        from holoviews.operation.datashader import datashade

        el = datashade(
            el,
            aggregator=ds.count(),
            line_width=0,
            precompute=True,
            width=800,
            height=600,
            cmap="viridis",
            cnorm="eq_hist",
        )
    else:
        from datashader_bokeh.holoviews import register

        register()
        el = el.opts(server_threshold=0, dynspread=False, cmap="viridis")
    el = el.opts(xlim=(0, 1), ylim=(0, 1), frame_width=800, frame_height=600)
    plot = hv.renderer("bokeh").instance(mode="server").get_plot(el, doc=doc)
    doc.add_root(plot.state)


PAN = """lo => new Promise((resolve, reject) => {
    const plot = Object.values(Bokeh.index.roots)[0]
    const views = [...plot.renderer_views.values()]
    const ds = views.find(v => v.stats)
    const image = views.find(v => v.model.data_source?.data.image != null)
    const timer = setTimeout(() => reject(Error('no matching repaint')), 30000)
    const drawn = () => {
        const x = ds ? ds.aggregate?.xRange[0] : image.model.data_source.data.x[0]
        if (!(Math.abs(x - lo) < 1e-7) || (ds && !ds.has_finished())) return
        clearTimeout(timer)
        plot.repainted.disconnect(drawn)
        resolve(performance.now() - start)
    }
    plot.repainted.connect(drawn)
    const start = performance.now()
    plot.model.x_range.setv({start: lo, end: lo + 0.6})
    plot.trigger_ranges_update_event()
})"""


def measure(browser, kind, vertices, stock):
    from playwright.sync_api import Error

    from helpers import bokeh_serve

    with tempfile.TemporaryDirectory() as tmp:
        app = Path(tmp) / "bench"
        app.mkdir()
        (app / "main.py").write_text(
            f"import sys\nsys.path.insert(0, {str(Path(__file__).parent)!r})\n"
            "from bokeh.io import curdoc\nfrom bench_glyphs import build\n"
            "if 'measure' in curdoc().session_context.request.arguments:\n"
            f"    build(curdoc(), {kind!r}, {vertices}, {stock})\n"
        )
        with bokeh_serve(app, command="panel") as (url, log):
            page = browser.new_page()
            page.on("pageerror", lambda e: print(e, flush=True))
            try:
                page.goto(url + "?measure=1", timeout=120000)
                page.wait_for_function(
                    "window.Bokeh && Object.keys(Bokeh.index).length && Bokeh.documents[0].is_idle", timeout=120000
                )
                page.evaluate(PAN, 0.05)
                return [page.evaluate(PAN, x) for x in (0.1, 0.2, 0.3, 0.15, 0.25)]
            except Error:
                print(log.read_text(), file=sys.stderr)
                raise
            finally:
                page.close()


def main():
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "tests"), str(root / "python/datashader-bokeh/tests")]
    from playwright.sync_api import sync_playwright

    from browser_utils import GPU_ARGS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vertices", type=int, default=100_000)
    args = parser.parse_args()
    if args.vertices <= 0 or args.vertices % 2000:
        parser.error("--vertices must be a positive multiple of 2000")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=GPU_ARGS)
        for kind in ("segments", "paths"):
            for stock in (False, True):
                times = measure(browser, kind, args.vertices, stock)
                print(
                    kind,
                    "datashade" if stock else "server",
                    np.round(times, 1),
                    "median ms",
                    np.median(times),
                    flush=True,
                )
        browser.close()


if __name__ == "__main__":
    main()
