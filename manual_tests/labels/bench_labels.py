"""Times DatashaderLabels' layout per frame on a real embedding, per backend.

Builds a page with a DatashaderRenderer (count_cat by a cluster column) and DatashaderLabels
over the first N rows of an embedding directory (umap.npy, <column>.npy, categories.json; see
examples/holoviews/labels.py), opens it in headless Chromium and steps through zooms and pans,
reading each layout's timings: the coarse count_cat grid on the backend, anchors and placement
in WASM. Prints medians and p90 per backend and saves a screenshot of the first and last view.

    scripts/check-mem.sh 4
    scripts/browser-lock.sh --exclusive ./to.sh 900 pixi run -e bokeh python manual_tests/labels/bench_labels.py DIR --n 1000000 4000000
"""

import argparse
import importlib.util
import json
import statistics
import sys
import tempfile
from pathlib import Path

import numpy as np
from bokeh.embed import file_html
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure
from bokeh.resources import INLINE
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[2]
TESTS = REPO / "python" / "datashader-bokeh" / "tests"
sys.path.insert(0, str(TESTS))
_spec = importlib.util.spec_from_file_location("bokeh_conftest", TESTS / "conftest.py")
_conf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_conf)

from datashader_bokeh import DatashaderLabels, DatashaderRenderer
from test_labels import LABELS_JS, WAIT_LABELS

STEPS = 12


def page_html(directory, n, column):
    xy = np.load(directory / "umap.npy", mmap_mode="r")[:n]
    names = json.loads((directory / "categories.json").read_text())[column]
    codes = np.load(directory / f"{column}.npy", mmap_mode="r")[:n]
    source = ColumnDataSource(
        {
            "x": np.ascontiguousarray(xy[:, 0]),
            "y": np.ascontiguousarray(xy[:, 1]),
            "c": np.array(codes),
        }
    )
    x0, x1 = float(xy[:, 0].min()), float(xy[:, 0].max())
    y0, y1 = float(xy[:, 1].min()), float(xy[:, 1].max())
    fig = figure(
        width=1000,
        height=750,
        x_range=(x0, x1),
        y_range=(y0, y1),
        toolbar_location=None,
    )
    r = DatashaderRenderer(
        source=source, x="x", y="y", category="c", categories=names, agg="count_cat"
    )
    fig.renderers += [r, DatashaderLabels(points=r, max_labels=40)]
    return fig, ((x0, x1), (y0, y1))


def views(full):
    (x0, x1), (y0, y1) = full
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    out = []
    for i in range(STEPS):
        # Zoom in towards a point off centre, then pan.
        z = 0.75 ** min(i, 7)
        px = cx + (x1 - x0) * 0.15 * (i >= 8) * (i - 7) / 4
        w, h = (x1 - x0) * z, (y1 - y0) * z
        tx, ty = cx - (x1 - x0) * 0.2 * (1 - z) + px, cy + (y1 - y0) * 0.1 * (1 - z)
        out.append(((tx - w / 2, tx + w / 2), (ty - h / 2, ty + h / 2)))
    return out


def run(browser, url, backend, full, shots, tag):
    page = browser.new_page(viewport={"width": 1100, "height": 850})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"{url}?backend={backend}")
    page.wait_for_function("window.Bokeh && Bokeh.index", timeout=60000)
    page.evaluate(f"""() => {{ for (const d of Bokeh.documents) for (const m of d.all_models)
                       if (m.type == 'DatashaderRenderer' || m.constructor.name == 'DatashaderRenderer') m.backend = '{backend}' }}""")
    page.evaluate(LABELS_JS)
    page.wait_for_function(WAIT_LABELS, arg=0, timeout=120000)
    samples = []
    for i, (xr, yr) in enumerate(views(full)):
        n = page.evaluate("() => window.__labels().l.label_stats.layouts")
        page.evaluate(
            """([xr, yr]) => { const {view} = window.__labels()
               view.frame.x_range.setv({start: xr[0], end: xr[1]})
               view.frame.y_range.setv({start: yr[0], end: yr[1]}) }""",
            [xr, yr],
        )
        page.wait_for_function(WAIT_LABELS, arg=n, timeout=120000)
        page.wait_for_timeout(150)
        s = page.evaluate(
            "() => { const {l} = window.__labels(); return {...l.label_stats.last_ms, labels: l.placed_labels().length,"
            " active: l.model.points.active_backend, cells: l.label_stats.grid} }"
        )
        samples.append(s)
        if shots and i in (0, STEPS - 1):
            page.screenshot(path=str(shots / f"labels_{tag}_{backend}_{i}.png"))
    page.close()
    return samples, errors


def summary(samples, key):
    v = sorted(s[key] for s in samples)
    return statistics.median(v), v[int(0.9 * (len(v) - 1))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--n", type=int, nargs="+", default=[1_000_000])
    ap.add_argument("--column", default="Main_cluster_name")
    ap.add_argument("--backends", nargs="+", default=["webgpu", "wasm", "cpu"])
    ap.add_argument("--shots", type=Path, default=None)
    args = ap.parse_args()
    if args.shots:
        args.shots.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
        url, _, srv = _conf.static_server(tmp)
        browser = p.chromium.launch(args=_conf.GPU_ARGS)
        for n in args.n:
            fig, full = page_html(args.directory, n, args.column)
            (Path(tmp) / f"labels_{n}.html").write_text(
                file_html(fig, INLINE, "labels")
            )
            del fig
            for backend in args.backends:
                samples, errors = run(
                    browser, f"{url}/labels_{n}.html", backend, full, args.shots, n
                )
                parts = "  ".join(
                    f"{k} {m:.1f}/{q:.1f}"
                    for k in ("grid", "anchors", "place", "total")
                    for m, q in [summary(samples, k)]
                )
                labels = statistics.median(s["labels"] for s in samples)
                print(
                    f"n={n:>9,} {backend:>6} (active {samples[-1]['active']}, grid {samples[-1]['cells']}): "
                    f"median/p90 ms {parts}; {labels:.0f} labels; errors {len(errors)}",
                    flush=True,
                )
        browser.close()
        srv.shutdown()


if __name__ == "__main__":
    main()
