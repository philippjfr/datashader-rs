"""Time and memory of building a DatashaderPointPlot above server_threshold, without a browser.

    scripts/check-mem.sh 4 && ./to.sh 600 pixi run -e bokeh python manual_tests/holoviews_hybrid/memory.py \
        --rows 10000000 [--context session|jupyter] [--trace]

Builds the plot of ``served_run.py``'s element (three Gaussian clusters, a categorical colour,
``server_threshold`` at half the rows) as the server builds it: ``session`` as a Bokeh server
session does (a document with a session context), ``panel`` as ``panel serve`` does
(``pn.pane.HoloViews`` in that document), ``jupyter`` as a notebook kernel does
(``pn.pane.HoloViews`` rendered for a Panel comm, then the notebook output serialized). Waits for
the service's aggregate pyramid, then prints the time to the output, the process's peak RSS, and
the RSS after each stage. ``--trace`` adds tracemalloc's view of the numpy allocations (the native
ones of datashader_rs are only in the RSS) and what holds memory at the end. ``--update`` shows
the element through a DynamicMap and times a stream event that only changes the shading.
"""

import argparse
import gc
import json
import os
import resource
import subprocess
import sys
import time
import tracemalloc
import types
import weakref
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RS_PYTHON = REPO / "crates" / "datashader-py" / "python"
if (RS_PYTHON / "datashader_rs").exists():
    sys.path.insert(0, str(RS_PYTHON))

MB = 1 << 20


def rss():
    return (
        int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]))
        * 1024
    )


def peak():
    # Bytes on macOS, KiB on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


class Stages:
    def __init__(self, trace):
        self.trace = trace
        self.rows = []
        self.t0 = time.perf_counter()

    def mark(self, name):
        row = {
            "stage": name,
            "t_ms": round((time.perf_counter() - self.t0) * 1000),
            "rss_mb": rss() // MB,
        }
        if self.trace:
            cur, top = tracemalloc.get_traced_memory()
            row.update(traced_mb=cur // MB, traced_peak_mb=top // MB)
            tracemalloc.reset_peak()
        self.rows.append(row)

    def wrap(self, owner, attr, name):
        fn = getattr(owner, attr)

        def wrapped(*args, **kwargs):
            out = fn(*args, **kwargs)
            self.mark(name(*args, out) if callable(name) else name)
            return out

        setattr(owner, attr, wrapped)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=10_000_000)
    ap.add_argument(
        "--context", choices=["session", "panel", "jupyter"], default="session"
    )
    ap.add_argument("--trace", action="store_true")
    ap.add_argument(
        "--update",
        action="store_true",
        help="time an update that only changes the shading",
    )
    args = ap.parse_args()
    if args.rows > 10_000_000:
        sys.exit("at most 1e7 rows on this machine")

    import datashader_bokeh.holoviews as dsh
    import holoviews as hv
    import numpy as np
    import pandas as pd
    import panel as pn
    from bokeh.document import Document
    from datashader_bokeh import viewport

    pn.extension()
    hv.extension("bokeh")
    dsh.register()
    if args.trace:
        tracemalloc.start()
    stages = Stages(args.trace)
    stages.mark("start")
    n = args.rows
    rng = np.random.default_rng(5)
    centers = np.array([(-1.5, -1.0), (1.2, 0.8), (0.0, 1.8)])
    # Made in chunks, so that the peak RSS is the plot's rather than the data's temporaries.
    idx = rng.integers(0, 3, n).astype(np.int8)
    scale = np.array([0.5, 0.35, 0.25])
    x, y = np.empty(n), np.empty(n)
    for start in range(0, n, 1 << 20):
        i = idx[start : start + (1 << 20)]
        z = rng.normal(0, 1, (len(i), 2)) * scale[i, None] + centers[i]
        x[start : start + len(i)], y[start : start + len(i)] = z[:, 0], z[:, 1]
    cat = pd.Categorical.from_codes(idx, ["a", "b", "c"])
    df = pd.DataFrame({"x": x, "y": y, "cat": cat}, copy=False)
    del x, y, idx, cat

    def points(how="eq_hist"):
        return hv.Points(df, ["x", "y"], ["cat"]).opts(
            color="cat",
            width=800,
            height=600,
            xlim=(-4, 4),
            ylim=(-3, 4),
            tools=["box_select"],
            server_threshold=n // 2,
            how=how,
        )

    shading = hv.streams.Stream.define("Shading", how="eq_hist")()
    if args.update:
        # A new element of the same DataFrame on every event, as a callback that changes the
        # shading builds it.
        el = hv.DynamicMap(points, streams=[shading])
    else:
        el = points()
        hv.streams.Selection1D(source=el)
    gc.collect()
    stages.mark("data")
    base = rss()

    plot_cls = dsh.DatashaderPointPlot
    stages.wrap(
        plot_cls,
        "_frame_data",
        lambda plot, element, *a: f"frame data ({plot._mode(element)})",
    )
    stages.wrap(plot_cls, "_swap", "swapped")
    stages.wrap(viewport, "quantize", "quantize")
    stages.wrap(viewport, "_service", "AggregationService")
    services = []
    service_fn = viewport._service

    def service(*a, **k):
        s = service_fn(*a, **k)
        services.append(s)
        return s

    viewport._service = service
    from datashader_rs import server

    index_cls = server.SpatialIndex

    def spatial_index(*a, **k):
        out = index_cls(*a, **k)
        stages.mark("SpatialIndex")
        return out

    server.SpatialIndex = spatial_index

    t0 = time.perf_counter()
    if args.context in ("session", "panel"):
        doc = Document()

        class Session:
            request = types.SimpleNamespace(arguments={}, cookies={}, headers={})
            id = "memory"

        session = Session()
        doc._session_context = weakref.ref(session)
        output = None
        if args.context == "session":
            plot = hv.renderer("bokeh").instance(mode="server").get_plot(el, doc=doc)
            doc.add_root(plot.state)
        else:
            from panel.io.document import set_curdoc

            pane = pn.pane.HoloViews(el)
            with set_curdoc(doc):
                doc.add_root(pane.get_root(doc))
            plot = next(iter(pane._plots.values()))[0]
    else:
        from panel.io.notebook import render_mimebundle
        from pyviz_comms import CommManager

        doc = Document()
        comm = CommManager.get_server_comm()
        pane = pn.pane.HoloViews(el)
        model = pane.get_root(doc, comm)
        stages.mark("pane rendered")
        output = render_mimebundle(model, doc, comm)
        plot = next(iter(pane._plots.values()))[0]
    t_output = time.perf_counter() - t0
    stages.mark("output" if output is not None else "plot built")
    for s in services:
        for event in list(s._pyramid_builds.values()):
            event.wait(300)
    stages.mark("pyramid built")
    if plot._hybrid is not None:
        # The browser's first request, for the whole view, answered on this thread.
        r = plot._hybrid.renderer
        request = {
            "id": 0,
            "x_range": [-4, 4],
            "y_range": [-3, 4],
            "width": 800,
            "height": 600,
        }
        request.update(
            agg=r.agg, values=r.values, category=r.category, categories=r.categories
        )
        r._aggregate_background = False
        r.set_from_json("aggregate_request", request)
        stages.mark(f"first aggregate ({len(r.aggregate_response or b'') // 1024} KB)")
    if args.update:
        from panel.io.document import set_curdoc

        hybrid = plot._hybrid
        t0 = time.perf_counter()
        # In the session's own thread, where HoloViews refreshes the plot at once.
        with set_curdoc(doc):
            shading.event(how="linear")
        kept = plot._hybrid is hybrid and hybrid is not None
        stages.mark(
            f"update, same rows, {round((time.perf_counter() - t0) * 1000)} ms ({'kept' if kept else 'rebuilt'})"
        )
    gc.collect()
    stages.mark("settled")
    out = {
        "rows": n,
        "context": args.context,
        "mode": plot._shown_mode(),
        "output_ms": round(t_output * 1000),
        "output_bytes": None
        if output is None
        else len(json.dumps(output[0], default=str)),
        "data_rss_mb": base // MB,
        "peak_rss_mb": peak() // MB,
        "settled_rss_mb": rss() // MB,
        "stages": stages.rows,
    }
    if plot._hybrid is not None:
        h = plot._hybrid
        out["hybrid_columns_mb"] = {k: v.nbytes // MB for k, v in h.columns.items()}
        s = h.service
        if s is not None:
            out["service_mb"] = {
                "binned offsets": (s._bx.nbytes + s._by.nbytes) // MB
                if s._bx is not s.x
                else 0,
                "values": sum(v.nbytes for v in s._values.values()) // MB,
                "categories": sum(c.nbytes for c, _ in s._categories.values()) // MB,
                "pyramids": sum(
                    getattr(p, "nbytes", 0)
                    for p in s._pyramids.values()
                    if p is not None
                )
                // MB,
            }
    if args.trace:
        snap = tracemalloc.take_snapshot()
        out["top_traced"] = [
            f"{stat.size // MB} MB {stat.traceback[0].filename.split('site-packages/')[-1]}:{stat.traceback[0].lineno}"
            for stat in snap.statistics("lineno")[:12]
        ]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
