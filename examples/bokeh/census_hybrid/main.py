"""The 2010 US census, one point per person (306.7M), with ViewportHybrid.

The server aggregates every view by race on the GPU (or the CPU) until a view holds few enough
people for the browser, then ships them and the browser takes over inside that box.

    python examples/bokeh/census_hybrid/prepare.py ~/data/census/census2010.parq ~/data/census/npy
    CENSUS_DATA=~/data/census/npy bokeh serve examples/bokeh/census_hybrid --port 5090 \\
        --websocket-max-message-size 1073741824 --allow-websocket-origin '*'

``prepare.py --hilbert`` writes the columns sorted along a Hilbert curve instead (e.g. to
``~/data/census/npy-hilbert``): the spatial index is then a ``HilbertIndex``, and the rows of a
zoomed-in view, aggregated on the server or shipped to the browser, are a few contiguous slices.

``CENSUS_BACKEND`` picks the server's backend for wide views, ``gpu`` (the default when there is
one) or ``cpu``; views holding fewer than ``CENSUS_INDEX_ROWS`` people are aggregated from the
rows the spatial index finds, on the CPU. Every server frame is logged as a JSON line to
``CENSUS_EVENTS`` (default ``census_events.jsonl`` next to this file). ``CENSUS_SHADING`` picks
the count_cat shading: ``predominance`` (the default: hue of the largest group, saturation from
its share, lightness from the number of people), ``mix`` or ``entropy``. ``CENSUS_BOX_S`` is the
longest a shipped box may take to send at the browser's measured bandwidth (default 1 s).
"""

import json
import os
import sys
import time
from pathlib import Path

from bokeh.io import curdoc
from bokeh.models import Div
from bokeh.plotting import figure

from datashader_bokeh import DatashaderRenderer, ViewportHybrid

sys.path.insert(0, str(Path(__file__).parent))
from census_data import dataset  # noqa: E402  (imported once per process, shared by sessions)

EVENTS = Path(os.environ.get("CENSUS_EVENTS", Path(__file__).parent / "census_events.jsonl"))
# CENSUS_PIXEL_RATIO=device asks for server frames at the device's pixel ratio throughout.
_ratio = os.environ.get("CENSUS_PIXEL_RATIO", "1")
SERVER_PIXEL_RATIO = None if _ratio == "device" else float(_ratio)
BACKGROUND = os.environ.get("CENSUS_BACKGROUND", "1") != "0"
SHADING = os.environ.get("CENSUS_SHADING", "predominance")
BOX_SECONDS = float(os.environ.get("CENSUS_BOX_S", "1"))
ds = dataset()
session = f"{time.time():.3f}"


def log_event(kind, **fields):
    with EVENTS.open("a") as f:
        f.write(json.dumps({"t": round(time.time(), 3), "session": session, "event": kind, **fields}, default=str))
        f.write("\n")


fig = figure(
    sizing_mode="stretch_both",
    x_range=(-13_900_000, -7_400_000),
    y_range=(2_700_000, 6_400_000),
    x_axis_type="mercator",
    y_axis_type="mercator",
    tools="pan,wheel_zoom,box_zoom,reset",
    active_scroll="wheel_zoom",
    match_aspect=True,
    background_fill_color="black",
    border_fill_color="black",
)
fig.axis.visible = False
fig.grid.visible = False
fig.toolbar.autohide = True

renderer = DatashaderRenderer(
    x="x",
    y="y",
    category="race",
    categories=ds.names,
    agg="count_cat",
    how="eq_hist",
    color_key=ds.colors,
    shading=SHADING,
    cmap="bmy",
    origin=ds.origin,
    data_bounds=ds.bounds,
    server_pixel_ratio=SERVER_PIXEL_RATIO,
)
fig.renderers.append(renderer)
frames = {"n": 0, "last": None}


def aggregate(columns, request):
    t0 = time.perf_counter()
    agg = ds.service.aggregate(request)
    t1 = time.perf_counter()
    buf = ds.service.encode(agg, request)
    t2 = time.perf_counter()
    (x0, x1), (y0, y1) = sorted(request["x_range"]), sorted(request["y_range"])
    limit = int(ds.service.index_share * hybrid.rows)
    in_view = ds.service.index.count_box((x0, x1), (y0, y1), limit=limit)
    frames["n"] += 1
    frames["last"] = {
        "id": request["id"],
        "size": [request["width"], request["height"]],
        "x_range": request["x_range"],
        "y_range": request["y_range"],
        "path": "index" if in_view <= limit else ds.backend,
        "rows_in_view": in_view if in_view <= limit else f">{limit}",
        "aggregate_ms": round((t1 - t0) * 1000, 1),
        "encode_ms": round((t2 - t1) * 1000, 1),
        "bytes": len(buf),
    }
    return buf


t0 = time.perf_counter()
hybrid = ViewportHybrid(
    renderer,
    ds.columns,
    aggregate=aggregate,
    index=ds.service.index,
    background=BACKGROUND,
    box_seconds=BOX_SECONDS,
)
attach_s = time.perf_counter() - t0
renderer.on_selection_request(ds.service.select)

status = Div(
    styles={
        "position": "fixed",
        "top": "12px",
        "left": "12px",
        "z-index": "10",
        "padding": "8px 12px",
        "background": "rgba(0,0,0,0.75)",
        "color": "#ddd",
        "font": "12px/1.5 ui-monospace, monospace",
        "border-radius": "6px",
        "pointer-events": "none",
    }
)
legend = " ".join(f"<span style='color:{c}'>&#9679;</span> {n}" for n, c in zip(ds.names, ds.colors, strict=True))


def update():
    r = renderer
    if r.resident_region is not None:
        mode = f"<b style='color:#7fd17f'>browser</b> inside the box ({len(r.source.data['x']):,} people)"
    else:
        mode = f"<b style='color:#f0a050'>server</b> ({ds.backend})"
    last = frames["last"]
    frame = ""
    if last is not None:
        frame = (
            f"<br>last frame: {last['path']} {last['aggregate_ms']:.0f} + {last['encode_ms']:.0f} ms, "
            f"{last['bytes'] / 1e6:.2f} MB"
        )
    t = ds.timings
    status.text = (
        f"{hybrid.rows:,} people &middot; {mode}{frame}<br>"
        f"server frames: {frames['n']} &middot; boxes shipped: {hybrid.shipped} ({hybrid.shipped_rows:,} people)<br>"
        f"{legend}<br>"
        f"<span style='color:#888'>load {t['load_s']:.1f} s, quantize {t['quantize_s']:.1f} s, "
        f"index {t['index_s']:.1f} s, upload {t['upload_s']:.1f} s</span>"
    )


def on_answered(request):
    log_event(
        "server_frame",
        n=frames["n"],
        **(frames["last"] or {}),
        box=renderer.resident_region,
        shipped=hybrid.shipped,
        shipped_rows=hybrid.shipped_rows,
        prefetched=hybrid.prefetched,
        cancelled=hybrid.cancelled,
        chunks=hybrid.chunks,
    )
    update()


renderer.on_aggregate_answered(on_answered)
renderer.on_change("capabilities", lambda attr, old, new: log_event("capabilities", caps=new, budget=hybrid.max_rows))


def on_region(attr, old, new):
    if new is not None:
        log_event("resident", box=new, rows=len(renderer.source.data["x"]), shipped=hybrid.shipped)
    update()


renderer.on_change("resident_region", on_region)
log_event(
    "session_start",
    rows=hybrid.rows,
    backend=ds.backend,
    server_pixel_ratio=SERVER_PIXEL_RATIO,
    background=BACKGROUND,
    attach_s=round(attach_s, 2),
    **ds.timings,
)
update()

curdoc().add_root(fig)
curdoc().add_root(status)
curdoc().title = "US census 2010, hybrid rendering"
