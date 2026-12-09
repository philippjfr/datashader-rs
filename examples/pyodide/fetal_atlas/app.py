"""The human fetal cell atlas (Cao et al. 2020): 4,062,980 cells of a global UMAP, in the browser.

A Panel app that build.py converts to a Pyodide worker app. The worker fetches the Parquet file,
reads it with pandas and pyarrow, and DatashaderPointPlot aggregates and shades the points on the
main thread with WebGPU, WASM or the CPU. `?data=<url>` loads another copy of the file (relative
URLs resolve against the app), `?backend=<auto|webgpu|wasm|cpu>` picks the backend.

Zoom-to-points and grouped cluster labels are used when the installed datashader-bokeh has them
(DatashaderPointPlot.points_threshold and .labels); otherwise one label per group is drawn at
its median position.

It also runs in CPython (needs pyarrow): panel serve app.py
"""

import asyncio
import io
import json
import sys
import time
from functools import partial

STARTED_MS = time.time() * 1000

import holoviews as hv  # noqa: E402
import pandas as pd  # noqa: E402
import panel as pn  # noqa: E402
import panel_material_ui as pmui  # noqa: E402
import param  # noqa: E402
from panel.custom import JSComponent  # noqa: E402

from datashader_bokeh import DatashaderRenderer  # noqa: E402
from datashader_bokeh.holoviews import DatashaderPointPlot, register  # noqa: E402

hv.extension("bokeh")
register()
IMPORTED_MS = time.time() * 1000

DATA_URL = "https://datasets.holoviz.org/fetal_atlas_umap/v1/fetal_atlas_umap.parq"
README_URL = "https://datasets.holoviz.org/fetal_atlas_umap/README.md"
COLUMNS = {"Main_cluster_name": "Cluster", "cell_type": "Cell type", "tissue": "Tissue", "development_stage": "Stage"}
TITLE = "Human fetal cell atlas"
IN_BROWSER = sys.platform == "emscripten"

# Markers are drawn only below points_threshold rows in view, so size needs it too.
EXTRA = {"points_threshold": 50_000, "size": 4} if "points_threshold" in DatashaderPointPlot.param else {}
SMART_LABELS = "labels" in DatashaderPointPlot.param

color_by = pmui.Select(label="Colour by", options={v: k for k, v in COLUMNS.items()}, value="Main_cluster_name")
show_labels = pmui.Switch(label="Labels", value=True)
status = pn.pane.Markdown("Loading the atlas...", css_classes=["atlas-status"], sizing_mode="stretch_width")
credit = pn.pane.Markdown(
    "Data: Cao et al. (2020), *A human cell atlas of fetal gene expression*, Science 370, eaba7721 "
    "([doi:10.1126/science.aba7721](https://doi.org/10.1126/science.aba7721)), via CZ CELLxGENE "
    f"Discover, CC BY 4.0. [Dataset and README]({README_URL}).",
    sizing_mode="stretch_width",
    styles={"font-size": "0.8em"},
)


class NarrowScreen(JSComponent):
    """Whether the page is narrower than Material UI's sm breakpoint (600 px), where Page shows
    its sidebar as an overlay; only the browser knows, a Pyodide worker or server does not."""

    narrow = param.Boolean(default=False)

    _esm = """
    export function render({ model }) {
      model.narrow = window.matchMedia("(max-width: 599.95px)").matches
    }
    """


narrow_screen = NarrowScreen(width=0, height=0, margin=0)
main = pn.Column(pmui.LoadingSpinner(value=True, size=60, margin=40), sizing_mode="stretch_both", min_height=600)
# Page replaces its default site_url "/" after creating its model, an edit the held document of
# a Pyodide worker cannot serialize; any other value avoids it.
page = pmui.Page(
    title=TITLE, site_url="./", sidebar=[color_by, show_labels, status, credit], main=[narrow_screen, main]
)


def close_sidebar_on_phones(event):
    # Page keeps sidebar_open on small screens and draws the sidebar over the plot.
    if event.new:
        page.sidebar_open = False


narrow_screen.param.watch(close_sidebar_on_phones, "narrow")

# Steps in s and epoch timestamps in ms, printed to the console for the benchmark in the tests.
timings = {"started_ms": STARTED_MS, "imported_ms": IMPORTED_MS}


def wasm_heap_mb():
    if not IN_BROWSER:
        return None
    import pyodide_js

    return pyodide_js._module.HEAP8.length / 1e6


async def read_atlas(url):
    t0 = time.perf_counter()
    if IN_BROWSER:
        from pyodide.http import pyfetch

        response = await pyfetch(url)
        if not response.ok:
            raise OSError(f"{url}: HTTP {response.status}")
        source = io.BytesIO(await response.bytes())
        timings["fetch_mb"] = round(source.getbuffer().nbytes / 1e6, 1)
    else:
        source = url
    t1 = time.perf_counter()
    df = pd.read_parquet(source, columns=["UMAP1", "UMAP2", *COLUMNS])
    del source
    timings["fetch_s"] = round(t1 - t0, 2)
    timings["parse_s"] = round(time.perf_counter() - t1, 2)
    return df


def centroids(df, column):
    med = df.groupby(column, observed=True)[["UMAP1", "UMAP2"]].median()
    return hv.Labels(med.reset_index(), ["UMAP1", "UMAP2"], column).opts(
        text_font_size="9pt", text_color="black", text_alpha=0.85
    )


def make_plot(df, backend=None):
    def set_backend(plot, element):
        for r in plot.state.renderers:
            if isinstance(r, DatashaderRenderer):
                r.backend = backend

    hooks = [set_backend] if backend else []
    empty_labels = hv.Labels([], ["UMAP1", "UMAP2"], "label")

    def umap(color, labels):
        points = hv.Points(df, ["UMAP1", "UMAP2"], [color]).opts(
            color=color,
            cmap="glasbey_hv",
            datashade_threshold=0,
            tools=["hover", "box_select", "lasso_select"],
            active_tools=["wheel_zoom"],
            show_legend=False,
            responsive=True,
            min_height=600,
            xaxis=None,
            yaxis=None,
            title=f"{len(df):,} cells coloured by {COLUMNS[color].lower()}",
            hooks=hooks,
            **EXTRA,
        )
        if SMART_LABELS:
            return points.opts(labels=color if labels else None)
        # A DynamicMap must return the same type for every key, so the overlay is kept.
        return points * (centroids(df, color) if labels else empty_labels)

    return hv.DynamicMap(pn.bind(umap, color_by, show_labels))


def report(step):
    timings["wasm_heap_mb"] = wasm_heap_mb()
    timings["step"] = step
    timings["t_epoch_ms"] = time.time() * 1000
    print("fetal-atlas " + json.dumps(timings))


async def load(url):
    try:
        status.object = "Fetching the atlas..."
        df = await read_atlas(url)
        report("parsed")
        status.object = f"Rendering {len(df):,} cells..."
        t0 = time.perf_counter()
        plot = make_plot(df, query.get("backend"))
        main[:] = [pn.pane.HoloViews(plot, sizing_mode="stretch_both", min_height=600)]
        timings["render_s"] = round(time.perf_counter() - t0, 2)
        page.title = f"{TITLE}, {len(df):,} cells"
        status.object = (
            f"{len(df):,} cells: fetch {timings['fetch_s']} s, read {timings['parse_s']} s, "
            f"plot {timings['render_s']} s"
        )
        report("rendered")
    except Exception as e:
        status.object = f"Could not load {url}: {e}"
        raise


query = {}


def located():
    loc = pn.state.location
    if loc is None or not loc.href:
        return False
    query.update(loc.query_params)
    return True


async def start_in_worker():
    # The worker learns the page's URL (and ?data=) only after the first render.
    for _ in range(200):
        if located():
            break
        await asyncio.sleep(0.05)
    await load(query.get("data", DATA_URL))


def on_load():
    # Also runs while `panel convert` executes the script, without a URL; nothing is loaded then.
    if located():
        pn.state.execute(partial(load, query.get("data", DATA_URL)))


if IN_BROWSER:
    asyncio.ensure_future(start_in_worker())
else:
    pn.state.onload(on_load)
page.servable()
