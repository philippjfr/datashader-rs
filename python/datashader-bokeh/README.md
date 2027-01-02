# datashader-bokeh

A Bokeh renderer that aggregates and shades millions of points in the browser with [datashader-js](https://github.com/philippjfr/datashader-rs/tree/main/js/datashader-js): on the GPU with WebGPU, or on the CPU with WebAssembly where WebGPU is missing. `DatashaderRenderer` goes into a normal `figure`, so axes, grids, tools and ranges are Bokeh's own, and every pan or zoom re-aggregates at the screen's resolution without a round trip to Python. Output matches `datashader.Canvas.points` plus `tf.shade` to within 8/255 on 99.8% of pixels.

## Install

```
pip install datashader-bokeh
```

It requires Bokeh 3.10.x. The package ships a prebuilt BokehJS extension that bundles datashader-js and its WASM module, so no Node.js or Rust is needed to install or use it.

## Example

```python
import numpy as np
from bokeh.io import save
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure

from datashader_bokeh import DatashaderRenderer

rng = np.random.default_rng(0)
x, y = rng.normal(size=(2, 1_000_000)).astype(np.float32)
source = ColumnDataSource({"x": x, "y": y, "v": x * y})

fig = figure(width=800, height=600, x_range=(-4, 4), y_range=(-4, 4), active_scroll="wheel_zoom")
fig.renderers.append(DatashaderRenderer(source=source, x="x", y="y", cmap="fire", how="log"))
save(fig, "points.html")
```

`save`, `file_html` and `show` produce a page that works on its own: BokehJS, the extension and the data are inlined with INLINE resources. With CDN resources BokehJS comes from cdn.bokeh.org and the extension is still inlined: Bokeh only loads an extension from a CDN when it is an npm package, from unpkg. `bokeh serve` apps work unchanged; the server serves the extension at `/static/extensions/datashader_bokeh/`.

Each release's extension is also on cdn.holoviz.org, for pages that embed documents with `json_item` and load the scripts themselves (after BokehJS 3.10):

```html
<script src="https://cdn.holoviz.org/datashader-bokeh/0.3.0/dist/datashader_bokeh.min.js"></script>
```

`dist/datashader_bokeh.js` is the unminified build and `dist/build-info.json` records the Bokeh version it was built against.

## Zoomable histograms

Pan or zoom on x to count the rows in the new range. The y axis follows the tallest
visible bar. Hover for the interval, total count and counts by category.

~~~python
from bokeh.plotting import figure, show
from datashader_bokeh import add_histogram

plot = figure(tools="xpan,xwheel_zoom,reset", active_scroll="xwheel_zoom")
add_histogram(plot, frame, "age", category="region", bin_px=5, normalize=True)
show(plot)
~~~

Use `bins=100` to keep the number of bars fixed while their edges move. Otherwise
`bin_px` sets the target width in CSS pixels (default 4). The last bin includes
its right edge. `normalize=True` divides heights by their visible total and the bin
width so the area is one. `log=True` uses a log y axis and hides nonpositive bars.
Pass `weights="sales"` to sum sales in each bin, or add `agg="mean"` to average them.
`category` stacks bars in category order, with the same `color_key` as `count_cat`.

For HoloViews, pass the **unbinned** element to `histogram` instead of calling
`hv.operation.histogram` first:

~~~python
import holoviews as hv
from datashader_bokeh.holoviews import histogram

hv.extension("bokeh")
h = histogram(hv.Dataset(frame), dimension="age", bin_px=5).opts(width=720, logy=True)
h
~~~

At or below `datashade_threshold` (100,000 rows) this returns a normal `hv.Histogram`.
Above it, `AdaptiveHistogram` retains the input column. Category stacks and Parquet
sources always use the adaptive plot. You can put it next to a points plot with
`h + points` or add a reference line with `h * hv.VLine(0)`. Overlaid histograms
share a y range that fits all visible bars and the y extents of other layers such as a
curve. Set `.opts(ylim=...)` on the histogram to fix the range; a `ylim` set on the
overlay itself is not seen by the histogram layer. For a HoloMap or DynamicMap, set
`datashade_threshold=0` to keep the adaptive element across nonempty frames.

Use `histogram(..., normalize=True)` for density on either side of the threshold.
On an adaptive histogram, `.opts(density=True)` scales the visible bars to unit
area. HoloViews uses `.opts(normalize=...)` to compute axis ranges across frames.

Both APIs keep rows above `server_threshold` (10 million by default) in Python.
This needs a live Bokeh or Panel server and datashader-rs. Use `server_threshold=None`
for standalone HTML when the rows fit in the browser. A Parquet source always uses
the server. Histograms in the same process share the requested columns while
plots use them. Those columns must fit in server memory:

~~~python
from datashader_rs import read_parquet

histogram(source=read_parquet("census.parquet"), dimension="x", category="race")
~~~

## Server-downsampled curves

`datashader_bokeh.holoviews.register()` also registers `DatashaderCurvePlot` for `hv.Curve`
when `datashader-rs` provides 1D downsampling (leaving the default `CurvePlot` in place
otherwise). At or below `downsample_threshold` (100,000 rows by default), `hv.Curve` renders
as a normal Bokeh curve; automatically intercepted in-memory curves with unsorted, NaN or
non-numeric `x`, or 64-bit integer `y` spanning more than 2**53, also fall back to `CurvePlot`
with a warning (explicit Parquet sources and raw kernels remain strict). Above the threshold,
the server keeps the series in Python (or memory-mapped from a Parquet column pair via
`source=`), downsamples the visible window to `n_out` points (`2..16384`, default: plot inner
pixel extent along the independent axis), and pushes browser-only updates on every debounced
range change while dropping stale responses by request id and data generation:

~~~python
import holoviews as hv
import datashader_bokeh.holoviews as dsh

hv.extension("bokeh")
dsh.register()

hv.Curve((x, y), "time", "signal").opts(algorithm="minmax-lttb", minmax_ratio=4)
# Or backed by an ascending-x Parquet file (never loaded in full into memory or the browser):
hv.Curve(([], []), "time", "signal").opts(source=("series.parquet", "time", "signal"))
~~~

A Parquet `source` must have its `x` column ascending through the whole file, with `x` and
`y` as float32 or float64 columns (`y` is stored in `x`'s dtype); other columns in the file
can be shown in hover. `write_parquet` sorts rows along a Hilbert curve by default, which
scrambles a time series, so write the file with `order="none"` from sorted `x`:

~~~python
import numpy as np
from datashader_rs import write_parquet

order = np.argsort(t, kind="stable")
write_parquet("series.parquet", t[order], v[order], names=("time", "signal"), order="none")
~~~

Only row groups overlapping the view (plus one neighbour on each side) are read, and wide
views are streamed `batch_rows` rows at a time; a single row group larger than that is read
whole, so keep `row_group_rows` well below it.

Each sampled curve owns its `ColumnDataSource`, so it is left out of HoloViews'
`shared_datasource` merging (as is a `DynamicMap` curve, since any later frame may be
sampled), and the curves of an `NdOverlay` are drawn as separate lines
rather than one batched `MultiLine`. `steps-*` interpolation is applied after sampling, within
each run of finite values, so a step never spans a gap. The server caps MinMaxLTTB at
`n_out * minmax_ratio <= 262,144` candidates by lowering `minmax_ratio`.

When the visible part of an in-memory, linear-axis, non-stepped `hv.Curve` (or a homogeneous
`hv.NdOverlay` of curves whose combined rows exceed `downsample_threshold`) is dense, the plot
switches from downsampled lines to a server-side aliased line count aggregate shaded in the
browser with `cmap` and `how`. The switch runs with hysteresis so a viewport near the boundary
does not flicker: it enters the datashaded aggregate at `rasterize_threshold` visible samples
per CSS pixel along the independent axis (128 by default) and returns to downsampled lines
only below half that density (64 by default). Set `rasterize_threshold=None` to stay on
downsampled lines at all zoom levels. Without a live server, a dense initial view embeds one
aggregate and logs one warning; an `NdOverlay` is judged by its combined rows, so many
individually small curves also become one image. Curves that are layers of an `hv.Overlay`,
of a HoloMap or DynamicMap of overlays, or of an `NdOverlay` with mixed options keep their own
coloured downsampled lines.

For plain Bokeh figures, `add_curve(plot, source, "x", "y", algorithm="lttb")` wires a
`Line` glyph to a `DatashaderCurve` controller directly. Extra keywords go to `plot.line`;
with `x_range_name` or `y_range_name`, the controller follows the same named ranges.

## Properties

| property | default | |
|---|---|---|
| `source` | | `ColumnDataSource` with the point columns. Float32 columns are used as is, others are converted. |
| `x`, `y` | | Coordinate column names. |
| `histogram` | `False` | Draw bars that re-bin the visible x range instead of a shaded image. See `add_histogram`. |
| `bins`, `bin_px` | `None`, `4` | Histogram bin count, overriding `bin_px`, the target bin width in CSS pixels. Integer columns get whole-number widths on half-integer edges unless `bins` is set. |
| `normalize` | `False` | Scale the visible histogram bars to unit area. |
| `integer_x`, `y_limits` | `None`, `None` | Histogram: treat x as integers (`None` detects integer typed arrays), and fix either end of the y range (`None` ends follow the bars and other layers). |
| `values` | `None` | Column reduced by `sum`, `mean`, `min` and `max`. |
| `category` | `None` | Column with each point's category, for `count_cat`. Integer codes are used as is; string and pandas categorical columns are replaced in the source by `int16` codes. |
| `categories` | `None` | Category names in code order. Set from the labels when `category` is a string or categorical column; for integer codes it names them (needed for a dict `color_key`) and fixes their number. |
| `agg` | `"count"` | `count`, `sum`, `mean`, `min`, `max` or `count_cat`. Set `values` (or `category`) before switching to a reduction that needs it. |
| `how` | `"eq_hist"` | `linear`, `log`, `cbrt` or `eq_hist`, as in `tf.shade`. |
| `cmap` | `"viridis"` | A colormap name as in datashader and colorcet: `viridis`, `inferno`, `Greys9`, `Hot`, `fire`, `bmy`, `kbc`, `blues` and the other names in datashader-js's `CMAPS`; `mpl_viridis`, `mpl_inferno`, `mpl_magma`, `mpl_blues` and `magma` are matplotlib's. Not used by `count_cat`. |
| `color_key` | `None` | `count_cat` colours: a list in code order or a dict of category name to colour. `None` uses datashader's `Sets1to3`. |
| `alpha`, `min_alpha` | `255`, `40` | `count_cat` alpha of the densest and of the sparsest non-empty pixel, as in `tf.shade`. |
| `color_baseline` | `None` | `count_cat`: subtracted from each category count before mixing colours; `None` uses the minimum. |
| `spread` | `0` | Spread each non-empty pixel by this many pixels after shading, as `tf.spread`; `0` is off. Takes precedence over `dynspread`. |
| `shape` | `"circle"` | `circle` or `square`, for `spread` and `dynspread`. |
| `dynspread` | `True` | Spread adaptively as `tf.dynspread`, by up to `max_px` while the share of non-empty pixels with non-empty neighbours stays below `threshold`, so sparse points stay visible when zoomed in. Applies when `spread` is `0`. |
| `threshold`, `max_px` | `0.5`, `3` | `dynspread` parameters. |
| `background` | `None` | Colour under empty pixels; `None` leaves them transparent. |
| `backend` | `"auto"` | `auto` (WebGPU, then WASM, then the JS CPU loop), `webgpu`, `wasm` or `cpu`. |
| `active_backend` | | Read-only, set by the browser after each upload: `webgpu`, `wasm` or `cpu`. |
| `bandwidth_probe` | `None` | URL the browser downloads once and times for the bandwidth estimate in `capabilities`. |
| `capabilities` | | Read-only, set by the browser on connect: what it can aggregate locally (WebGPU adapter and limits, `deviceMemory`, cores, WASM SIMD and threads, bandwidth). `renderer.client_capabilities` parses it into a `ClientCapabilities`. |

Shading and spreading options (`how`, `cmap`, `color_key`, `alpha`, `min_alpha`, `color_baseline`, `spread`, `shape`, `dynspread`, `threshold`, `max_px`, `background`) re-shade the last aggregate without aggregating again. Switching `agg` aggregates again, and uploads only if the resident points lack its column. Changing the data, `x`, `y`, `values`, `category` or `backend` uploads the points again, and so does patching the source.

Streaming writes only the new rows. A source that has streamed is uploaded with room for twice its rows (at most the rollover), so later streams append in place until that fills up, then one full upload doubles the room again. With a rollover the resident points become a ring: each stream overwrites the oldest rows, which is exact because aggregation does not depend on point order. A stream that the view cannot apply this way (a rollover that changes or that cuts rows the source already had) uploads everything instead.

`level` defaults to `image`, so grids and glyphs draw on top. Without explicit ranges, `DataRange1d` spans the data.

### Categories

```python
df["species"] = df["species"].astype("category")
source = ColumnDataSource(df)
renderer = DatashaderRenderer(
    source=source,
    x="x",
    y="y",
    agg="count_cat",
    category="species",
    categories=list(df["species"].cat.categories),
    color_key={"setosa": "#e41a1c", "versicolor": "#377eb8", "virginica": "#4daf4a"},
)
```

`ColumnDataSource(df)` turns a categorical column into strings, so pass `categories` to keep the categorical's order; without it the sorted labels are used. Stream new rows as integer codes, or as labels when `categories` is set.

### Hover

`DatashaderHoverTool` shows the aggregate value of the pixel under the cursor in a normal Bokeh tooltip, as hover on HoloViews' `rasterize` and `datashade` does:

```python
from datashader_bokeh import DatashaderHoverTool

fig.add_tools(DatashaderHoverTool())
```

By default the tooltip lists `x`, `y` and the value (`count`, or for example `mean(v)`); for `count_cat` it lists the total and the count of each category present in the pixel, with its colour. When the pixel under the cursor is empty, the tooltip snaps to the nearest non-empty pixel within `radius` screen pixels (default 5) and describes that pixel, so sparse points are easy to hit; `radius=0` reads only the pixel under the cursor, and empty pixels with nothing nearby show no tooltip. The value is the aggregate before `spread`, at device-pixel resolution, so on a high-DPI screen it belongs to a quarter of a CSS pixel. The tooltip follows zooms and data changes with the cursor still.

`tooltips` and `formatters` work as on Bokeh's `HoverTool`, with these fields:

| field | |
|---|---|
| `$x`, `$y` | Data coordinates of the cursor, or of the centre of the pixel the tooltip snapped to (`$sx`, `$sy`: the cursor on screen). |
| `$col`, `$row` | The aggregate cell, counted from x and y min in device pixels. |
| `@value` | The aggregate value; the total count for `count_cat`. |
| `@count`, `@sum`, `@mean`, `@min`, `@max` | The same value under the reduction's name; `@count` is the total for `count_cat`. |
| `@{name}` | The count of category `name` (`count_cat`). |

```python
DatashaderHoverTool(
    tooltips=[("points", "@count{0,0}"), ("setosa", "@setosa")],
    renderers=[renderer],  # default "auto": every DatashaderRenderer in the figure
)
```

`show_arrow` and `attachment` place the tooltip as on `HoverTool`.

On WebGPU the aggregate stays on the GPU; the tool reads back only the hovered cell, about 0.3 ms and 4 bytes per category, and only when the cursor or the frame changes. With `radius > 0` it reads the window of cells around the cursor in one readback (about 0.5 ms for 41 by 41 cells) and reuses it while the cursor stays within it.

With `rows=True` the tooltip also shows the row nearest to the cursor within `row_radius` screen pixels (default 5): `$index` is its row number and `@{column}` the value of each column in the renderer's `hover_columns`. The lookup runs on datashader-core's spatial index in the browser in client mode and on the server in server mode (see below).

### Selections

Bokeh's `BoxSelectTool`, `LassoSelectTool` and `PolySelectTool` select the rows of a `DatashaderRenderer` in the figure. The renderer's `selection` holds them as a bitmask in the selection wire format shared with datashader-core and `datashader_rs.Selection`; `renderer.selection_mask(n)` decodes it to a boolean array and `renderer.set_selection(mask)` sets it from Python. In client mode the query runs in the browser on datashader-core's spatial index (compiled to WASM); in server mode the geometry goes to the server and the answer comes back as the same bitmask.

Bokeh's tools always replace the selection. `DatashaderBoxSelectTool` and `DatashaderLassoSelectTool` are drop-in replacements that also honour the tool's `mode` and the modifier keys (Shift appends, Ctrl intersects, Shift+Ctrl subtracts), clear the selection on Escape and invert it from the tool's menu. They select glyph renderers as Bokeh's tools do, and `datashader_renderers` picks the DatashaderRenderers ('auto' is all of them). In server mode the request carries the mode and the renderer combines the server's answer with the current selection, so `on_selection_request` callbacks only compute the rows inside the geometry.

```python
from datashader_bokeh import DatashaderBoxSelectTool, DatashaderLassoSelectTool

fig.add_tools(DatashaderBoxSelectTool(), DatashaderLassoSelectTool())
renderer = DatashaderRenderer(..., selection_color=None, nonselection_alpha=0.2, nonselection_color="lightgray")
```

While there is a selection the renderer draws the selected rows over the others, which are drawn at `nonselection_alpha` (default 0.2). `selection_color` and `nonselection_color` draw either set in one colour instead of the colormap, and `show_selection=False` draws all rows alike. Drawing the selection aggregates the selected and the other rows once more per view, and needs the rows in the browser (client mode) on WebGPU or WASM; in server mode and on the JS CPU backend all rows are drawn alike. To highlight rows in either mode without sending a bitmask, see [Highlighting linked selections](#highlighting-linked-selections).

#### Reporting a brush without a row mask

To link plots by column values, set `selection_policy="geometry"` instead of the default `"mask"`. In both client and server mode the renderer draws only the latest box or lasso in data coordinates, regardless of the reported selection mode. Moving the brush repaints the region over the existing image without aggregating again or sending selected rows. Set `selection_color` to colour the outline and translucent fill. By default the Datashader tools use their `overlay` fill and line styles. `show_selection=False` hides it.

```python
from datashader_bokeh import DatashaderBoxSelectTool, DatashaderLassoSelectTool, DatashaderTapTool

renderer.selection_policy = "geometry"
renderer.hover_columns = ["vessel_id"]
fig.add_tools(DatashaderBoxSelectTool(), DatashaderLassoSelectTool(), DatashaderTapTool(mode="replace"))


def on_brush(attr, old, new):
    if new is not None:
        print(new["mode"], new["geometry"])


renderer.on_change("selection_geometry", on_brush)
```

Call `renderer.clear_selection_geometry()` from Python to remove the region and cancel a pending tap. This sets `selection_geometry` to `None`, as do Escape with a Datashader select tool and plot reset. Each gesture sets a new `id`, the tool's `mode` and a `geometry` dictionary:

| `type` | Fields |
| --- | --- |
| `rect` | Bounds in data coordinates, ordered `x0 <= x1` and `y0 <= y1` regardless of drag direction. |
| `poly` | `x` and `y` lists in data coordinates, implicitly closed. The browser simplifies the ring to one CSS pixel on release and keeps at most 1,024 vertices. A lasso with fewer than three vertices clears the brush in `replace` mode and leaves it unchanged in other modes. |
| `tap` | `x`, `y`, the nearest `row` within the row hover radius (5 pixels), and its `hover_columns` values in `keys`. A miss gives `None` and `{}`. `bin` gives the tapped aggregate cell's bounds in the same format as a box, or `None` without a cell. |
| `legend` | `column` (the renderer's `category`) and `category` (the clicked label). Call `renderer.link_legend(fig.legend[0])` on a Bokeh legend with one `legend_label` per category. |

Only an active `DatashaderTapTool` reports taps on its target renderers. Its default mode is `toggle` (reported as `xor`), and Shift appends. In server mode register `renderer.on_hover_request(service.nearest_rows)` for taps. A missing or timed-out reply leaves the current selection unchanged. Only expose columns that may leave the server. No `on_selection_request` callback is needed.

Each report describes one gesture. To combine selections, apply `mode` in your callback. A reported tap or legend click removes the drawn region, even when the tap mode is `append` or `xor`. Invert only applies to masks. See the [Bokeh server example](../../examples/bokeh/server_app/main.py) for all four gestures.

### Zooming in to points

Zoomed in far enough, an aggregate of a few scattered points is hard to read. `add_points` adds a scatter glyph that takes over from the image whenever the view holds at most `threshold` rows, and hands back to the image once it holds more than 1.25 times as many, so a view near the boundary does not flicker:

```python
fig = figure(output_backend="webgl")
renderer = DatashaderRenderer(source=source, x="x", y="y", agg="count_cat", category="species", ...)
fig.renderers.append(renderer)
renderer.add_points(fig, threshold=50_000, size=6, marker="circle")
```

Keyword arguments go to `fig.scatter`. To keep the density the image showed, the markers are coloured and faded by it, both recomputed in the browser as you pan and zoom and never synced to Python:

- Colour: without a `color`, the markers take the category's `color_key` colour for `count_cat`, so they match the image. For `count`, each marker takes the colour the image of the view has around it: the browser counts the rows in view per pixel and normalises the counts with `how`, as the image does, and gives each marker the `cmap` colour of the mean pixel count of the rows within about one and a half marker widths. An isolated marker has the colour of a single-count pixel and a dense cluster that of the dense pixels. Other reductions use the last colour of `cmap`. `renderer.points_density_color = False` keeps the glyph's colour, and so does a `color`, `fill_color` or `line_color` passed to `add_points`.
- Alpha: the browser bins the rows in view on a grid of cells one marker wide, and picks the alpha at which the markers piled up in the densest cells (the 99th percentile of the non-empty cells) reach 90% opacity, between 0.15 and 1, times the glyph's own alpha. Dense areas read darker, and zooming in, as the markers spread out, raises the alpha again. Selected markers get the alpha of their own overlap, never less than the others, and Bokeh's nonselection alpha fades the rest further. `renderer.points_density_alpha = False` keeps the glyph's alpha, and so does an `alpha`, `fill_alpha` or `line_alpha` passed to `add_points`.

The glyph is `renderer.points_renderer` and the threshold `renderer.points_threshold` (0 turns it off); any glyph renderer whose fields name columns of `source` can be set there. Its source is a separate `ColumnDataSource` that the browser fills with the rows in view, never synced back to Python. Finding them is one pass over the x and y columns, about 2.5 ms for 3 million rows. The selection is drawn on the markers with the glyph's selection styling, and the Datashader select tools keep selecting the renderer's rows. Nothing is aggregated while the markers are shown: `DatashaderHoverTool` describes the marker under the cursor instead, with `point_tooltips` (by default x, y and `hover_columns`, or every column), category codes shown as names. This works in client mode and inside a `ViewportHybrid`'s `resident_region`; server aggregates stay images. Use `output_backend="webgl"` for thresholds in the tens of thousands: 42,000 markers pan at 60 fps with WebGL and about 30 fps on a 2D canvas.

### Cluster labels

`DatashaderLabels` names the clusters of a categorical column over a `DatashaderRenderer`, where they are dense in the current view. It holds no data of its own: it reads the renderer's source, and when it labels the renderer's own `category` it reuses the points the renderer already holds, so adding labels transfers nothing.

```python
from datashader_bokeh import DatashaderLabels

renderer = DatashaderRenderer(source=source, x="x", y="y", category="cell_type", agg="count_cat")
labels = DatashaderLabels(points=renderer, fine_by="subtype", category_colors=True)
fig.renderers += [renderer, labels]
```

On every pan and zoom the labels are laid out again for the view: the points are counted per category on a coarse grid (`cell_size` screen pixels per cell, on the renderer's backend), each category's density is smoothed and split into dense regions, and each region with enough of the category's visible points (`min_share`, `min_count`) and enough of all points in it (`min_purity`) gets a label at its density peak. A category split into islands gets a label on each, a curved cluster gets its label on the points rather than at its mean, and a category sprinkled through another's cluster gets none there. Labels go in order of points, on their anchor or next to it with a leader line, never overlapping and at most `max_labels`; after a small pan or zoom a label stays where it was while that is still on its cluster.

`by` labels another column than the renderer's `category` (the points are then uploaded once more with its codes), and `fine_by` names a finer column, such as subtypes of the types in `by`: a type whose regions cover `fine_coverage` of the view (20% by default) is labelled by its subtypes instead. String and categorical columns are encoded to codes as for `category`. The text is drawn in `text_color` with a halo in the background colour (`halo_color`, `halo_width`), or in each category's colour with `category_colors=True`. Sizes are in CSS pixels and do not change with zoom: the label with the most visible points is drawn at `font_size` (15) and the others scale with the square root of their share down to `min_font_size` (11; None for one size). `font_weight` and `font_family` set the font.

Where the browser holds the rows (client mode, or a `resident_region` that holds the view) it finds the anchors itself. Elsewhere in server mode it asks the server for the anchors of the view (`label_request`) and places them as usual; the server counts the same coarse grid with the same rules, so both find the same anchors for the same view. `labels.serve(service)` answers from a `datashader_rs` `AggregationService` that holds `by` (or the renderer's `category`) and `fine_by` as categorical columns, `ViewportHybrid.serve_labels(labels)` from the hybrid's own service, and `on_label_request(counts, codes=)` from any function that returns a view's count grid. Without a server answering, no labels are drawn outside the browser's rows.

```python
service = AggregationService(df["x"], df["y"], {"cell_type": df["cell_type"], "subtype": df["subtype"]}, origin="min")
renderer = DatashaderRenderer(aggregation="server", x="x", y="y", category="cell_type", origin=service.origin, ...)
labels = DatashaderLabels(points=renderer, fine_by="subtype", fine_categories=list(df["subtype"].cat.categories))
labels.serve(service, background=True)
```

## Time windows

With a `time` column (datetimes, which Bokeh sends as milliseconds since the epoch), `time_window=(start, end)` draws only the points with `start <= time < end`. `time_slider` adds a date-time range slider over the data's time range, linked to `time_window` in the browser, and a play button that steps the window:

```python
from bokeh.layouts import column
from datashader_bokeh import DatashaderRenderer, time_slider

renderer = DatashaderRenderer(source=ColumnDataSource({"x": x, "y": y, "t": t}), x="x", y="y", time="t")
fig.renderers.append(renderer)
slider = time_slider(renderer, t.min(), t.max(), window=6 * 3_600_000, play_step=3_600_000)
show(column(fig, slider.layout))
```

In client mode each new window re-aggregates the points already in the browser (on the GPU with WebGPU), with no upload. In server mode the aggregate requests carry `"time_window"` and `"time_unit": "ms"` after the same debounce as a pan, and `datashader_rs.AggregationService(x, y, time=t)` answers them. Any widget can drive the window instead, for example `widget.js_link("value", renderer, "time_window")`. The JS CPU backend has no time windows. [examples/bokeh/time_window.py](https://github.com/philippjfr/datashader-rs/blob/main/examples/bokeh/time_window.py) scrubs two weeks of synthetic vessel positions over a map.

## Basemaps and tiles

Over a `WMTSTileSource` (or `hv.Tiles`) with Web Mercator axes, the renderer snaps its image to the basemap's pixel grid (`align_to_map="auto"`, the default), so points stay in the same pixels as you pan and switch pixels where the basemap does on zoom. `tile_mode=True` draws whole XYZ tiles instead, cached in the browser per tile, aggregation, time window and colormap, so panning back or zooming out to a view seen before draws cached tiles, and all tiles of a zoom level shade with one normalization. In server mode the browser asks for batches of tiles, which `on_tile_request` answers:

```python
from datashader_rs import AggregationService

service = AggregationService(x, y, {"type": kinds}, time=t)
renderer = DatashaderRenderer(
    aggregation="server", x="x", y="y", agg="count_cat", category="type", tile_mode=True, tile_size=256
)
renderer.on_aggregate_request(service.handle)
renderer.on_tile_request(service)
```

In HoloViews, `hv.Points(...).opts(tile_mode=True)` over `hv.Tiles` does the same. Tile mode takes `count`, `sum`, `mean`, `min`, `max` and `count_cat` with `mix` shading (others draw the view, with a console warning). While a selection or highlight is shown the view is drawn, and hover reports nothing in tile mode yet. [examples/ais/bokeh_app.py](https://github.com/philippjfr/datashader-rs/blob/main/examples/ais/bokeh_app.py) is a ship-traffic app with tracks, a time slider and lasso selection. See [docs/notes/basemap-alignment.md](https://github.com/philippjfr/datashader-rs/blob/main/docs/notes/basemap-alignment.md).

## Choropleths from points

`ZonalChoropleth` fills polygons by an aggregate of the points inside each one, counts per county from millions of pings for example, without aggregating to a grid first. It needs datashader-rs: `datashader_rs.AggregationService.zonal` computes the values and the polygons are drawn as a Bokeh `MultiPolygons` glyph with a colour mapper and a hover tool.

```python
from bokeh.plotting import figure, show
from datashader_rs import AggregationService
from datashader_bokeh import ZonalChoropleth

service = AggregationService(lon, lat, {"signal": signal}, coordinates="lnglat", time=t)
counties = geopandas.read_file("counties.gpkg").to_crs(4326)  # any polygons datashader_rs.Zones reads

counts = ZonalChoropleth(service, counties, "count", cmap="Inferno256", how="log")
fig = figure(x_axis_type="mercator", y_axis_type="mercator")
fig.add_tile("CartoDB Positron")
counts.add_to(fig, color_bar=True)
show(fig)
```

The first argument is an `AggregationService` or a table of points (a DataFrame, a dict of arrays or a PyArrow Table, with `x=`, `y=`, `coordinates=` and `time=` naming its columns). The polygons can be GeoArrow, spatialpandas, shapely, a GeoPandas `GeoSeries` or `GeoDataFrame`, or `(coords, offsets)` arrays. A GeoPandas object in EPSG:4326 or EPSG:3857 says what its coordinates are; otherwise pass `polygon_coordinates="lnglat"`, `"mercator"` or `"cartesian"` (the default is that of the points). Polygons in degrees are drawn in Web Mercator metres, to sit on a basemap; `mercator=False` keeps degrees.

`reduction` is `count`, `sum`, `mean`, `min`, `max` or `count_cat` of a `column`. A point on an edge two polygons share counts in one of them. A polygon without points has a count of 0 and a NaN mean, drawn in `nan_color` (transparent by default). `count_cat` fills each polygon with the `color_key` colour of its most frequent category and lists every category's count on hover.

`how` is `"linear"`, `"log"` or `"eq_hist"`, for Bokeh's `LinearColorMapper`, `LogColorMapper` and `EqHistColorMapper` over `cmap` (a Bokeh palette name such as `"Viridis256"`, a colorcet name or a list of colours). The mapper spans the values of the current result and follows every update; `span=(low, high)` fixes it, so that time windows compare. The hover shows the columns of a `GeoDataFrame` (or the `properties` you pass, a dict of arrays or a DataFrame) and the value; `tooltips=` replaces it. `renderer`, `source`, `mapper`, `hover` and `color_bar()` are the Bokeh models, for layouts of your own.

`update(time_window=(start, end), predicates=[...], mask=...)` recomputes the values, keeping whatever it is not given, and replaces only the value column of the source. `time_window` takes datetimes or milliseconds since the epoch, `predicates` the range and membership predicates of `AggregationService.select_predicates`, and `mask` a boolean array or `datashader_rs.Selection` over the service's rows. In a Bokeh or Panel server session it can follow other models through Python callbacks:

```python
slider = time_slider(density, t0, t1, window=24 * 3_600_000)  # density: a DatashaderRenderer over the service
slider.link(counts)  # or counts.follow_time(slider), or counts.follow_time(density)
counts.follow_selection(density)  # count only the rows selected on the DatashaderRenderer
```

`follow_selection` takes the renderer's `selection` over the service's rows, or with `selection_policy="geometry"` the last box or lasso, whose rows `AggregationService.select` finds. Without a server (`show`, `save`, `file_html`) the page has the values computed last and the slider does not change them. Recomputing is fast: 3 million points in 1320 regions take a few milliseconds per window. [examples/zonal/bokeh_app.py](https://github.com/philippjfr/datashader-rs/blob/main/examples/zonal/bokeh_app.py) fills synthetic regions from three million synthetic pings, with a time slider, a lasso and the pings themselves as a density layer.

### Choropleths in HoloViews

`element()` returns the polygons as an `hv.Polygons` with the properties and the value as value dimensions, so HoloViews colours them with `color=` that dimension. It takes the same `time_window`, `predicates` and `mask` as `update`, for that call only, so a `DynamicMap` recomputes the values for every stream event or widget change:

```python
import holoviews as hv
import panel as pn

zones = ZonalChoropleth(service, counties, "count")
style = dict(color="count", cmap="inferno", cnorm="eq_hist", colorbar=True, tools=["hover"])

static = zones.element().opts(**style)  # one set of values, for hv.save or a notebook

window = pn.ui.DatetimeRangeSlider(start=t0, end=t1, value=(t0, t0 + pd.Timedelta("1D")))
dynamic = hv.DynamicMap(pn.bind(lambda w: zones.element(time_window=w).opts(**style), window.param.value))
pn.Column(window, hv.Tiles("https://tile.openstreetmap.org/{Z}/{X}/{Y}.png") * dynamic).servable()
```

A `Stream` works as well: `hv.DynamicMap(lambda time_window: zones.element(time_window=time_window), streams=[hv.streams.Stream.define("Window", time_window=(t0, t1))()])`. With `register()`, polygons with more than `server_threshold` vertices (100,000) are aggregated to a grid like other `hv.Polygons`; set `server_threshold=None` on the element to keep the patches of a detailed choropleth. [examples/holoviews/zonal.py](https://github.com/philippjfr/datashader-rs/blob/main/examples/holoviews/zonal.py) is the HoloViews version of the example.

## HoloViews

`datashader_bokeh.holoviews` draws `hv.Points` through a `DatashaderRenderer` once they have more than `datashade_threshold` rows (100,000 by default), so a normal HoloViews workflow works with millions of points. At or below the threshold the plot is HoloViews' own `PointPlot` with its scatter glyph. It needs HoloViews (`pip install datashader-bokeh[holoviews]`); `import datashader_bokeh` does not import it.

```python
import holoviews as hv

from datashader_bokeh.holoviews import register

hv.extension("bokeh")
register()  # DatashaderPointPlot becomes the bokeh plot class of hv.Points; unregister() restores the old one

hv.Points(df, ["x", "y"], ["species"]).opts(color="species", cmap="Category10", tools=["hover", "box_select"])
```

The colour decides the reduction: a categorical `color` dimension (a column name or a `dim` expression) is aggregated with `count_cat` and coloured from `cmap` (a list, a colormap name or a dict of category to colour), with a legend of the categories; a numeric one with `mean`; without one the points are counted and shaded with `cmap`. The plot options `agg`, `how`, `spread`, `dynspread`, `max_px`, `threshold` and `shading` have the `DatashaderRenderer` names and defaults, and `agg` overrides the reduction picked from the colour. `nonselection_alpha`, `selection_color` and `nonselection_color` carry over. Style options for markers (`size`, `marker`, `angle`, `line_*` and the like) apply to the markers drawn when zoomed in; `radius` and style options mapped to a dimension are ignored with one warning (all marker options are with `points_threshold=0`), and `colorbar` is not drawn.

Zoomed in to at most `points_threshold` rows in view (50,000 by default, 0 turns it off), the rows are drawn as scatter markers with the element's style (`size`, `marker`, `alpha`, `line_*` and the like) instead of the aggregate, coloured as the aggregate is: per category with the same colours, by the colormap for a numeric colour, and without a colour dimension with the colour the shaded counts have around each marker. An explicit `color` (or `fill_color` or `line_color`) style option gives the markers that colour instead. The markers are faded by how much they overlap in the view unless the element sets an `alpha` (or `fill_alpha` or `line_alpha`), which they then keep. Zooming out past 1.25 times the threshold brings the aggregate back (see [Zooming in to points](#zooming-in-to-points)). The legend keeps one entry per category in both states.

`hover` becomes a `DatashaderHoverTool` showing the aggregate under the cursor, or the hovered marker's coordinates and colour dimension when zoomed in to markers, and `box_select` and `lasso_select` become `DatashaderBoxSelectTool` and `DatashaderLassoSelectTool`. A `Selection1D` stream on the element receives the selected rows, and the `selected` plot option sets the selection.

When a `DynamicMap`, `HoloMap` or stream update crosses the threshold, the plot swaps the renderer, the hover tool and the legend in place and keeps the data source. `datashade_threshold=0` always uses the `DatashaderRenderer` and `None` never does. Without `register()`, `DatashaderPointPlot(element, renderer=hv.renderer("bokeh"), datashade_threshold=0)` builds the plot directly; the new options are only accepted by `.opts` once it is registered.

### Time windows in HoloViews

The `time` plot option names a dimension with the time of each point and `time_window` sets the window. A `time_slider` or a stream moves the window through a hook, without re-rendering the element:

```python
from datashader_bokeh import time_slider
from datashader_bokeh.holoviews import time_window_hook

slider = time_slider(None, df.t.min(), df.t.max(), window=pd.Timedelta("6h"))
points = hv.Points(df, ["x", "y"], ["t"]).opts(time="t", hooks=[slider.hook])
pn.Column(points, slider.layout)

window = hv.streams.Stream.define("Window", time_window=(t0, t1))()
points = hv.Points(df, ["x", "y"], ["t"]).opts(time="t", hooks=[time_window_hook(window)])
window.event(time_window=(t1, t2))  # in a live session
```

Windows apply while the rows are in the browser, not above `server_threshold`.

### Paths, polygons and graph edges

With a build of datashader-rs that includes the line and polygon kernels, `register()` also handles `hv.Path`, `hv.Contours`,
`hv.Segments`, `hv.Spikes`, `hv.Polygons` and the edges of `hv.Graph`. The nodes
keep their Bokeh glyphs. Set `server_threshold` on the element to choose when to aggregate:

```python
import holoviews as hv
import numpy as np
from datashader_bokeh.holoviews import register

hv.extension("bokeh")
register()
rng = np.random.default_rng(42)
x, y = rng.normal(size=(2, 250_000))
segments = hv.Segments((x, y, x - 0.1 * y, y + 0.1 * x))
segments.opts(server_threshold=100_000, cmap="fire", how="log", dynspread=False)
```

The default is 100,000 vertices for paths, polygons and explicit graph edge paths,
or 100,000 rows for segments, spikes and straight edges. At or below it HoloViews
draws its usual glyphs. Zero always aggregates and `None` disables aggregation.
Above it, Python keeps the geometry and returns a grid on each pan or zoom in a
live session. Standalone HTML gets one grid for the initial view and a warning.

Use `color="speed", agg="mean"` for a numeric dimension (`edge_color` for a graph),
or `by="route", color_key={"A": "red", "B": "blue"}, show_legend=True` to count
by category. As for points, `alpha` controls the densest category pixels and
`colorbar=True` warns rather than drawing a colorbar. Aggregates use linear axes
and one-pixel lines. A positive `line_width` warns once. Hover and selection apply
only to ordinary glyphs.

Try `pixi run bokeh serve examples/holoviews/paths.py` or
`pixi run bokeh serve examples/holoviews/polygons.py` from the repository root.

### GeoParquet

`from_geoparquet(path)` returns an element for a GeoParquet file, picked by its geometry type: `hv.Points` for points, `hv.Path` for lines and `hv.Polygons` for polygons, with the file's attribute columns as value dimensions and `source` set to the file. In a live session the file stays on disk and each view reads only the row groups it meets; longitude and latitude are drawn in Web Mercator metres, over `hv.Tiles`:

```python
import holoviews as hv
from datashader_bokeh.holoviews import from_geoparquet, register

hv.extension("bokeh")
register()
hv.Tiles("https://tile.openstreetmap.org/{Z}/{X}/{Y}.png") * from_geoparquet("parcels.parquet", color="area")
```

`hv.Points(...).opts(source=path)`, `hv.Path(...).opts(source=path)` and `hv.Polygons(...).opts(source=path)` do the same with an element you build. Lines and polygons from a file take the reductions of [Paths, polygons and graph edges](#paths-polygons-and-graph-edges) (`color` for a numeric column, `by` for a categorical one) but no hover or selection. See [docs/notes/geoarrow.md](../../docs/notes/geoarrow.md).

### Tracks

`track` draws the rows of `hv.Points` or `hv.Path` as tracks, one path per value of that dimension (a ship's MMSI, a vehicle id), ordered by `track_time` and broken where consecutive points are more than `max_gap` apart in time (a `pd.Timedelta` for datetimes) or `max_jump` apart in distance:

```python
hv.Tiles("https://tile.openstreetmap.org/{Z}/{X}/{Y}.png") * hv.Points(df, ["x", "y"], ["mmsi", "time"]).opts(
    track="mmsi",
    track_time="time",
    max_gap=pd.Timedelta("30min"),
    max_jump=50_000,
    track_density="tracks",
    track_coordinates="mercator",
    tools=["lasso_select", "tap", "hover"],
)
```

The tracks are aggregated on the server with datashader-rs (`datashader_rs.Tracks`), in a live session; `hv.save` gets the initial view. `track_density="tracks"` counts the tracks crossing each pixel rather than their segments. Box, lasso and tap select every row of every track with a segment in the region, the selected tracks are drawn over the others, and a `Selection1D` stream receives their rows. Hover shows the nearest track's id, points, time span and length (km with `track_coordinates="mercator"`, for Web Mercator metres over `hv.Tiles`). [examples/holoviews/ships.py](https://github.com/philippjfr/datashader-rs/tree/main/examples/holoviews/ships.py) draws a few thousand synthetic ships over the North Sea.

### Rows on the server

Above `server_threshold` rows (10,000,000 by default) the rows stay in Python whenever Python answers the browser: in a Bokeh server or `panel serve` session, and in a Jupyter kernel showing the plot through Panel's comms (`pn.extension()` and `pn.panel(...)`, or HoloViews' own notebook display of a plot with streams or a `DynamicMap`; HoloViews embeds other plots as static output). A `ViewportHybrid` then serves the `DatashaderRenderer` (see [Server aggregation](#server-aggregation)): wide views are aggregated on the server with datashader-rs, and a small view gets a box of rows around it that the browser aggregates itself, so pans and zooms inside the box need no round trip. The plot picks one of three modes by row count:

| Rows | Drawn by |
| --- | --- |
| up to `datashade_threshold` (100,000) | HoloViews' scatter glyph |
| up to `server_threshold` (10,000,000) | `DatashaderRenderer`, every row in the browser |
| above `server_threshold`, with a server session or kernel | `DatashaderRenderer` with a `ViewportHybrid` |

Without a live session (`hv.save`, `file_html`, embedded output), or without datashader-rs installed, every row goes to the browser as in the middle tier, with one warning. `server_threshold=None` always sends every row. `hybrid_options` passes further `ViewportHybrid` arguments such as `budget`, `min_margin` or `preview_frames` (`background=True` by default). Updates swap between the three modes in place. An update whose columns hold the same values (the same DataFrame, an equal copy of it, or another style) keeps the `ViewportHybrid`, its index and the box the browser holds; new data replaces it. Changing the arrays in place is not seen, so send a new DataFrame. The end of a session or the plot's cleanup stops it.

A notebook saved with its output, or exported to HTML (`nbconvert`), shows only the frames that were drawn while the kernel ran: without a kernel nothing answers the plot's requests, so it can't pan or zoom into new views. Use `hv.save` or `server_threshold=None` for a plot that has to work on its own; it then holds every row.

Box and lasso selections are answered by the server with the rows of the whole element, which `Selection1D` streams receive as for client mode; `link_selections` works too, and holds a second copy for its selected layer as it does in the browser. Markers drawn inside a box report the element's row in their hover and show the selection, through the box's column of row positions (`DatashaderRenderer.row_column`). Labels (`labels=`) of views the browser holds no rows of come from the server, which finds their anchors on the same grid the browser uses inside a box. In a Bokeh server session a box goes out in chunks; through Jupyter comms it is sent whole, one message per column.

`labels=True` adds a `DatashaderLabels` for the categorical colour dimension, and `labels="dim"` for another dimension; `fine_labels="dim"` names the finer dimension shown when a cluster fills the view, and `label_options` passes further `DatashaderLabels` properties:

```python
hv.Points(df, ["x", "y"], ["cell_type", "subtype"]).opts(
    color="cell_type", labels=True, fine_labels="subtype", label_options={"max_labels": 40}
)
```

[examples/holoviews/labels.py](https://github.com/philippjfr/datashader-rs/tree/main/examples/holoviews/labels.py) labels a single-cell embedding.

Batched overlays (many `Points` in one `NdOverlay`) keep the scatter glyph. [examples/holoviews/points.py](https://github.com/philippjfr/datashader-rs/tree/main/examples/holoviews/points.py) draws 3 million points with four categories.

Importing `holoviews.plotting.bokeh` imports Panel, whose models add an `es-module-shims` script to every page Bokeh renders afterwards; pages saved with `INLINE` resources then request it from `static/extensions/panel/`, which fails harmlessly when nothing serves it.

## Server aggregation

With `aggregation="server"` the points stay on the server and the browser only shades. On every pan, zoom or resize (debounced by 50 ms) the renderer sets `aggregate_request` to the view's ranges and size in device pixels, and the server answers with the aggregate for it. Shading, spreading, the colorbar and `DatashaderHoverTool` work exactly as in client mode, and a response older than the one drawn last is dropped. Frames are decoded in a Web Worker and, when the renderer's `backend` is `auto` or `webgpu` and WebGPU is available, shaded on the GPU like a client aggregate; with `backend="wasm"` or `"cpu"` they are shaded on the CPU. This needs a Bokeh server.

```python
import datashader as ds

renderer = DatashaderRenderer(aggregation="server", x="x", y="y", data_bounds=(x0, x1, y0, y1))


def aggregate(request):
    cvs = ds.Canvas(
        plot_width=request["width"],
        plot_height=request["height"],
        x_range=request["x_range"],
        y_range=request["y_range"],
    )
    return cvs.points(df, "x", "y", ds.count())


renderer.on_aggregate_request(aggregate)
```

The callback returns a `(height, width)` array (`(height, width, ncat)` for `count_cat`) with row 0 at the bottom, or bytes already in the aggregate wire format of `datashader_rs` (`datashader_bokeh.wire` encodes and decodes it with numpy). `renderer.refresh()` answers the last request again after the data changed.

The request comes from the browser, so the renderer checks it first and ignores one whose `agg`, `values`, `category` or `categories` differ from its own, whose ranges are not finite or whose size is above 16384 pixels a side. It also carries `column`, the column the reduction reads, so `datashader_rs.AggregationService(...).handle` can answer it directly.

Selections and row hover need the server too, since the rows are not in the browser. `datashader_rs.AggregationService` answers both with the same core index the browser uses in client mode, so a lasso selects the same rows, byte for byte, in either mode:

```python
from datashader_rs import AggregationService

svc = AggregationService(df["x"], df["y"], {"v": df["v"]})
renderer.on_aggregate_request(svc.handle)
renderer.on_selection_request(svc.select)
renderer.on_hover_request(svc.nearest_rows)
renderer.hover_columns = ["v"]  # the only row values that leave the server
```

Frames go out deflate-compressed, which every browser decodes natively. `DatashaderRenderer(server_codec="zstd")` sends them as zstd instead, 1-27% smaller, once the browser has loaded datashader-wasm's decoder (it says so in each request) and Python has an encoder (datashader-rs, or Python 3.14+); otherwise it stays with deflate. The browser takes about twice as long to decode zstd, so it pays off on slow links, not on fast ones, and its WASM decoder keeps memory the size of the largest frame it has decoded for the life of the page. When the renderer picks zstd, the request it passes to the aggregation callback has `codec: "zstd"`, which `AggregationService.handle` follows; otherwise the request leaves zstd out and the service sends its own codec, or deflate if that is zstd. Encoded zstd bytes that a callback or preview returns for any other request are recompressed with deflate before they are sent.

`on_selection_request` gets `{"id", "type": "polygon", "polygon"}` (an `(n, 2)` vertex array) or `{"id", "type": "box", "x_range", "y_range"}` from the select tools, and a GeoJSON-like `{"id", "type": "Polygon" | "MultiPolygon", "coordinates"}` or `{"id", "type": "Circle", "coordinates", "radius"}` from a programmatic selection (holes included), all of which `AggregationService.select` answers. It returns a `Selection`, a boolean array or encoded bytes. `on_hover_request` gets `{"id", "x", "y", "max_dist", "k", "columns"}` and returns `{"rows": [...], "data": {column: [...]}}`; columns outside `hover_columns` are dropped before anything is sent.

### Highlighting linked selections

To keep the whole dataset visible, set `highlight_predicates=[]` when creating the renderer. Replace the list with all current brushes, including the plot's own. The renderer dims the base image and draws rows matching **every** predicate over it. Hover still reports the full bin. Clear the list to restore the original image, or use `None` for the bitmask behavior above.

```python
from datashader_rs import AggregationService

service = AggregationService(df["lon"], df["lat"], {"kind": df["kind"]}, predicate_columns={"mmsi": df["mmsi"]})
renderer = DatashaderRenderer(
    aggregation="server",
    x="lon",
    y="lat",
    agg="count_cat",
    category="kind",
    categories=list(df["kind"].cat.categories),
)
renderer.on_aggregate_request(service.handle, overlay=service.handle_overlay, background=True)
renderer.highlight_predicates = [
    {"field": "lon", "op": "range", "values": [-5, 2]},
    {"field": "lat", "op": "range", "values": [48, 52]},
    {"field": "kind", "op": "in", "values": ["Cargo", "Tanker"]},
]
```

The server sends the base once per canvas and only the selected aggregate as brushes move. A pan, zoom or resize requests a new base and reapplies the predicates. In client mode, put the columns in `source` instead and set `highlight_predicates=[]` up front. The browser does both aggregations.

- `range` includes both endpoints by default. Set `closed` to `"left"`, `"right"` or `"neither"` to exclude one or both. Use `None` for an open end. For float32 coordinates, pass float64 range columns in `predicate_columns` too, e.g. `predicate_columns={"speed": df["speed"]}`. Otherwise the server rounds value columns to float32 before comparing them to the endpoints.
- `within` takes a shape in data coordinates, e.g. `{"field": "lon", "y": "lat", "op": "within", "values": [shape]}`. GeoJSON Polygon and MultiPolygon exclude points on edges. `{"type": "Box", "coordinates": [[x0, y0], [x1, y1]]}` and `{"type": "Circle", "coordinates": [x, y], "radius": r}` include their boundaries. A Circle with `"units": "meters"` takes a lon/lat center in degrees and a great-circle radius in metres, with `"projection": "mercator"` when the plot's coordinates are Web Mercator.
- `in` accepts category labels or integer identifiers. Use `predicate_columns` to keep integer ids exact even with float32 coordinates. On the displayed category of a `count_cat` plot, membership only changes shading. This requires full per-category counts instead of summary planes, so the same byte budget may give a smaller image.

Try [the speed and vessel type example](../../examples/bokeh/highlight.py) in either mode.

### Whole tracks

`TrackAggregationService(tracks, values=..., categories=..., density="segments")` serves a `datashader_rs.Tracks` the same way, and `attach(renderer)` wires it up: aggregates draw the tracks as lines, box, lasso and tap (a small circle around the click) selections return every row of each track they touch, the selected tracks are drawn over the rest through `highlight_predicates` on the track column (only their rows are read), hover answers with the nearest track's `track`, `points`, `start`, `end` and `length` (`TRACK_TOOLTIPS`), and `selected_ids` holds the ids of the selected tracks.

```python
from datashader_rs import Tracks
from datashader_bokeh import TRACK_TOOLTIPS, DatashaderHoverTool, DatashaderRenderer, TrackAggregationService

tracks = Tracks(df.x, df.y, df.mmsi, df.time, max_gap=pd.Timedelta("30min"), coordinates="mercator")
renderer = DatashaderRenderer(aggregation="server", x="x", y="y", highlight_predicates=[])
TrackAggregationService(tracks, density="tracks").attach(renderer)
plot.add_tools(DatashaderHoverTool(renderers=[renderer], rows=True, tooltips=TRACK_TOOLTIPS))
```

### Same picture in both modes

A `ds.Canvas` aggregate follows datashader's float64 pixel rule, while the browser stores coordinates as float32 offsets from an origin and bins in float32, so a few points within float32 rounding of a pixel edge (3 to 5 in 1e5 on normally distributed data) land one pixel apart. For a plot that switches between server and client mode, aggregate with `AggregationService(..., origin="min")` and give the renderer the same origin; server-mode aggregates are then identical to the WASM and JS CPU backends' cell for cell, and the pixels with them:

```python
svc = AggregationService(df["x"], df["y"], {"v": df["v"]}, origin="min")
renderer = DatashaderRenderer(aggregation="server", x="x", y="y", values="v", origin=svc.origin, ...)
renderer.on_aggregate_request(svc.handle)
```

WebGPU bins with the same float32 rule, but the rounding of its arithmetic is up to the GPU, so it keeps the count totals with at most a few edge cells moved. Server frames shade on the GPU too when the renderer's backend allows it, so both modes shade alike; shaded on the CPU instead, pixels stay within a few levels of the GPU's (2 for colormaps). In deep zooms where it reads the float32 residuals of the offsets it bins more finely than the server does.

### Choosing client or server

`datashader_bokeh.resolver.resolve` decides where a plot's aggregation runs. A dataset whose rows may not leave the server (`client_rows_allowed=False`) is always aggregated on the server, and so are reductions and geometries the browser cannot aggregate yet (std, first, last, lines, rasters, more than 256 categories). Otherwise the rows go to the browser when they fit its budget: about 1e7 rows on WebGPU, 5e6 on WASM and 2e6 on the JS CPU loop, lowered by `navigator.deviceMemory`, the WebGPU buffer limits, wasm32's 4 GiB and the time to send them at the measured bandwidth (at most 5 s). `aggregation="client"` or `"server"` overrides the budget, never the policy.

```python
from datashader_bokeh.resolver import resolve, resolve_for

decision = resolve(len(df), reduction="mean", capabilities=renderer.client_capabilities)
decision = resolve_for(renderer, len(df))  # the same, with the renderer's agg and categories
decision.mode, decision.reason, decision.detail
# ('server', 'budget', '30000000 rows against a budget of 10000000 on webgpu (limited by backend)')
```

Before the browser has reported its capabilities, up to 1e6 rows go to the client; resolve again when `capabilities` changes. With `server=False` (a static HTML export) data above 5e6 rows resolves to `'static'`, an image rendered at export time. The thresholds are fields of `resolver.Limits`.

### Progressive start

`ProgressiveStart` gives a large plot its first frame from the server at once and moves aggregation to the browser in the background when the browser can take the rows:

```python
from datashader_bokeh import DatashaderRenderer, ProgressiveStart

renderer = DatashaderRenderer(x="x", y="y", values="v", agg="mean")
ProgressiveStart(renderer, df)  # aggregates with datashader_rs.AggregationService by default
```

The renderer starts in server mode. When the browser reports its capabilities, `resolve_for` decides where the plot belongs; if it is the client, the renderer's columns are streamed into its source in chunks (float32 values, int8 category codes, and float32 coordinates unless the data sits far from zero relative to its span, such as timestamps, where they stay float64), one chunk in flight at a time so that pan and zoom responses never wait behind megabytes of points. Once the browser has every row it switches to client mode, keeping the last server frame and hover on screen until its own first frame replaces it. The server aggregates the same columns it streams, and passes `origin` (the smallest x and y) with each request, so a server aggregator that bins like the browser makes the switch pixel-identical. With `client_rows_allowed=False` or a server decision nothing is streamed. Needs a Bokeh server.

## Pyodide

The wheel is pure Python and carries the built extension, so it installs in [Pyodide](https://pyodide.org) with micropip:

```javascript
const pyodide = await loadPyodide();
await pyodide.loadPackage("micropip");
await pyodide.pyimport("micropip").install(["bokeh>=3.10,<3.11", "datashader-bokeh"]);
```

To render a figure, Python hands the page the Bokeh document as `json_item` together with the scripts it needs. BokehJS must match the Bokeh version micropip installed, and the extension must be loaded before the document is embedded; `bundle_for_objs_and_resources` with CDN resources lists BokehJS on cdn.bokeh.org at the installed version and returns the extension's source from the wheel:

```python
import json

from bokeh.embed import json_item
from bokeh.embed.bundle import bundle_for_objs_and_resources
from bokeh.resources import CDN

bundle = bundle_for_objs_and_resources([fig], CDN)
json.dumps({"js_files": [str(url) for url in bundle.js_files], "js_raw": bundle.js_raw, "item": json_item(fig, "plot")})
```

```javascript
const out = JSON.parse(pyodide.runPython(code));
for (const src of out.js_files) {
  await new Promise((resolve, reject) => {
    document.head.append(Object.assign(document.createElement("script"), {src, onload: resolve, onerror: reject}));
  });
}
for (const text of out.js_raw) document.head.append(Object.assign(document.createElement("script"), {text}));
await Bokeh.embed.embed_item(out.item);
```

[examples/pyodide](https://github.com/philippjfr/datashader-rs/tree/main/examples/pyodide) is a complete page. Alternatively, `file_html(fig, CDN)` set as an iframe's `srcdoc` needs no script handling, at the cost of a second copy of BokehJS inside the frame.

## Browser requirements

WebGPU needs a secure context (https or `http://localhost`) and a browser that ships it: Chrome and Edge 113+, Safari 26+, Firefox 141+ on Windows. Elsewhere, and for pages opened from `file://`, the WASM backend runs on the CPU instead (the `.wasm` is embedded in the bundle, so nothing extra is fetched), and the plain JS loop where WebAssembly is unavailable.

If the GPU device is lost (a driver reset, a GPU crash), the renderer uploads the points to a new device and draws the same picture again. After more than three losses within ten seconds it stays on the CPU (`wasm`, else `cpu`) for the rest of the page's life, and `active_backend` says so. Points per column are capped by the adapter's storage buffer size (commonly 32M to 1G points).

## Limitations

The renderer has no built-in legend or colorbar. Use `link_legend` with a Bokeh legend made from empty glyphs. Patching re-uploads the whole source. `log_bounds()` returns the linear bounds. The extension is built for one Bokeh minor release, and importing it with another raises an `ImportError`.

## Development

From the repository root:

```
pixi install
pixi run playwright install chromium
pixi run build-js            # npm ci, the WASM module if stale, then bokeh build into src/datashader_bokeh/dist/
pixi run test-bokeh          # Playwright suite on WebGPU, WASM and CPU (-m 'not gpu' without WebGPU)
pixi run demo                # writes examples/bokeh/demo.html
pixi run demo-holoviews      # writes examples/holoviews/points.html
pixi run serve               # examples/bokeh/server_app on port 5080
pixi run dist-bokeh          # sdist and wheel in dist/datashader-bokeh/, twine check
pixi run build-pyodide-bokeh # examples/pyodide/dist: the page and a locally built wheel
pixi run serve-pyodide-bokeh # serves it on port 5086
pixi run test-pyodide        # boots it in headless Chromium (slow, needs network access)
```

The TypeScript view is in `extension/`. Building it needs Node.js, and the Rust toolchain with the `wasm32-unknown-unknown` target and wasm-pack when `crates/datashader-wasm/pkg` is missing or older than the Rust sources. `python -m build` runs `bokeh build` through the hatch hook in `hatch_build.py` when the built files are missing or out of date, and the sdist carries them, so building a wheel from the sdist needs neither Node.js nor Rust. Notes from the experiment this package grew out of are in [docs/notes/datashader-bokeh.md](https://github.com/philippjfr/datashader-rs/blob/main/docs/notes/datashader-bokeh.md).

## License

BSD 3-Clause.
