# datashader-bokeh: hover and hit testing (design spike, 2026-11-29)

Bokeh's `HoverTool` only inspects `GlyphRenderer`s (and graphs): it calls `sm.inspect(renderer_view, geometry)`, which goes through the glyph's spatial index, and builds its tooltips from a `ColumnDataSource` row. `DatashaderRenderer` is a plain `Renderer` with no glyph and no selection manager, so nothing in Bokeh can hit-test it. This note compares four ways to add hover, measures the ones that matter, and records why `DatashaderHoverTool` (option 3) is what the package ships.

## Options

### 1. Invisible companion GlyphRenderer over the same source

`fig.scatter("x", "y", source=source, alpha=0)` plus a normal `HoverTool(renderers=[glyph])`. It needs no extension code and gives the original row under the cursor with every HoverTool feature. But an invisible glyph is not free: `visible=False` also disables hit testing, so it has to be drawn at `alpha=0`, and Bokeh then maps all points to screen space and runs its canvas scatter loop on the main thread on every pan and zoom, plus a flatbush index over every point.

Measured with `examples/bokeh/manual_tests/hover_companion.py` (WebGPU, 800x600, range change to painted, median of 5):

| points | DatashaderRenderer alone | with alpha-0 scatter + HoverTool | hover to tooltip |
|---|---|---|---|
| 1e6 | 67 ms | 367 ms | 2 ms |
| 5e6 | 83 ms | 1650 ms | 2 ms |

The companion makes every pan and zoom 5x to 20x slower, the opposite of the point of the renderer. Rejected as the default; users can still add one for small data, and nothing in the package prevents it.

### 2. A custom hover model for DatashaderRenderer

Subclassing `HoverTool` itself does not work cleanly: its `renderers` property is typed `List(Ref(DataRenderer))` and BokehJS refuses to redefine a property in a subclass, its view's hit testing assumes a glyph renderer view with a selection manager, and its tooltips are filled from a data source row. Making `DatashaderRenderer` a `DataRenderer` would pull in selection managers, glyph views and the CDS view machinery for nothing. What does work is a separate `InspectTool` with HoverTool's surface (`tooltips`, `formatters`, `renderers`, `show_arrow`, `attachment`) that uses Bokeh's own `Tooltip` UI element, tooltip CSS classes and `replace_placeholders_html` templating, so the result looks and is configured like a HoverTool tooltip. This is the vehicle for options 3 and 4, not an alternative to them: the question is what it shows.

### 3. Aggregate-cell hover (HoloViews style)

HoloViews' `rasterize`/`datashade` hover reports the aggregate value of the cell under the cursor (with `selector` it can add a sample row, which is a separate, server-side feature). Here the view already keeps the last aggregate, so the value is one array lookup on the CPU and WASM backends. On WebGPU the aggregate lives in a device buffer (`keepOnGpu`), so a value needs a readback. Measured with `examples/bokeh/manual_tests/hover_readback.py` (5e6 points, median of 30 one-cell reads and 5 full reads of the renderer's aggregate):

| frame | agg | one cell (`readCell`) | whole aggregate (`read`) | aggregate size |
|---|---|---|---|---|
| 743x573 | count | 0.4 ms | 0.9 ms | 1.6 MB |
| 743x573 | count_cat, 4 cats | 0.3 ms | 1.7 ms | 6.5 MB |
| 1543x973 | count | 0.3 ms | 1.9 ms | 5.7 MB |
| 1543x973 | count_cat, 4 cats | 0.3 ms | 6.6 ms | 22.9 MB |

A cached CPU copy would make later hovers synchronous, but its cost grows with frame size, pixel ratio (4x at dpr 2) and categories (a 256-category `count_cat` at dpr 2 can be hundreds of MB), and it would have to be re-read after every zoom step. One-cell readback is 4 bytes per category, constant, and async (the main thread only issues a copy and a `mapAsync`), so that is what the tool does. Reads are coalesced (one in flight, the latest cursor position wins) and cached per aggregate and cell, so a stretched redraw of the same aggregate costs nothing.

### 4. Nearest-point lookup of the original row

What scatter users expect: the row nearest the cursor. Two ways:

- A CPU spatial index over the resident columns (a uniform grid or a k-d tree over x and y). The columns are on the main thread anyway (the CDS holds them), so no copy is needed, but building an index over 5e6 points is a one-off main-thread cost, estimated (not measured) at around 100 ms plus 20 to 40 MB, repeated on every data change or stream, and a query has to scan a neighbourhood that can hold thousands of points in dense cells. It could be built lazily on the first hover and dropped on data change.
- A GPU query: a compute pass over the resident points that keeps the minimum of (distance to the cursor, index) with a 64-bit atomic or a two-pass reduction, then reads back one index. It scans all n points per query (estimated at 1 to 3 ms for 5e6 by analogy with an aggregation pass, which takes 2.8 ms; not measured) and needs no index, but it competes with frame rendering on the same queue, needs coalescing as above, and only works on WebGPU, so the CPU backends still need the CPU index.

Either way, what the user sees differs from the picture: in a dense cell the nearest point is one of thousands, which is what aggregate hover avoids reporting.

## Choice

Option 3 through option 2's vehicle: `DatashaderHoverTool`, an `InspectTool` subclass in the extension that shows the aggregate value of the device pixel under the cursor in a Bokeh `Tooltip`. Reasons:

- It answers the question the picture poses (what is this colour?), and it is what HoloViews users get from `rasterize` and `datashade` hover.
- It is cheap at any data size: a lookup on the CPU backends, a 4-byte (times `ncat`) readback on WebGPU, and nothing during pan and zoom beyond one read per landed frame while the cursor rests on the plot.
- It needs no index and no main-thread work proportional to the number of points, so streaming and 5e6-point sources are unaffected.

Nearest-point lookup (option 4) stays out of this change. It fits as an opt-in later (for example `DatashaderHoverTool(rows=True)` adding `@{column}` fields for the nearest row), built on a lazily built CPU grid index that works on every backend, with the GPU query as an optimisation if the index cost turns out to matter.

### Behaviour

- Tooltips: `None` (default) gives x, y and the value, labelled `count` or for example `mean(v)`; for `count_cat` the total and each category present in the pixel with its colour swatch. A list of `(label, field)` or an HTML string works as on HoverTool, with the fields `$x`, `$y`, `$sx`, `$sy`, `$col`, `$row`, `@value`, `@count`/`@sum`/`@mean`/`@min`/`@max` and `@{category}`. `formatters` are HoverTool's.
- Empty pixels (count 0, NaN for value reductions) show no tooltip, which keeps the tooltip from flickering over the background.
- The value is the aggregate before `spread`/`dynspread`, at device-pixel resolution: at dpr 2 a CSS pixel covers four cells, and the cursor reports the one it is over. This matches how the picture is computed; HoloViews has the same behaviour for its own aggregate resolution.
- Zoom and pan: the tool re-inspects on every repaint while the cursor rests on the plot, like HoverTool. While a new frame is in flight, the cell comes from the kept aggregate under the cursor's current data coordinates; when the frame lands, the tooltip updates to the new aggregate.
- Cell binning: `Aggregate.cellAt` bins the cursor's data coordinates in float64 with the same rule as the aggregation (upper bound folds into the last cell). The tests compare with datashader on cells where no point lies within 1e-3 px of a cell edge, since float32 binning can put such a point one cell over.

### Frame time

`examples/bokeh/manual_tests/frametime.py` now runs each case with and without the tool, the cursor resting over the plot (so each range change triggers a cell read). Range change to new frame landed (pipeline) and to painted, median of 11, WebGPU:

| case | pipeline, no hover | pipeline, hover | painted, no hover | painted, hover |
|---|---|---|---|---|
| 1e6, 800x600 | 3.9 ms | 4.2 ms | 50 ms | 50 ms |
| 1e6, 1600x1000 | 6.1 ms | 4.7 ms | 66 ms | 50 ms |
| 5e6, 800x600 | 5.8 ms | 5.5 ms | 50 ms | 50 ms |
| 5e6, 1600x1000 | 8.3 ms | 8.1 ms | 50 ms | 50 ms |

The differences are within run-to-run noise. About two cell reads happen per range change (one on the stretched redraw, one when the frame lands).

## Selection and TapTool

Aggregate cells give selection a natural meaning (the points in a pixel or a box of pixels), but Bokeh's selection model is a set of row indices on the source, and producing that means finding the rows, which is option 4's problem: a CPU pass or index over the columns (a box select is a single linear scan, estimated at 10 to 20 ms for 5e6 points, acceptable on a click but not per mouse move), or a GPU pass that writes a mask and reads it back. The same `InspectTool`-style vehicle extends to a `DatashaderTapTool`/box select that sets `source.selected.indices` from such a scan, and to highlighting the selection by aggregating the selected rows into a second layer. None of it needs changes to the hover design; the cell lookup (`cellAt`) is shared.
