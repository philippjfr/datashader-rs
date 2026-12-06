# Changelog

## 0.1.0 (unreleased)

First release.

- Server mode can answer in two stages: `on_aggregate_request(callback, preview=)` sends a preview at once and the aggregate replaces it (`stage_counts`). `ViewportHybrid` previews from the service's aggregate pyramid. The browser keeps the widest server frame as an underlay for areas the last frame does not cover, and records per request the time to first and to exact frame (`stats.stages`).
- `DatashaderRenderer`, a Bokeh renderer that aggregates and shades points in the browser with datashader-js on WebGPU, falling back to the CPU, and re-aggregates on every pan and zoom.
- `count`, `sum`, `mean`, `min` and `max` with datashader's normalizations and colormaps. `cmap` names are datashader's and colorcet's lists, so `viridis`, `inferno`, `blues` and the rest shade as `tf.shade` does with those lists; matplotlib's tables are `mpl_viridis`, `mpl_inferno`, `mpl_magma` and `mpl_blues`.
- `count_cat` with `category`, `categories` and `color_key`, shaded like `tf.shade` with `alpha`, `min_alpha` and `color_baseline`. String and pandas categorical columns are encoded to integer codes on the Python side.
- `spread`, `shape`, `dynspread`, `threshold` and `max_px`, as `tf.spread` and `tf.dynspread`. Shading options re-shade the last aggregate without aggregating again.
- The `wasm` backend from datashader-js, with the `.wasm` embedded in the bundle; `auto` tries WebGPU, then WASM, then the JS CPU loop.
- Recovery from a lost WebGPU device: the points are uploaded to a new device and the picture comes back; after repeated losses the renderer stays on the CPU.
- `DatashaderHoverTool`, a Bokeh tooltip with the aggregate value of the pixel under the cursor (per-category counts for `count_cat`), configured with HoverTool's `tooltips` and `formatters`. On WebGPU it reads back only the hovered cell. Over an empty pixel it snaps to the nearest non-empty pixel within `radius` screen pixels (default 5), so sparse points are easy to hover on high-DPI screens.
- Streaming appends only the new rows to the resident points on every backend, with rollover handled as a ring buffer.
- A prebuilt BokehJS extension that bundles datashader-js, so saved HTML is self-contained and installing needs no Node.js. Built for Bokeh 3.10.
- `aggregation="server"`: the browser asks the server for each view's aggregate (`aggregate_request`, answered through `on_aggregate_request`) and shades it with the same shading and hover as client mode, dropping stale responses. `datashader_bokeh.wire` encodes the aggregate wire format v1.
- Box, lasso and polygon select tools set `selection`, a row bitmask in the shared selection wire format, the same in both modes: computed in the browser on datashader-core's index (WASM) in client mode, and through `selection_request`/`on_selection_request` in server mode. `datashader_bokeh.selection` encodes and decodes the format with numpy.
- `DatashaderBoxSelectTool` and `DatashaderLassoSelectTool`: Bokeh's box and lasso select tools with append, intersect, subtract and xor modes (or Shift and Ctrl), Escape to clear and invert, for DatashaderRenderers in both modes. The renderer draws the selected rows over the others with `selection_color`, `nonselection_color`, `nonselection_alpha` and `show_selection`.
- `DatashaderHoverTool(rows=True)` shows the nearest row and its `hover_columns`, from the browser in client mode and through `hover_request`/`on_hover_request` in server mode.
- `datashader_bokeh.resolver.resolve`, which decides whether a plot aggregates in the browser or on the server from the dataset's policy, the reduction and the browser's reported capabilities and bandwidth, with an `aggregation='auto'|'client'|'server'` override.
- `ProgressiveStart`: a plot starts from server aggregates, streams its points to the browser in the background when the resolver allows it, and switches to client aggregation once they are all there, without a visible change. The browser reports `received_rows` after each stream. `close()` hands the renderer to a new `ProgressiveStart` when the data changes.
- `cmap` also takes a list of colours, interpolated linearly, so any HoloViews or colorcet colormap can be used.
- `ViewportHybrid`: data too large for the browser is aggregated on the server for wide views; a view whose rows fit the browser's budget gets the rows of a box around it from the server's spatial index, and pans and zooms inside that `resident_region` aggregate in the browser without a round trip. The box grows (`min_margin`, `max_margin`) while it holds at most `box_fraction` of the budget, and is never just the view.
- The browser reports how long each server answer took to arrive (`transfer`); `DatashaderRenderer.measured_bandwidth` turns that into the throughput the budget plans with, ahead of the capability report's estimate. The browser's network hint is ignored for pages served from loopback (`loopback` in the capability report).
- Works in Pyodide: the wheel installs with micropip and the figure embeds with `json_item` (see the README).
- `DatashaderRenderer.origin`, the float64 point the browser offsets coordinates from. Set it to `AggregationService.origin` and server mode draws the same aggregate and pixels as client mode on the WASM and JS CPU backends.
- `on_aggregate_request(callback, background=True)` answers aggregate requests on a worker thread, one at a time, and drops answers to views the browser has already left; `ViewportHybrid(background=True)` uses it. `on_aggregate_answered` runs a callback after each answer.
- `server_pixel_ratio`: server frames are asked for at that pixel ratio while the view moves and at the device's once it rests, a quarter of the cells on a 2x display.
- `agg="entropy"` and `"purity"` in client and server mode, and `shading="predominance"` or `"entropy"` with `lightness` for count_cat: lightness encodes the count, hue the dominant category and chroma its purity, so mixed pixels fade to grey.
