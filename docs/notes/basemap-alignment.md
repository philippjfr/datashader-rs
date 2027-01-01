# Basemap alignment and tile mode

Points over a web map (Bokeh with `hv.Tiles` or a `WMTSTileSource`, deck.gl's `MapView`,
MapLibre through deck.gl's `MapboxOverlay`) are aggregated on the map's own pixel grid, and can
be drawn as whole XYZ tiles that are aggregated once, cached, and shaded with a normalization
shared by every tile of a zoom. This page gives the grid rule, how tile mode works, the
normalization scheme, the cache keys, the limits and what it costs.

## The grid

Web Mercator maps cover the square `[-H, H]` metres on both axes, `H = pi * 6378137`, and a map
at zoom level `g` draws it `256 * 2^g` pixels wide. The cells of *grid level* `g` are the pixels
of that map: `cell(g) = 2H / 2^(g + 8)` metres, and cell edge `i` is at `-H + i * cell(g)`.
That expression is the only way edges are computed (in Rust `datashader_core::tiles::edge`, in
JS `edge` in `tiles.js`, Python calls the Rust one). `cell(g)` is a power-of-two fraction of the
world, so edges at every level are exact doubles and the edges of level `g` are edges of every
deeper level, bit for bit.

**The rule.** A view whose device pixels cover `res` metres (the coarser of the two axes, as
Bokeh's tile renderer picks its level) is aggregated at grid level

    g = floor(log2(2H / (256 * res)) + 0.5)        clamped to 0..30

which rounds the map's fractional zoom as deck.gl's `TileLayer` and MapLibre round theirs. The
view's ranges are snapped outward to the nearest edges of level `g` (with a tolerance of 1e-6
cells, so an edge that is already on the grid stays put and snapping is idempotent), and the
canvas gets one pixel per cell. Tiles count rows from the north and the grid from the south; a
tile's grid rows are `2^z - 1 - y`.

In device pixels, deck.gl's zoom `z` draws the world `512 * 2^z` CSS pixels wide, so at a pixel
ratio `r` the grid level is `z + 1 + log2(r)` at integer zoom, and each aggregate cell is one
device pixel: the image is drawn 1:1 with no resampling. At fractional zoom the cells are those
of the nearest level, between 0.71 and 1.41 device pixels on a side, and the map scales the
image as it scales its own tiles. Bokeh's tile renderer picks its level from CSS pixels, so on a
2x screen the aggregate is one level deeper than the basemap's tiles; the cells still nest in
the basemap's pixels, four to a pixel.

**Where it applies.** `DatashaderRenderer.align_to_map` (`"auto"` by default) aligns when the
plot has a `TileRenderer` with a Mercator tile source, both scales are linear and both ranges
increase; `True` and `False` force it. deck.gl's `DatashaderLayer` has `alignToMap` (on by
default) and aligns on a geospatial view with no pitch or bearing. Either side falls back to the
view's own ranges when the snapped grid would be more than four times the view's pixels. A
view just past `z + 0.5` snaps to level `z + 1`, which is about twice its pixels plus the cells
snapped outward at the edges, so the bound sits well above that; only degenerate views pass it. A plot without a basemap is not touched: `"auto"` is then a
no-op, and the frame covers exactly the view as before.

## Tile mode

With `tile_mode=True` (Bokeh, `DatashaderPointPlot(tile_mode=True)` in HoloViews) or
`tileMode: true` (deck.gl), the view is drawn as XYZ tiles instead of one frame:

- The tile zoom is the view's grid level, minus one for 512-pixel tiles (a 512 tile at zoom
  `z` is 512 cells of level `z + 1`). `tile_size` (`tileSize`) is 256 or 512; by default 512 on
  screens with a pixel ratio of 1.5 or more.
- The tiles covering the view are requested centre first, at most 192 of them. A tile not
  drawn yet shows its nearest cached ancestor (up to six zooms up), scaled, so zooming in never
  flashes empty.
- Each tile is a canvas over exactly that tile's grid (plus a margin of `spread` cells, cropped
  after shading, so a spread reaches across the seam) aggregated on the layer's backend
  (WebGPU, WASM or JS CPU), or asked of the server.
- Every tile of a zoom is shaded with that zoom's normalization (below), so tiles rendered at
  different times, or only some of them after a pan, agree with each other at every seam.

Server side, the pieces are:

- `AggregationService.handle` answers `{"tile": [z, x, y], "tile_size", "tile_margin", ...}`
  like a view request (the id defaults to the tile id, `z << 58 | x << 29 | y`), and
  `AggregationService.normalization({"level": g, ...})` computes a level's normalization.
- `DatashaderRenderer.on_tile_request(service)` answers the Bokeh renderer's tile requests:
  `tile_request` names a batch of tiles of one spec and optionally a level; `tile_response` is
  the request id (u64) followed by each tile's aggregate wire frame, and `tile_normalization`
  the normalization (or an error). `ViewportHybrid` registers its service, so
  `DatashaderPointPlot(tile_mode=True)` above `server_threshold` gets server tiles.
- `datashader_rs.tiles.TileService` renders shaded PNG tiles or wire-format tiles with an LRU
  cache, and `TileService.handler()` is a Tornado handler for `/{z}/{x}/{y}.png`,
  `/{z}/{x}/{y}.wire` and `/normalization/{z}.json`, for any XYZ client (a `WMTSTileSource`,
  MapLibre raster source or deck.gl `TileLayer`).

## The normalization scheme

What makes tiles seamless is that they do not each normalize themselves. There is one scheme:

> The normalization of grid level `g` is the one an image of the whole Web Mercator square at
> level `g` would have: every point (of the time window, if any) is binned into the cells of
> level `g`, and the values of the non-empty cells give the span (`linear`, `log`, `cbrt`) and
> the eq_hist table.

- The pass is sparse. A cell's key is its index within the points' extent at the level
  (`(row - row0) * width + (col - col0)`, below 2^53), not its absolute row and column, which
  pass 2^32 from level 25. Rust sorts the keys (in row order for the values, so float sums come
  out in the same order as JS); JS uses a dense grid when the extent is at most 2^24 cells and
  an open-addressing hash table of the occupied cells otherwise, adding in row order within
  each cell. Both produce identical bits.
- The span is `(min, max)` of the non-empty cell values. The eq_hist table follows datashader's
  `eq_hist`: when the value range holds fewer than 65536 integers (counts), it is the exact
  step function over the distinct values; otherwise a 65536-bin histogram with bin centres,
  interpolated as `np.interp`. The table maps values to `[y[0], 1]`, the colormap's ends.
- count_cat normalizes the per-cell totals, so a count_cat tile is shaded with the count
  normalization of the same points; `color_baseline` defaults to 0 in tile mode (datashader's
  default, the smallest count of any cell and category, differs per image).
- The level is capped at the deepest at which the block of cells spanned by the data's extent
  holds at most 2^53 cells, so cell keys stay exact integers: level 18 for data spread over the
  whole world, level 23 for a dataset 1000 km across. Tiles deeper than the cap shade with the
  cap's normalization; all of them still share it.
- dynspread is not applied in tile mode (it chooses a radius per image); `spread` is.

Normalizations are cached per level and aggregation key next to the tiles. Because the scheme is
fixed, a test can compute the same normalization independently (the Python tests compare it
with datashader's shading of a whole-world image at a small level), and server and client tiles
of the same points are identical.

## Cache keys

A tile image is cached under `aggregation key | style key | z/x/y@size`:

- The **aggregation key** is what the aggregates depend on: the data (a generation counter that
  every data change increments, or the aggregate source), the reduction, `values`, `category`,
  `categories`, the time window and the tile size. A new window gets new keys, so moving the
  time slider back to a window finds its tiles; a data change also drops everything.
- The **style key** is the JSON of the shading options (colormap, `how`, colour key, alphas,
  spread, background). A style change reshades the cached aggregates with no new aggregation.

Aggregates (64 MB), images (96 MB of RGBA) and normalizations (64 entries) each have their own
LRU. A tile whose render failed is not asked again under the same key until the data changes.

## Limits

- Tile mode draws count, sum, mean, min, max and count_cat with `shading="mix"`. entropy and
  purity, the OKLab shadings and tracks draw the view as before (with a console warning).
- A shown selection or highlight draws the view image, in Bokeh and deck.gl, since tiles draw
  every row alike; the cached tiles are kept and drawn again once it is cleared
  (`show_selection=False` keeps the tiles while selecting). Hover reads the view's aggregate,
  which tile mode does not keep, so there is no cell hover in tile mode.
- Parity between a tile and the same cells of an aligned view is exact on the JS CPU and WASM
  backends with `lnglat` or `mercator` coordinates (the browser tests compare them bit for
  bit). WebGPU bins in float32 from the canvas's edges, and Bokeh's client mode stores float32
  offsets from the renderer's origin, so a point within float32 rounding of a cell edge can
  land in the neighbouring cell when the canvas origin moves; the tests measured fewer than 1
  in 10^4 cells differing. Rust's parallel sum and mean differ by an ulp between a tile and a
  view; the serial backend is exact.
- The normalization pass reads every point once per level and key, and is cached. For the 1e7
  synthetic AIS reports it takes about 0.13 s in Rust (server mode) and 0.5 s in JS in the
  browser, which is the delay of the first visit to each zoom level in client tile mode.
- A Parquet-backed `ParquetAggregationService` has no tile normalization (the sparse pass
  needs every occupied cell of the file at once, past the service's memory budget at deep
  levels). `supports_tiles` is False: `TileService` and `on_tile_request` refuse it, and a
  renderer in tile mode over a Parquet file draws the view.
- In Bokeh server mode the browser's tile cache is dropped when the renderer's source or
  options change, not when only the server's rows do. A HoloViews `DynamicMap` whose frames
  replace server-side columns (above `server_threshold`) with `tile_mode=True` keeps drawing the
  previous frame's cached tiles; use the view (`tile_mode=False`) for such plots for now.

## Latency

`benchmarks/browser/bench_tiles.py` takes a fresh deck.gl `DatashaderLayer` (800 by 600 CSS
pixels, DPR 1, headless Chromium on an M-series Mac) through eight steps over 1e7 synthetic AIS
reports at zoom 8 to 9 (pan east and back, zoom in and out, pan north and back, zoom in and
out), twice, and times each step from the view change to the first frame that shows the new
view complete. Medians of two runs after a warm-up, in ms; the frame clock quantizes them to
about 17 ms:

| backend | agg | mode | first frame | tour, first pass | tour, again | first zoom in | cached step |
|---|---|---|---:|---:|---:|---:|---:|
| webgpu | count | view | 272 | 269 | 271 | 33 | 33 |
| webgpu | count | tiles | 632 | 710 | 151 | 544 | 18 |
| webgpu | count_cat | view | 274 | 269 | 269 | 34 | 34 |
| webgpu | count_cat | tiles | 614 | 666 | 151 | 501 | 18 |
| wasm | count | view | 248 | 236 | 235 | 30 | 29 |
| wasm | count | tiles | 631 | 730 | 150 | 548 | 18 |
| wasm | count_cat | view | 240 | 261 | 263 | 32 | 32 |
| wasm | count_cat | tiles | 648 | 736 | 153 | 551 | 18 |

A view frame costs two animation frames whatever the view; tile mode draws a view it has seen
in one, and a pan to new tiles in two to three (35 to 45 ms), but the first visit to a zoom
level waits for that level's normalization. On the server the same data takes 3.9 ms for an
800 by 600 view, 2.2 ms for a 256 pixel tile and 130 ms for a level's normalization. 1e8
points were not run: this laptop keeps heavy runs at or below 1e7 points.
