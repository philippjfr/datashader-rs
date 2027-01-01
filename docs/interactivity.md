# Interactivity: instant preview, exact refinement

Every interaction gets an immediate approximate answer, then exact results replace it. This
note says which stages that takes, what each may cost, who owns it and what crosses the wire.
The target is the 306M-point census in the Bokeh hybrid renderer (H12) feeling instant at
every zoom; the NYC taxi data (11.8M) is the second test case.

## Where the time goes today

A pan or zoom in server mode (`DatashaderRenderer` with `ViewportHybrid`):

1. The browser stretches the last frame to the new range at once (`_paint`), so the first
   response already costs nothing. Areas the last frame did not cover stay blank.
2. After a 50 ms debounce it sends `aggregate_request`.
3. The server aggregates every point (`AggregationService.handle`), encodes (deflate) and sets
   `aggregate_response`. Bokeh runs the callback on its event loop, so a slow aggregate blocks
   every later request, which then all run in order even though only the last one matters.
4. The browser decodes, drops responses older than the last one drawn, and shades.

Step 3 is the problem. Aggregation costs grow with the points in the view, not with the
pixels, so a wide view of the census scans all 306M rows (count_cat on the CPU: around a
second), and a burst of wheel events queues that many seconds of work.

Two candidate techniques do not help with that cost:

- A lower-resolution frame first (1/4 or 1/8 of the cells) is not 16-64x cheaper to
  aggregate: the work is one scattered write per point at any resolution. It only saves
  encoding, transfer and shading, which are already small next to the aggregate.
- Coarse frames from a row sample do scale with the sample, but need rows in an order where
  every k-th row of a range is a fair sample. That is H12's Hilbert ordering; until it lands, a
  sample means a gather over random rows.

What does make wide views cheap is that count, count_cat, sum, min and max (and mean, as sum
and count) are exact under 2x2 pooling.

## Stages

| stage | answers | budget | owner |
|---|---|---|---|
| 0. transform | the last frame redrawn under the new view, a cached overview underneath where it does not reach | within the frame (< 16 ms), no request | browser (`datashader_renderer.ts`) |
| 1. pyramid preview | an exact aggregate on the pyramid's grid, at most 2x coarser than the view | server < 20 ms + transfer | server (`datashader_core::pyramid`, `AggregationService.preview`) |
| 2. exact | the aggregate on the view's own grid | target < 100 ms; never blocks a newer stage 1 | server (spatial index, GPU: H12) or the browser inside a shipped box (H11) |

Stage 1 is skipped where the pyramid runs out (views finer than its base cells), and stage 2
where the browser holds the rows (`resident_region`), which is already instant.

### Aggregate pyramid

`datashader_core::pyramid::Pyramid` aggregates the whole dataset once onto a square base grid
of 2^B x 2^B cells over the data's extent (B from a memory budget; 2^12 cells a side with 5
categories is 320 MB), then pools it 2x2 into every coarser level. Levels are related by
powers of two, so the bin of a point at a coarser level is exactly its base bin shifted
right: each level equals `count_cat` (or `aggregate`) run directly on that level's canvas, bit
for bit.

A query takes the view's ranges and pixel size and picks the finest level whose cells are no
smaller than a pixel (so the frame is at most 2x coarser per axis and drawing it stretched
never drops a cell). It returns the level's cells covering the view, with the ranges they
cover, or nothing when even the base cells are more than 4x a pixel. The cost is one copy of
the output cells, independent of the number of points.

Building costs one full-view aggregation, once, plus a third of the base grid's memory for the
coarser levels. A data change (streaming, a filter) rebuilds it; selections are answered by
stage 2 only.

### Latest-wins scheduling

`DatashaderRenderer.on_aggregate_request(callback, background=True, preview=...)` (the
background queue is H12's, #59) answers a request with the pyramid preview immediately, inside
the Bokeh callback, and runs the exact aggregate on a worker thread, one at a time. A request
that arrives meanwhile replaces the one waiting, and an answer overtaken by a newer request is
dropped unsent. So a burst of wheel events costs at most two exact aggregates, and every
intermediate view still gets its preview.

## The wire

No format change. A preview is an ordinary v1 aggregate (`docs/aggregate-wire-format.md`)
whose `x_range` and `y_range` are the pyramid cells it covers rather than the requested
ranges, carrying the request's id. The exact aggregate follows with the same id and replaces
it, which the browser already does for a response with the id it drew last. The browser draws
every frame at the ranges in its header, so a preview lands in the right place. Renderer stats
gain `previews` and per-request timings (request to first pixel, request to exact).

## Histograms

Histogram mode uses the point renderer's request schedule, latest-wins queue,
codec negotiation and response IDs. Only the x range and the number of bins
enter the view key. Changing the y range to fit the bars must not trigger a scan.
While the next frame is pending, or new rows are being binned, the previous bars stay
at their data coordinates. For integer columns the requested range is widened to
half-integer edges and whole-number bin widths, so bars never alternate between one
and two integer values.

Requests have height 1 and y range [0, 1]. Counts and category counts are ordinary
one-row v1 frames. For weighted data the renderer uses a v1 float64 frame of width
`bins` and height `2 * max(ncat, 1)`. Its flattened values are two equal parts:
counts then sums, each in bin order with categories contiguous within each bin.
The browser needs counts for hover and for dividing the sums when drawing means.
The frame budget charges both parts. Densities use the visible total, so changing
normalization or colors only repaints the bars.

The WebGPU count pass compares the bits of resident float64 values and bin edges
as ordered pairs of unsigned integers. This keeps points on the same side of each
edge as the Rust kernel, even at zoom levels where adjacent edges would round to
the same float32 value. Weighted data uses WASM or the JS fallback.

## Server-side paths and polygons

Above `server_threshold` the HoloViews plots prepare the coordinates and the requested
colour dimension once per element. A segment, spike or straight graph edge is a row
of two vertices. Equal-length paths use the same matrix layout. Ragged paths use
vertex offsets, and polygons add offsets for rings and parts. When a path has
per-vertex values, each segment reads its starting vertex and NaNs separate paths.
Polygons use one value per geometry, including all parts and holes. Ring winding
does not change the fill. Parallel sums and means can round differently from a
serial scan.

`GlyphAggregationService.handle` answers the point renderer's viewport requests
with v1 aggregates. The browser shades them and stretches the last frame during
a pan. It never receives the vertices or switches to client aggregation. Each
request scans the prepared geometry. The point index and pooled previews do not
apply: clipping and rasterizing a line on a coarser grid need not give the sum
of the corresponding fine pixels. The plots accept `background`, `unlocked` and
a custom `preview` callback in `hybrid_options`. Without a live session the plot
sets `static_aggregate` instead, which the renderer decodes on load without
submitting requests.

Tracks (the `track` option, `TrackAggregationService`) are server-side paths built
from points by id and time. Unlike the glyphs above they answer selections: box,
lasso and tap return every row of each track with a segment in the region, in the
usual selection wire format, and the selected tracks come back as an overlay frame
through `highlight_predicates` while the base frame stays, as for highlighted points.
In deck.gl the same index runs in datashader-wasm in the browser. See
[notes/tracks.md](notes/tracks.md).

## 1D downsampled curves

`DatashaderCurvePlot` (and `DatashaderCurve`) keeps sparse views of large `hv.Curve`
series as real Bokeh `Line` glyphs and switches dense views to a server-side line
aggregate. Below `downsample_threshold` all rows go to the browser. Above it (or with
a memory-mapped Parquet `source=`), `DatashaderCurve` debounces range and frame-extent
changes by 50 ms and sends a `downsample_request` (`n_out` in `2..16384`) to the server.
For sparse views the server runs `datashader_rs.downsample` (`lttb`, `minmax`, `m4`, or
`minmax-lttb`) on a latest-wins worker thread over the visible window plus one boundary
neighbour on each side (preserving boundary rows for `minmax`), and replies via
`downsample_response`; stale responses are dropped by request id and data generation
with the same `stale_response` check as histograms.

For in-memory, linear-axis, non-stepped curves (both a single `hv.Curve` and a
homogeneous `hv.NdOverlay` whose combined row count exceeds `downsample_threshold`),
`DatashaderCurve` also includes `y_range`, device-pixel `width` and `height` for the
grid, the CSS-pixel extent of the independent axis, and whether the shaded count grid
is currently visible (`dense`). Curves that are layers of an `hv.Overlay`, of a
HoloMap or DynamicMap of overlays, or of an `NdOverlay` with mixed options keep their
own coloured downsampled lines. When the visible samples per CSS pixel along the
independent axis reach `rasterize_threshold` (128 by default), the
server replies with a v1 line count aggregate (`GlyphAggregationService`) instead of
downsampled rows, and returns to downsampled lines only once the visible density drops
below half that threshold (`0.5 * rasterize_threshold`, 64 by default). Because the
hysteresis uses the last mode accepted by the browser, skipped worker results cannot
flip the band. On a transition from lines to the aggregate, the browser keeps the lines
drawn until the new frame has been decoded and shaded, then clears the line sources;
while dense, the previous shaded frame stretches across pans and zooms. A data update
(a `Pipe` or `Buffer` on a DynamicMap) keeps the aggregate renderer and its last frame,
sends no line rows while the browser shows the aggregate, and re-requests the view for
the new data generation, so a dense streaming curve does not flash its lines. Without a live
server, a dense initial view embeds one `static_aggregate` and logs one warning.

## Frame size and the link

A frame holds the session's websocket until it has arrived, and whatever the browser sends
meanwhile (the next request, a widget change) waits behind it, because Bokeh replies to each
message it reads and the reply queues behind the frame. So on slow links the browser asks for
smaller frames, sized to arrive in about `server_move_transfer_ms` (150 ms) while the view
moves and `server_rest_transfer_ms` (1 s) for the frame it asks for once the view has rested.

The server sets `aggregate_timing` (the request's id and how long it took from receiving the
request to setting the frame) just before each frame. A background answer sets it in one session
callback and the frame in the next, so it goes out as a message of its own also under
`panel serve`, which sends the changes of one callback as one message, as long as the socket is
idle. It arrives as the frame starts to arrive, and the frame's time on the link runs from there
to the frame's arrival; both carry the same propagation delay, so a distant link is not taken
for a slow one. A stamp later than the request plus the answer time plus the round trip was
taken late and is bounded by that. The bound also applies to a request the server read late
(waiting for the document lock, or behind another message's reply), whose transfer then reads up
to the answer time too long. The bound only tightens the cap. A frame
handled less than 20 ms after its answer time arrived while the main thread was busy, so both
stamps are late and it is no sample. Where the two come in one message (an answer set in the
request's own callback under Panel, or a background answer whose timing Panel queued behind
another write with `unlocked` and then sent with the frame), the time runs from the request plus
the answer time plus the round trip, measured from separate timing messages and small frames;
until one is measured such frames are no sample, so they leave the frame size alone rather than
take the round trip for time on the link. A frame queued behind the previous server message
starts when that one arrived. Most timing errors lengthen a transfer (the browser reading the
socket late, the server writing slowly), so the rate is the fastest of the latest three frames
of 64 KiB or more, a windowed maximum. The errors that shorten one come from stamps taken late:
after a long main-thread task, messages that have all arrived are handled back to back, a few ms
apart. Transfers shorter than 20 ms are therefore no sample; such a frame is far under any
target anyway. Samples more than 30 s older than the latest message are dropped, apart from the
newest. The wire bytes per pixel are the median of the latest exact frames of the current
aggregation (reduction, categories, colour sums or counts, codec), relative to the decoded bytes
per pixel, so a new aggregation starts from the last one's compression. They are kept apart for
moving and resting frames, since a coarser frame holds more points per pixel and compresses less
well (3.0 against 2.3 bytes per pixel for 1e7-point mean frames). The cap is rate x target /
wire bytes per pixel, at least 128 x 128 pixels, kept until a new value is 1.25 times smaller or
1.5 times larger (so a cap that a brief dip in the rate shrank, or a round trip that grew
after it was measured, recovers only once the rate is 1.5 times what it held, and errs towards
smaller frames meanwhile; the round trip is the shortest of the latest eight measurements), and
planned once per view so a frame that changes the estimates does not make
the view ask again. For 1600x1200 frames of 1e7-point means it stops binding from roughly 150 to
200 Mbit/s, near or distant, and on localhost it changes nothing. A moving frame the cap would
cut by less than a third is asked for as it is, since the cut would cost a second request at
rest.

## Later stages, in order of expected payoff

1. Overview underlay (browser): keep the first whole-extent frame and draw it under the
   stretched last frame, so zooming out or panning past the edge shows coarse data instead of
   blank. Cheap, purely client-side.
2. Stable colour across stages (with B7, T148): the preview's cells cover up to 4x the area of
   a pixel, so linear and log spans jump by up to 4x when the exact frame lands. Normalise the
   preview by the cell-to-pixel area ratio for display, keep eq_hist's breakpoints from the
   previous frame until the exact one lands, and cross-fade.
3. Margins: the exact stage aggregates the view widened by a quarter on each side at the same
   pixel density, so small pans reveal computed pixels. Costs 2.25x cells, and only pays where
   aggregation is cheap per point (the spatial index, the GPU).
4. Lazy deep levels: pyramid tiles finer than the base, built on demand from the rows the
   spatial index finds in the tile and cached under a byte budget, so stage 1 also covers city
   and neighbourhood zoom.
5. Sampled streaming (after H12's Hilbert ordering): for views where the pyramid runs out and
   the box exceeds the browser budget, aggregate every k-th row of the view's row ranges,
   scaled by 1/fraction, then stream further rows as additive partial aggregates.
6. Speculation: prefetch the exact frame for the next zoom level around the cursor and
   neighbouring pans along the pan velocity while idle. Only worth it once exact frames are
   cheap enough that wasted ones do not delay real ones.

The resident overview sample (a stratified 1-5M-row sample kept in the browser) overlaps with
the pyramid preview and the shipped boxes; it is not planned unless the network round trip
turns out to dominate stage 1.

## Measuring

Each stage reports, per scripted pan/zoom trace: time from request to first pixel, time to the
exact frame, server frames computed and skipped, and frames dropped. Numbers come from the
laptop browser; the census runs on the desktop server (H12), the taxi data locally.
