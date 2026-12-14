# datashader-bokeh: experiment notes

Notes from the datashader-bokeh experiment, which became the `datashader-bokeh` Python package in `python/datashader-bokeh`; the user documentation is that package's README. Timings and match rates in the first sections were measured in the experiment, before the move to a prebuilt `bokeh build` extension, and were not re-measured except where noted under Packaging.

## How the renderer works

Data travels in a regular `ColumnDataSource`, so Bokeh binary-serializes the columns as for any glyph. The view uploads them once (`upload()`) and listens to `source.change`, `source.streaming` and `source.patching`. A data change, a patch and changes to `x`, `y`, `values`, `category` or `backend` trigger a full upload; streams append (see below). The last aggregate is kept, so shading options (`how`, `cmap`, `color_key`, alpha options, spread options, `background`) only re-shade it; `agg` re-aggregates and uploads only when the resident points lack its column. Each `_paint` reads the frame bbox and x/y ranges, and if the range, frame size or style changed it starts an async render: `Canvas.points(..., {keepOnGpu})`, `shadeToCanvas` onto an offscreen WebGPU canvas, then `createImageBitmap`. Until the frame lands, `_paint` draws the previous bitmap stretched to the current range, so panning never flashes blank. Renders are coalesced: while one is in flight, further paints only redraw, and when it finishes it requests a repaint that starts a render for the latest range. `has_finished()` stays false while a render is in flight, so document idle and PNG export wait for it. The aggregate is computed at frame size times pixel ratio and blitted with an identity transform in whole device pixels. `bounds()` returns the column min/max, and the view is marked auto-ranged, so `DataRange1d` spans the data.

`view.stats` (uploads, appends, appended_rows, aggregations, device_losses, shades, frames, drawn, last_ms) is what the tests wait on; `window.__ds()` in the tests finds the renderer view, and `view._force_device_loss()` destroys the shared WebGPU device.

## Experiment log

- Environment: Bokeh 3.10.x, Node 26, about 24 GB free of 48 GB. macOS has no `timeout`, hence `to.sh`.
- The first version used runtime TypeScript compilation via `__implementation__` (`// @ts-nocheck`, loose types). It worked on the first try. Two quirks: Bokeh's module wrapper rewrites `import()` into a `require`, so the dynamic import of datashader.js went through `new Function("u", "return import(u)")`, and a view method named `render` collides with `DOMView.render`, so the async method is `ds_render`. datashader.js was not bundled, so a standalone HTML needed the modules served next to it (`module_url`, `window.DATASHADER_JS_URL`, `/datashader.js`). All of that went away with the `bokeh build` extension described below.
- The frame fill aligned with the axes in headless Chromium from the start; the CPU backend rendered 1e5 points through the runtime-compiled view.
- The first comparison with datashader matched only 81%: datashader's `viridis` list is not matplotlib's viridis, which `cmaps.js` was generated from. The reference now uses matplotlib's stops. Aggregates alone matched datashader on 99.98% of cells (max difference 1) on both backends.
- Bokeh's 2D context carries a 0.5 px translation and the pixel-ratio scale. A 1:1 `drawImage` through it was resampled, which looked like a 1 px blur. Drawing with `setTransform(1, 0, 0, 1, 0, 0)` in whole device pixels fixed it, and the dpr 2 case needed the same identity transform.
- A remaining 1 px offset in the first tests came from screenshot clipping, so the tests read the frame region from Bokeh's canvas with `getImageData` instead.
- Grid lines are painted over the image, so rows and columns within one pixel of a grid line are excluded from the comparison; without that the agreement is about 97.7%, all of it grid lines.
- The image viewer used during development once showed a stale file after a failed run; copying to a new name avoided it.

## Compositing

Apple Metal, headless Chromium, count aggregate, eq_hist, viridis, median of 8 runs after warm-up. Times are aggregate plus shade plus composite, in ms. Every GPU path produced identical pixel checksums.

| path | 1e6, 800x600 | 1e6, 1600x1000 | 5e6, 800x600 | 5e6, 1600x1000 |
|---|---|---|---|---|
| aggregate only (resident points) | 1.2 | 1.4 | 2.8 | 3.3 |
| `shadeToCanvas` alone (awaits workDone) | 4.7 | 4.3 | 6.1 | 5.7 |
| 1. `drawImage(webgpuCanvas)` after the await | 4.7 | 4.2 | 6.5 | 6.2 |
| 2. `createImageBitmap(webgpuCanvas)` then draw | 4.8 | 4.6 | 6.4 | 6.2 |
| 3. `shadeGpuToImageData` readback, putImageData, draw | 5.9 | 9.1 | 7.5 | 9.2 |
| CPU shade after aggregate readback (reference) | 13.9 | 37.1 | 15.4 | 43.0 |

Drawing synchronously right after `queue.submit`, before the await, was not tested: `shadeToCanvas` awaits `workDone` internally and the paths that await cost the same as shading alone. Path 2 is the default: the snapshot costs about 0.1 ms over path 1, is stable once the next frame overwrites the WebGPU canvas, and can be redrawn stretched while a new frame is in flight, which path 1 cannot. Path 3 is the slowest GPU option at large sizes, and is the one to use if `createImageBitmap` on a WebGPU canvas misbehaves in another browser.

Measured inside Bokeh (`manual_tests/bokeh/frametime.py`, range change to new frame landed): pipeline median 3.6, 5.2, 5.4 and 7.1 ms for the four cases above. Range change to painted pixels is 17 to 33 ms, one or two animation frames.

The scripts that produced the compositing table (`bench.py`, `bench.html`, `aggcmp.py`, `shadecmp.py`) loaded datashader.js from the server root of the experiment layout and measured datashader-js alone; they were dropped in the move and are in the import commit's `python/datashader-bokeh/manual_tests/`. datashader-js has its own benchmarks in `benchmarks/browser/`.

## Match with datashader

The frame region read back from Bokeh's canvas is compared with `datashader.Canvas.points` plus `tf.shade(cmap=<matplotlib viridis, 256 stops>, how='eq_hist')` for the same data, ranges and pixel size, excluding pixels next to grid lines. Re-measured with the packaged extension (2026-11-29), identical on the WebGPU, WASM and CPU backends:

| case | within 8/255 | mean abs error |
|---|---|---|
| initial, 800x600 figure, dpr 1 | 99.86% | 0.47 |
| after programmatic range change | 99.85% | 0.53 |
| after real wheel zoom and drag | 99.85% | 0.46 |
| dpr 2 (1486x1146 px frame) | 99.86% | 0.42 |
| sum, mean, min, max of a values column | 99.86% | 0.51 |
| count_cat, 4 categories, default and list/dict colour keys, linear/log/cbrt/eq_hist, alpha options | 99.86% | 0.41 to 0.43 |
| spread 1 and 2 (circle, square), dynspread, 3,000 points, painted pixels only | 100% | 0.00 |
| after a device loss (idle, mid-render, mid-drag) and on the fallback after four losses | 99.85 to 99.86% | 0.39 to 0.49 |
| after four streams, after rollover streams (mean, count_cat), after a patch | 99.86% | 0.41 to 0.47 |

The shaded image from `shadeGpuToImageData` equals datashader to within 2 levels on 99.99% of pixels and within 49 at worst.

## Packaging (2026-11-29)

The view is a `bokeh build` extension in `python/datashader-bokeh/extension/` that imports `datashader-js` as an npm workspace dependency, so the bundle contains the library and `file_html` output needs nothing else.

- `bokeh build` resolves bundled modules only from the extension's own `node_modules` (its linker's search bases are the compiled output and `<extension>/node_modules`; it does not walk up to a workspace root). With npm's default hoisting, `datashader-js` lands in the root `node_modules` and the link fails, so the root `.npmrc` sets `install-strategy=linked`, which gives each workspace its own `node_modules` with symlinks into `node_modules/.store`.
- `bokeh build` runs `npm install` in the extension directory whenever it finds no `package-lock.json` there, which is always the case for a workspace member. With the root lock in place this is a quick no-op.
- `bokeh build` names its output after the directory (`dist/extension.js`); `hatch_build.py` copies it to `src/datashader_bokeh/dist/datashader_bokeh{,.min}.js`, drops the source-map reference, and writes `build-info.json` with a hash of the inputs.
- Bokeh's discovery (`bokeh/embed/bundle.py`, 3.10): for a model whose `__view_module__` starts with `datashader_bokeh`, it imports the top-level module, requires `bokeh.ext.json` next to its `__init__.py`, and then, without a `package.json` there, uses `dist/datashader_bokeh.min.js` (or `.js` when resources are not minified). With a `package.json` it would build an unpkg URL for CDN mode, which would 404 since the extension is not on npm; without one, CDN mode inlines the extension. `bokeh serve` serves the directory at `/static/extensions/datashader_bokeh/`.
- Bundle: `datashader_bokeh.min.js` 74.5 kB (27.1 kB gzip -9), `datashader_bokeh.js` 159.3 kB (44.4 kB gzipped). Most of it is datashader-js (its own minified bundle is 64.1 kB, 24.0 kB gzipped); BokehJS is not included.
- The renderer used to look up `window.DATASHADER_BACKEND`; that is now the `backend` property, and the browser reports the backend it used in the read-only `active_backend` (formerly `backend`).

## Phase 4 features (2026-11-29)

### count_cat, spread and dynspread

`agg='count_cat'` uploads int codes from the `category` column with `ncat = len(categories)` (or max code + 1) and shades with datashader-js's categorical path. On the Python side, `DatashaderRenderer.__init__` and changes to `category` or `source` replace a string or pandas categorical column in the source by int16 codes and set `categories`; `ColumnDataSource(df)` already turns a categorical column into an object array, so its category order only survives through an explicit `categories`. Strings that reach the browser anyway (a JS-side data change) are coded through `categories`, or through the sorted labels without it.

Spread options are part of the shade options, so they re-shade the kept aggregate. The tests compare spread images of a sparse 3,000-point set with `tf.spread` and `tf.dynspread` on the pixels either image colours (the background would dominate otherwise).

### Device loss

`onDeviceLost` (idle) and a `DeviceLostError` from a frame (in flight) both land in `device_lost(generation)`, which counts a loss once per device generation, drops the resident points and the kept aggregate without destroying them, and marks the data dirty, so the next frame uploads to a new device. More than three losses within ten seconds set the view to `fallbackBackend()` for good (`wasm` with the bundled module, else `cpu`), and `active_backend` follows. Two traps:

- datashader-js's `presenterFor` caches the WebGPU canvas configuration per canvas and never reconfigures it for a new device. Shading a new device's aggregate onto the old canvas gives "TextureView is associated with [Device], and cannot be used with [Device]" warnings and a blank frame. The view keeps one canvas per device context.
- A frame aggregated just before the loss can land after the loss listener reset the view; its aggregate belongs to the dead device. The view checks `aggregate.gpu.ctx.lost` before shading and treats it as a loss.

### Streaming

`source.streaming` is a `Signal0`; `stream_to` emits it and then triggers a `ColumnsStreamedEvent` (with the new data and rollover) on the document, for local and server-side streams alike. The view queues one entry per signal and fills in its row count and rollover from the document event. At render time, if every queued stream is known, the rollover is the same for all of them and the source length is consistent, the new rows are written with `Points.write`, a datashader-js addition (`upload(..., {capacity})` reserves rows; the webgpu backend writes with `queue.writeBuffer`, the wasm and cpu backends into preallocated columns). A source that has streamed is uploaded with capacity `2n` (capped at the rollover), so the first stream costs one full upload and later ones only their rows.

Rollover: aggregation does not depend on point order, so the resident buffers do not need to mirror the source's order, only its rows. Until the rollover is reached rows are appended; after that the first `rollover` slots form a ring with the oldest row at `start`, and each stream overwrites the oldest rows (in at most two contiguous writes). A stream longer than the rollover overwrites every slot. Cases that fall back to a full upload: a stream without its document event, a rollover that changes, a rollover below the resident row count (BokehJS then keeps a typed column at its old length, so the source is not even `rollover` rows long), streamed labels without `categories`, a code above the uploaded `ncat`, backends without `write` (custom ones), and patches.

On the wasm backend the reserved rows are allocated in WASM memory up front. datashader-wasm fills unwritten coordinates with NaN and unwritten codes with -1, so rows past `n` drop out of the aggregation without a separate length on the Rust side; the cost is that every aggregation scans the full capacity, at most twice the resident rows. In Node, a count of 1e6 points onto 800x600 took 2.99 ms without reserve and 3.32 ms with 1e6 NaN rows reserved, about 0.3 ms per million unused rows.

### WASM backend

The extension imports `datashader-js/wasm-inline`, which registers the `wasm` backend from `datashader-wasm/inline`, the build that embeds the `.wasm` as base64, so saved HTML still makes no extra request. Two `bokeh build` linker details shaped that entry: it resolves package export maps only when the values are strings, so both packages map each subpath to a plain string (the declarations sit next to the modules, and `typesVersions` covers TypeScript's node10 resolution that `bokeh build` uses); and it links dynamic imports statically, so `datashader-js/wasm`'s default `import('datashader-wasm')` would pull in the URL-based glue, whose `import.meta.url` is a syntax error in Bokeh's classic-script bundle. `wasm-inline` shares its backend code with `wasm` through the side-effect-free `wasm_backend.js` and never names the URL-based build.

The hatch hook runs `npm run build --workspace datashader-wasm` (wasm-pack) when `crates/datashader-wasm/pkg` is missing or older than the Rust sources of `datashader-core` and `datashader-wasm`, and hashes the inline module with the other inputs. The sdist carries the built bundle as before.

Bundle sizes: `datashader_bokeh.min.js` 207.2 kB (77.4 kB gzip -9), `datashader_bokeh.js` 330.2 kB; the 85.2 kB `.wasm` is about 114 kB of base64.

### Hover

The design spike, measurements and the reasons for aggregate-cell hover are in [datashader-bokeh-hover.md](datashader-bokeh-hover.md).

## Server frame caps (2026-12-06)

`max_server_pixels` (default 4M) and `max_server_bytes` (default 64 MiB decoded, 4 bytes per
plane and pixel) limit the size of a server frame. The browser asks for the largest size with
the view's aspect under both and draws the frame scaled to the canvas; the server applies the
same rule (`renderer.capped_frame_size`) to the requests it receives. 64 MiB is half the
smallest `maxStorageBufferBindingSize` WebGPU guarantees, so the `RangeError`/CPU fallback in
`uploadAggregate` is a safety net rather than the 4K path. A 1500x900 view at pixel ratio 2
(2930x1780) becomes 2565x1558; 3840x2160 (7610x4300) becomes 2660x1503, and since the coarse
frame at `server_pixel_ratio=1` is capped to the same size, a resting 4K view sends no second
request.

Census traces (306.7M rows, predominance, laptop Chromium with WebGPU on Metal against a
census server on the desktop over the LAN, `trace.py`, 3 runs per case). Settle is bimodal per
gesture, around 285 or 770 ms, and the cap does not move either mode:

| case | server settle median per run | fast / slow gestures (median) | full-size frame |
| --- | --- | --- | --- |
| main 1500x900 | 715 / 288 / 777 ms | 21 at 284 ms / 24 at 794 ms | 2930x1780, 3.92 MB |
| cap 1500x900 | 304 / 302 / 655 ms | 26 at 283 ms / 21 at 756 ms | 2565x1558, 3.19 MB |
| main 3840x2160 | no frame in 120 s (3/3) | | 7610x4300 refused by max_cells |
| cap 3840x2160 | 489 / 533 / 516 ms | 16 at 400 ms / 38 at 538 ms | 2660x1503, 3.05 MB |

On main a 4K view at pixel ratio 2 asks for 163M cells, which `AggregationService` refuses
(max_cells 64M), and the page never draws. With the caps it draws; its client-side frames
once a box is resident still fail, because the browser's own count_cat aggregate at
7610x4300x5 needs 624 MB, over datashader-js's 512 MB canvas limit.

Packing the predominance planes (`benchmarks/summary_packing.py`, desktop, CPU backend, the
capped sizes above, views from the whole US to a few blocks of Manhattan; bytes after shuffle
and deflate level 1):

| view | 3 x u32 (current) | exact: u8 category, u16/u32 counts | u8 purity, u8 category, totals |
| --- | --- | --- | --- |
| us | 3.08 MB | 3.03 MB | 3.24 MB |
| state | 2.83 MB | 2.75 MB | 3.12 MB |
| metro | 3.02 MB | 2.95 MB | 3.44 MB |
| city | 1.97 MB | 1.86 MB | 2.18 MB |
| neighbourhood | 0.96 MB | 0.76 MB | 1.03 MB |
| blocks | 0.32 MB | 0.18 MB | 0.21 MB |

Shuffle already turns the zero high bytes of the u32 planes into runs deflate removes, so the
exact narrow layout saves 2-5% on the wide views that are the large frames, and quantizing
purity to a byte makes them larger (it has more entropy than the count outside the dominant
category). The wire format keeps the three u32 planes.

## Server frames sized to the link (2026-12-13)

On a slow link a large server frame holds the session's websocket until it has arrived, and
the browser's next request waits behind it ([transport-latency.md](transport-latency.md)).
The browser now caps frames to arrive in about `server_move_transfer_ms` (150 ms) while the
view moves and `server_rest_transfer_ms` (1 s) once it rests, from the link's measured
throughput and the wire bytes per pixel of the current aggregation; the estimator is described
in [interactivity.md](../interactivity.md#frame-size-and-the-link).

The server reports its answer time in `aggregate_timing`, set just before each frame, rather
than in the DSAG header or by timing Bokeh's text frames against the binary one. A header field
would extend the wire format every reader shares for one consumer, and frames that callbacks
or caches return already encoded would have to be patched. Timing Bokeh's frames would need a
hook into BokehJS's websocket, which is internal. The property is set just before the frame
on every path that sets one: previews, background answers, Panel's unlocked writes and Jupyter
comms. Bokeh sends each event as its own `PATCH-DOC`, so the browser can time the frame from
the timing message's arrival, which leaves the round trip out. Panel sends the changes of one
session callback as one patch, so a background answer sets the timing in one callback and the
frame in the next, both inside `unlocked` where it is used. While the socket is busy with
another write, Panel queues the timing and sends it with the frame; there, as for answers set
in the request's own callback, the browser subtracts a round trip it measured from separate
timing messages or small frames.

Measured with `bench_transport.py --drag` (results in
[data/frame_cap_results.json](data/frame_cap_results.json)): each drag sets 8 views 250 ms
apart without waiting for frames, 1.5% of the width each, then waits for the last frame and
rests 300 ms. Rows with the cap off set both targets to None, which asks for the same frame sizes as before
(the server still sends `aggregate_timing` ahead of each frame).
"Pan to frame" is the time from a view change until a frame of that view or a later one is
painted, "request wait" from the browser setting a request until the server's callback gets
it, and the last column from the last step until the drag's last frame is painted. Bokeh
server with `background=True`, the same machine and proxy as transport-latency.md, WebGPU.

```
scripts/check-mem.sh 8 && pixi run --frozen bench-transport --drag --sizes 1e7 --frames 1600x1200 \
    --reductions mean count_cat --mbits 0 100 20 --out main.json
pixi run --frozen bench-transport --drag --sizes 1e7 --frames 1600x1200 \
    --reductions mean count_cat --mbits 0 100 --rtt-ms 100 --out rtt.json
```

The second run adds 50 ms each way in the proxy (`--rtt-ms`), so its request waits include
the 50 ms upstream trip. Both runs are merged in the JSON file. Medians over 3 drags per row
after a warm-up drag, p90 in brackets (the maximum for the request wait):

| points | frame | reduction | link | cap | frames | frame KiB | request kpx | last frame KiB | pan to frame ms | request wait ms (max) | last step to last frame ms | measured Mbit/s |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e7 | 1600x1200 | mean | localhost | off | 24 | 4402 (4423) | 1920 (1920) | 4316 (4367) | 126 (135) | 1 (1) | 130 (134) | - |
| 1e7 | 1600x1200 | mean | localhost | on | 24 | 4402 (4423) | 1920 (1920) | 4316 (4367) | 127 (136) | 1 (1) | 132 (140) | - |
| 1e7 | 1600x1200 | mean | 100 Mbit | off | 18 | 4398 (4424) | 1920 (1920) | 4316 (4367) | 674 (860) | 120 (311) | 589 (617) | 98 |
| 1e7 | 1600x1200 | mean | 100 Mbit | on | 27 | 2155 (3017) | 752 (1220) | 4316 (4367) | 312 (317) | 1 (2) | 809 (809) | 97 |
| 1e7 | 1600x1200 | mean | 20 Mbit | off | 9 | 4380 (4419) | 1920 (1920) | 4316 (4367) | 3066 (3841) | 697 (1743) | 3821 (3844) | 20 |
| 1e7 | 1600x1200 | mean | 20 Mbit | on | 27 | 360 (1415) | 121 (521) | 2820 (2836) | 244 (258) | 1 (9) | 1617 (1620) | 20 |
| 1e7 | 1600x1200 | count_cat | localhost | off | 24 | 1955 (1974) | 1920 (1920) | 1884 (1940) | 152 (184) | 1 (30) | 154 (166) | - |
| 1e7 | 1600x1200 | count_cat | localhost | on | 24 | 1955 (1974) | 1920 (1920) | 1884 (1940) | 140 (158) | 0 (2) | 136 (140) | - |
| 1e7 | 1600x1200 | count_cat | 100 Mbit | off | 24 | 1955 (1974) | 1920 (1920) | 1884 (1940) | 317 (343) | 1 (3) | 329 (351) | 96 |
| 1e7 | 1600x1200 | count_cat | 100 Mbit | on | 24 | 1955 (1974) | 1920 (1920) | 1884 (1940) | 351 (382) | 2 (11) | 371 (494) | 90 |
| 1e7 | 1600x1200 | count_cat | 20 Mbit | off | 12 | 1951 (1975) | 1920 (1920) | 1884 (1940) | 1638 (1927) | 258 (796) | 1645 (1669) | 20 |
| 1e7 | 1600x1200 | count_cat | 20 Mbit | on | 27 | 432 (1011) | 188 (880) | 1884 (1940) | 288 (293) | 1 (27) | 1258 (1269) | 20 |
| 1e7 | 1600x1200 | mean | localhost, 100 ms RTT | off | 24 | 4402 (4423) | 1920 (1920) | 4316 (4367) | 254 (284) | 52 (54) | 254 (269) | - |
| 1e7 | 1600x1200 | mean | localhost, 100 ms RTT | on | 24 | 4402 (4423) | 1920 (1920) | 4316 (4367) | 263 (298) | 53 (79) | 280 (294) | 554 |
| 1e7 | 1600x1200 | mean | 100 Mbit, 100 ms RTT | off | 18 | 4398 (4424) | 1920 (1920) | 4316 (4367) | 764 (954) | 159 (361) | 709 (814) | 99 |
| 1e7 | 1600x1200 | mean | 100 Mbit, 100 ms RTT | on | 27 | 2126 (3000) | 740 (1212) | 4316 (4367) | 421 (428) | 52 (54) | 921 (935) | 96 |
| 1e7 | 1600x1200 | count_cat | localhost, 100 ms RTT | off | 24 | 1955 (1974) | 1920 (1920) | 1884 (1940) | 277 (292) | 52 (53) | 277 (300) | - |
| 1e7 | 1600x1200 | count_cat | localhost, 100 ms RTT | on | 24 | 1955 (1974) | 1920 (1920) | 1884 (1940) | 277 (308) | 52 (54) | 273 (313) | - |
| 1e7 | 1600x1200 | count_cat | 100 Mbit, 100 ms RTT | off | 24 | 1955 (1974) | 1920 (1920) | 1884 (1940) | 419 (435) | 52 (88) | 410 (431) | 95 |
| 1e7 | 1600x1200 | count_cat | 100 Mbit, 100 ms RTT | on | 24 | 1955 (1974) | 1920 (1920) | 1884 (1940) | 463 (490) | 52 (126) | 445 (476) | 94 |

On localhost both settings ask for the full 1600x1200 frame, and the frames cross too fast to
time, so there is no estimate at all ("-"). At 20 Mbit/s every step of a drag gets a frame of
about 150 ms instead of a third of them getting 1.8 s frames, and the next request no longer
waits behind a frame. At rest the mean frame is 2,820 KiB rather than 4,316 KiB, so it arrives
in about 1.2 s instead of 1.8 s, at about 80% of the linear resolution. At 100 Mbit/s the 1e7
mean frames are capped while moving and refined once the view rests, which brings the final
frame about 220 ms later than without the cap; the count_cat frames are 5% over the 150 ms
budget, which the cap leaves alone rather than cutting them and asking again at rest (the cap-on
count_cat row at 100 Mbit/s asks for the same frames as the cap-off one; its slower times are
load on the machine). For 1600x1200 mean frames the moving cap stops binding at roughly 150 to
200 Mbit/s. With a 100 ms round trip, set before the page loads, the rate is still measured at 96 Mbit/s and the moving mean frames are as large as over the same link without the delay (740 against 752 kpx). An unpaced link with that delay is left uncapped. Pan to frame is 421 ms against 764 ms without the cap, and the final frame arrives about 210 ms later, as at 100 Mbit/s without the delay. On localhost with the delay it measures 554 Mbit/s, far above any cap. The count_cat frames are 5% over the budget and left alone, so their cap-on and cap-off rows ask for the same frames and differ by load.

The first 12 rows were measured at c34f54c (load average 6 to 16), the 100 ms RTT rows at bc57c30 (12 to 22), both with other test runs on the machine.
