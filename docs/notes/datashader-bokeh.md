# datashader-bokeh: experiment notes

Notes from the datashader-bokeh experiment, which became the `datashader-bokeh` Python package in `python/datashader-bokeh`; the user documentation is that package's README. Timings and match rates in the first sections were measured in the experiment, before the move to a prebuilt `bokeh build` extension, and were not re-measured except where noted under Packaging.

## How the renderer works

Data travels in a regular `ColumnDataSource`, so Bokeh binary-serializes the columns as for any glyph. The view uploads them once (`upload()`) and listens to `source.change`, `source.streaming` and `source.patching`; those signals and changes to `x`, `y`, `values`, `agg` or `backend` trigger a re-upload. A change to `how`, `cmap` or `background` only re-shades. Each `_paint` reads the frame bbox and x/y ranges, and if the range, frame size or style changed it starts an async render: `Canvas.points(..., {keepOnGpu})`, `shadeToCanvas` onto an offscreen WebGPU canvas, then `createImageBitmap`. Until the frame lands, `_paint` draws the previous bitmap stretched to the current range, so panning never flashes blank. Renders are coalesced: while one is in flight, further paints only redraw, and when it finishes it requests a repaint that starts a render for the latest range. `has_finished()` stays false while a render is in flight, so document idle and PNG export wait for it. The aggregate is computed at frame size times pixel ratio and blitted with an identity transform in whole device pixels. `bounds()` returns the column min/max, and the view is marked auto-ranged, so `DataRange1d` spans the data.

`view.stats` (uploads, aggregations, shades, frames, drawn, last_ms) is what the tests wait on; `window.__ds()` in the tests finds the renderer view.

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

Measured inside Bokeh (`examples/bokeh/manual_tests/frametime.py`, range change to new frame landed): pipeline median 3.6, 5.2, 5.4 and 7.1 ms for the four cases above. Range change to painted pixels is 17 to 33 ms, one or two animation frames.

The scripts that produced the compositing table (`bench.py`, `bench.html`, `aggcmp.py`, `shadecmp.py`) loaded datashader.js from the server root of the experiment layout and measured datashader-js alone; they were dropped in the move and are in the import commit's `python/datashader-bokeh/manual_tests/`. datashader-js has its own benchmarks in `js/datashader-js/manual_tests/`.

## Match with datashader

The frame region read back from Bokeh's canvas is compared with `datashader.Canvas.points` plus `tf.shade(cmap=<matplotlib viridis, 256 stops>, how='eq_hist')` for the same data, ranges and pixel size, excluding pixels next to grid lines. Re-measured with the packaged extension (2026-11-29), identical on the WebGPU and CPU backends:

| case | within 8/255 | mean abs error |
|---|---|---|
| initial, 800x600 figure, dpr 1 | 99.86% | 0.47 |
| after programmatic range change | 99.85% | 0.53 |
| after real wheel zoom and drag | 99.85% | 0.46 |
| dpr 2 (1486x1146 px frame) | 99.86% | 0.42 |
| sum, mean, min, max of a values column | 99.86% | 0.51 |

The shaded image from `shadeGpuToImageData` equals datashader to within 2 levels on 99.99% of pixels and within 49 at worst.

## Packaging (2026-11-29)

The view is a `bokeh build` extension in `python/datashader-bokeh/extension/` that imports `datashader-js` as an npm workspace dependency, so the bundle contains the library and `file_html` output needs nothing else.

- `bokeh build` resolves bundled modules only from the extension's own `node_modules` (its linker's search bases are the compiled output and `<extension>/node_modules`; it does not walk up to a workspace root). With npm's default hoisting, `datashader-js` lands in the root `node_modules` and the link fails, so the root `.npmrc` sets `install-strategy=linked`, which gives each workspace its own `node_modules` with symlinks into `node_modules/.store`.
- `bokeh build` runs `npm install` in the extension directory whenever it finds no `package-lock.json` there, which is always the case for a workspace member. With the root lock in place this is a quick no-op.
- `bokeh build` names its output after the directory (`dist/extension.js`); `hatch_build.py` copies it to `src/datashader_bokeh/dist/datashader_bokeh{,.min}.js`, drops the source-map reference, and writes `build-info.json` with a hash of the inputs.
- Bokeh's discovery (`bokeh/embed/bundle.py`, 3.10): for a model whose `__view_module__` starts with `datashader_bokeh`, it imports the top-level module, requires `bokeh.ext.json` next to its `__init__.py`, and then, without a `package.json` there, uses `dist/datashader_bokeh.min.js` (or `.js` when resources are not minified). With a `package.json` it would build an unpkg URL for CDN mode, which would 404 since the extension is not on npm; without one, CDN mode inlines the extension. `bokeh serve` serves the directory at `/static/extensions/datashader_bokeh/`.
- Bundle: `datashader_bokeh.min.js` 74.5 kB (27.1 kB gzip -9), `datashader_bokeh.js` 159.3 kB (44.4 kB gzipped). Most of it is datashader-js (its own minified bundle is 64.1 kB, 24.0 kB gzipped); BokehJS is not included.
- The renderer used to look up `window.DATASHADER_BACKEND`; that is now the `backend` property, and the browser reports the backend it used in the read-only `active_backend` (formerly `backend`).
