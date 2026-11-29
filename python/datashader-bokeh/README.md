# datashader-bokeh

A minimal Bokeh renderer that aggregates and shades points in the browser with [datashader.js](../datashader-js) (WebGPU, with a CPU fallback). `DatashaderRenderer` is a custom `bokeh.models.Renderer` that lives in a normal `figure`, so axes, grids, tools and range updates are Bokeh's own.

## What exists

- `python/datashader_bokeh/renderer.py`: the `DatashaderRenderer` model. Properties: `source` (a `ColumnDataSource`), `x`, `y`, `values`, `agg` (count, sum, mean, min, max), `how` (linear, log, cbrt, eq_hist), `cmap`, `background`, `module_url`, and `backend` (informational, set by the browser). `level` is `image`.
- `python/datashader_bokeh/datashader_renderer.ts`: the BokehJS view, compiled at runtime by Bokeh using the Node in the pixi env.
- `datashader.js`, `datashader_gpu_shade.js`, `datashader_gpu_spread.js`, `cmaps.js`: unmodified copies from datashader-js, loaded by dynamic `import()` from `/datashader.js` (override with `window.DATASHADER_JS_URL`; force a backend with `window.DATASHADER_BACKEND = 'cpu'`).
- `demo.py`: a figure with a 1e6-point gaussian-blob source, pan, wheel zoom, box zoom, reset and save. Writes `demo.html`.
- `tests/`: Playwright and pytest suite. `manual_tests/`: benchmarks and screenshot scripts. `PROGRESS.md`: the step log. `to.sh SECS cmd...`: hard-timeout wrapper (macOS has no `timeout`).

How it works: data travels in a regular `ColumnDataSource`, so Bokeh binary-serializes the columns as for any glyph. The view uploads them once (`upload()`) and listens to `source.change`, `source.streaming` and `source.patching`; only those signals trigger a re-upload. A change to `how`, `cmap` or `background` only re-shades. Each `_paint` reads the frame bbox and x/y ranges, and if the range, frame size or style changed it starts an async render: `Canvas.points(..., {keepOnGpu})`, `shadeToCanvas` onto an offscreen WebGPU canvas, then `createImageBitmap`. Until the frame lands, `_paint` draws the previous bitmap stretched to the current range, so panning never flashes blank. Renders are coalesced: while one is in flight, further paints do nothing, and when it finishes it requests a repaint that starts a render for the latest range. `has_finished()` stays false while a render is in flight, so document idle and PNG export wait for it. The aggregate is computed at frame size times pixel ratio and blitted with an identity transform in whole device pixels. `bounds()` returns the CDS min/max so `DataRange1d` autoranges.

## Build, run, test

```
pixi run python demo.py                 # writes demo.html
python -m http.server 8765              # in this directory, then open http://localhost:8765/demo.html
pixi run pytest tests -v                # about 40 s, launches one headless Chromium
pixi run lint
```

## Bokeh server example

```
pixi run bokeh serve server_app --port 5078 --websocket-max-message-size 1073741824
# open http://localhost:5078/server_app
```

`server_app/main.py` has Select widgets for `agg` (count, sum, mean, min, max; non-count sets `values='v'` before `agg`), `how` and `cmap`, a points slider (0.1 to 5 million, regenerates the CDS in one assignment so x, y and v upload together), and a status Div fed by the renderer's `backend` property (set by the browser to `webgpu` or `cpu`). `server_app/static/` holds symlinks to the four datashader.js modules, so Bokeh serves them at `/server_app/static/datashader.js`; the app passes that as `module_url`. `module_url` resolution order: the property, `window.DATASHADER_JS_URL`, then `/datashader.js` (what `demo.html` uses). The websocket limit is raised because 5e6 points times three float32 columns exceeds Tornado's default message size. `manual_tests/server_app_check.py` drives a running server with Playwright (widgets, points, wheel zoom, console errors); `tests/test_server_app.py` checks the page and static routes.

WebGPU needs a secure context, so serve over `http://localhost`; `file://` falls back to the CPU backend. Headless Chromium needs `--enable-unsafe-webgpu --use-angle=metal --enable-features=Vulkan` (see `tests/conftest.py`). `demo.html` inlines BokehJS and the 8 MB of data; datashader.js is fetched from the server root.

## Packaging route

Option 1, runtime TypeScript compilation via `__implementation__`. It worked on the first try with the pixi Node, the file carries `// @ts-nocheck` and loose types, and no build step is needed. Two quirks: Bokeh's module wrapper rewrites `import()` into a `require`, so the dynamic import goes through `new Function("u", "return import(u)")`; and a view method named `render` collides with `DOMView.render`, so the async method is `ds_render`. `bokeh build` was not tried. The cost of this route is that datashader.js is not bundled, so a standalone HTML needs the modules served next to it.

## Compositing findings

Apple Metal, headless Chromium, count aggregate, eq_hist, viridis, median of 8 runs after warm-up (`manual_tests/bench.py`). Times are aggregate plus shade plus composite, in ms. Every GPU path produced identical pixel checksums.

| path | 1e6, 800x600 | 1e6, 1600x1000 | 5e6, 800x600 | 5e6, 1600x1000 |
|---|---|---|---|---|
| aggregate only (resident points) | 1.2 | 1.4 | 2.8 | 3.3 |
| `shadeToCanvas` alone (awaits workDone) | 4.7 | 4.3 | 6.1 | 5.7 |
| 1. `drawImage(webgpuCanvas)` after the await | 4.7 | 4.2 | 6.5 | 6.2 |
| 2. `createImageBitmap(webgpuCanvas)` then draw | 4.8 | 4.6 | 6.4 | 6.2 |
| 3. `shadeGpuToImageData` readback, putImageData, draw | 5.9 | 9.1 | 7.5 | 9.2 |
| CPU shade after aggregate readback (reference) | 13.9 | 37.1 | 15.4 | 43.0 |

I did not test drawing synchronously right after `queue.submit` before the await: `shadeToCanvas` awaits `workDone` internally and the paths that await cost the same as shading alone, so there was nothing to gain. Path 2 is the default: the snapshot costs about 0.1 ms over path 1, is stable once the next frame overwrites the WebGPU canvas, and can be redrawn stretched while a new frame is in flight, which path 1 cannot. Path 3 is the slowest GPU option at large sizes, and is the one to use if `createImageBitmap` on a WebGPU canvas misbehaves in another browser.

Measured inside Bokeh (`manual_tests/frametime.py`, range change to new frame landed): pipeline median 3.6, 5.2, 5.4 and 7.1 ms for the four cases above. Range change to painted pixels is 17 to 33 ms, which is one or two animation frames.

## Does it match datashader

Yes, with caveats. The frame region read back from Bokeh's canvas is compared with `datashader.Canvas.points` plus `tf.shade(cmap=<matplotlib viridis, 256 stops>, how='eq_hist')` for the same data, ranges and pixel size. Rows and columns within one pixel of a Bokeh grid line are excluded because Bokeh paints grid over the image.

| case | within 8/255 | mean abs error |
|---|---|---|
| initial, 800x600 figure, dpr 1 | 99.86% | 0.47 |
| after programmatic range change | 99.85% | 0.53 |
| after real wheel zoom and drag | 99.85% | 0.46 |
| dpr 2 (1486x1146 px frame) | 99.86% | 0.42 |

Without the grid exclusion the agreement is about 97.7%, all of it grid lines. The aggregate alone agrees cell for cell with datashader on 99.98% of cells (max difference 1, from float32 coordinates at pixel edges), on both backends. The shaded image from `shadeGpuToImageData` equals datashader to within 2 levels on 99.99% of pixels and within 49 at worst. The reference uses matplotlib's viridis because `cmaps.js` was generated from it; datashader's own `viridis` list differs visibly.

## Surprises

- Bokeh's 2D context carries a 0.5 px translation (and the pixel-ratio scale). A 1:1 `drawImage` through it was resampled, which looked like a 1 px blur and dropped the match to 81%. Drawing with `setTransform(1,0,0,1,0,0)` in whole device pixels fixed it.
- The image viewer used during development showed a stale file once after a failed run; copying to a new name avoided it.
- `window.__ds()` and `view.stats` (uploads, aggregations, shades, frames, last_ms) are the hooks the tests use.

## Tests

`tests/test_renderer.py`: initial render matches datashader; programmatic range change re-aggregates and matches; cmap change re-shades with `uploads` unchanged; replacing the source data re-uploads; real wheel zoom and drag; `has_finished()` and PNG export after a range change; dpr 2. Console and page errors fail the tests.

## Known gaps

Hover and inspection, selection, legends and colorbars, categorical aggregation (`count_cat` exists in datashader.js, not wired), spread and dynspread, device-loss recovery, incremental streaming upload (streaming and patching re-upload everything), Pyodide, and a bundled `bokeh build` extension. `log_bounds()` returns the linear bounds. Float64 columns are uploaded as float64 and converted by datashader.js; integer columns are copied to Float64Array each upload. The result bitmap is held at the last rendered size, so a very large resize shows one stretched frame first. `agg='sum'`/`'mean'` and `values` are wired but untested here.

## Recommended next steps

1. Wire `count_cat` with a `CategoricalColorMapper`-like property, and add spread/dynspread as renderer properties.
2. Hit testing: use the CPU copy of the source with a spatial index, or ask the GPU for the nearest point under the cursor.
3. Device-loss recovery with `onDeviceLost` (re-upload and re-render).
4. Build a prebuilt extension with `bokeh build` that bundles datashader.js, so `file_html` output is self-contained.
5. Move per-frame aggregation off the main paint path when ranges change faster than frames (already coalesced; measure with live pan on a slower GPU).
6. A `source.streaming`-aware append upload instead of a full re-upload.
