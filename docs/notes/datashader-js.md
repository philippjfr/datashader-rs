# datashader-js: experiment notes

These are the notes from the datashader-js experiment: datashader's 2D point aggregation and shading in the browser, with a WebGPU compute backend and a plain typed-array CPU fallback, hosted in a Panel `JSComponent`. They record semantics, precision, timings and design decisions; the user-facing documentation is `js/datashader-js/README.md`. Timings and test counts are from the experiment and were not re-measured after the move into this repository.

## Files

- `js/datashader-js/src/`: `datashader.js` (aggregation, CPU shading, spread, backend registry), `gpu_shade.js`, `gpu_spread.js` and `cmaps.js`, ES modules with no build step. `Canvas({width, height, xRange, yRange, backend}).points(x, y, {agg, values})` returns an `Aggregate` (`data` is a `Uint32Array` for count, otherwise a `Float32Array` with NaN in empty cells; also `backend`, `timings`, `dropped`). `upload(x, y, values, {backend})` creates resident point buffers once; passing the result to `Canvas.points` only re-dispatches, which is the zoom and pan path. `shade(agg, {cmap, how, span, background})` returns an `ImageData` (CPU), `normalize(agg, how, span)` exposes the pre-colormap values, `gpuInfo()` reports the adapter. GPU shading is described below. `npm run build` adds the esbuild bundles in `dist/` and the generated `.d.ts` files in `types/`.
- `examples/panel/datashader_panel.py`, `datashader_panel.js`: `DatashaderPoints`, a `JSComponent`. The component imports the built `datashader-wasm.min.mjs` bundle from a blob URL, so no static route or import map entry is needed. Points travel as typed arrays (float64 coordinates, float32 values) through Bokeh's binary serialization, not JSON.
- `examples/panel/app.py`: demo with `panel-material-ui` selects and sliders. The Points slider is a discrete, roughly logarithmic slider from 1e4 to 2e7 (default 1e6). Mouse wheel zooms about the cursor, drag pans, double click resets. Ranges sync back to `x_range` and `y_range` after a 200 ms debounce. `status`, `used_backend` and `timings` are params filled from the browser.
- `js/datashader-js/tests/` (library against datashader, plus the bundle tests), `examples/panel/tests/` (component, app and device-loss recovery), `benchmarks/browser/`, and `manual_tests/{js,panel}/`.

## Run

From the repository root, in the `js` pixi environment. The `panel` environment adds the Panel example and the manual scripts' extras (psutil, colorcet, matplotlib):

```
pixi install -e panel
pixi run -e js playwright install chromium
pixi run -e js npm-install      # npm ci at the repository root
pixi run -e js build-npm        # datashader-wasm pkg/, then datashader-js types/ and dist/
pixi run -e js test-js          # library suite against src/, including the bundle tests
pixi run -e js test-js-node     # Node tests of the CPU and WASM backends
pixi run -e js typecheck-js
pixi run -e panel test-panel    # examples/panel suite (slow Pyodide tests deselected; -m slow after build-pyodide)
pixi run -e panel app           # panel serve examples/panel/app.py --port 5077
pixi run -e js lint-js
pixi run -e panel lint-panel
pixi run -e panel python benchmarks/browser/bench.py            # browser timings
pixi run -e panel python benchmarks/browser/bench_gpu_shade.py  # per-frame GPU vs CPU shade, up to 2e7 points
pixi run -e panel gen-cmaps                                     # regenerate src/cmaps.js
pixi run -e panel python benchmarks/browser/bench_cat.py        # categorical frame times, up to 2e7 points
pixi run -e panel python benchmarks/browser/bench_spread.py     # spread and dynspread cost, up to 5e6 points
pixi run -e panel python manual_tests/js/edge_rate.py           # pixel-edge mismatch rate vs datashader
```

The screenshot, comparison and stress scripts that drive the Panel app (`screenshot*.py`, `compare_cat*.py`, `stress_app.py`, `slider_check.py`, `cycle_controls.py`, `pyodide_check.py`) live in `manual_tests/panel/`, `bench_2e7.py` in `benchmarks/browser/`, and `build_pyodide.py` in `examples/panel/`.

WebGPU in headless Chromium on macOS needs `--enable-unsafe-webgpu --use-angle=metal --enable-features=Vulkan`; without `--use-angle=metal` Chromium exposes a SwiftShader software adapter instead of the GPU. `navigator.gpu` also requires a secure context, so use `localhost`. In a normal Chrome window none of this is needed.

## Semantics and precision

The pixel mapping follows `Point._build_extend`: `scale = n / (hi - lo)`, floor, bounds inclusive, the upper bound folded into the last pixel, NaN and out-of-range points skipped. Row 0 of an aggregate is `y_min`; `shade` draws it at the bottom.

Coordinates are stored as float32 offsets from the float64 data minimum, and the view bounds are subtracted from that origin in float64 before conversion, so views far from zero work (tested at origin 1e6 against datashader). A point whose float64 position is within float32 rounding of a pixel edge can still land one pixel away. WebGPU also uploads the float32 residual of each offset (8 bytes per point, skipped when every offset is exact) and reads it, with the view bounds split the same way, when the float32 spacing at the view's offset exceeds 1/4096 of a bin; a 1-unit window 5e5 from the data minimum at 800 bins then fills all 800 bins instead of 33 (`tests/test_gpu_precision.py`). The CPU and WASM backends keep the float32 offsets alone, so they still collapse at such zooms. Measured on 1e6 uniform points at 600x600: 82 count units differ from `ds.Canvas.points`, a rate of 8e-5, identical for the CPU and WebGPU backends.

WebGPU reductions:

- count: `atomicAdd` on a u32 per cell. With `values` it counts non-NaN values like `ds.count('col')`.
- min and max: float to order-preserving u32 key with `atomicMin` and `atomicMax`. Exact relative to the float32 inputs.
- sum and mean: 96-bit fixed point from three u32 atomics per cell plus a u32 count and a flags word, the same kernel as datashader-wgpu (`sum_fixed` in `crates/datashader-wgsl/src/aggregate.wgsl`). Each value is quantized to `round(v * 2^k)` as an i64, with `k` chosen from the largest finite `|value|` ever uploaded or written so `max|v| * 2^k` is in [2^61, 2^62). The i64 is added as two u32 words with carries into the next word and the sign extension into the third; integer addition commutes, so the sum is exact for the quantized values, independent of order, and no update is ever lost under contention (the earlier float32 compare-and-swap loop dropped 998k of 1e6 updates when every point fell in one cell on NVIDIA). Precision: values down to `max|v| * 2^-38` keep all 24 bits, so one outlier no longer coarsens every other cell (1000 x 0.3 next to one 1e9 summed to 500 with the earlier 64-bit accumulator, which quantized to `max|v| / 2^31`, and sums to 300 now). +inf and -inf set per-cell flags and give +inf, -inf, or NaN when both occur in one cell, like `np.nansum`. Mean divides by the count. `Aggregate.dropped` stays 0.

NaN tests in WGSL are bit tests (`(bits & 0x7fffffff) > 0x7f800000`), for values and coordinates: NVIDIA's Vulkan compiler folds `v != v` to false, which let NaN values into sums, min and max.

Safety: every WGSL index is bounds-checked against `arrayLength`, the aggregation kernels have no loops, points are dispatched in chunks of 4M per submission with an await between chunks, and `upload` and the canvas size throw a clear error when a buffer would exceed `maxStorageBufferBindingSize` or `maxBufferSize`.

`shade` mirrors datashader's `_interpolate`: subtract the minimum of non-empty cells, then linear, `log1p`, cbrt, or `eq_hist`. `eq_hist` uses an exact bincount for integer aggregates spanning fewer than 65536 values and otherwise a 65536-bin histogram CDF with empty bins removed. Empty cells (0 for count, NaN for floats) are transparent unless `background` is set. Colormaps are piecewise-linear stops; the named ones are datashader's and colorcet's lists at their native lengths (see `js/datashader-js/scripts/gen_cmaps.py`), so they interpolate the same stops as `tf.shade`, which truncates where datashader-js rounds.

## Tests

`tests/test_datashader_js.py` runs `datashader.js` in a plain page and compares with `datashader.Canvas.points` for all five reductions on both backends (NaNs in x, y and values, points on both range bounds, points outside the range, empty input, data at origin 1e6, resident re-aggregation over three views and canvas sizes), WebGPU against CPU, and `shade` against `datashader.transfer_functions.shade` using a black-to-white colormap so the red channel is the normalized value. Tolerances: count within 6 units of edge moves per 2e4 points; sum and mean `rtol=1e-5`; shade within 1.5 levels of 255 (2 levels for float eq_hist). `tests/test_gpu_shade.py` compares GPU shading with CPU shading and datashader (four `how` options, count and float, span, background, all-empty and constant aggregates) and checks the no-readback and no-leak properties. `tests/test_categorical.py` compares `count_cat` with `ds.by` on both backends (including absent categories, missing codes, the memory-limit error and ncat validation), and categorical shading on GPU and CPU with `tf.shade` for all four `how` options, ncat 1, 2, 4 and 8, span, alpha, baseline and background. `tests/test_spread.py` compares image and aggregate spread and dynspread (GPU, CPU, datashader) and checks the no-readback and no-leak properties. `tests/test_device_loss.py` forces a device loss while idle, during an in-flight render, during a pan and zoom loop, during dynspread and with categorical data resident, checks that the picture comes back identical with a status note and no unhandled error, that more than three losses fall back to CPU, and that a readback issued as the device is destroyed raises `DeviceLostError` only. `tests/test_panel_component.py` serves the component and checks the canvas renders and is non-blank, wheel zoom and drag sync ranges to Python, Python-side param changes re-render without re-uploading, and backend switching.

Result on this machine: 207 passed, plus 2 slow Pyodide tests. WebGPU worked headless, so no WebGPU test was skipped; they skip cleanly when no adapter exists.

## Measured timings

Headless Chromium on an Apple M5 Pro through ANGLE Metal (adapter vendor apple, architecture metal-3, maxStorageBufferBindingSize 4 GiB), 600x600 canvas, gaussian data, median of 7 re-aggregations over slightly different views after one warm-up. `aggregate` includes dispatch and readback on WebGPU and the typed-array loop on CPU. `shade` is the CPU eq_hist shader in JS. `upload` is the one-time resident upload (float64 to float32 offset conversion plus buffer creation). `one-shot` is `Canvas.points(x, y)` with typed arrays, which uploads each call. Times in ms.

| points | agg | backend | upload | first call | resident aggregate | shade | one-shot |
|---|---|---|---:|---:|---:|---:|---:|
| 1e6 | count | cpu | 4.1 | 5.1 | 4.6 | 5.0 | 7.2 |
| 1e6 | count | webgpu | 4.1 | 6.7 | 1.7 | 4.8 | 9.2 |
| 1e6 | mean | cpu | 4.0 | 9.7 | 6.5 | 15.2 | 8.9 |
| 1e6 | mean | webgpu | 4.9 | 6.9 | 3.2 | 13.9 | 8.5 |
| 5e6 | count | cpu | 13.7 | 15.0 | 14.4 | 5.4 | 26.4 |
| 5e6 | count | webgpu | 17.4 | 9.8 | 3.1 | 5.2 | 22.0 |
| 5e6 | mean | cpu | 17.0 | 25.7 | 24.2 | 17.8 | 39.3 |
| 5e6 | mean | webgpu | 20.6 | 14.1 | 6.5 | 16.8 | 30.3 |

The WebGPU resident aggregate is 2 to 4 times faster than the CPU loop, and at these sizes shading on the CPU costs as much as or more than aggregating. The first WebGPU call includes pipeline compilation. Through the Panel app the first render at 1e6 points reports upload of 25 to 60 ms (including the buffer copy from Panel's binary message). These are single-machine numbers from a headless browser with a short warm-up; treat them as order of magnitude. The CPU backend here is faster than a naive JIT-cold loop would suggest because the loop is monomorphic and V8 has warmed it.

## GPU shading

`points(..., {keepOnGpu: true})` (WebGPU only) returns an `Aggregate` whose values stay in a device buffer (`agg.gpu.buffer`, u32 for count, f32 with NaN for empty otherwise, flat row-major so a trailing category axis can be added later). `await agg.read()` fills `agg.data` on demand; `agg.destroy()` frees the buffer. Without `keepOnGpu` the aggregate is read back and released inside `points()`, so the old API is unchanged.

- `shadeToCanvas(agg, canvas, {cmap, how, span, background})` shades a GPU-resident aggregate straight onto a canvas with a `webgpu` context and resolves when the GPU is done, returning `{shade_ms, gpu_ms}` (`gpu_ms` from timestamp queries when the device has `timestamp-query`).
- `shadeGpuToImageData(agg, opts)` runs the same shaders into an offscreen texture and reads the RGBA back (tests, export). `shade()` stays as the CPU path.
- `gpuStats()` returns debug counters (`liveBuffers`, `buffersCreated`, `mapCalls`).

Pipeline, one command buffer per frame: a workgroup min/max reduction over unmasked cells (order-preserving u32 keys, one atomic per workgroup), an optional 65536-bin histogram (eq_hist), a single-workgroup scan that compacts non-empty bins into a CDF table and bin centers, and a per-pixel shade pass that transforms (linear, log1p, cbrt, or CDF lookup by binary search and interpolation like `np.interp`), normalizes by the span and looks up a 256-entry colormap LUT with interpolation. It writes the swapchain texture as a storage texture (`bgra8unorm` when the device has `bgra8unorm-storage`, else `rgba8unorm`), so no render pass is needed. Masking follows datashader: 0 for count and NaN for float aggregates are transparent (or `background`); the offset is the minimum of unmasked cells or `span[0]`; a single level maps to the last colormap entry, as `np.interp` does on a flat span; `span` with `eq_hist` raises, as in datashader. Integer aggregates spanning fewer than 65536 values use exact one-value bins like `_eq_hist_integer`; float aggregates use numpy.histogram style bins over `[min, max]`. Loops are bounded and every index is checked.

Colormaps are now exact: `fire` from colorcet and `viridis`, `blues`, `inferno`, `magma` from matplotlib, 256 entries each, generated by `js/datashader-js/scripts/gen_cmaps.py` into `cmaps.js` and shared by the CPU and GPU paths.

In the component, the WebGPU backend uses the GPU path in a second `<canvas>` (a canvas keeps the first context type it is given, so the CPU path keeps its own 2d canvas and only the active one is shown). Rapid view changes are coalesced: a render in flight remembers only the latest view and draws it when done. The status line shows aggregate and shade wall time, plus GPU time in parentheses when timestamp queries exist.

Readback in the interactive path: none of the aggregate, and none of the eq_hist histogram, because the CDF is built on the device. Remaining mappings: count, min and max frames map nothing except the 16-byte timestamp buffer when `timestamp-query` is available; sum and mean map nothing either. Tests assert zero aggregate mapping for count, mean and min, and that the live buffer count is unchanged after repeated frames, including during real wheel zooming in the component.

Agreement with datashader (red channel with a black-to-white colormap, measured): linear, log and cbrt within 1 level of 255 for count and float; eq_hist on count within 1 level (exact bins); eq_hist on float aggregates within 3 levels at the 99.9th percentile (the GPU builds bins in float32, so a value near a bin edge can land in the neighbouring bin); `span` within 2 levels; all-empty aggregates fully transparent and constant aggregates match datashader. On 2e7 points the GPU-shaded canvas matched the CPU-shaded canvas with a maximum pixel difference of 0 (count, eq_hist, fire) and 1 (mean, log, viridis) out of 255, and no pixel differing by more than 2.

Per-frame cost (aggregate + shade + present, ending with `await queue.onSubmittedWorkDone()`), headless Chromium on Apple M5 Pro, gaussian data, median of 15 frames over slightly zooming views, ms. "GPU agg + CPU shade" is the previous path (aggregate read back, `shade()`, `putImageData`); "CPU backend" is the typed-array loop plus CPU shade.

| points | canvas | agg | how | GPU shade frame | of which aggregate | of which shade | GPU agg + CPU shade (old) | CPU backend frame |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 1e6 | 600x600 | count | linear | 1.8 | 0.8 | 1.1 | 7.3 | 9 |
| 1e6 | 600x600 | count | eq_hist | 2.3 | 0.5 | 1.8 | 6.5 | 12 |
| 1e6 | 600x600 | mean | linear | 2.7 | 1.5 | 1.1 | 8.6 | 16 |
| 1e6 | 600x600 | mean | eq_hist | 3.6 | 1.5 | 2.2 | 17.0 | 18 |
| 1e6 | 1600x1000 | count | linear | 3.4 | 0.9 | 2.4 | 27.3 | 28 |
| 1e6 | 1600x1000 | count | eq_hist | 4.1 | 0.7 | 3.3 | 22.6 | 23 |
| 1e6 | 1600x1000 | mean | linear | 2.2 | 1.2 | 1.0 | 30.1 | 37 |
| 1e6 | 1600x1000 | mean | eq_hist | 4.5 | 1.7 | 2.9 | 50.9 | 51 |
| 5e6 | 600x600 | count | linear | 3.2 | 2.1 | 1.2 | 8.9 | 28 |
| 5e6 | 600x600 | count | eq_hist | 5.0 | 2.0 | 2.9 | 7.0 | 32 |
| 5e6 | 600x600 | mean | linear | 4.6 | 3.9 | 0.9 | 10.6 | 42 |
| 5e6 | 600x600 | mean | eq_hist | 2.7 | 1.7 | 1.0 | 23.4 | 39 |
| 5e6 | 1600x1000 | count | linear | 3.8 | 2.2 | 2.1 | 31.9 | 45 |
| 5e6 | 1600x1000 | count | eq_hist | 3.5 | 1.3 | 2.3 | 25.9 | 40 |
| 5e6 | 1600x1000 | mean | linear | 3.9 | 2.7 | 1.3 | 34.8 | 70 |
| 5e6 | 1600x1000 | mean | eq_hist | 5.5 | 2.8 | 2.4 | 67.8 | 96 |
| 2e7 | 600x600 | count | linear | 5.3 | 3.9 | 1.1 | 11.6 | 107 |
| 2e7 | 600x600 | count | eq_hist | 4.2 | 2.8 | 1.4 | 9.2 | 108 |
| 2e7 | 600x600 | mean | linear | 7.0 | 6.1 | 0.9 | 13.4 | 136 |
| 2e7 | 600x600 | mean | eq_hist | 8.5 | 7.2 | 1.4 | 27.5 | 116 |
| 2e7 | 1600x1000 | count | linear | 7.3 | 4.7 | 2.7 | 38.2 | 97 |
| 2e7 | 1600x1000 | count | eq_hist | 5.6 | 2.9 | 2.6 | 33.2 | 94 |
| 2e7 | 1600x1000 | mean | linear | 9.3 | 7.6 | 1.7 | 42.1 | 184 |
| 2e7 | 1600x1000 | mean | eq_hist | 10.0 | 7.4 | 2.6 | 84.6 | 234 |

GPU shading takes 1 to 3 ms per frame on a 600x600 canvas and is under 3.5 ms at 1600x1000, down from 6.5 to 85 ms for the previous path (eq_hist and mean on a large canvas cost the most there). At 2e7 points a full frame is 4 to 10 ms, dominated by the aggregation. The frame time includes waiting on `onSubmittedWorkDone`, so it is a conservative figure; the GPU-side shade time from timestamp queries is 0.2 to 2.2 ms.

## Categorical aggregation (count_cat)

`points(x, y, {agg: 'count_cat', categories, ncat})` counts points per category, like `ds.by('cat', ds.count())`. `categories` is a Uint8Array, Int32Array or similar of codes in `[0, ncat)`, `ncat` is between 1 and 256. The result is an `Aggregate` with `ncat > 0` and shape (height, width, ncat). `upload(x, y, values, {categories, ncat})` uploads the codes once with the points (widened to u32 on the GPU, 80 MB at 2e7 points), so view changes only re-dispatch. The result stays on the GPU with `keepOnGpu: true`, exactly as for 2D aggregates, and `await agg.read()` returns a Uint32Array.

Buffer layout: cell-major, index `(row * width + col) * ncat + cat`. The shade pass reads all categories of one pixel together, so contiguous categories mean one cache line per pixel, and the atomic adds of points landing in the same cell hit adjacent words instead of words a whole canvas apart. A category-major layout would make the per-pixel reads strided.

Memory guard: `ncat * width * height * 4` bytes must be at most `Canvas({memoryLimit})` (default 512 MB) and below the device buffer limits; otherwise `points` throws before allocating, naming the shape, size and limit. 600x600 with 32 categories is 46 MB, 1600x1000 with 32 is 205 MB. All per-cell loops are bounded by `min(ncat, 256)` and every index is checked.

Missing categories: out-of-range or negative codes (what a NaN category becomes after conversion to integer codes) are skipped on both backends. Datashader's categorical reduction instead wraps negative codes into the last category through negative indexing. This implementation deliberately does not reproduce that quirk, so aggregates differ from datashader only for data that contains negative codes.

Shading takes a 3D aggregate in `shade`, `shadeToCanvas` and `shadeGpuToImageData` with `colorKey` (array of `#rrggbb` strings or RGB triples; or an object keyed by `categoryNames`; default `SETS1TO3`, datashader's palette, repeated past 22 categories), `how`, `alpha` (default 255), `minAlpha` (40), `span`, `colorBaseline` and `background`. It reproduces `_colorize`: the colour of a pixel is `sum(count_k * colour_k) / sum(count_k)` truncated to uint8 (counts reduced by the baseline, which is the minimum over every cell and category, so zero for sparse data), pixels whose weights vanish use the mean colour of all categories, and alpha comes from the per-pixel total passed through `how` (including eq_hist on the totals), normalized and mapped to `[minAlpha, alpha]`. On the GPU a totals pass sums each cell's categories into a u32 buffer, the existing min/max/histogram/CDF passes run on that buffer, and a colour-mixing pass reads the 3D buffer. Nothing is read back. Unlike datashader, an explicit `colorBaseline` clips counts below the baseline to zero rather than wrapping modulo 2**32 for unsigned data.

The categorical frame is a `shadeToCanvas` call on the swapchain, which is premultiplied; the colour-mixing pass premultiplies in that case and keeps straight alpha for `shadeGpuToImageData`. (The first version forgot this and brightened translucent pixels; the GPU-versus-CPU pixel comparison below caught it.)

In the component, `agg='count_cat'` uses the `categories` (uint8, or int32 when codes are negative), `category_names` and `color_key` params; `set_data(x, y, categories=..., category_names=...)` fills them. The demo app has a Data select (blobs or four overlapping classes) that switches to `count_cat` and shows a legend of colour swatches under the canvas.

Agreement with datashader (on 30 x 40 aggregates, RGBA levels of 255, GPU and CPU paths both measured): aggregation equals `ds.by` exactly on both backends apart from float32 pixel-edge moves (at most 12 count units on 3e4 points with points deliberately placed on bounds); colour channels within 1 level; alpha within 1 level for linear, log and cbrt and within 2 for eq_hist; empty cells transparent; `span`, `alpha`/`minAlpha`, `colorBaseline` (where counts are at least the baseline) and `background` match within 1 level. On the hand-built random aggregates the GPU path matched `tf.shade` with a maximum error of 0 for all four `how` options. On 2e7 points through the app, the GPU canvas matched the CPU-shaded canvas with a maximum pixel difference of 1 and a mean of 0.0000 (eq_hist and log), with 0 of 360000 pixels differing by more than 2.

Frame time (aggregate + shade + present with `await queue.onSubmittedWorkDone()`), headless Chromium on Apple M5 Pro, median of 12 frames over slightly zooming views, ms. `clustered` is one gaussian blob per category around a ring, `uniform` draws positions and categories independently. CPU is the typed-array backend with CPU shade (CPU rows are omitted at 2e7 points). Rows with ncat 32 at 1600x1000 and 2e7 points were not run (memory). Full results, including the linear and eq_hist variants and every other combination, are in `docs/notes/data/bench_cat_results.json`.

| points | canvas | ncat | layout | GPU aggregate | GPU frame (eq_hist) | GPU frame (linear) | CPU aggregate | CPU frame (eq_hist) |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 1e6 | 600x600 | 3 | clustered | 0.9 | 3.5 | 2.4 | 6.5 | 14.7 |
| 1e6 | 1600x1000 | 3 | clustered | 1.6 | 7.0 | 3.8 | 9.3 | 45.4 |
| 1e6 | 600x600 | 3 | uniform | 0.9 | 3.7 | 2.2 | 4.0 | 16.2 |
| 1e6 | 1600x1000 | 3 | uniform | 1.4 | 5.1 | 4.3 | 11.0 | 61.3 |
| 1e6 | 600x600 | 8 | clustered | 1.2 | 3.9 | 2.4 | 7.2 | 22.7 |
| 1e6 | 1600x1000 | 8 | clustered | 2.6 | 8.3 | 5.2 | 15.1 | 72.2 |
| 1e6 | 600x600 | 8 | uniform | 1.5 | 4.5 | 2.7 | 8.6 | 30.4 |
| 1e6 | 1600x1000 | 8 | uniform | 2.8 | 9.0 | 5.8 | 18.1 | 94.6 |
| 1e6 | 600x600 | 32 | clustered | 2.7 | 5.8 | 4.5 | 14.3 | 59.5 |
| 1e6 | 1600x1000 | 32 | clustered | 8.4 | 11.6 | 11.3 | 25.9 | 182 |
| 1e6 | 600x600 | 32 | uniform | 2.8 | 5.9 | 4.3 | 17.2 | 80.4 |
| 1e6 | 1600x1000 | 32 | uniform | 8.5 | 12.9 | 11.4 | 24.3 | 231 |
| 5e6 | 600x600 | 3 | clustered | 2.6 | 5.4 | 3.8 | 27.8 | 35.9 |
| 5e6 | 1600x1000 | 3 | clustered | 2.4 | 5.9 | 5.6 | 31.1 | 71.7 |
| 5e6 | 600x600 | 3 | uniform | 1.3 | 2.4 | 3.7 | 18.7 | 30.5 |
| 5e6 | 1600x1000 | 3 | uniform | 2.3 | 4.9 | 3.9 | 40.5 | 96.8 |
| 5e6 | 600x600 | 8 | clustered | 2.8 | 5.6 | 4.0 | 27.7 | 46.1 |
| 5e6 | 1600x1000 | 8 | clustered | 3.6 | 6.8 | 7.2 | 49.9 | 121 |
| 5e6 | 600x600 | 8 | uniform | 3.0 | 5.6 | 3.6 | 30.4 | 51.2 |
| 5e6 | 1600x1000 | 8 | uniform | 5.0 | 9.7 | 8.1 | 71.0 | 165 |
| 5e6 | 600x600 | 32 | clustered | 3.8 | 6.5 | 4.4 | 50.5 | 102 |
| 5e6 | 1600x1000 | 32 | clustered | 11.2 | 15.3 | 15.2 | 90.8 | 287 |
| 5e6 | 600x600 | 32 | uniform | 4.8 | 7.4 | 6.2 | 68.9 | 130 |
| 5e6 | 1600x1000 | 32 | uniform | 11.8 | 15.3 | 16.3 | 92.8 | 381 |
| 2e7 | 600x600 | 3 | clustered | 5.7 | 7.8 | 6.7 |  |  |
| 2e7 | 1600x1000 | 3 | clustered | 6.2 | 10.8 | 8.0 |  |  |
| 2e7 | 600x600 | 3 | uniform | 4.3 | 5.8 | 8.3 |  |  |
| 2e7 | 1600x1000 | 3 | uniform | 5.9 | 7.9 | 7.3 |  |  |
| 2e7 | 600x600 | 8 | clustered | 4.5 | 6.1 | 8.9 |  |  |
| 2e7 | 1600x1000 | 8 | clustered | 7.2 | 9.6 | 8.8 |  |  |
| 2e7 | 600x600 | 8 | uniform | 7.1 | 9.4 | 9.0 |  |  |
| 2e7 | 1600x1000 | 8 | uniform | 13.2 | 15.5 | 14.9 |  |  |
| 2e7 | 600x600 | 32 | clustered | 6.4 | 7.8 | 7.8 |  |  |
| 2e7 | 600x600 | 32 | uniform | 12.4 | 14.1 | 13.9 |  |  |

Contention: clustered data with many categories did not show an atomics problem. With 32 categories at 2e7 points on 600x600, clustered was 6.7 ms against 12.8 ms for uniform, because clustered points concentrate in fewer cells that stay in cache while uniform points spread the 46 MB buffer across cache lines. Spreading the same points over 32 counters per cell divides the contention per word by the number of categories, so no workgroup-local histogram was added. Cost grows with canvas size times ncat mainly through the totals and shade passes (about 3 ms of a 12 ms frame at 1600x1000 with 32 categories and 1e6 points).

## Spread and dynspread

`spread` and `dynspread` follow `datashader.transfer_functions` and run in image space (on the shaded RGBA) or aggregate space.

- Image space, GPU: `shadeToCanvas(agg, canvas, {..., spread})` and `shadeGpuToImageData(agg, {..., spread})` take `spread: {mode: 'spread', px, shape, how}` or `{mode: 'dynspread', threshold, maxPx, shape, how}`. `shape` is `circle` or `square`, `how` is `over` (default), `add`, `saturate` or `source`. `px` and `maxPx` are capped at 16.
- Image space, CPU: `shade(agg, {..., spread})` and `shadeWithInfo(agg, opts)` (returns `{image, px}`), plus `spreadImage(rgba, w, h, {px, shape, how})` and `dynspreadImage(...)` on packed RGBA `Uint32Array`s.
- Aggregate space: `spreadAggregate(data, w, h, {px, shape, how, ncat})` and `dynspreadAggregate(...)` on count or float aggregates (`how`: `add` default, `max`, `min`, `source`; empty cells are 0 for integers and NaN for floats; a categorical aggregate is spread per layer, and its dynspread density counts cells with any non-empty layer). This is CPU only. Spreading counts changes the histogram, so it must happen before shading; the app uses image space, as in datashader's usual `dynspread(shade(agg))`.
- Component params: `spread` (`none`, `spread`, `dynspread`), `spread_px`, `spread_shape`, `spread_how`, `dynspread_threshold`, `dynspread_max_px`; the read-only `spread_px_used` and the status line report the radius dynspread chose. The demo app has a Spread section whose controls show only for the active mode.

Pipeline order, as in datashader: shade, then spread, then `set_background`, then present. The GPU shade passes now write packed straight-alpha RGBA (r | g << 8 | b << 16 | a << 24) to a storage buffer; the spread passes read and write such buffers; a final present pass composites over the background, premultiplies for the swapchain when there is no background, and writes the target texture. The aggregate and the image never leave the device.

Semantics:

- The GPU spread is a gather. Datashader scatters each non-transparent source pixel, in row-major order, onto its stencil in a zero-initialised buffer, so the order-dependent operators (`over`, `saturate`, `source`) depend on source order. Each output pixel here composites the sources inside its stencil in the same row-major source order, which I verified reproduces the scatter result exactly for all four operators, both shapes and px 1 and 2 before writing the shader. The stencil is datashader's: square is all true, circle is `sqrt(dx^2 + dy^2) <= px + 0.5`.
- Compositing arithmetic follows `composite.py`: channels in [0, 1], truncated like `combine_scaled`. The CPU path uses float64 and is exact. The GPU uses float32, which is exact in the tests for opaque images and can differ by one level in rare ties for translucent categorical pixels.
- dynspread image density uses radius `2 * px` (datashader passes `px * 2` to `_rgb_density`), counts a pixel as non-empty when its alpha is non-zero, and a pixel has a neighbour when a second non-empty pixel lies in the `(4 px + 1)^2` window. The search takes the first `px` in `1..max_px` whose density exceeds the threshold and uses `px - 1`; an empty image has density infinity and spreads by 0.
- dynspread on the GPU: a density pass runs one thread per non-empty pixel and, for every candidate px up to `max_px`, atomically adds to two counters (non-empty, has a neighbour); a one-thread selection pass reproduces the loop above and writes the chosen px into a storage buffer; the spread pass reads px from that buffer. No image readback and no CPU decision. The status line shows the chosen px, which costs one 4-byte mapping per dynspread frame (the only readback dynspread adds, and it can be dropped by not reading `spread_px_used`; the frame itself does not wait on it).

Agreement with datashader (tests in `tests/test_spread.py`, GPU and CPU against `tf.spread` and `tf.dynspread` on the same shaded image):

- Image spread, px 1, 2, 3, circle and square, `over`, `add`, `saturate`, `source`, count aggregates: CPU exact; GPU within 1 level (the 1 comes from the GPU colormap interpolation differing from the CPU render by one level in rare ties, independent of spread; the spread step itself matched exactly in the direct checks).
- Categorical translucent pixels: CPU exact, GPU within 1 level.
- Aggregate spread: exact for count and float (NaN) arrays with `add`, `max`, `min`, `source`, and per category layer.
- dynspread: identical output and identical chosen px on very sparse, sparse, medium, dense, single point, empty and full images, thresholds 0, 0.5 and 1, max_px 1 and 3.
- Edges: points on every border, px larger than the image (16 on a 9x11 image), px 0, bad arguments raise datashader's errors, and the background is applied after spread.
- Through the app, GPU canvas versus datashader plus `set_background`: 400 points with dynspread (px 3) exact (max 0), 2e4 points with spread px 2 circle and square and with dynspread max 1 level, categorical spread max 77 to 90 with a mean of 0.09 to 0.21, 1e6 blobs max 97 with mean 0.06. The larger maxima come from the roughly 56 cells per 1e6 points whose aggregate differs by one count (float32 pixel-edge moves); spreading turns one moved count into a visible change at that pixel and its neighbours, and 99th percentiles stay at 1.

The first version of the spread test also found that two inlined modules declared the same top-level name, which broke the component at load; `tests/test_panel_component.py` now checks for duplicate top-level names in the inlined source.

Per-frame cost (aggregate + shade + spread + present with `await queue.onSubmittedWorkDone()`, count with eq_hist), headless Chromium on Apple M5 Pro, median of 12 frames, ms. The last column is datashader's own `tf.spread`/`tf.dynspread` time on a shaded 1e6-point image of the same canvas size (numba, warmed up).

| points | canvas | variant | GPU frame | CPU frame | datashader tf.spread |
|---:|---|---|---:|---:|---:|
| 1e6 | 600x600 | none | 3.5 | 10 |  |
| 1e6 | 600x600 | spread px1 | 4.3 | 22 | 3.5 |
| 1e6 | 600x600 | spread px2 | 2.0 | 38 | 5.9 |
| 1e6 | 600x600 | spread px3 | 2.1 | 56 | 10.8 |
| 1e6 | 600x600 | spread px5 | 4.6 | 134 | 25.3 |
| 1e6 | 600x600 | dynspread max3 | 3.9 | 10 | 2.2 |
| 1e6 | 1600x1000 | none | 3.8 | 23 |  |
| 1e6 | 1600x1000 | spread px1 | 3.4 | 55 | 9.1 |
| 1e6 | 1600x1000 | spread px2 | 4.8 | 100 | 16.6 |
| 1e6 | 1600x1000 | spread px3 | 4.7 | 163 | 27.1 |
| 1e6 | 1600x1000 | spread px5 | 6.7 | 358 | 68.7 |
| 1e6 | 1600x1000 | dynspread max3 | 5.8 | 30 | 6.3 |
| 5e6 | 600x600 | none | 5.1 | 28 |  |
| 5e6 | 600x600 | spread px1 | 2.4 | 42 | 3.5 |
| 5e6 | 600x600 | spread px2 | 4.9 | 67 | 5.9 |
| 5e6 | 600x600 | spread px3 | 4.0 | 98 | 10.8 |
| 5e6 | 600x600 | spread px5 | 3.4 | 204 | 25.3 |
| 5e6 | 600x600 | dynspread max3 | 5.6 | 28 | 2.2 |
| 5e6 | 1600x1000 | none | 6.8 | 46 |  |
| 5e6 | 1600x1000 | spread px1 | 5.9 | 91 | 9.1 |
| 5e6 | 1600x1000 | spread px2 | 6.2 | 154 | 16.6 |
| 5e6 | 1600x1000 | spread px3 | 5.2 | 250 | 27.1 |
| 5e6 | 1600x1000 | spread px5 | 7.4 | 582 | 68.7 |
| 5e6 | 1600x1000 | dynspread max3 | 5.5 | 47 | 6.3 |

On the GPU the added cost of spread is below the frame-to-frame noise of this measurement (frames of 2 to 7 ms with no trend in px); the spread pass is a gather over at most `(2 px + 1)^2` neighbours of a 600x600 or 1600x1000 image. The CPU path grows with px (about 5 to 25 ms at px 1 to 5 on 600x600) and is dominated by the compositing per overlap. The CPU path is a scatter like datashader's, but it is slower than datashader's numba kernel at px 5 (25 ms against 134 ms here at 600x600), because each overlap goes through a general JavaScript compositing function in float64 and the frame also includes aggregation and shading.

## Device loss

WebGPU devices can be lost mid-session: the GPU resets, the driver crashes, the watchdog kills a long submission, the browser reclaims the device, or our own code destroys it. Chromium reports this through `device.lost` (reason `destroyed` or `unknown`), and every pending `mapAsync` or `onSubmittedWorkDone` then rejects, which is where the browser error "Failed to execute 'mapAsync' on 'GPUBuffer': [Device] is lost" came from.

Behaviour:

- One shared device, created lazily. When it is lost the context and its cached pipelines, buffers and resident points are dropped, and the next use requests a new adapter and device. A previous version only cleared the context variable and kept a promise that still resolved to the dead device, so every later call failed.
- Every readback and wait goes through one helper that turns a failure on a lost device into a typed `DeviceLostError` (with `reason`) instead of a raw browser exception, so in-flight work fails in a controlled way and nothing is left as an unhandled rejection. `onDeviceLost(fn)` registers a listener; `device.onuncapturederror` is logged and counted (`gpuStats().uncaptured`).
- The Panel component re-uploads the resident points from the arrays the model still holds (no resend from Python), redraws the current view, and adds `WebGPU device lost (reason: ..., recovered` to the status line. More than three losses within ten seconds switch the component to the CPU backend for the session, with `WebGPU device lost (reason: ...), switched to CPU` in the status line. It never loops.
- The shared device is only destroyed by the test hook; components never destroy it, only their own buffers.
- Test hook: `window.__ds.module.forceDeviceLoss()` destroys the shared device (reason `destroyed`) and resolves after `device.lost` fired. A real loss reports `unknown`; recovery treats both identically. `window.__ds.recovery` holds the loss history.

Reducing the watchdog risk, measured on an Apple M-series GPU: the aggregation runs in 4M-point submissions (sum and mean too, since the fixed-point sum has no retry loop: 5e6 points in one cell take 13 to 25 ms on a TITAN RTX, down from 288 ms). The spread, dynspread density and present passes now run as separate submissions, and spread and density run in row bands sized to a roughly constant amount of work, so a 4096x4096 canvas with px 16 or dynspread `max_px` 16 stays at 60 ms or less per submission (it was a single 380 to 930 ms submission). The single-workgroup CDF scan and the one-thread dynspread selection are bounded and took under a millisecond. The swapchain texture is acquired only for the final present submission, because it expires when the task yields.

What I could and could not reproduce: stress runs through the app (three rounds of every control, 1200x1200 canvases with spread px 10 and dynspread `max_px` 10, all aggregations, categorical, backend switching), 200 repeated frames, 5e6 points in one cell, 4096x4096 canvases with the largest spread, and a 32 category 2000x2000 aggregate produced no device loss and no uncaptured errors, and the live buffer count was stable (4 at start, 16 during use, unchanged over 20 frames of each mode). Creating a second device is not possible from the same adapter, so the multiple-device trigger cannot happen through our code. Only a forced `destroy()` reproduces the reported error, and it reproduced it exactly: the in-flight aggregate rejected with "The Device was lost before mapping was resolved". A GPU reset or sleep on macOS (reason `unknown`) cannot be triggered here, which is why recovery is trigger-independent.

## 20M points

The slider cap is 2e7. Checks and limits:

- Python generates float32 arrays directly in 1M-point chunks, so peak memory is about the three output arrays (240 MB) plus small temporaries. The component shows Panel's loading overlay while points are generated and sent.
- The binary message for 2e7 points (float32 x, y, values) is about 240 MB, far above Tornado's 20 MB default websocket limit, so the `app` task passes `--websocket-max-message-size 1073741824` (1 GiB). Without it the websocket closes on the first large load. Chunked sending would avoid the large limit but was not needed.
- WebGPU buffers are 80 MB per column against a 4 GiB device limit. Dispatches stay at 4M points per submission, so a 2e7 aggregate is five short submissions.
- Memory observed while running the check (free plus inactive 19 GB at start, minimum 17.8 GB during): the Python server process peaked at 1.5 GB RSS. Browser process memory was not captured by the script.

Measured through the app (headless Chromium, Apple M5 Pro, 600x600, eq_hist; resident figures are the median of three re-aggregations over slightly narrower views; times in ms). Load plus first render of 2e7 points took 3.9 s end to end including generation and transfer.

| agg | backend | upload (JS) | first aggregate | resident aggregate | shade |
|---|---|---:|---:|---:|---:|
| count | webgpu | 123 | 181 | 10.1 | 8.8 |
| mean | webgpu | resident | n/a | 18.6 | 23.1 |
| count | cpu | 70 | 108 | 105 | 7.6 |
| mean | cpu | resident | n/a | 142 | 21.6 |

The first WebGPU aggregate includes pipeline compilation. CPU resident aggregation is about 10 times slower than WebGPU at 2e7 points but still interactive. `benchmarks/browser/bench_2e7.py` reproduces the numbers and `manual_tests/panel/slider_check.py` drives the slider through the UI.

## Screenshots

`screenshots/` holds the demo at 1e6 count with eq_hist and fire, 1e6 mean with viridis, a zoomed mean view, the CPU backend zoomed on count, and 5e6 points with inferno. At 2e7 points: `demo_2e7_count_webgpu.png`, `demo_2e7_mean_webgpu.png`, `demo_2e7_mean_cpu.png` and `demo_slider_max.png` (slider moved to its maximum through the UI). GPU shade path at 2e7 points: `gpushade_2e7_count_eq_hist.png` and `gpushade_2e7_mean_log.png` (with `_cpu_canvas` images of the CPU-shaded canvas for comparison). Both show the expected structure, no blank or clipped areas, and the status line with GPU timing.

Categorical, 2e7 points with four overlapping classes: `cat_2e7_eq_hist.png` and `cat_2e7_log.png` (plus `_cpu_canvas` images of the CPU-shaded canvas). Red, green, purple and blue-grey classes show smooth blending where they overlap, sparse edges fade to the minimum alpha over the black background, the legend sits under the canvas with swatches matching the colours, and there is no blank area or overflow. The eq_hist image reveals more of the sparse halo; log is smoother in the dense cores. Checked for layout, overflow and blank canvases: the canvas is centered in the main area at its native 600x600, the sidebar widgets fit with their sliders inside the margin, and the status line shows backend, point count, aggregate and shade times.

Spread screenshots (`spread_*.png`): `spread_sparse_none.png` against `spread_sparse_px2_circle.png` and `spread_sparse_px2_square.png` at 2e4 points show isolated points becoming round or square marks that merge where they touch; `spread_400pts_dynspread.png` (400 points, dynspread chooses px 3, round marks) matches datashader exactly; `spread_cat_px1.png` and `spread_cat_dynspread.png` show the categorical colours spread with the legend unchanged. At 2e4 and 1e6 points dynspread correctly picks px 0 (density already above the threshold), so those frames look unspread. `spread_ref_datashader_crop.png` is a datashader reference crop of the px 2 render. In the first 400-point shot the marks were square because the previous step had left the shape on square; the script now sets the shape explicitly.

## JS CPU backend freeze

Decided in T48 (2026-12-05): the JS CPU loop duplicates datashader-core, which the WASM backend already runs 1.5 to 5x faster in Chromium from 1e6 points on, so it is frozen at the 0.1 feature set and kept only for pages that cannot instantiate WebAssembly (a CSP without `'wasm-unsafe-eval'`). `CpuPoints.reductions` returns the frozen `CPU_REDUCTIONS`; `Canvas.points` checks every backend's `reductions` before aggregating and throws `NotSupportedError` for anything else, so a reduction added to `REDUCTIONS` for core and WebGPU fails loudly on `'cpu'` rather than needing a third implementation. `Points.write` on a backend without it throws the same error. New work goes into core (and through it WASM) and the shared WGSL.

## Integration notes (design thoughts, not implemented or tested)

Bokeh: the natural fit is a custom Bokeh model, a `DataRenderer` subclass (or an `ImageRGBA`-like glyph renderer) whose view owns a WebGPU-backed canvas layered above the plot canvas, in the same coordinate frame as the plot's `x_range` and `y_range`. The model would take the point buffers (or a reference to previously uploaded ones) as properties, subscribe to range changes (`x_range.change`/`y_range.change`, or the plot's `ranges_update` event) and re-dispatch the aggregate and shade passes for the new view instead of asking Python for a new image, which is what datashader's current `ImageRGBA` round trip does. The shaded texture would be drawn into the renderer's own canvas, with pan and zoom previewed by CSS transform until the next frame lands. Hover and `agg.read()` would feed Bokeh tooltips, and the debounced range sync used here maps to the existing range-update callbacks for Python-side consumers.

Vega: a custom mark is awkward because Vega marks render through its scenegraph, so the practical approach is an external canvas layer positioned under or over the Vega view's plot area. Scale domains would be exposed as signals (`xdomain`, `ydomain`, and the plot rectangle from the view's padding), a signal listener would call `Canvas.points` with the new ranges, and the shaded GPU canvas would be aligned using the same range-to-pixel transform that Vega's scales apply. Axes, legends and selections stay Vega-native. A legend for categorical data could be generated from the same `colorKey`, and categorical filters in Vega would map to re-aggregation with a category mask.

## Deviations and missing

- The CPU fallback is plain JS, not wasm. `rustup` is not on this machine's PATH, so adding the wasm32 target was skipped to stay in scope.
- Spread: px is capped at 16 on the GPU; aggregate-space spread is CPU only; the CPU image spread is a scatter like datashader's but slower at large px; custom `mask` arguments are not supported.
- Colormaps are 256-entry tables (nothing else is supported on the GPU path); custom colormaps are resampled to 256 entries.
- No `rescale_discrete_levels`, no callable `how`, no non-mixing `color_key` shading of 2D category-id aggregates. Categorical aggregation supports count only (no sum, mean or other `by` reductions), at most 256 categories, and the default palette repeats past 22 categories.
- Categorical frames with 32 categories at 1600x1000 grow to 11 to 16 ms (the 3D aggregate is 205 MB); the 2e7-point 1600x1000 ncat 32 case was not run.
- GPU eq_hist on floats is binned in float32 and can differ from datashader by up to 3 levels near bin edges.
- Hover and value lookup are not implemented; `agg.read()` is the hook for them.
- Only count, sum, mean, min, max with a single float value column, plus categorical count; no spreading, no antialiasing, no log axes.
- Sum and mean on WebGPU are fixed point with a scale set by the largest finite `|value|` of all resident points, not just those in view, so a single outlier coarsens every cell: with one value of 1e9 anywhere, each value is rounded to a multiple of 0.5, and a cell of 0.3s has mean 0.5 (the CPU backend gives 0.3). Data with heavy tails or outliers should use the WASM or CPU backend for sum and mean, or clip the values first.
- Device loss is recovered automatically (see Device loss); a loss during a frame drops that frame and redraws, and the aggregate of an in-flight `keepOnGpu` call is lost with the device.
- The component inlines `datashader.js` into the ESM string. A bundled static file with `_importmap` would avoid the string transform but needs `--static-dirs`.
- `width` and `height` are Panel layout params, so the aggregate size params are `canvas_width` and `canvas_height`.
- Browser axes and tick labels are not drawn; the canvas shows only the image.
- Above 2e7 points was not tried; the Python side holds all arrays in memory and the whole dataset is sent in one message.
