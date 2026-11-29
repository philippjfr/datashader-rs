# datashader-js

Datashader-style aggregation and shading of millions of 2D points in the browser. Points are binned into a fixed grid on the GPU with WebGPU compute shaders (or on the CPU when WebGPU is missing), then normalized and colormapped like `datashader.transfer_functions.shade`. Results match [datashader](https://datashader.org) cell for cell, apart from points within float32 rounding of a pixel edge.

## Install

```
npm install datashader-js
```

The package is plain ES modules with TypeScript declarations. Bundlers pick up `src/`; for a page without a build step, `datashader-js/bundle` is a single self-contained file (`dist/datashader.mjs`, or `dist/datashader.min.mjs` minified).

## Example

```js
import { Canvas, upload, shade, shadeToCanvas } from 'datashader-js';

const n = 1_000_000;
const x = Float64Array.from({ length: n }, () => Math.random() * 2 - 1);
const y = Float64Array.from({ length: n }, () => Math.random() * 2 - 1);

// One-off: aggregate, read back and shade on the CPU into ImageData.
const cvs = new Canvas({ width: 600, height: 600, xRange: [-1, 1], yRange: [-1, 1] });
const agg = await cvs.points(x, y, { agg: 'count' });
document.querySelector('#c2d').getContext('2d').putImageData(shade(agg, { cmap: 'fire' }), 0, 0);

// Interactive: upload once, re-aggregate per view and shade straight onto a WebGPU canvas
// without reading anything back.
const pts = await upload(x, y);
const view = new Canvas({ width: 600, height: 600, xRange: [-0.5, 0.5], yRange: [-0.5, 0.5] });
const gpuAgg = await view.points(pts, null, { keepOnGpu: true });
await shadeToCanvas(gpuAgg, document.querySelector('#cgpu'), { how: 'eq_hist', background: '#000000' });
gpuAgg.destroy();
```

## API

- `new Canvas({width, height, xRange, yRange, backend, memoryLimit})` and `canvas.points(x, y, {agg, values, categories, ncat, keepOnGpu})` aggregate points into an `Aggregate`. Reductions: `count`, `sum`, `mean`, `min`, `max` (with `values`) and `count_cat` (per-category counts, with integer `categories` codes and `ncat` up to 256). Row 0 of the result is `y_min`, as in datashader; empty cells are 0 for counts and NaN otherwise.
- `upload(x, y, values, {backend, categories, ncat})` keeps points resident (on the GPU with WebGPU) so pan and zoom only re-dispatch. Pass the returned `Points` as `x` to `canvas.points`.
- `Aggregate` has `data` (`Uint32Array` or `Float32Array`), `width`, `height`, `ncat`, `backend` and `timings`. With `keepOnGpu: true` it stays in a device buffer; `await agg.read()` reads it back and `agg.destroy()` frees it.
- `shade(agg, opts)` returns `ImageData`; `shadeWithInfo` also returns the dynspread radius. `shadeToCanvas(agg, canvas, opts)` shades a GPU-resident aggregate onto a canvas entirely on the device, and `shadeGpuToImageData` reads the GPU result back. Options: `cmap` (a name in `CMAPS`: fire, viridis, blues, inferno, magma, or a list of `[r, g, b]` stops), `how` (`eq_hist`, `linear`, `log`, `cbrt`), `span`, `background`, `spread`, and for `count_cat` `colorKey`, `categoryNames`, `alpha`, `minAlpha` and `colorBaseline`.
- Spreading: `spread: {mode: 'spread', px, shape, how}` or `{mode: 'dynspread', threshold, maxPx, shape, how}` in the shade options, as `tf.spread` and `tf.dynspread`. `spreadAggregate`, `dynspreadAggregate`, `spreadImage` and `dynspreadImage` work on arrays directly.
- `normalize(agg, how, span)` exposes datashader's pre-colormap transform; `resolveColorKey` and `SETS1TO3` (the default category palette) cover categorical colours.
- `gpuInfo()` reports the WebGPU adapter and limits, or null. `onDeviceLost(fn)` is called when the GPU device is lost (GPU reset, driver crash). Operations in flight reject with `DeviceLostError`; the next call creates a new device, but resident points and GPU aggregates must be recreated.

The generated declarations in `types/` document every option.

## Backends

`backend` is `'auto'` (default), `'webgpu'` or `'cpu'`. `'auto'` uses WebGPU when an adapter is available and falls back to the CPU otherwise; `'webgpu'` throws when it is not available. Both backends map points to pixels with the same float32 arithmetic. WebGPU accumulates `sum` and `mean` in float32, the CPU in float64.

Other backends plug in with `registerBackend(name, loader, {auto})`. The loader runs on first use, so it can load its code lazily, and returns an object whose `upload` builds a `Points` subclass implementing `aggregate`.

## Browser requirements

WebGPU needs a secure context (https or localhost) and a browser that ships it: Chrome and Edge 113+, Safari 26+, Firefox 141+ on Windows (other platforms behind a flag). Without WebGPU everything runs on the CPU backend, which needs only ES2022. `shadeToCanvas` needs WebGPU; `shade` works everywhere.

Points per column and grid size are capped by the adapter's `maxStorageBufferBindingSize` (`gpuInfo()` reports it; commonly 128 MiB to 4 GiB, so 32M to 1G points). Very large `count_cat` grids are capped by `memoryLimit` (512 MiB by default).

## License

BSD-3-Clause
