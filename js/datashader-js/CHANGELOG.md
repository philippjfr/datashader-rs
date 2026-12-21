# Changelog

## Unreleased

- `downsample(x, y, nOut, options)`: 1D time-series downsampling (`'lttb'`, `'minmax'`, `'m4'`, `'minmax-lttb'`) returning `Uint32Array` row indices across `'worker'`, `'wasm'` and `'cpu'` backends, with optional `xRange` binary-search windowing, boundary neighbours, `minmaxRatio` and NaN-gap preservation. Results match datashader-rs on every backend, including mixed Float32Array/Float64Array inputs.

## 0.2.0 (2026-12-19)

- Published as `@holoviz/datashader-js` and depends on `@holoviz/datashader-wasm`; import from `@holoviz/datashader-js`, `@holoviz/datashader-js/wasm` and so on. The unscoped `datashader-js` package on npm is deprecated and gets no further releases. The CDN keeps its paths (`cdn.holoviz.org/datashader-js/<version>/`).
- `uploadHistogram` keeps a column resident for repeated range queries on WebGPU, WASM or the CPU.
- `decodeAggregate` and `aggregateFromWire` read zstd frames (codec 2) with datashader-wasm's decoder, on the main thread or with `{worker: true}` in the decode Worker, and reject them with a clear error when `datashader-js/wasm` or `wasm-inline` is not imported. The header's `codec` can be `'zstd'`. If the decode Worker can't be sent the module or a message can't be deserialized, the job and later ones decode on the main thread.

## 0.1.0 (2026-12-09)

First release.

- `labelAnchors`, `labelParents` and `placeLabels`: cluster labels from a count_cat aggregate of any backend (anchors at the density peak of each dense region, optionally two-level) and overlap-free placement of label boxes, through datashader-core in the WASM module (needs `datashader-js/wasm` or `wasm-inline`). `wasmModule()` returns the loaded module.
- `Canvas.points(..., {agg: 'color_sum', colorKey})` aggregates count_cat as colour sums, 16 bytes per pixel whatever the number of categories, on every backend (JS CPU included); `shade` and `shadeToCanvas` draw them like count_cat with the 'mix' shading, and `readCell` counts the hovered pixel's categories from the points (`Points.cellCounts`). `colorSumNeedsCounts` says when the counts are needed instead.
- `Canvas.points(..., {agg: 'predominance'})` and `{agg: 'entropy_count'}` build the summaries the `predominance` and `entropy` shadings need on every backend, one category at a time from the rows grouped by category, so they take 20 to 24 bytes per pixel whatever the number of categories (`SUMMARY_WORKING_WORDS`) where count_cat takes 4 per category. `readCell` counts the hovered pixel's categories from the points.
- `aggregateFromWire(buf, {colors})` and `decodeAggregate` read `color_sum` frames, which shade like count_cat with the colours given. `uploadAggregate` refuses frames wider or taller than the device's largest texture with a RangeError, and the WebGPU device asks for the adapter's `maxTextureDimension2D`.
- `aggregateFromWire` and `decodeAggregate` read the `predominance` and `entropy_count` summaries, which `shade` draws with the matching shading, and take `{worker: true}` to inflate and unfilter the payload in a Web Worker (`decodeAggregate(buf, {float32: true})` narrows float64 frames there too, as `aggregateFromWire` does). `uploadAggregate` copies a server aggregate to the device so `shadeToCanvas` shades it on the GPU: counts, count_cat, colour sums, summaries and float32 reductions.
- `readArrow` and `uploadArrow`: Arrow IPC streams and files as typed-array views on the buffer (float32, float64, integers, and dictionary-encoded strings as category codes with `Points.categoryNames`), with no Arrow library.
- `Canvas.points` for `count`, `sum`, `mean`, `min`, `max` and `count_cat` on WebGPU, with a JS CPU fallback, matching datashader cell for cell apart from points within float32 rounding of a pixel edge.
- Resident points (`upload`) and GPU-resident aggregates for interactive pan and zoom without readback.
- `upload(..., {capacity})` reserves rows that `Points.write` fills in place, for streaming without a full upload, on the WebGPU, WASM and JS CPU backends.
- `shade` and `shadeToCanvas` with datashader's `eq_hist`, `linear`, `log` and `cbrt` normalizations, colormaps and categorical colour keys, plus `spread` and `dynspread`.
- Named colormaps are datashader's and colorcet's lists (`viridis`, `inferno`, `Greys9`, `Hot`, `fire`, `bmy`, `kbc`, `blues`, ...), so they shade as `tf.shade` does with those lists. `viridis`, `inferno` and `blues` used to be matplotlib's tables: `blues` now changes visibly (colorcet's light grey to mid blue instead of matplotlib's white to navy), `viridis` and `inferno` by at most one level per channel. matplotlib's tables are `mpl_viridis`, `mpl_inferno`, `mpl_magma` and `mpl_blues`.
- The JS CPU backend is frozen as the fallback for pages without WASM: reductions and features added after 0.1 throw `NotSupportedError` on it. `CPU_REDUCTIONS` lists what it supports and `Points.reductions` what any backend supports.
- An opt-in WASM CPU backend (`datashader-js/wasm`, or `datashader-js/wasm-inline` with the `.wasm` embedded) built on datashader-wasm, and a backend registry for custom backends.
- Device-loss handling with `onDeviceLost` and `fallbackBackend`. A canvas that `shadeToCanvas` drew on before a loss keeps working on the new device.
- `shadeToCanvas` rejects with `GpuValidationError` when WebGPU cannot use the canvas texture (headless Chromium on macOS without ANGLE on Metal hands out invalid ones in every format), instead of leaving the canvas blank with only an uncaptured error in the console.
- `selectBox`, `selectRadius` and `selectPolygon` on WebGPU points: a `Selection` bitmask computed on the device in one compute pass, by datashader-core's rules.
- `Aggregate.cellAt` and `Aggregate.readCell` to look up one cell, reading back 4 bytes per category from a GPU-resident aggregate, and `Aggregate.readRect` to read a window of cells (clamped to the aggregate) in one readback.
- ES modules with TypeScript declarations, and self-contained bundles with and without the WASM backend. Every `exports` entry is a plain path, for resolvers that read nothing else.
- `Selection` and `select`: row bitmasks in plain JavaScript, laid out like a WebGPU `array<u32>` and datashader-wasm's selection words, with the same wire encoding as datashader-core (`Selection.decode(bytes, maxLength)`).
- An opt-in Web Worker backend (`datashader-js/worker`): datashader-wasm in a pool of workers with the rows split between them, so aggregation and selection leave the main thread free and use every core, with no cross-origin isolation needed. `workerInfo()` reports the pool and a capability string.
- `upload(..., {origin: [x, y]})` stores coordinates relative to that origin instead of the data minimum, so uploads of a subset or a server using the same origin bin every point into the same pixel.
- A `percentiles: [lo, hi]` shade option that sets the colour span from percentiles of the non-empty cells, computed on the GPU for `shadeToCanvas` without readback, and `percentileSpan(agg)` on the CPU.
- `shading: "predominance" | "entropy"` and `lightness` in the shade options colour count_cat in OKLab (lightness from the count, hue and chroma from the dominant category and its purity, or a colormap at the entropy), on the CPU and in the WebGPU shade kernel. `entropy` and `purity` aggregates now also run on the JS CPU backend, computed from its count_cat aggregate, and decode from the aggregate wire format.
