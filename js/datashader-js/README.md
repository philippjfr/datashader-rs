# datashader-js

Datashader-style aggregation and shading of millions of 2D points in the browser. Points are binned into a fixed grid on the GPU with WebGPU compute shaders (or on the CPU, in WebAssembly or plain JS, when WebGPU is missing), then normalized and colormapped like `datashader.transfer_functions.shade`. Results match [datashader](https://datashader.org) cell for cell, apart from points within float32 rounding of a pixel edge.

## Install

```
npm install @holoviz/datashader-js
```

The package is plain ES modules with TypeScript declarations. Bundlers pick up `src/`; for a page without a build step, `@holoviz/datashader-js/bundle` is a single self-contained file (`dist/datashader.mjs`, or `dist/datashader.min.mjs` minified).

### From the CDN

Every release is also on cdn.holoviz.org, at `https://cdn.holoviz.org/datashader-js/<version>/` followed by the same path as in the npm package. A page without a build step imports a bundle from there:

```html
<script type="module">
  import { Canvas, shade } from 'https://cdn.holoviz.org/datashader-js/0.3.0/dist/datashader.min.mjs';
  // or dist/datashader-wasm.min.mjs for the bundle with the WASM backend and its .wasm embedded
</script>
```

The bundles need nothing else from the CDN. The versioned URLs never change, so browsers cache them for a year. datashader-wasm is at `https://cdn.holoviz.org/datashader-wasm/<version>/` in the same way, for an import map that points the `@holoviz/datashader-wasm` specifier of the unbundled `src/` modules there.

## Example

```js
import { Canvas, upload, shade, shadeToCanvas } from '@holoviz/datashader-js';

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

- `new Canvas({width, height, xRange, yRange, backend, memoryLimit})` and `canvas.points(x, y, {agg, values, categories, ncat, keepOnGpu})` aggregate points into an `Aggregate`. Reductions: `count`, `sum`, `mean`, `min`, `max` (with `values`) `count_cat` (per-category counts, with integer `categories` codes and `ncat` up to 256) and `color_sum` (the total and the red, green and blue sums of the categories' colours per pixel, from `colorKey`: 4 words per pixel whatever `ncat`, shaded to the same pixels as `count_cat` with the `mix` shading and a `colorBaseline` of null or at most 0)), and `predominance` and `entropy_count` (what the `predominance` and `entropy` shadings of `count_cat` need, built one category at a time in a few words per pixel whatever `ncat`). Row 0 of the result is `y_min`, as in datashader; empty cells are 0 for counts and NaN otherwise.
- `upload(x, y, values, {backend, categories, ncat})` keeps points resident (on the GPU with WebGPU) so pan and zoom only re-dispatch. Pass the returned `Points` as `x` to `canvas.points`.
- `uploadArrow(ipcBytes, {x, y, values, categories, backend})` uploads columns of an Arrow IPC stream or file without converting them first: `readArrow` views float32, float64 and integer columns in the IPC buffer, and a dictionary-encoded string column becomes the category codes, with its strings as `points.categoryNames` for `shade(agg, {categoryNames})`. Columns split over several record batches or holding nulls are copied (nulls become NaN, or -1 codes). Compressed IPC is not supported.
- WebGPU `Points` select rows on the device without moving them: `await pts.selectBox(xMin, xMax, yMin, yMax)`, `selectRadius(cx, cy, r)` and `selectPolygon(coords, ringOffsets)` return a `Selection` bitmask by datashader-core's rules (inclusive boxes and circles, even-odd polygons with holes and multipolygons, up to 65536 edges). Rows within `float32` rounding of the boundary may differ from the WASM backend's float64 result. `selectWhere(column, op, args)` tests the resident `'values'` or `'categories'` column (`gt`, `ge`, `lt`, `le`, `between`, `isnan`, `notnan`, `in`) on the device, exactly as `select` would on the float32 values and int32 codes. `pts.query(expr)` combines these: `{and: [{polygon: lasso}, {where: 'values', op: 'gt', args: [2]}]}`, with `box`, `radius`, `rows` (an earlier `Selection`), `or` and `not` parts, the same expressions `datashader_rs.query` takes in Python. The WASM backend has the same methods, computed by datashader-core.
- Geographic selections: `await pts.selectGeometry(shape)` selects by a GeoJSON `Polygon`, `MultiPolygon`, `Feature` or `FeatureCollection` (object or string), WKT text or WKB bytes, holes included, parsed by datashader-wasm and run as a multi-ring `selectPolygon` on any backend. Geometries are in the units of the stored points, like aggregate ranges; on points uploaded with `coordinates: 'lnglat'` (stored as Web Mercator metres), `pts.selectGeometry(shape, 'lnglat')` reads the shape in degrees and selects the rows it would on the unprojected points (WASM and worker backends). `await pts.selectRadiusMeters(lon, lat, meters, coordinates)` selects within a great-circle distance of a center in degrees on the WASM and worker backends (WebGPU `Points` do not support it): points uploaded as `'lnglat'` or `'mercator'` use their stored metres, and for `'cartesian'` points `coordinates` says whether they hold `'lnglat'` degrees (the default) or `'mercator'` metres. In `pts.query` these are `{geometry: shape, rangeCoordinates}` and `{radiusMeters: [lon, lat, meters], coordinates}`. `DatashaderLayer.select` also takes GeoJSON `Polygon` and `MultiPolygon` geometries.
- Time windows: `upload(x, y, values, {times, timeUnit})` keeps an int64 time column next to the points (a `BigInt64Array`, or numbers or `Date`s floored to whole units of `timeUnit`, default `'ms'`), as do `uploadArrow({times: 'column'})` for Arrow timestamp and date columns and `pts.setTimes(times, unit)`. `canvas.points(pts, null, {timeWindow: [start, end]})` aggregates only the rows with `start <= t < end`, alone or within a `selection`; `await pts.selectTime(window)` and `{time: window}` in `query` select them. Bounds are `Date`s, ISO strings, bigints or numbers, in `{start, end, unit}` for units other than milliseconds, and either side may be null. The rule is datashader-core's (bounds rounded up to the column's unit, exactly), and on WebGPU the times stay on the GPU as two u32 planes and the window is written into the aggregation's row mask there, so scrubbing a window moves nothing but its bounds. The webgpu, wasm and worker backends have time windows; the JS CPU backend throws `NotSupportedError`. See [docs/notes/time-windows.md](https://github.com/philippjfr/datashader-rs/blob/main/docs/notes/time-windows.md).
- Points in polygons: `uploadZones(geojson)` and `await zones.aggregate(pts, {agg, timeWindow})` count or aggregate the points in each polygon, see [Points in polygons](#points-in-polygons).
- Live labeling: `await pts.assignLabel(selection, label)` sets the category code of every selected row to `label` in place (one GPU pass over the selection on WebGPU, datashader-core's `assign_label` on WASM), so the next `count_cat` shows the new labels without uploading the points again. Labels are int32 codes like the categories, and a negative label (such as -1 for "unlabeled") leaves rows out of `count_cat`. `await pts.readCategories()` returns the current codes.
- `Aggregate` has `data` (`Uint32Array` or `Float32Array`), `width`, `height`, `ncat`, `backend` and `timings`. With `keepOnGpu: true` it stays in a device buffer; `await agg.read()` reads it back and `agg.destroy()` frees it. `agg.cellAt(x, y)` gives the `{col, row}` holding a data point, and `await agg.readCell(col, row)` returns one cell's value (the per-category counts for `count_cat`), reading back only that cell from the GPU, which is what a hover tool needs. `await agg.readRect(col, row, width, height)` reads a window of cells in one readback, clamped to the aggregate: it returns the clamped `{col, row, width, height}` and their values in `data`, row-major with `ncat` values per cell for `count_cat`, so a hover tool can snap to the nearest non-empty cell.
- `shade(agg, opts)` returns `ImageData`; `shadeWithInfo` also returns the dynspread radius. `shadeToCanvas(agg, canvas, opts)` shades a GPU-resident aggregate onto a canvas entirely on the device, and `shadeGpuToImageData` reads the GPU result back. Options: `cmap` (a name in `CMAPS`: fire, viridis, blues, inferno, magma, or a list of `[r, g, b]` stops), `how` (`eq_hist`, `linear`, `log`, `cbrt`), `span`, `background`, `spread`, and for `count_cat` `colorKey`, `categoryNames`, `alpha`, `minAlpha` and `colorBaseline`.
- Named colormaps are the lists datashader and colorcet define, so a name shades as `tf.shade` does with that list: `viridis`, `inferno`, `Greys9`, `Hot` and `Elevation` from `datashader.colors`, and colorcet's `fire`, `bmy`, `bmw`, `bgy`, `kbc`, `kgy`, `blues`, `gray`, `rainbow` and `coolwarm`. matplotlib's tables are `mpl_viridis`, `mpl_inferno`, `mpl_magma` and `mpl_blues`, and `magma` is matplotlib's.
- Spreading: `spread: {mode: 'spread', px, shape, how}` or `{mode: 'dynspread', threshold, maxPx, shape, how}` in the shade options, as `tf.spread` and `tf.dynspread`. `spreadAggregate`, `dynspreadAggregate`, `spreadImage` and `dynspreadImage` work on arrays directly.
- `normalize(agg, how, span)` exposes datashader's pre-colormap transform; `resolveColorKey` and `SETS1TO3` (the default category palette) cover categorical colours.
- `capabilities({bandwidthUrl})` reports what this browser can aggregate locally, as versioned JSON for a server to decide where aggregation runs: the WebGPU adapter, its features and limits (without creating a device), `deviceMemory`, the JS heap limit, cores, WASM SIMD and threads, the registered backends, `navigator.connection` hints and a bandwidth estimate. The estimate times a fetch of `bandwidthUrl` when given (or `measureBandwidth(url)` directly), else the page's own larger downloads from resource timing.
- `gpuInfo()` reports the WebGPU adapter and limits, or null. `onDeviceLost(fn)` is called when the GPU device is lost (GPU reset, driver crash). Operations in flight reject with `DeviceLostError`; the next call creates a new device, but resident points and GPU aggregates must be recreated. `shadeToCanvas` rejects with `GpuValidationError` when the device is alive but cannot draw on the canvas; drawing again fails the same way, so switch to `fallbackBackend()`.

- Longitude and latitude: `upload(lng, lat, values, {coordinates: 'lnglat'})` (or `uploadArrow`) projects them to Web Mercator metres once, with datashader's `lnglat_to_meters` formula in float64, and keeps them precise enough for street-level zooms on every backend (float64 on the CPU, WASM and worker backends, float32 offsets with their residuals on WebGPU). `coordinates: 'mercator'` takes metres. Ranges are metres, or degrees with `new Canvas({rangeCoordinates: 'lnglat', ...})`. `projectLngLat`, `projectRanges`, `lngLatToMeters` and `metersToLngLat` are exported; `DatashaderLayer` uses the same projection.

### GeoArrow and WKB

`uploadArrow` and `DatashaderLayer` read points from a [GeoArrow](https://geoarrow.org) geometry column, in Arrow IPC bytes, an `ArrowTable` from `readArrow` or an apache-arrow JS `Table` (used as it is, with no apache-arrow dependency here): `geoarrow.point` with separate (struct) or interleaved coordinates, or `geoarrow.wkb` holding points. Give `x` and `y` as before, or leave them out to use the column named by `geometry` (by default the table's first GeoArrow column):

```js
const pts = await uploadArrow(await (await fetch('places.arrows')).arrayBuffer(), { values: 'population' });
```

The column's CRS decides `coordinates`: EPSG:4326 or OGC:CRS84 are longitude and latitude (`'lnglat'`), EPSG:3857 is Web Mercator (`'mercator'`) and no CRS is `'cartesian'`. Other CRSs throw "unsupported CRS ..."; reproject those first, or pass `coordinates` yourself, which always wins over the CRS. Null and empty points are dropped like NaN. datashader-js aggregates points only: a column of lines, polygons or multipoints throws, and those aggregate with datashader_rs in Python. Single-batch struct coordinates are read in place; interleaved or multi-batch columns are copied once.

`table.geometryColumns()`, `table.metadata(name)` and `table.geometry(name)` give the GeoArrow columns, a field's metadata and any GeoArrow column decoded to `{type, x, y, offsets, valid, coordinates, crs}` (lines and polygons included), `asArrowTable(table)` wraps an apache-arrow `Table` in the same methods, `decodeWkb(blobs)` decodes WKB (ISO or EWKB, either byte order) and `crsCoordinates(crs, 'geoparquet' | 'geoarrow')` applies the CRS rules to a CRS taken from GeoParquet or GeoArrow metadata.

The generated declarations (`src/*.d.ts`) document every option.

### Zoomable histograms

Upload a numeric column once with `const h = await uploadHistogram(x)`. Call
`await h.rebin(bins, lo, hi)` for each new view and `h.destroy()` when done.
The optional second argument takes `backend`, `categories` (Int32Array codes) with
`ncat`, and `weights` (Float64Array). The result holds counts in bin order, with
categories contiguous within each bin, followed by sums in the same order if
weighted. Divide by the corresponding count for means. WebGPU handles counts;
weighted histograms use WASM when registered, otherwise JS.

### 1D downsampling

`await downsample(x, y, nOut, {algorithm, xRange, neighbors, minmaxRatio, backend})`
downsamples an ascending 1D series (`x` may be `null` for implicit `0..y.length`) with
`'lttb'`, `'minmax'`, `'m4'` or `'minmax-lttb'`, returning a `Uint32Array` of row indices.
Runs on `'worker'`, `'wasm'` or `'cpu'` (`'auto'` picks the first registered non-GPU backend,
then CPU; there is no WebGPU backend for this O(n) scan). NaN values in `y` split the
series into runs with one NaN index kept per interior gap, and unsorted `x` rejects. Float32Array
inputs stay float32 per array, so every backend bins and averages in the same precision as
datashader-rs.

## Backends

`backend` is `'auto'` (default), `'webgpu'`, `'wasm'`, `'worker'` or `'cpu'`. `'auto'` uses WebGPU when an adapter is available, then WASM or the worker pool when their entry is imported, then the JS CPU loop; an explicit backend throws when it is not available. WebGPU and the JS CPU loop map points to pixels with the same float32 arithmetic. WebGPU accumulates `sum` and `mean` exactly in 64-bit fixed point scaled to the largest `|value|` (each value is quantized to `max|value| / 2^30`, so one large outlier costs precision in every cell), the CPU backends in float64.

### JS CPU fallback

The `'cpu'` backend is a plain typed-array loop with no WASM and no WebGPU, for pages whose Content Security Policy blocks WebAssembly (no `'wasm-unsafe-eval'`) and browsers without either. It is frozen at the 0.1 feature set: `count`, `sum`, `mean`, `min`, `max`, `count_cat`, `color_sum`, `predominance` and `entropy_count` (listed in `CPU_REDUCTIONS`), resident points and `Points.write`. Features added later go into datashader-core, and so the WASM backend, and into WebGPU; on `'cpu'` they throw `NotSupportedError` (with `feature` and `backend` fields) instead of computing something different. Pages that can load WASM should import `@holoviz/datashader-js/wasm` so `'auto'` and `fallbackBackend()` prefer it.

### WASM

The WASM backend runs [@holoviz/datashader-wasm](https://www.npmjs.com/package/@holoviz/datashader-wasm) (datashader's aggregation in Rust, about 30 KB gzipped) and is 1.5 to 5x faster than the JS CPU loop in Chromium from 1e6 points on. It is opt-in, so the core module stays free of it:

```js
import { Canvas, upload } from '@holoviz/datashader-js';
import '@holoviz/datashader-js/wasm'; // registers backend 'wasm'

const pts = await upload(x, y, values); // webgpu, else wasm, else cpu
```

Nothing is fetched at import: the `.wasm` is loaded and instantiated on first use. By default it comes from next to the datashader-wasm module, which bundlers that handle `new URL(..., import.meta.url)` (Vite, webpack 5, Parcel) copy as an asset. Otherwise point it elsewhere or use the build with the `.wasm` embedded:

```js
import { registerWasmBackend } from '@holoviz/datashader-js/wasm';

registerWasmBackend({ wasm: '/static/datashader_wasm_bg.wasm' }); // URL, Response, bytes or Module
```

`@holoviz/datashader-js/wasm-inline` registers the same backend from the build with the `.wasm` embedded, for single-file pages, Node, and bundlers that cannot resolve the `.wasm` URL or that link dynamic imports statically (`bokeh build`). Nothing in it refers to the separate `.wasm` file:

```js
import '@holoviz/datashader-js/wasm-inline'; // registers backend 'wasm', no separate file
```

If the module fails to load, `'auto'` warns and moves on to the CPU loop. A failed load is not cached, so the next call retries (concurrent callers share one attempt; a persistent failure retries and warns on each call). WASM keeps the same float32 offset columns as the other backends and includes exactly the same points, but bins them in float64, so a point within float32 rounding of an interior pixel edge can land one pixel away from the WebGPU and JS CPU result. Resident WASM points hold WASM memory until `pts.destroy()`; the memory grows to the largest set held at once and is not returned to the browser.

`fallbackBackend()` names the best available backend that does not use the GPU (`'wasm'` when registered, else `'cpu'`), for staying off a GPU that keeps losing its device.

### Worker

`@holoviz/datashader-js/worker` registers backend `'worker'`: datashader-wasm in a pool of Web Workers, so uploads, aggregation, the spatial index and selections run off the main thread and only the finished aggregate or bitmask comes back. The rows are split into one shard per worker, and the workers merge their partial grids pairwise among themselves, so every core is used without SharedArrayBuffer, WASM threads or cross-origin isolation. `'auto'` tries it after WebGPU.

```js
import { upload } from '@holoviz/datashader-js';
import { registerWorkerBackend, workerInfo } from '@holoviz/datashader-js/worker'; // registers 'worker'

registerWorkerBackend({ workers: 4 }); // optional: defaults to the core count, at most 8
const pts = await upload(x, y, values, { backend: 'worker' });
(await workerInfo()).capability; // 'worker: datashader-wasm <version>, 4 workers, sharded'
```

Workers do not see the page's import map, so the backend resolves `@holoviz/datashader-wasm` on the page (`import.meta.resolve`) and hands the URL to the workers; pass `module` (the datashader-wasm JS) and `wasm` (URL, bytes or `WebAssembly.Module`) to load them from elsewhere. The `.wasm` is compiled once and shared with every worker. The worker script, `wasm_worker.js` next to the module, has to be served as a module script; bundlers that handle `new Worker(new URL(..., import.meta.url))` copy it, others can pass `workerUrl`. The bundles do not include this backend.

Datasets under two shards of `MIN_SHARD_ROWS` (262144) rows stay in one worker and give exactly the `'wasm'` backend's aggregates. Split datasets give the same `count`, `count_cat`, `min`, `max` and selections; `sum` and `mean` add float64 partial sums pairwise, which can change the float32 result in the last bit. `Points.write` posts the rows to the workers and returns at once; later requests see them. The columns passed to `upload` and `write` are copied, so the caller keeps them; that copy, `upload`'s pass for the data minimum and a copy of each finished aggregate (so the workers can reuse their buffers) are the only work left on the main thread.

`memoryLimit` applies to each shard's grid. While merging, a worker holds its own partial grid and the one it receives, so a sharded aggregate can briefly use up to about two grids per worker at once, more than the single grid `'wasm'` allocates.

`'auto'` picks `'worker'` over `'wasm'` whenever both are registered, to keep the main thread free. A single `'wasm'` aggregate is faster on small datasets (about 6 against 10 ms at 1e6 points into 1200x800); pass `registerWorkerBackend({ auto: false })` to keep `'auto'` on `'wasm'` and choose `'worker'` explicitly for large uploads.

### Bundles

`@holoviz/datashader-js/bundle` (`dist/datashader.mjs`) has WebGPU and the JS CPU loop. `@holoviz/datashader-js/bundle-wasm` (`dist/datashader-wasm.mjs`, 85 KB gzipped against 36 KB) also has the WASM backend registered, with the `.wasm` embedded, so one file gives WebGPU, WASM and the JS fallback without another request. Both have a `.min` variant.

### Custom backends

Other backends plug in with `registerBackend(name, loader, {auto, gpu})`. The loader runs on first use, so it can load its code lazily, and returns an object whose `upload` builds a `Points` subclass implementing `aggregate`. `gpu: true` keeps a backend out of `fallbackBackend()`. A subclass that implements only some reductions overrides the `reductions` getter, and `Canvas.points` throws `NotSupportedError` for the rest.

## deck.gl layer

`@holoviz/datashader-js/deckgl` exports `DatashaderLayer`, a deck.gl 9 layer that datashades millions of points on a map. It uploads the points once; on every view change it aggregates the visible part of them at the screen's device-pixel size, shades the grid and draws it as a bitmap on the ground, so it stays put when the map pitches or rotates. The previous image stays up until the next one is ready. deck.gl is a peer dependency (`@deck.gl/core` and `@deck.gl/layers` 9.4 or later), not bundled.

```js
import { Deck } from '@deck.gl/core';
import { DatashaderLayer } from '@holoviz/datashader-js/deckgl';

new Deck({
  initialViewState: { longitude: -74, latitude: 40.7, zoom: 9 },
  controller: true,
  layers: [
    new DatashaderLayer({
      id: 'trips',
      data: { lng, lat, fare, kind },  // typed arrays, one value per point
      x: 'lng', y: 'lat',
      agg: 'mean', values: 'fare',      // or agg: 'count_cat', category: 'kind', categories: [...]
      cmap: 'fire',
      pickable: true,
    }),
  ],
  getTooltip: ({ object }) => object && `${object.count ?? object.value}`,
});
```

`data` is an object of columns or deck.gl's binary form `{length, attributes: {name: {value}}}` (an interleaved `getPosition` attribute works too); columns are only uploaded again when a different array is passed. `coordinates` says what x and y are: `'lnglat'` (the default for columns, projected to Web Mercator once on upload), `'mercator'` (Web Mercator metres) or `'cartesian'` for an `OrthographicView`. `category` takes integer codes or labels. The shading options have the names and defaults of datashader-bokeh's `DatashaderRenderer`: `agg`, `how`, `cmap`, `color_key`, `shading`, `lightness`, `alpha`, `min_alpha`, `spread`, `dynspread` (on by default), `threshold`, `max_px` and `background`, plus `backend` and `max_client_bytes`. A style change shades the same aggregate again without aggregating.

`data` can also be a GeoArrow table (Arrow IPC bytes, an `ArrowTable` or an apache-arrow `Table`): the points come from its `geometry` column (by default the first GeoArrow column, see [GeoArrow and WKB](#geoarrow-and-wkb)) and `values`, `category` and `time` name its columns. `coordinates` defaults to null, which means the geometry column's CRS for a table and `'lnglat'` for plain columns; a value you pass wins over the CRS.

`time` names a column of times (a `BigInt64Array`, or numbers or `Date`s in `timeUnit`, default `'ms'`) and `timeWindow` (`[start, end]` or `{start, end, unit}`, null for every row) draws only the points in that half-open window. A new window re-aggregates the resident points without uploading them; with an `aggregateSource` the requests carry `time_window` and `time_unit`.

With `pickable: true`, `info.object` of a hover or click is the pixel under the pointer: `count` for counts, `counts` and `categories` (name to count) for `count_cat`, `value` for the other reductions.

`onFrame` receives each frame's bounds, grid size, backend and timings, and `onError` any error.

### Selections

`selectionTool: 'box'` or `'lasso'` turns drags on the map into selections, while plain clicks still reach deck.gl (so picking and `onClick` handlers keep working; with shift held, clicks do not reach MapLibre) and the map keeps its own pan and zoom for everything else (scroll, drag with the tool off). As with Bokeh's select tools, shift adds to the selection, ctrl (or cmd) intersects, both subtract, and Escape cancels a drag in progress or clears the selection when focus is inside the map container; `selectionMode` sets the mode of a plain drag. Selected points are drawn as usual and the others at `nonselection_alpha` (0.2), or in `selection_color` and `nonselection_color` when given; `show_selection: false` keeps the image as it is. `onSelect` receives `{count, geometry, mode, indices(), encode(), ...}`, or null when the selection is cleared.

Selections can also be made from code: `layer.select(geometry, mode)`, `layer.clearSelection()` and `layer.invertSelection()` on the layer instance, or the `selectionGeometry` prop. Geometries are `{type: 'box', x_range, y_range}` or `{type: 'polygon', polygon: [[x, y], ...]}` in the layer's coordinates (longitude and latitude by default). `selectionGeometry` applies when it differs from the last value passed, and null clears; set it back to undefined to leave the selection to the tools again.

### Tracks

With `track` naming a column of ids (a ship's MMSI, say), the layer joins each id's points into a path, drawn as lines: `time` orders each track, and a track breaks where consecutive points are more than `maxGap` apart in time (in the unit of `time`) or `maxJump` apart on the ground (Web Mercator metres), so a ship that went dark is not drawn across the map. `trackDensity: 'tracks'` makes `agg: 'count'` count the tracks crossing each pixel rather than the segments. Box and lasso then select every track with a segment in the region, whole (`onSelect`'s `trackIds()` lists their ids), and hover adds `info.object.track` (`{id, points, parts, start, end, length}`, the length in metres) for the track under the pointer. Tracks need datashader-wasm (`import '@holoviz/datashader-js/wasm'`, or a `-wasm` bundle), and do not take a `timeWindow` yet.

```js
new DatashaderLayer({
  data: { lon, lat, mmsi, time },
  x: 'lon', y: 'lat', track: 'mmsi', time: 'time',
  maxGap: 30 * 60 * 1000, maxJump: 50_000, trackDensity: 'tracks',
  selectionTool: 'lasso', pickable: true,
});
```

Outside deck.gl, `uploadTracks(x, y, ids, {time, maxGap, maxJump, coordinates, values, categories, density})` (from `@holoviz/datashader-js/wasm`) returns `TrackPoints` that `Canvas.points` aggregates like resident points, with `selectBox`, `selectPolygon`, `selectRadius` and `selectIds` returning the rows of whole tracks, and `selectedIds`, `nearest` and `summary`.

### Basemaps and tiles

On a flat map (no pitch or bearing) the layer snaps each image to the map's own pixel grid (`alignToMap: true`, the default), so a point stays in the same pixel as the map pans and moves between pixels exactly where the basemap's do on zoom, at any device pixel ratio. `tileMode: true` draws whole XYZ tiles instead of one image of the view (`tileSize` 256 or 512; by default 512 on high-DPI screens). Tiles are cached per tile, aggregation, time window and colormap, so panning back or zooming out to a view seen before draws cached tiles without aggregating again, and a new colormap reshades the cached aggregates. All tiles of a zoom level shade with one normalization, so they join without seams and equal the aligned view pixel for pixel. It works with MapLibre through `MapboxOverlay`:

```js
const map = new maplibregl.Map({ container: 'map', style: 'https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json' });
map.addControl(new MapboxOverlay({ layers: [
  new DatashaderLayer({ data: { lon, lat, type }, x: 'lon', y: 'lat', agg: 'count_cat', category: 'type', tileMode: true }),
] }));
```

Tile mode supports `count`, `sum`, `mean`, `min`, `max` and `count_cat`; other aggregations, tracks and shown selections fall back to the view image, and hover reports nothing on tiles yet. With an `aggregateSource`, `request` is called with `tile`, `tile_size` and `tile_margin` added to the usual aggregation fields, and `normalization` with `{level, agg, reduction, values, column, category, time_window, time_unit}`; `datashader_rs.AggregationService.handle` and `.normalization` answer them. [examples/ais/index.html](https://github.com/philippjfr/datashader-rs/blob/main/examples/ais/index.html) shows ten million synthetic ship reports over MapLibre. See [docs/notes/basemap-alignment.md](https://github.com/philippjfr/datashader-rs/blob/main/docs/notes/basemap-alignment.md).

### Server aggregates

Data that stays on a server comes through `aggregateSource` instead of `data`:

```js
new DatashaderLayer({
  id: 'remote',
  aggregateSource: {
    // The aggregate of one view, in the aggregate wire format (docs/aggregate-wire-format.md).
    request: async (req) => (await fetch('/aggregate', { method: 'POST', body: JSON.stringify(req) })).arrayBuffer(),
    // Optional: selections, answered with {count, selection?} or the selection's bitmask.
    select: async (req) => (await fetch('/select', { method: 'POST', body: JSON.stringify(req) })).json(),
  },
});
```

Requests carry the view's ranges in Web Mercator metres, its size in device pixels and the shading's `agg`, `values` and `category`, in the fields `datashader_rs.server.AggregationService.handle` takes; requests are debounced by 50 ms, answers to older requests are dropped, and a frame's header id must match its request. A selection request is `{id, geometry, mode}` with the geometry in metres, in the format `AggregationService.select` takes. While a selection is drawn, aggregate requests ask for the `'selected'` or `'unselected'` rows of the source's current selection, which the server answers with `handle(req, mask=...)`. `AggregationService(lng, lat, columns, coordinates="lnglat")` projects the points the way the layer does, so its frames match the layer's own.

### With your own deck.gl: CDN bundles and layer modules

deck.gl tells layers apart with `instanceof`, so the layer has to extend the `CompositeLayer` of the deck.gl that renders it. `@holoviz/datashader-js/deckgl` imports deck.gl and builds the layer on that copy. A page or host with its own copy builds the class with `createDatashaderLayer`, which takes deck.gl's `CompositeLayer`, `BitmapLayer`, `PathLayer` and `SolidPolygonLayer` and returns the same class for the same deck.gl:

```js
import { createDatashaderLayer } from '@holoviz/datashader-js/deckgl-layer';  // imports no deck.gl
const DatashaderLayer = createDatashaderLayer({ ...deckCore, ...deckLayers });
```

`dist/datashader-deckgl.min.mjs` and `dist/datashader-deckgl-wasm.min.mjs` (with the WASM backend) bundle datashader-js and `createDatashaderLayer` and import nothing, so they load from a CDN next to any deck.gl. [examples/deckgl](../../examples/deckgl/index.html) builds the layer on deck.gl's standalone bundle (`createDatashaderLayer(deck)`) on a MapLibre map. A panel-deckgl layer module receives the pane's deck.gl and registers the class for deck.gl's `JSONConverter`:

```js
import { createDatashaderLayer } from './datashader-deckgl-wasm.min.mjs';
export default (imports) => ({
  classes: { DatashaderLayer: createDatashaderLayer({ ...imports['@deck.gl/core'], ...imports['@deck.gl/layers'] }) },
});
```

The relative import works only when the bundle is served from the module's directory, such as a directory registered as a Bokeh extension. Otherwise import the bundle from its CDN URL, or bundle it into the module, which panel-deckgl needs when it inlines the module (`save(..., resources="inline")`, and Jupyter outside the conventional extension layout).

Through the converter the columns can come as binary attributes, and an `aggregateSource` can be added with `layer.clone({aggregateSource})`.

## Points in polygons

Zonal aggregation counts the points in each polygon (or sums, averages, or takes the minimum, maximum or per-category counts of their values), which makes a choropleth straight from raw points: trips per district, pings per county, sensors per parcel. The polygons are built into a raster of their ids once, so each aggregation costs a lookup per point, with an exact point-in-polygon test only for points in cells a boundary crosses. A point exactly on an edge belongs to the polygon on its right, or above a horizontal edge, so polygons that share an edge never both count it, and a point in overlapping polygons counts in each. The results match `datashader_rs.zonal` in Python exactly.

```js
import { upload, uploadZones } from '@holoviz/datashader-js';
import '@holoviz/datashader-js/wasm';

const zones = await uploadZones(await (await fetch('districts.geojson')).json());
const pts = await upload(lon, lat, fare, { backend: 'wasm', coordinates: 'lnglat', times });
const trips = await zones.aggregate(pts);                                  // Float64Array, one per zone
const meanFare = await zones.aggregate(pts, { agg: 'mean', timeWindow: [start, end] });
```

`uploadZones(input, {coordinates, maxCells})` takes a GeoJSON `FeatureCollection`, a `Feature`, a `Polygon` or `MultiPolygon`, or an array of features and geometries, one zone each in order (a feature with a null or empty geometry is a zone that holds nothing, and `zones.features` keeps them), or GeoArrow buffers `{coords, ringOffsets, polygonOffsets, multipolygonOffsets}` with interleaved coordinates. Holes and multipolygons follow the even-odd rule. `coordinates` says what the vertices are: `'lnglat'` degrees (the default for GeoJSON), `'mercator'` metres, or `'cartesian'`, the units of the points (the default for buffers). Points uploaded with `coordinates: 'lnglat'` or `'mercator'` land in zones given in degrees as their longitude and latitude would. `maxCells` caps the id raster (2^23 cells, 32 MB, by default); its resolution changes the speed, never the result.

`await zones.aggregate(points, {agg, timeWindow, selection})` returns one value per zone: `'count'` (of the points, or of the non-NaN values when the points have values), `'sum'`, `'min'`, `'max'` and `'mean'` of the values (NaN for a zone without any), or `'count_cat'`, `points.ncat` counts per zone with the categories of one zone next to each other. Only the points in the half-open `timeWindow` and in `selection` (a `Selection`, from a lasso or `pts.query`) count. `await zones.locate(points)` gives the first zone containing each point, -1 for none, `zones.zonesAt(x, y)` the zones containing one point, and `zones.destroy()` frees the WASM memory.

The exact edge test needs float64, which WebGPU shaders lack, so zonal aggregation runs on datashader-wasm: import `@holoviz/datashader-js/wasm` (or use a `-wasm` bundle) and upload the points with `{backend: 'wasm'}`. Points on the WebGPU, worker or JS CPU backends throw `NotSupportedError`. Points with map coordinates are kept in float64 and follow the edge rule exactly; `'cartesian'` points are stored as float32 offsets from their origin, so a point within float32 rounding of an edge can land on either side of it.

`decodeZonal(bytes)` reads the answer of `datashader_rs.AggregationService.handle_zonal` (an aggregate frame with one column per zone) into `{values, agg, ncat, id}`, `values` laid out as `zones.aggregate` returns them, and `zonalColors(values, {agg, ncat, how, cmap, span, colorKey})` colours each zone as `shade` colours pixels, four bytes per zone.

### ZonalLayer

`ZonalLayer` (from `@holoviz/datashader-js/deckgl`, or `createZonalLayer({CompositeLayer, SolidPolygonLayer, PathLayer})` with your own deck.gl, as for `DatashaderLayer`) draws the polygons of `data` as a choropleth coloured by the points inside them:

```js
import { ZonalLayer } from '@holoviz/datashader-js/deckgl';
import '@holoviz/datashader-js/wasm';

new ZonalLayer({
  id: 'districts',
  data: districts,                         // GeoJSON, or GeoArrow buffers
  points: { lon, lat, fare, time },        // columns, uploaded once
  x: 'lon', y: 'lat', values: 'fare', time: 'time',
  agg: 'mean', timeWindow: [start, end],
  cmap: 'fire', how: 'eq_hist',
  pickable: true,
});
```

`points` is an object of columns (or deck.gl's `{length, attributes}`), named by `x`, `y`, `values`, `category` (codes or labels, with `categories` names) and `time` (in `timeUnit`), with `coordinates` saying what x and y are (`'lnglat'` by default); the layer uploads them to datashader-wasm once. Resident `Points` uploaded with `{backend: 'wasm'}` work too. `selection` limits the values to some rows, for example the `selection` a `DatashaderLayer` over the same rows reports to `onSelect` (in server mode, `predicates` are sent to the server instead). `zoneCoordinates` says what the polygon vertices are (`'lnglat'` by default). A new `agg`, `timeWindow` or `selection` recomputes the values; a new `how`, `cmap`, `span`, `color_key`, `alpha` or `min_alpha` only recolours them. Shading follows `DatashaderLayer`: counts of 0 and NaN values are empty and drawn in `nullColor` (a faint grey by default), and `count_cat` mixes the `color_key` colours. `stroked`, `lineColor` and `lineWidth` (pixels) style the outlines, and `onValues` receives each new set of values.

With `pickable: true`, `info.object` of a hover or click is `{index, feature, agg, value}` for the zone under the pointer, with `counts` and `categories` (name to count) for `count_cat`, so a tooltip needs no lookup of its own: `getTooltip: ({object}) => object && object.feature.properties.name + ': ' + object.value`.

For points that stay on a server, pass `zonalSource` instead of `points`: an async function that receives `{id, zones, reduction, column, time_window, time_unit, predicates}` (`zones` is the layer's `zonesName`) and answers with the bytes of `AggregationService.handle_zonal(request)` for polygons registered with `add_zones(name, polygons)`. Answers to requests older than the latest are dropped. Server mode needs no WASM, so the layer works from `dist/datashader-deckgl.min.mjs` too. [examples/zonal/index.html](https://github.com/philippjfr/datashader-rs/blob/main/examples/zonal/index.html) colours a synthetic city's districts by a week of synthetic trips, with a time slider.

## Browser requirements

WebGPU needs a secure context (https or localhost) and a browser that ships it: Chrome and Edge 113+, Safari 26+, Firefox 141+ on Windows (other platforms behind a flag). Without WebGPU everything runs on the CPU backends; the JS loop needs only ES2022 and the WASM backend any browser with WebAssembly. `shadeToCanvas` needs WebGPU; `shade` works everywhere.

Points per column and grid size are capped by the adapter's `maxStorageBufferBindingSize` (`gpuInfo()` reports it; commonly 128 MiB to 4 GiB, so 32M to 1G points). Very large `count_cat` grids are capped by `memoryLimit` (512 MiB by default).

## License

BSD-3-Clause
