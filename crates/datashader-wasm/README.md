# datashader-wasm

[Datashader](https://datashader.org)'s 2D point aggregation compiled to WebAssembly, for browsers and Node. Points are binned onto a canvas and reduced per pixel with `count`, `sum`, `mean`, `min`, `max` or a per-category `count_cat`, with the same pixel mapping as `ds.Canvas(...).points(df, 'x', 'y', agg)`.

It is the WASM CPU backend of [datashader-js](https://www.npmjs.com/package/@holoviz/datashader-js) and can be used on its own. The Rust code lives in [datashader-core](https://crates.io/crates/datashader-core); this package adds the JavaScript bindings, about 30 KB gzipped.

```sh
npm install @holoviz/datashader-wasm
```

## Usage

```js
import init, { Points } from '@holoviz/datashader-wasm';

await init(); // fetches datashader_wasm_bg.wasm next to the module

// Allocate once in WASM memory and write the columns.
const pts = new Points(x.length, 'float32', /* hasValues */ true);
pts.originX = xMin; // float32 points are stored as offsets from a float64 origin
pts.originY = yMin;
pts.setX(x);        // any numeric typed array or Array; the origin is subtracted
pts.setY(y);
pts.setValues(v);

// Aggregate as often as needed, for any view and canvas size, without copying the points.
const counts = pts.aggregate('count', x0, x1, y0, y1, 800, 600); // Uint32Array
const means = pts.aggregate('mean', x0, x1, y0, y1, 800, 600);   // Float32Array

pts.free();
```

Results are row-major JavaScript typed arrays of `height * width` cells with row 0 at `yMin`: a `Uint32Array` for `count` (0 where empty) and a `Float32Array` for the others (NaN where empty). `aggregateF64` returns a `Float64Array` instead, the precision the values are computed in. They are copies, so they stay valid after `free()`.

### Points

`new Points(length, dtype = 'float32', hasValues = false, ncat = 0, coordinates = 'cartesian')` allocates the columns; all coordinates start as NaN, so unwritten points are dropped.

- `'float32'` halves the memory. Coordinates are stored as `value - origin`, subtracted in float64, which keeps their resolution for data far from zero (timestamps, projected coordinates). Range bounds are rounded to float32 the same way, so points on a bound stay inside. Set `originX`/`originY` before writing, usually to the data minimum.
- `'float64'` stores coordinates and values as given and matches datashader on float64 data bit for bit (sums and means up to summation order).
- `hasValues` adds the values column needed by `sum`, `mean`, `min` and `max`. With values, `count` counts only the points whose value is not NaN, like `ds.count('v')`.
- `ncat > 0` adds an `Int32Array` of category codes for `count_cat`; codes outside `[0, ncat)` are skipped.

- `coordinates` (the fifth argument) is `'cartesian'` by default, `'mercator'` for Web Mercator metres or `'lnglat'` for longitude and latitude in degrees, which `setX` and `setY` project to metres with datashader's `lnglat_to_meters` formula. Both need, and default to, `'float64'`, so street-level views bin exactly. Ranges stay metres; `projectRanges('lnglat', x0, x1, y0, y1)` converts ranges in degrees.

`setX(src, start = 0)`, `setY`, `setValues` and `setCategories` copy into the columns from index `start`, so large inputs can be written in chunks. `x()`, `y()`, `values()` and `categories()` return live views into WASM memory for writing without a temporary copy. A view is detached when WASM memory grows, which any allocation can trigger, so take it right before writing and don't keep it:

```js
const xs = pts.x();
for (let i = 0; i < n; i++) xs[i] = x[i] - pts.originX;
```

`bounds()` returns `[xMin, xMax, yMin, yMax]` of the stored points. `length`, `dtype`, `hasValues`, `hasCategories`, `ncat` and `byteLength` describe the columns.

`setTimes(times, unit, start = 0)` stores an int64 time column (a `BigInt64Array` of `'s'`, `'ms'`, `'us'` or `'ns'` since the epoch; unwritten rows have no time) and `selectTime(start, end, unit)` returns the rows with `start <= t < end` (bigints, undefined for an open side) as a `Selection` for `aggregateSelected`. Bounds are rounded up to the column's unit exactly, as in datashader-core; a sorted column is windowed by binary search. `timeUnit` and `timeRange()` describe the column.

### Aggregating

`aggregate(agg, xMin, xMax, yMin, yMax, width, height, memoryLimit?)`

- `agg` is `'count'`, `'sum'`, `'mean'`, `'min'`, `'max'` or `'count_cat'`.
- Ranges are inclusive on both ends; points on the upper bound go into the last pixel. NaN and out-of-range coordinates are dropped, NaN values are skipped.
- `count_cat` returns a `Uint32Array` of `height * width * ncat` counts with the categories of one pixel next to each other.
- `memoryLimit` caps the size of the aggregate in bytes (default `defaultMemoryLimit()`, 512 MiB, the same as datashader.js).

### Tracks

`new Tracks(x, y, ids, times?, maxGap?, maxJump?, coordinates?)` joins the points that share a track id into paths ordered by `times` and broken where consecutive points are more than `maxGap` apart in time or `maxJump` apart in distance (Web Mercator metres for `'lnglat'` and `'mercator'`). `ids` is a `BigInt64Array`, integer numbers or an `Int32Array` of category codes (negative for missing); `times` a `BigInt64Array`, `Float64Array` or numbers. Rows already grouped and in time order are not reordered.

```js
const tracks = new Tracks(lon, lat, mmsi, timeNs, 1800e9, 50_000, 'lnglat');
const ships = tracks.aggregate('count_tracks', xMin, xMax, yMin, yMax, width, height);
const picked = tracks.selectPolygon(lasso);             // a Selection over tracks
const rows = tracks.rows(picked);                        // every row of those tracks
const highlight = tracks.aggregateSelected(picked, 'count', xMin, xMax, yMin, yMax, width, height);
```

- `aggregate` takes `'count'`, `'sum'`, `'mean'`, `'min'`, `'max'` (of `setValues`, a segment taking the value of its first point) or `'count_tracks'` (tracks per pixel); `countCat` counts segments per category of `setCategories`. The `*Selected` variants draw only the tracks in a selection over tracks.
- `selectBox`, `selectPolygon` and `selectRadius` return the tracks with a segment in the region; `expand` turns a row selection into whole tracks, `rows` a track selection into rows, `selectedIds` gives their ids and `withIds` selects by id.
- `nearest(x, y, maxDist)` and `summary(track)` (`{id, points, parts, first, last, length}`) answer hover.

### Points in polygons

`new Zones(coords, ringOffsets, polygonOffsets, multipolygonOffsets?, coordinates?, maxCells?)` holds polygons (GeoArrow buffers: interleaved vertices and `Int32` offsets) and a raster of their ids; `points.zonal(zones, agg)` returns one value per polygon as a `Float64Array`, and `points.zonalSelected(selection, zones, agg)` counts only the selected rows (the selection is borrowed, free it yourself).

```js
const zones = new Zones(coords, rings, polygons, undefined, 'lnglat');
const counts = points.zonal(zones, 'count');                        // points per polygon
const window = points.selectTime(t0, t1, 'ms');
const mean = points.zonalSelected(window, zones, 'mean');          // only the time window
window.free();
const first = points.locateZones(zones);                            // each point's polygon, or -1
```

- `agg` is `'count'`, `'sum'`, `'mean'`, `'min'`, `'max'` (NaN for a polygon without values) or `'count_cat'` (`ncat` counts per polygon). Points with values count their non-NaN values.
- A point on an edge belongs to the polygon on its right, or above a horizontal edge; overlapping polygons each count it. Points stored as Web Mercator metres (`'lnglat'` or `'mercator'` Points) land in polygons given in degrees where their longitude and latitude would.
- One thread: 1e6 points into 3,000 polygons of 720 vertices take about 9 ms in Node.

### Shading and spreading

```js
import init, { shade, dynspreadImage, setBackground } from '@holoviz/datashader-wasm';

const rgba = shade(counts, width, height, cmap, 'eq_hist'); // cmap: Uint8Array of r, g, b bytes
const { data, px } = dynspreadImage(rgba, width, height, 0.5, 3);
const img = setBackground(data, 'black');
```

- `shade`, `shadeCategorical`, `spreadImage`, `spreadAggregate`, `dynspreadImage`, `dynspreadAggregate` and `setBackground` produce the same pixels as datashader's `tf.shade`, `tf.spread`, `tf.dynspread` and `tf.set_background`.
- Images are `Uint32Array`s of packed straight-alpha RGBA (the byte order of `ImageData`), with row 0 at the bottom of the y range like the aggregates.

### 1D downsampling

`downsampleF64(algorithm, x, y, nOut, xMin?, xMax?, neighbors?, minmaxRatio?)` and `downsampleF32(...)` (or `downsampleX32Y64` and `downsampleX64Y32` for mixed precision; bins and LTTB arithmetic follow each array's dtype) run `lttb`, `minmax`, `m4` or `minmax-lttb` over ascending `x` (pass `undefined`/`null` for implicit `0..n`) and `y`, returning a `Uint32Array` of sorted row indices. NaN values in `y` act as line breaks, keeping one NaN index per interior gap.

Invalid input throws an `Error` with a message saying what is wrong.

### Loading

The main entry is a `--target web` wasm-bindgen module: `await init()` fetches `datashader_wasm_bg.wasm` relative to the module through `new URL(..., import.meta.url)`, which plain browser ESM understands, as do bundlers that treat that pattern as an asset reference, such as Vite, webpack 5 and Parcel. `init({ module_or_path })` takes a URL, a `Response`, bytes or a compiled `WebAssembly.Module` instead, and `initSync({ module })` instantiates synchronously from bytes or a module.

`@holoviz/datashader-wasm/inline` is the same module with the `.wasm` embedded as base64 (about 140 KB of JavaScript, 50 KB gzipped): `await init()` needs no file, for single-file HTML output and bundlers that cannot load binary assets.

In Node:

```js
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { initSync, Points } from '@holoviz/datashader-wasm';

const wasm = createRequire(import.meta.url).resolve('@holoviz/datashader-wasm/datashader_wasm_bg.wasm');
initSync({ module: readFileSync(wasm) });
```

Everything runs on the calling thread; run it in a Web Worker to keep a page responsive with many millions of points. WASM memory grows to the largest set of points and aggregates held at once and is not returned to the system after `free()`.

## License

BSD-3-Clause
