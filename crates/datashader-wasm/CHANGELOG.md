# Changelog

Released on npm only (the Rust crate has `publish = false`; Rust users depend on `datashader-core`).

## Unreleased

- Points in polygons: `new Zones(coords, ringOffsets, polygonOffsets, multipolygonOffsets, coordinates, maxCells)` and `Points.zonal(zones, agg)` and `Points.zonalSelected(selection, zones, agg)` (which borrows the selection) return one count, sum, mean, min or max (or per-category counts) per polygon as a `Float64Array`; `Points.locateZones(zones)` gives each point's first polygon.
- Time windows: `Points.setTimes(BigInt64Array, unit, start)` stores an int64 time column (NaT for unwritten rows), `selectTime(start, end, unit)` returns the rows of a half-open window as a `Selection` for `aggregateSelected`, and `timeUnit` and `timeRange()` describe the column.
- `shadeColorSum` and `shadeCategorical` agree for negative fractional baselines and reject non-finite `colorBaseline` values; categorical shading with a fractional `colorBaseline` (either sign) can differ by one channel LSB from 0.3.0. `summaryOfCells` combines shards before scaling overflowing pixel totals to fit in `uint32`, keeping nonzero categories present.
- `new Points(length, dtype, hasValues, ncat, coordinates)`: `coordinates` `'lnglat'` projects longitude and latitude to Web Mercator metres in `setX` and `setY`, and `'lnglat'` and `'mercator'` store float64, so street-level views bin exactly. `projectRanges(coordinates, x0, x1, y0, y1)` projects ranges given in degrees and `lngLatToMeters(values, latitude)` one column.
- `Points.selectGeometry(shape, out, strict, rangeCoordinates)` selects by a GeoJSON object or string, WKT string or WKB `Uint8Array`, holes and multipolygons included (in degrees over points stored in metres with `rangeCoordinates: 'lnglat'`), and `parsePolygon(shape)` returns its interleaved `coords` and `ringOffsets` for `selectPolygon` or the GPU.
- `Points.selectRadiusMeters(lon, lat, meters, coordinates)`: a great-circle radius on lon/lat (`'lnglat'`) or Web Mercator (`'mercator'`) points. Points created with `'lnglat'` or `'mercator'` coordinates always use their stored metres.
- `Tracks`: paths from points grouped by track id, ordered by time and broken at `maxGap` and `maxJump`, aggregated as lines (`aggregate`, `aggregateF64`, `countCat`, with `'count_tracks'` for tracks per pixel) and selected whole (`selectBox`, `selectPolygon`, `selectRadius`, `expand`, `rows`, `selectedIds`, `withIds`); `aggregateSelected`, `aggregateSelectedF64` and `countCatSelected` draw only the selected tracks, and `nearest` and `summary` describe them.

## 0.3.0 (2026-12-30)

- `downsampleF64`, `downsampleF32`, `downsampleX32Y64` and `downsampleX64Y32`: 1D time-series downsampling (`lttb`, `minmax`, `m4`, `minmax-lttb`) returning `Uint32Array` row indices, with optional `x` (implicit `0..n`), `xMin`/`xMax` binary-search slicing with boundary neighbours, `minmaxRatio` and NaN-gap preservation.

## 0.2.0 (2026-12-19)

- Published as `@holoviz/datashader-wasm`. The unscoped `datashader-wasm` package on npm is deprecated and gets no further releases.
- `Histogram.rebin` counts a resident column over changing ranges, with optional categories and weights.
- `decompressZstd(payload, expectedBytes)` decodes the zstd payload of an aggregate wire frame (codec 2, one or more frames) and rejects corrupt, truncated or oversized streams. `compiledModule()` returns the compiled `WebAssembly.Module`, which datashader-js's decode Worker instantiates to decode zstd off the main thread. The decoder adds 78 KB to the .wasm (29 KB gzipped).

## 0.1.0 (2026-12-09)

First release.

- `labelAnchors`, `labelParents` and `placeLabels`: datashader-core's `cluster_labels` over flat typed arrays.
- `aggregate('predominance', ...)` and `aggregate('entropy_count', ...)` build the summaries of count_cat that the predominance and entropy shadings need without the count_cat aggregate (datashader-core's `category_passes`); `Points.categoryCells` and `summaryOfCells` build them from row shards.
- `aggregate('color_sum', ...)` with `Points.setColorKey`: colour sums of count_cat in four planes, shaded by `shadeColorSum`; `Points.cellCounts` counts the categories of one pixel from the points.
- `Points` columns allocated in WASM memory (`float32` offsets from a `float64` origin, or `float64`), with optional values and category codes, written in chunks or through live views.
- `aggregate` for `count`, `sum`, `mean`, `min`, `max` and `count_cat`, returning typed arrays, plus `aggregateF64`.
- `shade`, `shadeCategorical`, `spreadImage`, `spreadAggregate`, `dynspreadImage`, `dynspreadAggregate` and `setBackground`, matching datashader's transfer functions pixel for pixel.
- A `--target web` module for browsers, bundlers and Node, and a `datashader-wasm/inline` entry with the `.wasm` embedded.
- `Selection` with set operations, live `Uint32Array`/`BigUint64Array` views of its words and the shared wire encoding (`Selection.decode(bytes, maxLength)`), and `Points.select` for predicates on the x, y, values and category columns.
- Spatial selection on `Points`: `selectBox`, `selectPolygon` (rings with GeoArrow offsets), `selectRadius` into a `Uint32Array` bitmask, and `nearest`.
- `RowOrder` (from `Points.rowOrder()` or `RowOrder.fromOrder`) to reorder columns by location so spatial selections encode compactly, with `apply` for typed arrays and `toOriginal`/`toSorted` for selections.
- `Points.columnStats`, `categoryCounts` and `histogram` over the rows of a `Selection`, and `aggregateSelected`/`aggregateSelectedF64` to aggregate only those rows.
- `aggregateInto` and `aggregateSelectedInto` write an aggregate (also `count_split`) into a caller's typed array, for callers that reuse buffers instead of touching a fresh one per frame.
- Float32 points bin with datashader.js's float32 rule, so the WASM and JS CPU backends agree cell for cell, also for points within float32 rounding of a pixel edge.
- `Points.quantiles` and `Points.percentileSpan` over a column and selection, and `percentileSpan` over aggregate cells, for robust colour spans.
- `shadeLightness` shades count_cat with the OKLab predominance or entropy shading of datashader-core.
