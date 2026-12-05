# Changelog

The crate on crates.io and the package on npm are released together under the same version.

## 0.1.0 (unreleased)

First release.

- `Points` columns allocated in WASM memory (`float32` offsets from a `float64` origin, or `float64`), with optional values and category codes, written in chunks or through live views.
- `aggregate` for `count`, `sum`, `mean`, `min`, `max` and `count_cat`, returning typed arrays, plus `aggregateF64`.
- `shade`, `shadeCategorical`, `spreadImage`, `spreadAggregate`, `dynspreadImage`, `dynspreadAggregate` and `setBackground`, matching datashader's transfer functions pixel for pixel.
- A `--target web` module for browsers, bundlers and Node, and a `datashader-wasm/inline` entry with the `.wasm` embedded.
<<<<<<< HEAD
- `Selection` with set operations, live `Uint32Array`/`BigUint64Array` views of its words and the shared wire encoding, and `Points.select` for predicates on the x, y, values and category columns.
- Spatial selection on `Points`: `selectBox`, `selectPolygon` (rings with GeoArrow offsets), `selectRadius` into a `Uint32Array` bitmask, and `nearest`.
=======
- `Selection` with set operations, live `Uint32Array`/`BigUint64Array` views of its words and the shared wire encoding (`Selection.decode(bytes, maxLength)`), and `Points.select` for predicates on the x, y, values and category columns.
>>>>>>> fe46c10 (Bound selection decoding by a caller-supplied length, compare integer columns exactly, ignore dirty tail bits)
- `RowOrder` (from `Points.rowOrder()` or `RowOrder.fromOrder`) to reorder columns by location so spatial selections encode compactly, with `apply` for typed arrays and `toOriginal`/`toSorted` for selections.
- `Points.columnStats`, `categoryCounts` and `histogram` over the rows of a `Selection`, and `aggregateSelected`/`aggregateSelectedF64` to aggregate only those rows.
- Float32 points bin with datashader.js's float32 rule, so the WASM and JS CPU backends agree cell for cell, also for points within float32 rounding of a pixel edge.
