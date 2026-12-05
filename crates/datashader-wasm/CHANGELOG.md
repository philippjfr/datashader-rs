# Changelog

The crate on crates.io and the package on npm are released together under the same version.

## 0.1.0 (unreleased)

First release.

- `Points` columns allocated in WASM memory (`float32` offsets from a `float64` origin, or `float64`), with optional values and category codes, written in chunks or through live views.
- `aggregate` for `count`, `sum`, `mean`, `min`, `max` and `count_cat`, returning typed arrays, plus `aggregateF64`.
- `shade`, `shadeCategorical`, `spreadImage`, `spreadAggregate`, `dynspreadImage`, `dynspreadAggregate` and `setBackground`, matching datashader's transfer functions pixel for pixel.
- A `--target web` module for browsers, bundlers and Node, and a `datashader-wasm/inline` entry with the `.wasm` embedded.
