# Changelog

## 0.1.0 (unreleased)

First release.

- `aggregate` for `count`, `sum`, `mean`, `min` and `max` and `count_cat` for per-category counts over `f32` or `f64` points, with datashader's pixel mapping, so counts, minima and maxima match `ds.Canvas.points` exactly.
- `shade` and `spread` modules: `shade`, `shade_categorical`, `normalize`, `set_background`, `spread`, `spread_image`, `dynspread` and `dynspread_image`, with the same pixels as datashader's transfer functions.
- Multi-threaded aggregation with rayon behind the default `parallel` feature, with an automatic choice between per-thread canvases and a tiled pass.
- Without default features, no dependencies and support for `wasm32-unknown-unknown`.
