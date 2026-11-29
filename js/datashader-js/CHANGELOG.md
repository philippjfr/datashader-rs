# Changelog

## 0.1.0 (unreleased)

First release.

- `Canvas.points` for `count`, `sum`, `mean`, `min`, `max` and `count_cat` on WebGPU, with a JS CPU fallback, matching datashader cell for cell apart from points within float32 rounding of a pixel edge.
- Resident points (`upload`) and GPU-resident aggregates for interactive pan and zoom without readback.
- `shade` and `shadeToCanvas` with datashader's `eq_hist`, `linear`, `log` and `cbrt` normalizations, colormaps and categorical colour keys, plus `spread` and `dynspread`.
- An opt-in WASM CPU backend (`datashader-js/wasm`) built on datashader-wasm, and a backend registry for custom backends.
- Device-loss handling with `onDeviceLost` and `fallbackBackend`.
- ES modules with TypeScript declarations, and self-contained bundles with and without the WASM backend.
