# Changelog

## 0.1.0 (unreleased)

First release.

- `count`, `sum`, `mean`, `min` and `max` aggregation on Apple GPUs through Metal, using datashader-core's canvas, reduction and output types.
- Resident `Points` that are uploaded once and aggregated for any view, with an origin offset that keeps deep zooms precise in `f32`.
- Memory limits checked before anything is allocated, and work split into bounded command buffers.
- Compiles to an empty library on platforms other than macOS.
