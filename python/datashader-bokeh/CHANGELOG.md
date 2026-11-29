# Changelog

## 0.1.0 (unreleased)

First release.

- `DatashaderRenderer`, a Bokeh renderer that aggregates and shades points in the browser with datashader-js on WebGPU, falling back to the CPU, and re-aggregates on every pan and zoom.
- `count`, `sum`, `mean`, `min` and `max` with datashader's normalizations and colormaps.
- A prebuilt BokehJS extension that bundles datashader-js, so saved HTML is self-contained and installing needs no Node.js. Built for Bokeh 3.10.
