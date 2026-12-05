# datashader-wgpu

[Datashader](https://datashader.org)'s 2D point aggregation on any GPU through [wgpu](https://wgpu.rs): Vulkan, Metal and DX12 natively and WebGPU in the browser, from one set of WGSL kernels. Points are uploaded once as `f32` and aggregated into a `(height, width)` grid with `count`, `sum`, `mean`, `min`, `max` or `count_cat`, using the canvas, reduction and output types of [datashader-core](https://crates.io/crates/datashader-core).

```rust
use datashader_wgpu::{aggregate, Canvas, Context, Points, Reduction};

let ctx = Context::new()?;
// Resident points serve any number of views.
let points = Points::new(&ctx, &x, &y, Some(&values))?;
let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 800, 600)?;
let (grid, report) = aggregate(&ctx, &points, Reduction::Mean, &canvas)?;
```

- The kernels are the WGSL of [datashader-wgsl](../datashader-wgsl), shared with datashader-js's WebGPU backend.
- The pixel mapping follows datashader, computed in `f32` on the GPU relative to the view after shifting coordinates to the data's minimum in `f64`. A point within `f32` rounding of a bin edge can land one bin away from datashader's result. Each offset's `f32` residual is uploaded too (when not exact) and read for views whose bins are narrower than the `f32` spacing of their offset, so deep zooms far from the data's minimum keep their resolution. Counts, `count_cat`, minima and maxima are otherwise exact.
- WGSL has no float atomics, so sums and means accumulate in 96-bit fixed point from three `u32` atomics: exact for the values quantized to `max|value| / 2^62`, and the same on every run. Values down to `max|value| * 2^-38` keep full `f32` precision.
- Requests that would exceed `Context::memory_limit()` (2 GiB by default) or the device's buffer limits fail with `Error::Memory` before anything is allocated. Points are dispatched in chunks of at most 2^22.
- `Selector::select` gives the rows of resident `Points` inside a box, circle or polygon (datashader-core's `Rect`, `Circle` and `Polygon`, same rules) as a `Selection`, one compute pass per query. Polygons have at most 65536 edges.
- On wasm32 use the `_async` functions; the blocking ones need `pollster` and exist natively only.

This crate is an experiment for the backend decision and is not published.

## License

BSD-3-Clause
