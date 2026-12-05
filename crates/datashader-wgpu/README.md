# datashader-wgpu

[Datashader](https://datashader.org)'s 2D point aggregation on any GPU through [wgpu](https://wgpu.rs): Vulkan, Metal and DX12 natively and WebGPU in the browser, from one set of WGSL kernels. Points are uploaded once as `f32` and aggregated into a `(height, width)` grid with `count`, `sum`, `mean`, `min`, `max` or `count_cat`, using the canvas, reduction and output types of [datashader-core](https://crates.io/crates/datashader-core).

```rust
use datashader_wgpu::{aggregate, Canvas, Context, Points, Reduction, SumMode};

let ctx = Context::new()?;
// Resident points serve any number of views.
let points = Points::new(&ctx, &x, &y, Some(&values))?;
let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 800, 600)?;
let (grid, report) = aggregate(&ctx, &points, Reduction::Mean, &canvas, SumMode::Fixed)?;
```

- The pixel mapping follows datashader, computed in `f32` on the GPU after shifting coordinates to the data's minimum in `f64`. A point within `f32` rounding of a bin edge can land one bin away from datashader's result, and that rounding grows with the distance from the data's minimum: a view whose bins are narrower than the `f32` spacing there collapses onto a few bins, so deep zooms far from the minimum need the points uploaded again. Counts, `count_cat`, minima and maxima are otherwise exact.
- WGSL has no float atomics, so `SumMode::Fixed` (the default) sums in 64-bit fixed point built from two `u32` atomics: exact for the values quantized to `max|value| / 2^30`, and the same on every run. `SumMode::CasF32` is the `f32` compare-and-swap loop of the datashader.js WebGPU backend, kept for comparison; it drops updates under contention and reports them in `Report::dropped`.
- Requests that would exceed `Context::memory_limit()` (2 GiB by default) or the device's buffer limits fail with `Error::Memory` before anything is allocated. Points are dispatched in chunks of at most 2^22 (2^19 for the CAS loop).
- On wasm32 use the `_async` functions; the blocking ones need `pollster` and exist natively only.

This crate is an experiment for the backend decision and is not published.

## License

BSD-3-Clause
