# datashader-metal

[Datashader](https://datashader.org)'s 2D point aggregation on Apple GPUs through Metal. Points are uploaded once as `f32` and aggregated into a `(height, width)` grid with `count`, `sum`, `mean`, `min` or `max`, using the canvas, reduction and output types of [datashader-core](https://crates.io/crates/datashader-core).

```rust
use datashader_metal::{aggregate, ctx, data_origin, Canvas, Mapping, Points, Reduction, Request, Src, Strategy};

let ctx = ctx()?;
let (xs, ys, vs) = (Src::F64(&x), Src::F64(&y), Src::F64(&values));
let (points, _) = Points::new(ctx, &xs, &ys, Some(&vs), Mapping::Offset, data_origin(&xs, &ys), false)?;

// Resident points serve any number of views.
let req = Request {
    red: Reduction::Mean,
    strategy: Strategy::AUTO,
    canvas: Canvas::new((0.0, 1.0), (0.0, 1.0), 800, 600)?,
};
let (grid, timings) = aggregate(ctx, &points, &req)?;
```

- The pixel mapping follows datashader, computed in `f32` on the GPU. `Mapping::Offset` shifts coordinates to the data's origin in `f64` before converting, which keeps deep zooms far from zero precise. A point within `f32` rounding of a bin edge can still land one bin away from datashader's result.
- Sums and means accumulate in `f32` with atomic adds, so they differ from a CPU result by `f32` rounding and are not bit-reproducible between runs. Counts, minima and maxima are exact.
- Requests that would exceed `memory_limit()` (2 GiB by default), the device's `maxBufferLength` or its recommended working set fail with `Error::Memory` before anything is allocated. Work is split into command buffers of at most `chunk_size()` points.
- Kernels are compiled at runtime from source, so neither Xcode nor the offline Metal compiler is needed.

On platforms other than macOS the crate compiles to an empty library.

The Python package [datashader-rs](https://pypi.org/project/datashader-rs/) exposes this crate as `datashader_rs.metal` on macOS.

## License

BSD-3-Clause
