# datashader-core

[Datashader](https://datashader.org)'s 2D point aggregation in pure Rust. Points are binned onto a fixed canvas and reduced per pixel with `count`, `sum`, `mean`, `min`, `max` or a per-category count, giving the same grid as `ds.Canvas(...).points(df, 'x', 'y', agg)` with linear axes.

```rust
use datashader_core::{aggregate, Canvas, Options, Reduction};

let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 600, 400)?;
let grid = aggregate(Reduction::Mean, &x, &y, Some(&values), &canvas, &Options::parallel())?;
assert_eq!(grid.shape(), [400, 600]);
let means: &[f64] = grid.data.as_f64().unwrap(); // row-major, NaN where empty
```

- Inputs are `f32` or `f64` slices. Coordinates are mapped to pixels in `f64` exactly as datashader does (`int(v * scale + translate)`, inclusive bounds, the upper bound folded into the last bin), so counts, minima and maxima match datashader bit for bit.
- NaN or out-of-range coordinates are dropped and NaN values are skipped. `count` returns `u32` cells; the other reductions return `f64` with NaN for empty cells.
- `count_cat` counts per category from integer codes into a `(height, width, ncat)` grid, like `ds.by('cat', ds.count())`.

The `shade` and `spread` modules turn aggregates into images like datashader's `tf.shade` (linear, log, cbrt and eq_hist with colormaps or alpha ramps, and categorical colour mixing), `tf.spread`, `tf.dynspread` and `tf.set_background`, following numpy's arithmetic so the pixels match datashader's.

The `downsample` module provides 1D time-series downsampling (`lttb`, `minmax`, `m4`, `minmax_lttb`) over ascending `f32`/`f64` `x` (or implicit `0..n`) and `y`, with binary-search `x_range` slicing, NaN-gap preservation, `lttb` matching HoloViews' NumPy `_lttb` and the other three matching tsdownsample apart from two documented boundary rules, full-slice sortedness validation (`SortedSlice` to validate once across repeated zooms) and rayon parallelism for `minmax`, `m4` and `minmax_lttb`.

## Features

- `parallel` (default) runs calls with `Options::parallel()` on rayon's thread pool. An automatic strategy picks between per-thread canvases and a tiled pass that bins points into stripes, based on canvas size, point count and how spread out the points are.
- `parquet` adds a dependency-free Parquet writer and reader (`parquet::Writer`, `parquet::read_layout`) for uncompressed files whose numeric values are 64-byte aligned, so a memory-mapped row group can be read in place.
- Without default features the crate has no dependencies and builds for `wasm32-unknown-unknown`.

The Python package [datashader-rs](https://pypi.org/project/datashader-rs/) wraps this crate for numpy arrays.

## License

BSD-3-Clause
