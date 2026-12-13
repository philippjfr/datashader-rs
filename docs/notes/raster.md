# Regular-grid raster resampling (`Canvas.raster`)

Notes on the `datashader-core` raster resampling implementation (`crates/datashader-core/src/raster.rs`), its Python binding (`datashader_rs.raster`), parity with `datashader 0.19.1`, and CPU benchmarks.

## Parity with datashader 0.19.1

`datashader_core::raster::resample` matches `datashader.Canvas.raster` (`datashader/core.py` and `datashader/resampling.py`) bit for bit for every method, both dtypes and every path (downsampling, upsampling, mixed-axis, 1:1 copy, partial overlap and all four axis orientations), apart from the deliberate differences listed below. No float summation order differs, so there is no tolerance: bilinear interpolation rounds the neighbour differences to the source dtype and `std` rounds the variance to the output dtype before `sqrt`, as datashader's Numba kernels do, and row-streaming accumulation visits source cells in the same order per output cell, so serial and rayon runs also agree bit for bit.

The 48 golden fixtures in `tests/fixtures/parity/raster` and the Python parity tests compare with tolerance 0. `test_random_parity_against_datashader` checks 400 random grids, views, orientations and methods per run (6,000 across 60 seeds locally, all bit for bit), with data around 10 and around 1e4.

datashader computes `var` and `std` of a float64 raster on the float32-cast window and returns float32. `datashader_rs.raster` does the same through `resample_f64_as_f32` (matching `nodata` against the float64 values first, like datashader's mask), so it is a drop-in for `Canvas.raster`. `resample` on an `f64` grid keeps `f64` precision for Rust callers.

### Deliberate differences

- **Variance clamped at 0**: on cells with a single valid sample, datashader's `(wvv_sum * w_sum - wv_sum * wv_sum) / w_sum / w_sum` can round to a tiny negative value (for example `-2.1e-14`), so its `var` is negative and its `std` is `NaN` for a valid cell. `datashader-core` clamps the variance at `0.0`. In mixed-axis resampling (one axis downsampled, the other upsampled) the clamped intermediate is then interpolated into its neighbours, which also differ. Over 400 random float32 `std` cases, 76 differed from datashader (66 of them mixed-axis); with the clamp removed all 400 matched.
- **Fractional-scale `mode`**: `datashader/resampling.py` stores the per-pixel `frequencies` as `uint32`, truncating fractional area weights `wx * wy < 1.0` to `0` on non-integer scales. `datashader-core` accumulates exact area weights in `f64`, as datashader's docstring describes. On integer scale factors every weight is `1.0` and both match bit for bit.
- **View starting inside the last source cell**: when the view's lower bound along an axis falls inside the last source cell (any zoomed-in view that starts in the last row or column), `datashader.utils.get_indices` returns a start index past the end, datashader slices an empty window and fills the whole active region with zeros. `datashader-core` resamples that last cell.
- **`nodata` output fill and mixed-axis masking**: `datashader.Canvas.raster(..., nan_value=v)` writes `v` into empty and padded cells, and its mixed-axis path passes the un-resized source mask into the second pass (corrupting interpolated cells near `nan_value`). `datashader-core` normalizes missing, `nodata` and out-of-bounds cells to `NaN` in every pass, so resampled grids work directly with `tf.shade` and the aggregate wire format.
- **Disjoint view ranges**: when `x_range` or `y_range` does not overlap the source raster, `datashader-core` returns an all-`NaN` grid rather than raising or writing a zero-filled strip.

### Not supported

- **Multi-band rasters** (3D arrays with a band dimension). In the core this is a loop over `resample` per band; the Python side needs the `layer=` selection, per-band dispatch and datashader's `(y, x, band)` output transposition, which was not needed for the first raster glyph.
- **Dask-backed DataArrays**: the wrapper calls `np.asarray`, which computes the whole array; datashader has a chunked `resample_2d_distributed` path.

`mode` uses the same per-pixel search over distinct values as datashader, `O(n^2)` in the number of source cells per pixel. At `16384x16384` to `800x600` with continuous data that is about 560 values per pixel, so `mode` is left out of the default benchmark set (it runs with `--methods mode`).

## Wire format

A resampled raster is a row-major `(height, width)` `float32` or `float64` grid with `NaN` for empty or out-of-bounds cells. It encodes directly with the existing v1 aggregate wire format (`WireReduction::Mean`, `ncat = 0`, `Dtype::F32` or `Dtype::F64`) with no wire format changes needed. For descending-y sources (such as GeoTIFFs), callers flip rows (`grid[::-1]`) before encoding so row 0 corresponds to `y_range[0]`, matching `docs/aggregate-wire-format.md`.

## Benchmarks

Machine: Apple M5 Pro (18 cores, 48 GB unified memory), macOS, exclusive lock (`benchmarks/cpu/bench_raster.py`, best of 5). Both `datashader` (`@ngjit_parallel`, after JIT warmup) and `rust par` (rayon) use all 18 cores; `rust serial` runs on 1 thread. Input is a synthetic `float32` grid with a `NaN` band (`16384x16384` is 1.07 GB).

### Downsampling (float32)

| src | canvas | method | datashader | rust serial | rust par | par speedup |
|---|---|---|---:|---:|---:|---:|
| 4096x4096 | 800x600 | mean | 2.79 ms | 10.73 ms | 1.79 ms | 1.56x |
| 4096x4096 | 800x600 | min | 2.66 ms | 11.02 ms | 1.81 ms | 1.47x |
| 4096x4096 | 800x600 | max | 2.35 ms | 10.71 ms | 1.83 ms | 1.28x |
| 4096x4096 | 800x600 | first | 0.52 ms | 0.96 ms | 0.76 ms | 0.68x |
| 4096x4096 | 800x600 | last | 2.01 ms | 1.01 ms | 0.61 ms | 3.28x |
| 4096x4096 | 800x600 | std | 7.80 ms | 11.26 ms | 1.73 ms | 4.50x |
| 4096x4096 | 800x600 | var | 8.38 ms | 11.70 ms | 1.62 ms | 5.19x |
| 4096x4096 | 800x600 | mode | 15.11 ms | 173.21 ms | 12.75 ms | 1.19x |
| 4096x4096 | 1600x1200 | mean | 3.91 ms | 16.58 ms | 2.31 ms | 1.70x |
| 4096x4096 | 1600x1200 | min | 3.05 ms | 15.53 ms | 2.36 ms | 1.29x |
| 4096x4096 | 1600x1200 | max | 3.02 ms | 15.55 ms | 2.48 ms | 1.22x |
| 4096x4096 | 1600x1200 | first | 1.12 ms | 2.87 ms | 1.00 ms | 1.12x |
| 4096x4096 | 1600x1200 | last | 3.08 ms | 3.09 ms | 1.19 ms | 2.60x |
| 4096x4096 | 1600x1200 | std | 9.43 ms | 20.25 ms | 2.92 ms | 3.23x |
| 4096x4096 | 1600x1200 | var | 8.60 ms | 19.86 ms | 3.06 ms | 2.81x |
| 4096x4096 | 1600x1200 | mode | 11.08 ms | 126.47 ms | 9.66 ms | 1.15x |
| 16384x16384 | 800x600 | mean | 26.15 ms | 121.50 ms | 12.43 ms | 2.10x |
| 16384x16384 | 800x600 | min | 19.87 ms | 105.60 ms | 10.13 ms | 1.96x |
| 16384x16384 | 800x600 | max | 22.18 ms | 106.70 ms | 10.75 ms | 2.06x |
| 16384x16384 | 800x600 | first | 0.67 ms | 1.10 ms | 0.66 ms | 1.02x |
| 16384x16384 | 800x600 | last | 18.30 ms | 1.11 ms | 0.78 ms | 23.39x |
| 16384x16384 | 800x600 | std | 95.11 ms | 111.98 ms | 11.56 ms | 8.23x |
| 16384x16384 | 800x600 | var | 100.69 ms | 112.42 ms | 9.97 ms | 10.10x |
| 16384x16384 | 1600x1200 | mean | 19.83 ms | 130.57 ms | 12.49 ms | 1.59x |
| 16384x16384 | 1600x1200 | min | 16.14 ms | 127.05 ms | 13.34 ms | 1.21x |
| 16384x16384 | 1600x1200 | max | 20.04 ms | 126.62 ms | 12.20 ms | 1.64x |
| 16384x16384 | 1600x1200 | first | 1.25 ms | 3.32 ms | 1.35 ms | 0.93x |
| 16384x16384 | 1600x1200 | last | 15.74 ms | 3.76 ms | 1.25 ms | 12.63x |
| 16384x16384 | 1600x1200 | std | 97.43 ms | 133.17 ms | 12.61 ms | 7.72x |
| 16384x16384 | 1600x1200 | var | 95.03 ms | 139.60 ms | 13.79 ms | 6.89x |

### Upsampling (512x512 float32)

| src | canvas | interpolate | datashader | rust serial | rust par | par speedup |
|---|---|---|---:|---:|---:|---:|
| 512x512 | 800x600 | nearest | 0.43 ms | 0.36 ms | 0.42 ms | 1.03x |
| 512x512 | 800x600 | linear | 0.48 ms | 0.71 ms | 0.44 ms | 1.09x |
| 512x512 | 1600x1200 | nearest | 0.73 ms | 1.10 ms | 0.79 ms | 0.93x |
| 512x512 | 1600x1200 | linear | 0.97 ms | 2.45 ms | 0.87 ms | 1.11x |

### Wire encoding (4096x4096 float32 `mean`, shuffle + deflate level 1)

| canvas | encode | decode | raw | wire | ratio |
|---|---:|---:|---:|---:|---:|
| 800x600 | 7.72 ms | 4.80 ms | 1.92 MB | 1.37 MB | 1.40x |
| 1600x1200 | 7.35 ms | 17.14 ms | 7.68 MB | 5.19 MB | 1.48x |

### Observations

- At `16384x16384` (1.07 GB input), `mean`, `min`, `max`, `var`, and `std` all finish in 10 to 14 ms (~80 to 107 GB/s effective bandwidth). Row-streaming keeps each thread's accumulator in L1 cache and scans source rows linearly.
- `last` scans each cell span in reverse and stops at the first valid sample, turning an `O(scale_x * scale_y)` scan into `O(1)` on non-empty grids (12-23x faster than datashader at `16384x16384`).
- `mode` (measured at `4096x4096` only, about 35 source cells per pixel) runs about as fast as datashader in parallel. `16384x16384` `mode` was not measured.
- `std` and `var` avoid datashader's temporary `source_window.astype('f')` copy (1.07 GB at `16384x16384`), giving 7-10x speedups.
