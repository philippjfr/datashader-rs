# datashader-rs

Fast [datashader](https://datashader.org)-compatible 2D point aggregation, implemented in Rust. It produces the same grids as `ds.Canvas(...).points(df, 'x', 'y', agg)` for explicit ranges and linear axes, from plain numpy arrays, and on macOS it can run the aggregation on the GPU through Metal.

```
pip install datashader-rs
```

## CPU

```python
import numpy as np
import datashader_rs

x, y, v = np.random.default_rng(0).random((3, 10_000_000))

counts = datashader_rs.points_aggregate(x, y, (0, 1), (0, 1), 800, 600, "count")
means = datashader_rs.points_aggregate(
    x, y, (0, 1), (0, 1), 800, 600, "mean", values=v, parallel=True
)
```

- `points_aggregate(x, y, x_range, y_range, width, height, reduction, values=None, parallel=False, strategy="auto")` returns a `(height, width)` array. `reduction` is `count`, `sum`, `min`, `max` or `mean`. `count` returns uint32 with 0 for empty pixels; the others float64 with NaN. `count` with `values` counts only non-NaN values, like `ds.count('v')`.
- `points_count_cat(x, y, codes, ncat, x_range, y_range, width, height, parallel=False)` returns a `(height, width, ncat)` uint32 array from int32 category codes, like `ds.by('cat', ds.count())`. Codes outside `0..ncat` (pandas uses -1 for missing) are skipped.
- Inputs are contiguous float64 arrays. NaN or out-of-range coordinates are dropped and NaN values skipped. The pixel mapping is datashader's, so counts, minima and maxima match exactly; parallel sums and means differ only by summation order.
- The GIL is released while aggregating. `parallel=True` uses all cores; `strategy="auto"` then picks between per-thread canvases and a tiled pass. `auto_strategy(...)` reports its choice.

## GPU (macOS)

```python
import datashader_rs.metal as dm

grid = dm.points_aggregate(x, y, (0, 1), (0, 1), 800, 600, "mean", v)

pts = dm.GpuPoints(x, y, v)  # upload once
grid = pts.aggregate((0.2, 0.4), (0.1, 0.3), 800, 600, "count")  # any view, any canvas
```

`datashader_rs.metal` exists only in macOS wheels and raises `ImportError` elsewhere; `dm.is_available()` tells whether a Metal device can be used. Inputs are float32 or float64 arrays and are aggregated in float32, so a point within float32 rounding of a pixel edge can land in the neighbouring pixel and sums carry float32 rounding. `mapping="offset"` (the default) shifts coordinates to the data's origin in float64 first, which keeps deep zooms precise. Requests larger than `dm.memory_limit()` (2 GiB by default) raise `ValueError` before allocating anything.

## License

BSD-3-Clause
