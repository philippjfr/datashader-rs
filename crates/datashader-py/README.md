# datashader-rs

Fast [datashader](https://datashader.org)-compatible 2D point aggregation, implemented in Rust. It produces the same grids as `ds.Canvas(...).points(df, 'x', 'y', agg)` for explicit ranges and linear axes, from plain numpy arrays, and can run the aggregation on any GPU through Vulkan, Metal or DX12.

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
- Inputs are contiguous float32 or float64 arrays; when x, y and values are all float32 they are aggregated without a conversion. NaN or out-of-range coordinates are dropped and NaN values skipped. The pixel mapping is datashader's, so counts, minima and maxima match exactly; parallel sums and means differ only by summation order.
- The GIL is released while aggregating. `parallel=True` uses all cores; `strategy="auto"` then picks between per-thread canvases and a tiled pass. `auto_strategy(...)` reports its choice.

## Arrow IPC

`read_ipc(source)` reads an Arrow IPC stream or file (bytes, any buffer, or a path, which is memory-mapped) without pyarrow. Columns are numpy arrays that view the input when they are one record batch without nulls, so float32 coordinates go into `points_aggregate` with no copy at all:

```python
table = datashader_rs.read_ipc("cells.arrows")
agg = datashader_rs.points_count_cat(
    table["umap_x"],
    table["umap_y"],
    table.codes("cell_type"),
    len(table.categories("cell_type")),
    (-12, 12),
    (-12, 12),
    800,
    600,
)
```

Dictionary-encoded string columns read as int32 codes with `table.categories(name)` for the strings; nulls become NaN in float columns and -1 in codes. Other column types are listed in `table.names` but raise `TypeError` when read, and compressed IPC is not supported.

## Selections

`SpatialIndex(x, y)` answers box, polygon (lasso), radius and nearest-neighbour queries, `select(values, op, *args)` tests one column (`gt`, `ge`, `lt`, `le`, `between`, `isnan`, `notnan`, `in`), and both return or build a `Selection` bitmask. `query(expr, columns, index=None)` combines them in one expression, the same dicts datashader-js's `Points.query` takes:

```python
sel = datashader_rs.query(
    {"and": [{"polygon": lasso}, {"where": "GENE", "op": "gt", "args": [2.0]}]},
    columns,  # a dict or DataFrame of numeric columns
    index=datashader_rs.SpatialIndex(x, y),
)
```

Parts are `{"where": column, "op": op, "args": [...]}`, `{"box": [x0, x1, y0, y1]}`, `{"radius": [cx, cy, r]}`, `{"polygon": coords}`, `{"rows": selection}`, `{"and": [...]}`, `{"or": [...]}` and `{"not": expr}`. The spatial parts of an `and` run first and its predicates then only test the 64-row blocks they left non-empty, which pays off when rows are stored in spatial order (`RowOrder`).

## Shading and spreading

```python
from datashader.colors import viridis
from datashader_rs import tf

img = tf.shade(counts, cmap=viridis, how="eq_hist")  # (height, width) uint32 RGBA
img = tf.dynspread(img, threshold=0.5, max_px=3, image=True)
img = tf.set_background(img, "black")
```

- `tf.shade`, `tf.spread`, `tf.dynspread` and `tf.set_background` follow `datashader.transfer_functions` and produce the same pixels for uint32, float32 and float64 aggregates (numpy arrays or the xarray aggregates of `ds.Canvas`), including 3D `(height, width, ncat)` count aggregates mixed with a `color_key`. Images are uint32 arrays of packed RGBA like `tf.shade(...).data`.
- `cmap` is a list of colours (names, `'#rrggbb'` or `(r, g, b)`) or a single colour for an alpha ramp; matplotlib colormaps are not supported.
- `spread` and `dynspread` need `image=True` for images, since both images and counts are uint32. `parallel=True` uses all cores in `shade`, `spread` and `dynspread`, with the same result.

## GPU

```python
import datashader_rs.gpu as dg

grid = dg.points_aggregate(x, y, (0, 1), (0, 1), 800, 600, "mean", values=v)

pts = dg.Points(x, y, values=v)  # upload once
grid = pts.aggregate((0.2, 0.4), (0.1, 0.3), 800, 600, "count")  # any view, any canvas
```

`datashader_rs.gpu` runs on [wgpu](https://wgpu.rs) (Vulkan on Linux, Metal on macOS, DX12 or Vulkan on Windows) with the same WGSL kernels as datashader-js's WebGPU backend in the browser. `dg.is_available()` tells whether an adapter can be opened and `dg.device_info()` which one was picked; `VK_ICD_FILENAMES` selects a Vulkan driver, such as lavapipe for software rendering.

- `Points(x, y, values=None, codes=None)` keeps the data on the GPU; `.aggregate(x_range, y_range, width, height, reduction)` and `.count_cat(ncat, x_range, y_range, width, height)` return the same arrays as `points_aggregate` and `points_count_cat`. `dg.points_aggregate` and `dg.points_count_cat` upload and aggregate in one call.
- Inputs are contiguous arrays, all float32 or all float64. Coordinates are mapped in float32 relative to the view, after shifting to the data's minimum in float64 (with each offset's float32 residual kept, so deep zooms far from that minimum stay precise). Values are stored as float32. A point within float32 rounding of a pixel edge can land in the neighbouring pixel; counts and `count_cat` are otherwise exact, and minima and maxima are the float32-rounded values.
- Sums and means accumulate in 96-bit fixed point, so they are deterministic and exact for values quantized to `max|value| / 2^62`.
- Requests larger than `dg.memory_limit()` (2 GiB by default) raise `ValueError` before allocating anything. `timings=True` returns `(grid, dict)` with upload, aggregate, readback and kernel seconds.

`datashader_rs.metal`, the earlier Metal-only backend, has been removed: on macOS `datashader_rs.gpu` runs on Metal, and importing `datashader_rs.metal` raises an `ImportError` that says so.

## License

BSD-3-Clause
