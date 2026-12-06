# Changelog

## 0.1.0 (unreleased)

First release.

- `mixing::summary`: what the predominance or entropy shading needs of a count_cat aggregate (`SummaryKind::Predominance`: totals, totals minus the largest counts and dominant categories; `SummaryKind::Entropy`: totals and 12-bit entropies), sent by the aggregate wire format as the new reductions `predominance` and `entropy_count`, and `predominance::shade_summary_predominance` and `shade_summary_entropy` to shade them.
- `pyramid::Pyramid`: the whole dataset aggregated once onto a square `2^bits` grid and pooled 2x2 into every coarser level (count, sum, min, max, mean, count_cat), each level bit for bit what `aggregate` gives on its canvas; `query` returns the cells covering a view from the finest level no finer than a pixel, so wide views cost a copy of cells instead of a pass over the points.
- `arrow::read_ipc` behind the `arrow` feature: a dependency-free Arrow IPC stream and file reader that locates each column's buffers without copying, with typed access (`Ipc::column`, `Ipc::codes`) that borrows single aligned chunks.
- `aggregate` for `count`, `sum`, `mean`, `min` and `max` and `count_cat` for per-category counts over `f32` or `f64` points, with datashader's pixel mapping, so counts, minima and maxima match `ds.Canvas.points` exactly.
- `shade` and `spread` modules: `shade`, `shade_categorical`, `normalize`, `set_background`, `spread`, `spread_image`, `dynspread` and `dynspread_image`, with the same pixels as datashader's transfer functions.
- Multi-threaded aggregation with rayon behind the default `parallel` feature, with an automatic choice between per-thread canvases and a tiled pass, for `aggregate` and `count_cat` alike.
- Without default features, no dependencies and support for `wasm32-unknown-unknown`.
- `selection::Selection`, a row bitmask with set operations, iteration and a compact versioned wire encoding (`docs/selection-format.md`) whose decoder rejects lengths above a caller-supplied row count before allocating, and `selection::select` for predicate selections (`gt`, `ge`, `lt`, `le`, `between`, `isnan`, `notnan`, `in`) over float and 8 to 64-bit integer columns, with exact integer comparisons.
- `index::GridIndex`, a Morton-ordered grid spatial index with box, polygon (multipolygons with holes, even-odd rule), radius and k-nearest queries writing into a `u64` selection bitmask.
- `index::RowOrder`, the Morton row permutation of a `GridIndex`: reorder columns at load with `apply` so spatial selections become runs and encode compactly (a 30% lasso over 1e8 rows: 12.5 MB to 55 KB), and translate selections with `to_original`/`to_sorted`.
- Selection statistics on the CPU: `selection::column_stats` (count, NaN count, sum, mean, min, max), `category_counts`, `histogram` (numpy's bins) and the per-pixel `aggregate_selected` and `count_cat_selected`, which give the same grids as aggregating only the selected rows. They skip empty words of the mask, so a 1% selection of 1e8 rows summarizes a column in 2.5 ms on 24 threads.
- `Axis::browser` and `Canvas::browser` bin float32 offsets from a float64 origin with datashader.js's float32 arithmetic, so a server aggregating with the browser's origin gets the browser's aggregate cell for cell.
- Robust colour spans: `selection::quantiles` and `selection::percentile_span` over a column and selection, and `shade::cell_quantiles` and `shade::percentile_span` over aggregate cells, exact against `numpy.nanquantile` without sorting or copying the data.
- `predominance::shade_predominance` and `shade_entropy` shade a `count_cat` aggregate in OKLab: lightness from the total normalised with `how`, hue and chroma from the dominant category and its purity (or a colormap at the entropy), with chroma reduced into the sRGB gamut. Wire format reduction codes 6 and 7 carry entropy and purity.
