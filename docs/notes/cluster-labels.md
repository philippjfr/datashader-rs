# Cluster labels (E4)

`DatashaderLabels` lays out labels in four steps on every view change, throttled to one layout
per 80 ms while the view moves:

1. A coarse `count_cat` of the view (`cell_size` = 8 CSS px per cell, so about 120 x 90 cells
   for a 1000 x 750 plot) on the DatashaderRenderer's backend, from its resident points when
   the label column is its `category`, else from a second upload with the label codes.
2. `datashader_core::cluster_labels::anchors` (WASM): per category, a separable box blur
   (radius 1, twice), a cut at 15% of the category's peak, 8-connected components, and an
   anchor at each component's peak (refined to the density-weighted centre of the 3x3 around
   it) when the component has at least 10% of the category's visible rows, 10 rows, and 20% of
   all rows in its cells. Previous anchors are kept while their cell is still in the component
   at half its peak or more.
3. Text measured with canvas `measureText`.
4. `place` (WASM): greedy in order of rows, previous offset first, then centred, then the eight
   neighbouring positions; rejected when out of the view, within `gap` of a placed box, or
   (offset) covering a placed label's anchor.

The hierarchy (`fine_by`) maps each fine category to the coarse one most of its rows have
(`parents`, computed once per data change) and replaces a coarse group by its fine categories
when its components cover 20% of the grid.

## Timings

`manual_tests/labels/bench_labels.py`, Cao et al. 2020 UMAP (CELLxGENE), 77
`Main_cluster_name` categories, plot 1000 x 750, label grid 122 x 90, 12 steps of zoom and pan,
Apple Silicon laptop (Metal), headless Chromium, 2026-12-08. Median / p90 ms per layout:

| points | backend | grid (count_cat) | anchors | place | total |
|---|---|---|---|---|---|
| 1,000,000 | WebGPU | 9.6 / 11.5 | 1.6 / 3.0 | 0.1 / 0.2 | 12.3 / 13.7 |
| 1,000,000 | WASM | 2.0 / 3.7 | 1.4 / 2.5 | 0.1 / 0.2 | 3.6 / 6.1 |
| 1,000,000 | JS CPU | 2.5 / 5.3 | 1.3 / 3.1 | 0.1 / 0.2 | 3.9 / 9.2 |
| 4,062,980 | WebGPU | 11.2 / 14.7 | 2.9 / 7.0 | 0.2 / 0.3 | 16.8 / 19.4 |
| 4,062,980 | WASM | 9.4 / 14.2 | 2.3 / 6.7 | 0.1 / 0.3 | 13.8 / 18.6 |
| 4,062,980 | JS CPU | 15.5 / 21.0 | 2.5 / 7.0 | 0.2 / 0.2 | 17.9 / 29.2 |

On WebGPU the grid step is dominated by the readback (`mapAsync`) of the 122 x 90 x 77 counts,
not by the aggregation. The first 1M rows of the file cover only some tissues, so most of the
1M zoom steps land on sparse areas with few labels.

## Server mode (E4b)

Where the browser holds no rows (server mode outside a `resident_region`), step 1 and 2 run on
the server: the browser sends `label_request` (view, grid size, previous anchors in data
coordinates) instead of aggregating, Python counts the grid with the AggregationService
(`count_cat` at the label grid size, from the renderer's `origin`, so the same float32 binning as
the browser) and runs `cluster_label_anchors`, and the browser measures and places the answer.
It is a separate message rather than part of the aggregate frame: the label grid is coarser than
the frame, it needs the label columns rather than the shaded one, and the frame's wire format
stays as it is. One request is in flight at a time; a response for another id is ignored, and an
answer to the last request repeated by `refresh()` with other anchors lays the labels out again.
The rows of a box streaming into the source do not ask again.

`test_server_labels.py` compares the browser's anchors with the server's for the same view and
grid on WebGPU, WASM and JS CPU (200k points, 6 views incl. a fine level): equal in level,
category, count, cells and position.

## Not done

- The WASM worker backend is not registered by the Bokeh extension, so the WASM numbers above
  are for the main-thread WASM backend.
