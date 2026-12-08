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
| 1,000,000 | WebGPU | 11.1 / 16.7 | 1.9 / 4.1 | 0.1 / 0.1 | 14.4 / 18.2 |
| 1,000,000 | WASM | 2.2 / 3.4 | 1.0 / 2.4 | 0.0 / 0.1 | 3.0 / 6.4 |
| 1,000,000 | JS CPU | 2.6 / 5.6 | 1.2 / 2.6 | 0.0 / 0.1 | 3.8 / 9.2 |
| 4,062,980 | WebGPU | 15.6 / 18.6 | 2.6 / 7.5 | 0.1 / 0.2 | 19.0 / 23.1 |
| 4,062,980 | WASM | 8.9 / 13.3 | 2.2 / 6.2 | 0.1 / 0.2 | 12.7 / 17.7 |
| 4,062,980 | JS CPU | 15.1 / 20.9 | 2.7 / 6.7 | 0.1 / 0.2 | 17.1 / 27.8 |

On WebGPU the grid step is dominated by the readback (`mapAsync`) of the 122 x 90 x 77 counts,
not by the aggregation. The first 1M rows of the file cover only some tissues, so most of the
1M zoom steps land on sparse areas with few labels.

## Not done

- Server aggregation: the browser does not hold the rows, so no labels are drawn. The
  AggregationService could return anchors with each frame (`datashader_rs.cluster_label_anchors`
  on a coarse `points_count_cat`), placed in the browser.
- The WASM worker backend is not registered by the Bokeh extension, so the WASM numbers above
  are for the main-thread WASM backend.
