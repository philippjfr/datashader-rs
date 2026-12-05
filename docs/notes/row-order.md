# Morton row order: compact spatial selections (2026-12-05)

A lasso over rows in their original order selects rows spread over the whole bitmask, so the
v1 wire format falls back to bitmap chunks: 12.5 MB per update at 1e8 rows. `RowOrder`
(`datashader_core::index::RowOrder`, `datashader_rs.RowOrder`, `Points.rowOrder()` and
`RowOrder` in datashader-wasm) is the permutation of a `GridIndex`: rows sorted by their
Morton cell key, original order within a cell, rows with a NaN or infinite coordinate last.
Applied to every column at load, the same lasso selects a few long runs per block of cells
and encodes in run chunks.

The order costs 4 bytes per row. An index rebuilt over the reordered coordinates has the
identity permutation. Selections translate between the numberings with
`to_original` (a scatter over the selected rows) and `to_sorted` (a parallel gather of
every row's bit).

## Benchmark

`cargo run -p datashader-core --release --example row_order_bench -- 10000000 100000000`

Desktop, Ryzen 9 5900X (12 cores, 24 threads), 64 GB, Linux. Uniform f32 points in the unit
square; 64-vertex wobbly lassos of 1% and 30% area. Two runs from two builds with identical
data checksums (x `d054f4b0900cb4bb`, y `c0dc23a655e40948` at 1e8); the benchmark checks that
`to_original` and `to_sorted` map the two selections onto each other exactly. Timings
are medians of 11 (1e7) or 5 (1e8) runs from the second run.

Cost of the order:

| step | 1e7 ms | 1e8 ms |
|---|---|---|
| `RowOrder::morton(x, y)` | 54.3 | 496.1 |
| `apply`, one f32 column | 11.3 | 215.1 |
| `GridIndex::new`, original rows | 38.9 | 307.8 |
| `GridIndex::new`, sorted rows | 27.5 | 242.8 |
| order memory | 40 MB | 400 MB |

Encoded size of the selection (v1 wire format) and the time of the operations around it:

| n | lasso | raw bitmask | original order | Morton order | ratio | query orig / sorted ms | encode orig / sorted ms | to_original ms | to_sorted ms |
|---|---|---|---|---|---|---|---|---|---|
| 1e7 | 1% | 1.25 MB | 200 KB | 4 KB | 56x | 0.9 / 0.3 | 0.8 / 0.08 | 0.6 | 1.4 |
| 1e7 | 30% | 1.25 MB | 1.25 MB | 19 KB | 65x | 2.8 / 1.1 | 0.3 / 0.16 | 5.0 | 1.6 |
| 1e8 | 1% | 12.5 MB | 2.0 MB | 11 KB | 184x | 2.5 / 1.3 | 7.4 / 0.70 | 6.0 | 19.7 |
| 1e8 | 30% | 12.5 MB | 12.5 MB | 55 KB | 228x | 22.9 / 14.3 | 3.3 / 0.98 | 64.3 | 20.1 |

Queries get faster too: over sorted rows a block of the index is a contiguous range of rows,
so bulk-setting inside blocks writes whole words in order.

The remaining bytes are the boundary cells, where rows within a cell are in original order,
and the run headers: one run per maximal span of selected cells in Morton order. A finer grid
(`morton_with_cells`) orders rows within what would be one default cell, but the grid is
capped at 2^24 cells, which at 1e8 is about the default already.
