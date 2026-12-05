# Spatial index: design and benchmarks (2026-12-05)

`datashader_core::index::GridIndex` answers box, polygon, radius and k-nearest queries over
resident points for selections (lane S2).

## Design

- Uniform grid over the extent of the finite points, `2^kx` by `2^ky` cells with about 8
  points per cell, the split chosen to keep cells roughly square. Cells are numbered in
  Morton order with the low bits interleaved and any extra bits of the longer axis on top,
  so every aligned block of `2^b` keys is a rectangle of cells.
- One O(n) counting sort gives a `u32` row permutation and `u32` cell offsets:
  4 bytes per point plus about 0.5 for offsets. Cell keys are computed in parallel with
  rayon under the `parallel` feature; the scatter is serial.
- A query walks the implicit binary tree of key blocks. Each block's rectangle is widened by
  a margin far above the rounding of the cell assignment (1e-6 of a cell plus 64 ulps of the
  coordinates) and classified: inside blocks are bulk-set from the permutation, outside
  blocks skipped, boundary blocks split until they hold 32 points or fewer, whose points are
  tested exactly. Results are identical to a brute-force scan with the same predicate.
- Polygons are any number of rings under the even-odd rule (holes, multipolygons,
  self-intersecting lassos). Point tests use a half-open crossing rule decided by one cross
  product, so points on a shared edge belong to exactly one of two adjacent polygons. Edges
  are bucketed twice: into horizontal strips for point tests and into a 2D grid for block
  classification, each capped at 8 entries per edge. The 2D grid made the 9000-edge
  multipolygon about 1.6x faster than classifying with strips alone.
- kNN is a best-first search over the same blocks with a bounded max-heap; ties at equal
  distance go to the lower row, as a stable sort would.
- `Region` is public: a haversine radius on lon/lat is another implementation of
  `bounds`/`classify`/`contains`.

The index does not own coordinates; queries take the slices it was built from (checked by
length, never read out of bounds).

## Native (Rust)

AMD Ryzen 9 5900X (12 cores), Linux, rustc 1.94, `--release`, one thread per query, other
benchmarks running on the machine at the same time (load average 8 to 11), so single runs
vary by up to 2x. `cargo run -p datashader-core --release --example index_bench -- 1e6 5e6 1e7`.
The scan uses the same strip-accelerated point test, so for the multipolygon it is already
far faster than a naive all-edges scan. 1e7 was run manually after checking 54 GB free.

| data | points | build ms | index MB | lasso | verts | selected | index ms | scan ms | speedup |
|---|---|---|---|---|---|---|---|---|---|
| clustered | 1e6 | 6.4 | 4.5 | 1% | 50 | 9999 | 0.07 | 5.87 | 84x |
| clustered | 1e6 | 6.4 | 4.5 | 10% | 120 | 100000 | 0.33 | 13.35 | 41x |
| clustered | 1e6 | 6.4 | 4.5 | 30% | 200 | 299999 | 1.21 | 20.70 | 17x |
| clustered | 1e6 | 6.4 | 4.5 | multipolygon | 9000 | 265661 | 4.00 | 34.35 | 9x |
| uniform | 1e6 | 6.2 | 4.5 | 1% | 50 | 10000 | 0.07 | 7.65 | 105x |
| uniform | 1e6 | 6.2 | 4.5 | 10% | 120 | 100000 | 0.43 | 13.63 | 32x |
| uniform | 1e6 | 6.2 | 4.5 | 30% | 200 | 299999 | 1.08 | 19.38 | 18x |
| uniform | 1e6 | 6.2 | 4.5 | multipolygon | 9000 | 305031 | 5.67 | 43.72 | 8x |
| clustered | 5e6 | 35.1 | 22.1 | 1% | 50 | 50000 | 0.27 | 30.41 | 112x |
| clustered | 5e6 | 35.1 | 22.1 | 10% | 120 | 500000 | 1.22 | 67.49 | 55x |
| clustered | 5e6 | 35.1 | 22.1 | 30% | 200 | 1499999 | 4.60 | 105.72 | 23x |
| clustered | 5e6 | 35.1 | 22.1 | multipolygon | 9000 | 1325595 | 12.64 | 169.33 | 13x |
| uniform | 5e6 | 38.3 | 22.1 | 1% | 50 | 49999 | 0.25 | 36.81 | 149x |
| uniform | 5e6 | 38.3 | 22.1 | 10% | 120 | 499999 | 1.43 | 68.07 | 48x |
| uniform | 5e6 | 38.3 | 22.1 | 30% | 200 | 1499999 | 5.60 | 95.16 | 17x |
| uniform | 5e6 | 38.3 | 22.1 | multipolygon | 9000 | 1522431 | 22.01 | 219.06 | 10x |
| clustered | 1e7 | 114.5 | 44.2 | 1% | 50 | 99999 | 0.80 | 61.28 | 76x |
| clustered | 1e7 | 114.5 | 44.2 | 10% | 120 | 1000000 | 2.49 | 135.90 | 55x |
| clustered | 1e7 | 114.5 | 44.2 | 30% | 200 | 2999999 | 11.59 | 213.75 | 18x |
| clustered | 1e7 | 114.5 | 44.2 | multipolygon | 9000 | 2655116 | 24.74 | 335.13 | 14x |
| uniform | 1e7 | 100.0 | 44.2 | 1% | 50 | 100000 | 0.64 | 75.46 | 117x |
| uniform | 1e7 | 100.0 | 44.2 | 10% | 120 | 1000000 | 2.53 | 135.31 | 53x |
| uniform | 1e7 | 100.0 | 44.2 | 30% | 200 | 2999999 | 6.92 | 191.77 | 28x |
| uniform | 1e7 | 100.0 | 44.2 | multipolygon | 9000 | 3043038 | 36.49 | 439.80 | 12x |

kNN with k = 10: 1.6 to 2.2 us at every size.

## WASM (Node)

Same machine, Node from the pixi `wasm` environment, wasm-bindgen 0.2.130 without wasm-opt
(wasm-pack is not installed on the desktop), float32 points uploaded with an origin.
`node tests/node/bench_select.mjs 5e6`. The JS column is a plain even-odd scan with a
bounding-box check over the same float32 columns, what a JS CPU backend would do.

| points | build ms | lasso | verts | selected | WASM index ms | JS scan ms |
|---|---|---|---|---|---|---|
| 1e6 | 14.7 | 1% | 50 | 10061 | 0.12 | 9.1 |
| 1e6 | 14.7 | 10% | 120 | 100109 | 0.19 | 35.8 |
| 1e6 | 14.7 | 30% | 200 | 300003 | 0.48 | 236.6 |
| 5e6 | 106.2 | 1% | 50 | 50304 | 1.10 | 64.9 |
| 5e6 | 106.2 | 10% | 120 | 500565 | 1.97 | 235.6 |
| 5e6 | 106.2 | 30% | 200 | 1500055 | 4.27 | 1590.8 |

kNN with k = 10: 7 to 8 us.

## WASM size

After `wasm-opt -O`: 78.5 KB (29.1 KB gzipped) on main, 106.7 KB (40.4 KB gzipped) with
the index. Error messages in the index avoid formatting floats so Rust's float formatter
stays out, and the binding takes `&dyn Region` so the query walk is only instantiated per
dtype.
