# Selections: benchmarks and format choice

Measured on the desktop (AMD Ryzen 9 5900X, 12 cores / 24 threads, 64 GB, Linux), release
builds, median of 21 runs (Rust) or 11 runs (Node 26). Reproduce with

```
cargo run -p datashader-core --release --example selection_bench -- 1000000 5000000
pixi run -e wasm build-wasm && cd crates/datashader-wasm && node tests/node/bench_selection.mjs
```

## Format choice

I compared four encodings on the masks selections produce: a lasso over rows in arbitrary
order (random rows, 10% and 30%), a sparse scatter (0.1%), a predicate over clustered data
(rows sorted by cluster, so whole clusters are selected plus scattered edge rows), 100 picked
rows, none and all. Roaring-style containers with a run container (the v1 format) are the
smallest or within a few bytes of the raw bitmask everywhere: they never exceed the raw size by
more than the 16-byte header and one byte per 65536 rows, beat run-length over words by 1.5x
to 11x on everything except none/all (169 vs 28 bytes at 1e7), and the run container shrinks
the clustered case 3-5x over plain roaring. Encode and decode stay under 0.5 ms at 1e7.

## Rust (datashader-core)

Set operations are memory-bound and take tens of microseconds at 5e6, so they stay
single-threaded: rayon was no faster at 1e6 and 5e6. Predicates gain 3-8x from the `parallel`
flag at 5e6.


## n = 1000000

| op | ms |
|---|---|
| and (by value) | 0.005 |
| and_assign | 0.002 |
| and_assign rayon | 0.002 |
| or_assign | 0.002 |
| xor_assign | 0.002 |
| andnot_assign | 0.002 |
| invert | 0.002 |
| count | 0.006 |
| count rayon | 0.006 |
| any (none set) | 0.008 |
| to_indices (30%) | 0.268 |
| from_indices (30%) | 0.316 |
| select f32 gt, serial | 0.330 |
| select f64 gt, serial | 0.302 |
| select f32 between, serial | 0.406 |
| select i32 in (4 codes), serial | 0.899 |
| select f32 gt, parallel | 0.138 |
| select f64 gt, parallel | 0.126 |
| select f32 between, parallel | 0.159 |
| select i32 in (4 codes), parallel | 0.418 |

| mask | count | raw bytes | v1 bytes | word RLE bytes | no-runs bytes | encode ms | decode ms |
|---|---|---|---|---|---|---|---|
| lasso, unordered rows, 30% | 299696 | 125000 | 125032 | 187516 | 125032 | 0.032 | 0.003 |
| lasso, unordered rows, 10% | 100004 | 125000 | 125032 | 187516 | 125032 | 0.032 | 0.003 |
| sparse scatter, 0.1% | 973 | 125000 | 2010 | 21940 | 2010 | 0.023 | 0.002 |
| predicate, clustered rows | 421980 | 125000 | 23084 | 79888 | 125032 | 0.060 | 0.012 |
| 100 picked rows | 100 | 125000 | 264 | 2392 | 264 | 0.021 | 0.001 |
| none | 0 | 125000 | 32 | 28 | 32 | 0.006 | 0.001 |
| all | 1000000 | 125000 | 32 | 28 | 32 | 0.006 | 0.002 |

## n = 5000000

| op | ms |
|---|---|
| and (by value) | 0.045 |
| and_assign | 0.016 |
| and_assign rayon | 0.033 |
| or_assign | 0.022 |
| xor_assign | 0.022 |
| andnot_assign | 0.017 |
| invert | 0.012 |
| count | 0.040 |
| count rayon | 0.043 |
| any (none set) | 0.025 |
| to_indices (30%) | 1.345 |
| from_indices (30%) | 1.589 |
| select f32 gt, serial | 1.654 |
| select f64 gt, serial | 1.700 |
| select f32 between, serial | 2.023 |
| select i32 in (4 codes), serial | 4.466 |
| select f32 gt, parallel | 0.289 |
| select f64 gt, parallel | 0.329 |
| select f32 between, parallel | 0.347 |
| select i32 in (4 codes), parallel | 0.665 |

| mask | count | raw bytes | v1 bytes | word RLE bytes | no-runs bytes | encode ms | decode ms |
|---|---|---|---|---|---|---|---|
| lasso, unordered rows, 30% | 1499536 | 625000 | 625093 | 937516 | 625093 | 0.164 | 0.023 |
| lasso, unordered rows, 10% | 501137 | 625000 | 625093 | 937492 | 625093 | 0.164 | 0.023 |
| sparse scatter, 0.1% | 4973 | 625000 | 10193 | 111724 | 10193 | 0.125 | 0.013 |
| predicate, clustered rows | 2578920 | 625000 | 79671 | 331480 | 363367 | 0.244 | 0.047 |
| 100 picked rows | 100 | 625000 | 403 | 2428 | 403 | 0.081 | 0.007 |
| none | 0 | 625000 | 93 | 28 | 93 | 0.032 | 0.006 |
| all | 5000000 | 625000 | 93 | 28 | 93 | 0.033 | 0.014 |

### 1e7 (manual run)


## n = 10000000

| op | ms |
|---|---|
| and (by value) | 0.086 |
| and_assign | 0.031 |
| and_assign rayon | 0.038 |
| or_assign | 0.036 |
| xor_assign | 0.030 |
| andnot_assign | 0.030 |
| invert | 0.028 |
| count | 0.101 |
| count rayon | 0.050 |
| any (none set) | 0.109 |
| to_indices (30%) | 2.693 |
| from_indices (30%) | 3.168 |
| select f32 gt, serial | 3.370 |
| select f64 gt, serial | 3.580 |
| select f32 between, serial | 4.126 |
| select i32 in (4 codes), serial | 8.979 |
| select f32 gt, parallel | 0.567 |
| select f64 gt, parallel | 1.311 |
| select f32 between, parallel | 0.555 |
| select i32 in (4 codes), parallel | 1.136 |

| mask | count | raw bytes | v1 bytes | word RLE bytes | no-runs bytes | encode ms | decode ms |
|---|---|---|---|---|---|---|---|
| lasso, unordered rows, 30% | 3000358 | 1250000 | 1250169 | 1875016 | 1250169 | 0.503 | 0.099 |
| lasso, unordered rows, 10% | 998703 | 1250000 | 1250169 | 1875016 | 1250169 | 0.315 | 0.099 |
| sparse scatter, 0.1% | 9979 | 1250000 | 20433 | 224632 | 20433 | 0.252 | 0.098 |
| predicate, clustered rows | 4258104 | 1250000 | 137975 | 783832 | 403413 | 0.493 | 0.146 |
| 100 picked rows | 100 | 1250000 | 517 | 2428 | 517 | 0.129 | 0.048 |
| none | 0 | 1250000 | 169 | 28 | 169 | 0.064 | 0.044 |
| all | 10000000 | 1250000 | 169 | 28 | 169 | 0.065 | 0.111 |

## WASM (datashader-wasm) and JS (datashader-js), Node 26

WASM is single-threaded. `select` on the WASM side runs over the resident `Points` columns
(`Points.select`); the JS side runs over a Float32Array or Int32Array.

| n | op | WASM ms | JS ms |
|---|---|---|---|
| 1000000 | and | 0.01 | 0.036 |
| 1000000 | or | 0.01 | 0.036 |
| 1000000 | invert | 0.006 | 0.033 |
| 1000000 | count | 0.007 | 0.05 |
| 1000000 | toIndices | 1.309 | 0.614 |
| 1000000 | select gt | 0.651 | 1.264 |
| 1000000 | select between | 0.798 | 1.474 |
| 1000000 | select in (4 codes) | 1.192 | 3.796 |
| 1000000 | encode lasso 30% | 0.112 | 0.698 |
| 1000000 | decode lasso 30% | 0.04 | 0.473 |
| 1000000 | encode clustered | 0.039 | 0.338 |
| 1000000 | decode clustered | 0.008 | 0.064 |
| 5000000 | and | 0.045 | 0.15 |
| 5000000 | or | 0.045 | 0.172 |
| 5000000 | invert | 0.028 | 0.132 |
| 5000000 | count | 0.033 | 0.231 |
| 5000000 | toIndices | 6.228 | 3.011 |
| 5000000 | select gt | 3.173 | 4.714 |
| 5000000 | select between | 3.969 | 6.019 |
| 5000000 | select in (4 codes) | 5.873 | 18.931 |
| 5000000 | encode lasso 30% | 0.182 | 2.537 |
| 5000000 | decode lasso 30% | 0.093 | 2.323 |
| 5000000 | encode clustered | 0.108 | 1.041 |
| 5000000 | decode clustered | 0.032 | 0.18 |
