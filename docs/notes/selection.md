# Selections: benchmarks and format choice

Measured on the desktop (AMD Ryzen 9 5900X, 12 cores / 24 threads, 64 GB, Linux), release
builds, median of 21 runs (Rust) or 11 runs (Node 26). Reproduce with

```
cargo run -p datashader-core --release --example selection_bench -- 1000000 5000000
pixi run build-wasm && cd crates/datashader-wasm && node tests/node/bench_selection.mjs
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

## Geographic shapes

Selections by admin boundaries, geofences and drawn shapes go through the same `GridIndex` and the same `Polygon` as the lasso. `Polygon::from_geojson`, `from_wkb` and `from_wkt` read GeoJSON `Polygon`, `MultiPolygon`, `Feature` and `FeatureCollection`, WKB in either byte order (ISO and EWKB, with Z and M ordinates skipped and an EWKB SRID ignored) and WKT polygons and multipolygons into interleaved vertices and ring offsets. Every ring is filled with the even-odd rule, so holes and multipolygons need no winding or nesting information, and points on an edge follow the lasso's half-open rule (`strict` for `ST_Contains`). The reader is about 400 lines of hand-written JSON, WKB and WKT parsing in datashader-core with no new dependencies: serde_json would also have added `PartialEq<serde_json::Value>` impls for the integer types, which break type inference in code that depends on datashader-core. The WKB reader never reserves memory from a count in the input, so a truncated or hostile header fails at the end of the bytes instead of allocating.

Python accepts GeoJSON dicts and strings, WKT, WKB `bytes` or `bytearray` and any object with a `.wkb` attribute (shapely, without importing it); dicts are walked in place, since serializing a 20k-vertex dict with `json.dumps` for the Rust reader took 10.6 ms against 1.1 ms. datashader-wasm's `parsePolygon` hands the rings to `selectPolygon` on every backend, including the WebGPU polygon kernel, which already took GeoArrow ring offsets.

`index::Haversine` is a closed spherical cap of a radius in metres on a sphere of the mean Earth radius (6,371,008.8 m), centred on a lon/lat point in degrees. The indexed points are lon/lat degrees or Web Mercator metres (`Coordinates::WebMercator`, converted back to degrees with `projection::lnglat`, the inverse of the projection `coordinates="lnglat"` uploads use), so a radius on Mercator data is still a distance on the sphere rather than a Euclidean circle in Mercator units, which would stretch by `1 / cos(lat)`. `bounds` only limits latitude (longitude wraps, and data may hold several copies of the world), and `classify` bounds the distance from the cap's center to every point of a cell by the distance to the cell's angular midpoint plus half its latitude span plus half its longitude span times the cosine of the midpoint's latitude (a walk along the parallel, which is never shorter than the great circle, then the meridian). That is exact across the antimeridian and conservative near the poles, where cells that reach past ±90° are always tested point by point. Each point is then tested with the haversine formula. The tests compare it with the spherical law of cosines on 40,000 random points at seven centers (the equator, 60°N and 80°S at the antimeridian, 89.8°N, the south pole and caps of 19,000 and 30,000 km).

Median of 11 queries on 5e6 points uniform on the sphere, Apple M-series laptop, `SpatialIndex` from Python:

| Query | ms |
|---|---|
| Euclidean circle of 4.5° (lon/lat) | < 0.1 |
| haversine 500 km at 50°N, lon/lat or Mercator | 0.1 |
| haversine 500 km at 85°N | 0.1 |
| Euclidean circle of 18° | 0.1 |
| haversine 2000 km at 50°N, lon/lat | 0.3 |
| haversine 2000 km at 50°N, Mercator | 0.8 |
| haversine 2000 km at 85°N | 0.3 |
| polygon with a hole, 20k vertices, as nested lists | 2.7 |
| the same as a GeoJSON string | 2.2 |
| the same as a GeoJSON dict | 1.1 |
| the same as a shapely geometry or WKB | 1.0 |

A cap costs about what a Euclidean circle of the same extent does. On Mercator data the cells are converted with `exp` and `atan`, which shows at 2000 km. For a polygon, reading the input is most of the cost at this size; the selection itself is the same as the lasso's.

### Shapes on projected points

Points given as longitude and latitude with `coordinates="lnglat"` are stored as Web Mercator metres (see `geo-projection.md`). A GeoJSON polygon is a polygon in degrees: its edges are straight in degrees, not in Mercator, so projecting its vertices to metres would move a long slanted edge by kilometres. `index::Geographic` wraps any region given in degrees instead. A cell of the index (a box in metres, offset by the points' origin) maps to a box in degrees, since both axes convert monotonically, so the inner region prunes as before; the box is widened by a few ulps so that a point whose own conversion rounds differently from its cell's edges is still tested. Each point in a partial cell is converted back with `projection::lnglat` and tested in degrees. A degree polygon with a hole over 5e6 Mercator points selects in 0.94 ms, against 0.97 ms for the same polygon on the points in degrees.

Shapes follow the rule of aggregate ranges: they are in the stored units (metres) unless the request says `range_coordinates="lnglat"` (`rangeCoordinates` in datashader-wasm and datashader-js). I kept that default because the select tools, the deck.gl layer and Bokeh `within` predicates all send GeoJSON-typed polygons in the plot's metres; reading every GeoJSON shape as degrees on projected points would break them. Meter circles are different: their center is always in degrees and a projected service or `Points` knows its points are metres, so they need no option. The tests select polygons with holes and meter circles (including near 84°N, 89°N and across the antimeridian) on points given as `lnglat`, against the same shape on the unprojected degrees: the core index on 60,000 points from three origins (oracle: `Polygon::contains` in degrees), `SpatialIndex`, `query`, `AggregationService` and `ParquetAggregationService` on 50,000 points (shapely and the haversine formula), and datashader-wasm and the datashader-js worker backend on 20,000 points stored from a nonzero origin.

WebGPU `Points` have no great-circle kernel, so `selectRadiusMeters` and `selectGeometry` with `rangeCoordinates: 'lnglat'` report themselves unsupported there; the WASM and worker backends run datashader-core's test.
