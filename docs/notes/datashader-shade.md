# Shading and spreading in datashader-core (K9)

Timings of `datashader_rs.tf` and the datashader-wasm exports against the existing
implementations, on the desktop (AMD Ryzen 9 5900X, 12 cores / 24 threads, Linux), on
synthetic aggregates: a Gaussian blob of Poisson counts, float means where counts are
non-zero, 5-category counts, and a sparse count grid (0.3% non-empty) for dynspread.
Median of 7 runs after a warm-up call, in milliseconds. Other jobs were running on the
desktop, so single rows vary by up to 2x between runs (the parallel ones most).

## Python: datashader 0.19.1 (numba) vs datashader_rs.tf

`crates/datashader-py/manual_tests/bench_shade.py`, Python 3.13, numpy 2. "rs" is serial,
"rs par" is `parallel=True`; the speedup is against the faster of the two.

```
threads: 24
      size operation                           datashader        rs    rs par  speedup
1000x1000  shade count eq_hist                       56.7      20.4       7.8     7.3x
1000x1000  shade count log                           51.4      23.1       6.6     7.8x
1000x1000  shade mean eq_hist                       119.2      38.7      12.0     9.9x
1000x1000  shade mean linear                         65.3      18.5       6.1    10.8x
1000x1000  shade count_cat (5) eq_hist              139.1      37.1      16.3     8.5x
1000x1000  set_background                            17.2       8.7               2.0x
1000x1000  spread image px=2                         96.4      87.7      26.5     3.6x
1000x1000  spread count px=2                          5.7      15.5       2.4     2.4x
1000x1000  dynspread sparse image                     3.8       4.1       1.4     2.7x
3000x2000  shade count eq_hist                      429.8     157.8      76.5     5.6x
3000x2000  shade count log                          364.0     277.4      72.4     5.0x
3000x2000  shade mean eq_hist                       761.9     283.9      88.6     8.6x
3000x2000  shade mean linear                        443.4     160.3      70.0     6.3x
3000x2000  shade count_cat (5) eq_hist              862.3     318.1     140.5     6.1x
3000x2000  set_background                           103.2      49.0               2.1x
3000x2000  spread image px=2                        598.8     546.3      54.5    11.0x
3000x2000  spread count px=2                         19.7      91.4      11.0     1.8x
3000x2000  dynspread sparse image                    26.8      24.6       5.7     4.7x
```

Serial `spread` on a dense count aggregate is about 5x slower than numba's kernel, which the
compiler vectorizes over the whole padded buffer; the banded scatter wins on images (where
the compositing dominates) and in parallel.

## Node: datashader.js CPU functions vs datashader-wasm

`crates/datashader-wasm/tests/node/bench_shade.mjs`, Node 26.13.

```
      size operation                       js cpu      wasm
 1000x1000 shade count eq_hist               30.8      21.1
 1000x1000 shade count log                   28.4      23.5
 1000x1000 shade mean f32 eq_hist            36.8      34.6
 1000x1000 shade count_cat (5)               48.0      36.1
 1000x1000 spread image px=2                192.8      89.4
 1000x1000 spread count px=2                 38.5      17.3
 1000x1000 dynspread sparse image            20.7       9.7
 3000x2000 shade count eq_hist              181.3     132.7
 3000x2000 shade count log                  176.4     142.1
 3000x2000 shade mean f32 eq_hist           233.5     208.5
 3000x2000 shade count_cat (5)              283.5     216.7
 3000x2000 spread image px=2               1388.3     545.5
 3000x2000 spread count px=2                180.7      81.8
 3000x2000 dynspread sparse image            91.8      45.2
```
