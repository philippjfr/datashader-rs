device: Apple M5 Pro

## Pixel-assignment mismatches, 2e+06 points (float64 input, float32 on the GPU)

| data | canvas | mapping | mismatched points | rate | in/out flips | max pixel distance |
|---|---|---|---:|---:|---:|---:|
| uniform [0, 1] | 100x100 | f32 | 11 | 5.50e-06 | 0 | 1 |
| uniform [0, 1] | 100x100 | gpu_offset | 11 | 5.50e-06 | 0 | 1 |
| uniform [0, 1] | 100x100 | offset | 11 | 5.50e-06 | 0 | 1 |
| uniform [0, 1] | 600x600 | f32 | 56 | 2.80e-05 | 0 | 1 |
| uniform [0, 1] | 600x600 | gpu_offset | 56 | 2.80e-05 | 0 | 1 |
| uniform [0, 1] | 600x600 | offset | 56 | 2.80e-05 | 0 | 1 |
| uniform [0, 1] | 2000x2000 | f32 | 149 | 7.45e-05 | 0 | 1 |
| uniform [0, 1] | 2000x2000 | gpu_offset | 149 | 7.45e-05 | 0 | 1 |
| uniform [0, 1] | 2000x2000 | offset | 149 | 7.45e-05 | 0 | 1 |
| uniform, range [1e3, 1e3+1] | 100x100 | f32 | 5966 | 2.98e-03 | 0 | 1 |
| uniform, range [1e3, 1e3+1] | 100x100 | gpu_offset | 5966 | 2.98e-03 | 0 | 1 |
| uniform, range [1e3, 1e3+1] | 100x100 | offset | 6 | 3.00e-06 | 0 | 1 |
| uniform, range [1e3, 1e3+1] | 600x600 | f32 | 36177 | 1.81e-02 | 0 | 1 |
| uniform, range [1e3, 1e3+1] | 600x600 | gpu_offset | 36177 | 1.81e-02 | 0 | 1 |
| uniform, range [1e3, 1e3+1] | 600x600 | offset | 61 | 3.05e-05 | 0 | 1 |
| uniform, range [1e3, 1e3+1] | 2000x2000 | f32 | 119850 | 5.99e-02 | 0 | 1 |
| uniform, range [1e3, 1e3+1] | 2000x2000 | gpu_offset | 119850 | 5.99e-02 | 0 | 1 |
| uniform, range [1e3, 1e3+1] | 2000x2000 | offset | 143 | 7.15e-05 | 0 | 1 |
| uniform, range [1e5, 1e5+1] | 100x100 | f32 | 693261 | 3.47e-01 | 0 | 1 |
| uniform, range [1e5, 1e5+1] | 100x100 | gpu_offset | 693261 | 3.47e-01 | 0 | 1 |
| uniform, range [1e5, 1e5+1] | 100x100 | offset | 4 | 2.00e-06 | 0 | 1 |
| uniform, range [1e5, 1e5+1] | 600x600 | f32 | 1907401 | 9.54e-01 | 0 | 3 |
| uniform, range [1e5, 1e5+1] | 600x600 | gpu_offset | 1907401 | 9.54e-01 | 0 | 3 |
| uniform, range [1e5, 1e5+1] | 600x600 | offset | 47 | 2.35e-05 | 0 | 1 |
| uniform, range [1e5, 1e5+1] | 2000x2000 | f32 | 1991618 | 9.96e-01 | 0 | 8 |
| uniform, range [1e5, 1e5+1] | 2000x2000 | gpu_offset | 1991618 | 9.96e-01 | 0 | 8 |
| uniform, range [1e5, 1e5+1] | 2000x2000 | offset | 162 | 8.10e-05 | 0 | 1 |
| uniform, range [1e6, 1e6+1] | 100x100 | f32 | 1941945 | 9.71e-01 | 0 | 4 |
| uniform, range [1e6, 1e6+1] | 100x100 | gpu_offset | 1941945 | 9.71e-01 | 0 | 4 |
| uniform, range [1e6, 1e6+1] | 100x100 | offset | 10 | 5.00e-06 | 0 | 1 |
| uniform, range [1e6, 1e6+1] | 600x600 | f32 | 1998406 | 9.99e-01 | 0 | 19 |
| uniform, range [1e6, 1e6+1] | 600x600 | gpu_offset | 1998406 | 9.99e-01 | 0 | 19 |
| uniform, range [1e6, 1e6+1] | 600x600 | offset | 66 | 3.30e-05 | 0 | 1 |
| uniform, range [1e6, 1e6+1] | 2000x2000 | f32 | 1999865 | 1.00e+00 | 0 | 63 |
| uniform, range [1e6, 1e6+1] | 2000x2000 | gpu_offset | 1999865 | 1.00e+00 | 0 | 63 |
| uniform, range [1e6, 1e6+1] | 2000x2000 | offset | 170 | 8.50e-05 | 0 | 1 |
| web mercator-like [-2e7, 2e7] | 100x100 | f32 | 8 | 4.00e-06 | 0 | 1 |
| web mercator-like [-2e7, 2e7] | 100x100 | gpu_offset | 11 | 5.50e-06 | 0 | 1 |
| web mercator-like [-2e7, 2e7] | 100x100 | offset | 9 | 4.50e-06 | 0 | 1 |
| web mercator-like [-2e7, 2e7] | 600x600 | f32 | 47 | 2.35e-05 | 0 | 1 |
| web mercator-like [-2e7, 2e7] | 600x600 | gpu_offset | 26 | 1.30e-05 | 0 | 1 |
| web mercator-like [-2e7, 2e7] | 600x600 | offset | 25 | 1.25e-05 | 0 | 1 |
| web mercator-like [-2e7, 2e7] | 2000x2000 | f32 | 159 | 7.95e-05 | 0 | 1 |
| web mercator-like [-2e7, 2e7] | 2000x2000 | gpu_offset | 254 | 1.27e-04 | 0 | 1 |
| web mercator-like [-2e7, 2e7] | 2000x2000 | offset | 181 | 9.05e-05 | 0 | 1 |

Float32 inputs compared with datashader on the same (rounded) values:

| data | canvas | mapping | mismatched points | rate |
|---|---|---|---:|---:|
| uniform [0, 1] | 600x600 | f32 | 48 | 2.40e-05 |
| uniform [0, 1] | 600x600 | gpu_offset | 48 | 2.40e-05 |
| uniform [0, 1] | 600x600 | offset | 48 | 2.40e-05 |
| uniform [0, 1] | 2000x2000 | f32 | 134 | 6.70e-05 |
| uniform [0, 1] | 2000x2000 | gpu_offset | 134 | 6.70e-05 |
| uniform [0, 1] | 2000x2000 | offset | 134 | 6.70e-05 |
| uniform, range [1e3, 1e3+1] | 600x600 | f32 | 0 | 0.00e+00 |
| uniform, range [1e3, 1e3+1] | 600x600 | gpu_offset | 0 | 0.00e+00 |
| uniform, range [1e3, 1e3+1] | 600x600 | offset | 0 | 0.00e+00 |
| uniform, range [1e3, 1e3+1] | 2000x2000 | f32 | 0 | 0.00e+00 |
| uniform, range [1e3, 1e3+1] | 2000x2000 | gpu_offset | 0 | 0.00e+00 |
| uniform, range [1e3, 1e3+1] | 2000x2000 | offset | 0 | 0.00e+00 |

## Sum and mean error of float32 atomic accumulation vs float64

Error is |gpu - exact| / sum(|v|) per cell (mean: / mean(|v|)). `acc` compares with float64 sums over the same cell assignments and the same float32-rounded inputs, so it isolates the accumulation. `plain` is the plain relative error |gpu - exact| / |exact| (unbounded under cancellation). `vs ds` is the maximum against datashader on the original float64 inputs, over cells where the counts agree (cells that differ are reported in the last column).

| points | canvas | values | reduction | median pts/cell | acc median | acc max | plain median | plain max | vs ds max | cells with differing count |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1e+06 | 100x100 | positive | sum | 100 | 1.0e-07 | 6.0e-07 | 1.0e-07 | 6.0e-07 | 6.0e-07 | 6 |
| 1e+06 | 100x100 | positive | mean | 100 | 9.9e-08 | 5.8e-07 | 9.9e-08 | 5.8e-07 | 5.8e-07 | 6 |
| 1e+06 | 100x100 | signed | sum | 100 | 1.1e-08 | 2.0e-07 | 1.5e-07 | 9.7e-04 | 2.0e-07 | 6 |
| 1e+06 | 100x100 | signed | mean | 100 | 1.1e-08 | 1.4e-07 | 1.5e-07 | 5.9e-04 | 1.4e-07 | 6 |
| 1e+06 | 600x600 | positive | sum | 3 | 1.8e-08 | 1.9e-07 | 1.8e-08 | 1.9e-07 | 1.8e-07 | 40 |
| 1e+06 | 600x600 | positive | mean | 3 | 1.8e-08 | 1.6e-07 | 1.8e-08 | 1.6e-07 | 1.8e-07 | 40 |
| 1e+06 | 600x600 | signed | sum | 3 | 7.8e-09 | 1.4e-07 | 1.5e-08 | 1.2e-03 | 1.6e-07 | 40 |
| 1e+06 | 600x600 | signed | mean | 3 | 7.8e-09 | 1.6e-07 | 1.5e-08 | 1.2e-03 | 1.6e-07 | 40 |
| 1e+07 | 100x100 | positive | sum | 1000 | 2.9e-07 | 1.8e-06 | 2.9e-07 | 1.8e-06 | 1.8e-06 | 96 |
| 1e+07 | 100x100 | positive | mean | 1000 | 2.9e-07 | 1.8e-06 | 2.9e-07 | 1.8e-06 | 1.8e-06 | 96 |
| 1e+07 | 100x100 | signed | sum | 1000 | 1.1e-08 | 1.8e-07 | 4.8e-07 | 2.7e-03 | 1.8e-07 | 96 |
| 1e+07 | 100x100 | signed | mean | 1000 | 1.1e-08 | 1.7e-07 | 4.7e-07 | 4.2e-03 | 1.7e-07 | 96 |
| 1e+07 | 600x600 | positive | sum | 28 | 5.3e-08 | 3.7e-07 | 5.3e-08 | 3.7e-07 | 3.4e-02 | 524 |
| 1e+07 | 600x600 | positive | mean | 28 | 5.3e-08 | 4.1e-07 | 5.3e-08 | 4.1e-07 | 3.4e-02 | 524 |
| 1e+07 | 600x600 | signed | sum | 28 | 1.2e-08 | 2.2e-07 | 8.2e-08 | 3.2e-02 | 7.2e-02 | 524 |
| 1e+07 | 600x600 | signed | mean | 28 | 1.2e-08 | 2.2e-07 | 8.2e-08 | 3.2e-02 | 7.2e-02 | 524 |
