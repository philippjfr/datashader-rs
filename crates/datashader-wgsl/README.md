# datashader-wgsl

The WGSL kernels of datashader-rs's GPU paths, written once for two hosts: [datashader-js](../../js/datashader-js) on WebGPU in the browser and [datashader-wgpu](../datashader-wgpu) natively on Vulkan, Metal and DX12.

| file | entry points | what |
|---|---|---|
| `src/aggregate.wgsl` | `count`, `count_cat`, `min_key`, `max_key`, `sum_fixed` | point aggregation, one thread per point |
| `src/resolve.wgsl` | `resolve` | raw accumulators to one `f32` per cell |
| `src/shade.wgsl` | `reduce`, `histogram`, `scan`, `pct_hist`, `pct_scan`, `pct_finish`, `shade`, `totals`, `cat_shade` | transfer function, eq_hist, percentile spans, colormaps, categorical colours |
| `src/select.wgsl` | `select_box`, `select_radius`, `select_polygon` | rows inside a box, circle or polygon into a selection bitmask |
| `src/spread.wgsl` | `spread`, `density`, `choose_px`, `present` | spread, dynspread, background and present |

Sizes are WGSL `const`s, and the Rust constants append `src/common.wgsl` to `aggregate.wgsl`, `resolve.wgsl`, `shade.wgsl` and `select.wgsl`. The one runtime substitution left is the present pass's storage texture format, which is part of the texture's type (`SPREAD_TEXTURE_DECL`).

`cargo test -p datashader-wgsl` validates every assembled module with naga and checks that `js/datashader-js/src/wgsl.js`, the module datashader-js imports, is up to date. After editing a shader, regenerate it:

```sh
cargo run -p datashader-wgsl --bin gen_wgsl
```

## License

BSD-3-Clause
