//! WebAssembly bindings for [`datashader_core::downsample`].

use datashader_core::downsample::{self as core, Algorithm, Options};
use js_sys::Uint32Array;
use wasm_bindgen::prelude::*;

use crate::{core_err, js_err, to_usize};

fn parse_options(
    algorithm: &str,
    n_out: f64,
    x_min: Option<f64>,
    x_max: Option<f64>,
    neighbors: Option<bool>,
    minmax_ratio: Option<f64>,
) -> Result<(Algorithm, usize, Options), JsError> {
    let alg: Algorithm = algorithm.parse().map_err(|e| js_err(core_err(e)))?;
    let n_out = to_usize("nOut", n_out)?;
    let x_range = match (x_min, x_max) {
        (Some(lo), Some(hi)) => Some((lo, hi)),
        (None, None) => None,
        _ => {
            return Err(js_err(
                "xMin and xMax must either both be provided or both be omitted".into(),
            ))
        }
    };
    let minmax_ratio = match minmax_ratio {
        Some(r) => to_usize("minmaxRatio", r)?,
        None => 4,
    };
    Ok((
        alg,
        n_out,
        Options {
            x_range,
            neighbors: neighbors.unwrap_or(true),
            minmax_ratio,
            parallel: false,
        },
    ))
}

fn to_u32_array(indices: Vec<usize>) -> Uint32Array {
    let u32s: Vec<u32> = indices.into_iter().map(|i| i as u32).collect();
    let out = Uint32Array::new_with_length(u32s.len() as u32);
    out.copy_from(&u32s);
    out
}

macro_rules! downsample_export {
    ($(#[$doc:meta])* $js:literal, $name:ident, $x:ty, $y:ty) => {
        $(#[$doc])*
        #[allow(clippy::too_many_arguments)]
        #[wasm_bindgen(js_name = $js)]
        pub fn $name(
            algorithm: &str,
            x: Option<Vec<$x>>,
            y: &[$y],
            #[wasm_bindgen(js_name = nOut)] n_out: f64,
            #[wasm_bindgen(js_name = xMin)] x_min: Option<f64>,
            #[wasm_bindgen(js_name = xMax)] x_max: Option<f64>,
            neighbors: Option<bool>,
            #[wasm_bindgen(js_name = minmaxRatio)] minmax_ratio: Option<f64>,
        ) -> Result<Uint32Array, JsError> {
            let (alg, n_out, opts) =
                parse_options(algorithm, n_out, x_min, x_max, neighbors, minmax_ratio)?;
            let indices = core::downsample(alg, x.as_deref(), y, n_out, &opts)
                .map_err(|e| js_err(core_err(e)))?;
            Ok(to_u32_array(indices))
        }
    };
}

downsample_export! {
    /// 1D downsampling over float64 slices (`lttb`, `minmax`, `m4`, `minmax-lttb`), returning
    /// row indices as a `Uint32Array`. Pass `undefined`/`null` for `x` to use implicit `0..n`.
    "downsampleF64", downsample_f64, f64, f64
}
downsample_export! {
    /// 1D downsampling over float32 slices; see `downsampleF64`.
    "downsampleF32", downsample_f32, f32, f32
}
downsample_export! {
    /// 1D downsampling over float32 `x` and float64 `y`; see `downsampleF64`. Bin edges and LTTB
    /// means follow the precision of each array, as in `datashader-core` and NumPy.
    "downsampleX32Y64", downsample_x32_y64, f32, f64
}
downsample_export! {
    /// 1D downsampling over float64 `x` and float32 `y`; see `downsampleX32Y64`.
    "downsampleX64Y32", downsample_x64_y32, f64, f32
}
