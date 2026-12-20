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

/// 1D downsampling over float64 slices (`lttb`, `minmax`, `m4`, `minmax-lttb`), returning
/// row indices as a `Uint32Array`. Pass `undefined`/`null` for `x` to use implicit `0..n`.
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen(js_name = downsampleF64)]
pub fn downsample_f64(
    algorithm: &str,
    x: Option<Vec<f64>>,
    y: &[f64],
    #[wasm_bindgen(js_name = nOut)] n_out: f64,
    #[wasm_bindgen(js_name = xMin)] x_min: Option<f64>,
    #[wasm_bindgen(js_name = xMax)] x_max: Option<f64>,
    neighbors: Option<bool>,
    #[wasm_bindgen(js_name = minmaxRatio)] minmax_ratio: Option<f64>,
) -> Result<Uint32Array, JsError> {
    let (alg, n_out, opts) =
        parse_options(algorithm, n_out, x_min, x_max, neighbors, minmax_ratio)?;
    let indices =
        core::downsample(alg, x.as_deref(), y, n_out, &opts).map_err(|e| js_err(core_err(e)))?;
    Ok(to_u32_array(indices))
}

/// 1D downsampling over float32 slices (`lttb`, `minmax`, `m4`, `minmax-lttb`), returning
/// row indices as a `Uint32Array`. Pass `undefined`/`null` for `x` to use implicit `0..n`.
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen(js_name = downsampleF32)]
pub fn downsample_f32(
    algorithm: &str,
    x: Option<Vec<f32>>,
    y: &[f32],
    #[wasm_bindgen(js_name = nOut)] n_out: f64,
    #[wasm_bindgen(js_name = xMin)] x_min: Option<f64>,
    #[wasm_bindgen(js_name = xMax)] x_max: Option<f64>,
    neighbors: Option<bool>,
    #[wasm_bindgen(js_name = minmaxRatio)] minmax_ratio: Option<f64>,
) -> Result<Uint32Array, JsError> {
    let (alg, n_out, opts) =
        parse_options(algorithm, n_out, x_min, x_max, neighbors, minmax_ratio)?;
    let indices =
        core::downsample(alg, x.as_deref(), y, n_out, &opts).map_err(|e| js_err(core_err(e)))?;
    Ok(to_u32_array(indices))
}
