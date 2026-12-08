//! Shading and spreading from datashader-core, matching datashader's `tf.shade`,
//! `tf.spread`, `tf.dynspread` and `tf.set_background`.
//!
//! Images are `Uint32Array`s of packed straight-alpha RGBA (`r | g << 8 | b << 16 | a << 24`,
//! the byte order of `ImageData` on little-endian machines), row-major with row 0 at the
//! bottom of the y range like the aggregates; flip the rows to draw them top-down.

use datashader_core::predominance;
use datashader_core::shade::{self, Cells, Colormap, ShadeOptions};
use datashader_core::spread::{self, ArrayOp, ImageOp, SpreadMask};
use js_sys::{Float32Array, Float64Array, Object, Reflect, Uint32Array, Uint8Array};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

use crate::{core_err, to_usize};

fn err(e: datashader_core::Error) -> JsError {
    JsError::new(&core_err(e))
}

fn dims(width: f64, height: f64) -> Result<(usize, usize), JsError> {
    Ok((to_usize("width", width)?, to_usize("height", height)?))
}

fn rgb_stops(cmap: &[u8]) -> Result<Vec<shade::Rgb>, JsError> {
    if cmap.is_empty() || !cmap.len().is_multiple_of(3) {
        return Err(JsError::new(
            "cmap must hold r, g, b bytes for at least one colour",
        ));
    }
    Ok(cmap.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect())
}

#[allow(clippy::too_many_arguments)]
fn options(
    how: Option<String>,
    alpha: Option<f64>,
    min_alpha: Option<f64>,
    span_min: Option<f64>,
    span_max: Option<f64>,
    rescale: Option<bool>,
) -> Result<ShadeOptions, JsError> {
    let d = ShadeOptions::default();
    let span = match (span_min, span_max) {
        (Some(lo), Some(hi)) => Some((lo, hi)),
        (None, None) => None,
        _ => return Err(JsError::new("give both spanMin and spanMax, or neither")),
    };
    Ok(ShadeOptions {
        how: match how {
            Some(h) => h.parse().map_err(err)?,
            None => d.how,
        },
        alpha: alpha.unwrap_or(d.alpha),
        min_alpha: min_alpha.unwrap_or(d.min_alpha),
        span,
        rescale_discrete_levels: rescale.unwrap_or(false),
        parallel: false,
    })
}

enum Agg {
    U32(Vec<u32>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

fn agg_from(v: &JsValue) -> Result<Agg, JsError> {
    if let Some(a) = v.dyn_ref::<Uint32Array>() {
        Ok(Agg::U32(a.to_vec()))
    } else if let Some(a) = v.dyn_ref::<Float32Array>() {
        Ok(Agg::F32(a.to_vec()))
    } else if let Some(a) = v.dyn_ref::<Float64Array>() {
        Ok(Agg::F64(a.to_vec()))
    } else {
        Err(JsError::new(
            "agg must be a Uint32Array, Float32Array or Float64Array",
        ))
    }
}

fn u32_array(v: &[u32]) -> Uint32Array {
    let out = Uint32Array::new_with_length(v.len() as u32);
    out.copy_from(v);
    out
}

fn agg_array(a: Agg) -> JsValue {
    match a {
        Agg::U32(v) => u32_array(&v).into(),
        Agg::F32(v) => {
            let out = Float32Array::new_with_length(v.len() as u32);
            out.copy_from(&v);
            out.into()
        }
        Agg::F64(v) => {
            let out = Float64Array::new_with_length(v.len() as u32);
            out.copy_from(&v);
            out.into()
        }
    }
}

fn with_px(data: JsValue, px: usize) -> Result<JsValue, JsError> {
    let o = Object::new();
    Reflect::set(&o, &"data".into(), &data).map_err(|_| JsError::new("Reflect.set failed"))?;
    Reflect::set(&o, &"px".into(), &(px as f64).into())
        .map_err(|_| JsError::new("Reflect.set failed"))?;
    Ok(o.into())
}

/// A robust colour span `[lo, hi]` for `shade`: the percentiles `lo` and `hi` (0 to 100) of
/// the non-empty cells of an aggregate (0 counts and NaN are empty), like
/// `numpy.nanpercentile` with empty cells left out. `undefined` when every cell is empty.
#[wasm_bindgen(js_name = percentileSpan, unchecked_return_type = "[number, number] | undefined")]
pub fn percentile_span(
    #[wasm_bindgen(unchecked_param_type = "Uint32Array | Float32Array | Float64Array")]
    agg: JsValue,
    lo: f64,
    hi: f64,
) -> Result<JsValue, JsError> {
    let agg = agg_from(&agg)?;
    let cells = match &agg {
        Agg::U32(v) => Cells::U32(v),
        Agg::F32(v) => Cells::F32(v),
        Agg::F64(v) => Cells::F64(v),
    };
    Ok(
        match shade::percentile_span(cells, (lo, hi), false).map_err(err)? {
            Some((a, b)) => js_sys::Array::of2(&a.into(), &b.into()).into(),
            None => JsValue::UNDEFINED,
        },
    )
}

/// Shades a 2D aggregate (`Uint32Array` counts with 0 empty, or `Float32Array` /
/// `Float64Array` with NaN empty) to packed RGBA, like `tf.shade`.
///
/// `cmap` holds r, g, b bytes per colour, interpolated in order. With `singleColor` it is one
/// colour whose alpha ramps from `minAlpha` to `alpha` instead. `how` is linear, log, cbrt
/// or eq_hist (default); `spanMin`/`spanMax` fix the data range (not with eq_hist).
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen]
pub fn shade(
    #[wasm_bindgen(unchecked_param_type = "Uint32Array | Float32Array | Float64Array")]
    agg: JsValue,
    width: f64,
    height: f64,
    cmap: &[u8],
    how: Option<String>,
    alpha: Option<f64>,
    #[wasm_bindgen(js_name = minAlpha)] min_alpha: Option<f64>,
    #[wasm_bindgen(js_name = spanMin)] span_min: Option<f64>,
    #[wasm_bindgen(js_name = spanMax)] span_max: Option<f64>,
    #[wasm_bindgen(js_name = rescaleDiscreteLevels)] rescale: Option<bool>,
    #[wasm_bindgen(js_name = singleColor)] single_color: Option<bool>,
) -> Result<Uint32Array, JsError> {
    let (w, h) = dims(width, height)?;
    let opts = options(how, alpha, min_alpha, span_min, span_max, rescale)?;
    let stops = rgb_stops(cmap)?;
    let cmap = if single_color.unwrap_or(false) {
        if stops.len() != 1 {
            return Err(JsError::new("singleColor needs exactly one colour"));
        }
        Colormap::Alpha(stops[0])
    } else {
        Colormap::Ramp(stops)
    };
    let agg = agg_from(&agg)?;
    let cells = match &agg {
        Agg::U32(v) => Cells::U32(v),
        Agg::F32(v) => Cells::F32(v),
        Agg::F64(v) => Cells::F64(v),
    };
    let img = shade::shade(cells, h, w, &cmap, &opts).map_err(err)?;
    Ok(u32_array(&img.data))
}

/// Shades per-category counts (`height * width * ncat`, categories of a pixel contiguous, as
/// `Points.aggregate('count_cat', ...)` returns them) like `tf.shade` on a `ds.by` count.
/// `colors` holds r, g, b bytes per category.
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen(js_name = shadeCategorical)]
pub fn shade_categorical(
    counts: &[u32],
    width: f64,
    height: f64,
    ncat: f64,
    colors: &[u8],
    how: Option<String>,
    alpha: Option<f64>,
    #[wasm_bindgen(js_name = minAlpha)] min_alpha: Option<f64>,
    #[wasm_bindgen(js_name = colorBaseline)] color_baseline: Option<f64>,
    #[wasm_bindgen(js_name = spanMin)] span_min: Option<f64>,
    #[wasm_bindgen(js_name = spanMax)] span_max: Option<f64>,
    #[wasm_bindgen(js_name = rescaleDiscreteLevels)] rescale: Option<bool>,
) -> Result<Uint32Array, JsError> {
    let (w, h) = dims(width, height)?;
    let ncat = to_usize("ncat", ncat)?;
    let opts = options(how, alpha, min_alpha, span_min, span_max, rescale)?;
    let colors = rgb_stops(colors)?;
    let img = shade::shade_categorical(counts, h, w, ncat, &colors, color_baseline, &opts)
        .map_err(err)?;
    Ok(u32_array(&img.data))
}

/// Shades colour sums (`Points.aggregate('color_sum', ...)`: four `height * width` planes of
/// totals and red, green and blue sums) to the pixels `shadeCategorical` gives for the counts
/// they came from. `ncat` and `colors` are those the sums were built with. Fails for a positive
/// `colorBaseline`, or the default one when every pixel may hold every category: those need
/// the per-category counts.
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen(js_name = shadeColorSum)]
pub fn shade_color_sum(
    sums: &[u32],
    width: f64,
    height: f64,
    ncat: f64,
    colors: &[u8],
    how: Option<String>,
    alpha: Option<f64>,
    #[wasm_bindgen(js_name = minAlpha)] min_alpha: Option<f64>,
    #[wasm_bindgen(js_name = colorBaseline)] color_baseline: Option<f64>,
    #[wasm_bindgen(js_name = spanMin)] span_min: Option<f64>,
    #[wasm_bindgen(js_name = spanMax)] span_max: Option<f64>,
    #[wasm_bindgen(js_name = rescaleDiscreteLevels)] rescale: Option<bool>,
) -> Result<Uint32Array, JsError> {
    let (w, h) = dims(width, height)?;
    let ncat = to_usize("ncat", ncat)?;
    let opts = options(how, alpha, min_alpha, span_min, span_max, rescale)?;
    let colors = rgb_stops(colors)?;
    let img = datashader_core::color_sum::shade_color_sum(
        sums,
        h,
        w,
        ncat,
        &colors,
        color_baseline,
        &opts,
    )
    .map_err(err)?;
    Ok(u32_array(&img.data))
}

/// Shades per-category counts in OKLab (`datashader_core::predominance`): lightness from the
/// pixel's total normalised with `how`, mapped onto `[lightnessMin, lightnessMax]` (default
/// 0.35 to 0.9), and alpha `alpha`. `shading` is `'predominance'` (hue of the dominant
/// category's colour, chroma scaled by its purity; `colors` is the colour key) or `'entropy'`
/// (hue and chroma of the colormap `colors` at the pixel's entropy). `colors` holds r, g, b
/// bytes per colour.
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen(js_name = shadeLightness)]
pub fn shade_lightness(
    counts: &[u32],
    width: f64,
    height: f64,
    ncat: f64,
    colors: &[u8],
    shading: &str,
    how: Option<String>,
    alpha: Option<f64>,
    #[wasm_bindgen(js_name = lightnessMin)] lightness_min: Option<f64>,
    #[wasm_bindgen(js_name = lightnessMax)] lightness_max: Option<f64>,
    #[wasm_bindgen(js_name = spanMin)] span_min: Option<f64>,
    #[wasm_bindgen(js_name = spanMax)] span_max: Option<f64>,
    #[wasm_bindgen(js_name = rescaleDiscreteLevels)] rescale: Option<bool>,
) -> Result<Uint32Array, JsError> {
    let (w, h) = dims(width, height)?;
    let ncat = to_usize("ncat", ncat)?;
    let opts = options(how, alpha, None, span_min, span_max, rescale)?;
    let colors = rgb_stops(colors)?;
    let (l0, l1) = predominance::DEFAULT_LIGHTNESS;
    let lightness = (lightness_min.unwrap_or(l0), lightness_max.unwrap_or(l1));
    let f = match shading {
        "predominance" => predominance::shade_predominance,
        "entropy" => predominance::shade_entropy,
        _ => {
            return Err(JsError::new(&format!(
                "unknown shading {shading:?}, expected predominance or entropy"
            )))
        }
    };
    let img = f(counts, h, w, ncat, &colors, lightness, &opts).map_err(err)?;
    Ok(u32_array(&img.data))
}

/// Composites an image over an opaque colour (`'#rrggbb'` or a colour name), like
/// `tf.set_background`.
#[wasm_bindgen(js_name = setBackground)]
pub fn set_background(image: &[u32], color: &str) -> Result<Uint32Array, JsError> {
    let c = shade::parse_color(color).map_err(err)?;
    let mut out = image.to_vec();
    shade::set_background(&mut out, c);
    Ok(u32_array(&out))
}

/// `[r, g, b]` of `'#rrggbb'` or a colour name from datashader's table.
#[wasm_bindgen(js_name = parseColor)]
pub fn parse_color(color: &str) -> Result<Uint8Array, JsError> {
    let c = shade::parse_color(color).map_err(err)?;
    Ok(Uint8Array::from(&c[..]))
}

fn mask(px: f64, shape: Option<String>) -> Result<SpreadMask, JsError> {
    let px = to_usize("px", px)?;
    SpreadMask::from_shape(shape.as_deref().unwrap_or("circle"), px).map_err(err)
}

/// Spreads an image like `tf.spread` on an `Image`; `how` is over (default), add, saturate or
/// source and `shape` circle (default) or square.
#[wasm_bindgen(js_name = spreadImage)]
pub fn spread_image(
    image: &[u32],
    width: f64,
    height: f64,
    px: f64,
    shape: Option<String>,
    how: Option<String>,
) -> Result<Uint32Array, JsError> {
    let (w, h) = dims(width, height)?;
    let m = mask(px, shape)?;
    let op: ImageOp = how.as_deref().unwrap_or("over").parse().map_err(err)?;
    let out = spread::spread_image(image, h, w, &m, op, false).map_err(err)?;
    Ok(u32_array(&out))
}

/// Spreads whichever dtype the aggregate holds.
trait SpreadAny {
    fn run(
        &self,
        h: usize,
        w: usize,
        layers: usize,
        mode: &Mode,
        op: ArrayOp,
    ) -> Result<(Agg, usize), datashader_core::Error>;
}

enum Mode<'a> {
    Fixed(&'a SpreadMask),
    Dynamic(f64, usize, &'a str),
}

impl SpreadAny for Agg {
    fn run(
        &self,
        h: usize,
        w: usize,
        layers: usize,
        mode: &Mode,
        op: ArrayOp,
    ) -> Result<(Agg, usize), datashader_core::Error> {
        fn go<T: spread::SpreadValue>(
            d: &[T],
            h: usize,
            w: usize,
            layers: usize,
            mode: &Mode,
            op: ArrayOp,
        ) -> Result<(Vec<T>, usize), datashader_core::Error> {
            match mode {
                Mode::Fixed(m) => {
                    spread::spread(d, h, w, layers, m, op, false).map(|o| (o, m.px()))
                }
                Mode::Dynamic(t, max_px, shape) => {
                    spread::dynspread(d, h, w, layers, *t, *max_px, shape, op, false)
                }
            }
        }
        Ok(match self {
            Agg::U32(d) => go(d, h, w, layers, mode, op).map(|(o, p)| (Agg::U32(o), p))?,
            Agg::F32(d) => go(d, h, w, layers, mode, op).map(|(o, p)| (Agg::F32(o), p))?,
            Agg::F64(d) => go(d, h, w, layers, mode, op).map(|(o, p)| (Agg::F64(o), p))?,
        })
    }
}

/// Spreads an aggregate like `tf.spread` on a non-image array: `how` is add (default), max,
/// min or source. With `ncat` the aggregate is `height * width * ncat` and each category is
/// spread separately. Returns the same array type.
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen(js_name = spreadAggregate, unchecked_return_type = "Uint32Array | Float32Array | Float64Array")]
pub fn spread_aggregate(
    #[wasm_bindgen(unchecked_param_type = "Uint32Array | Float32Array | Float64Array")]
    agg: JsValue,
    width: f64,
    height: f64,
    px: f64,
    shape: Option<String>,
    how: Option<String>,
    ncat: Option<f64>,
) -> Result<JsValue, JsError> {
    let (w, h) = dims(width, height)?;
    let layers = to_usize("ncat", ncat.unwrap_or(0.0))?.max(1);
    let m = mask(px, shape)?;
    let agg = agg_from(&agg)?;
    let op: ArrayOp = how.as_deref().unwrap_or("add").parse().map_err(err)?;
    let (out, _) = agg.run(h, w, layers, &Mode::Fixed(&m), op).map_err(err)?;
    Ok(agg_array(out))
}

/// `tf.dynspread` on an image: `{data, px}` with the radius chosen in `0..=maxPx` (default 3)
/// whose density stays at or below `threshold` (default 0.5).
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen(js_name = dynspreadImage, unchecked_return_type = "{ data: Uint32Array, px: number }")]
pub fn dynspread_image(
    image: &[u32],
    width: f64,
    height: f64,
    threshold: Option<f64>,
    #[wasm_bindgen(js_name = maxPx)] max_px: Option<f64>,
    shape: Option<String>,
    how: Option<String>,
) -> Result<JsValue, JsError> {
    let (w, h) = dims(width, height)?;
    let max_px = to_usize("maxPx", max_px.unwrap_or(3.0))?;
    let op: ImageOp = how.as_deref().unwrap_or("over").parse().map_err(err)?;
    let shape = shape.as_deref().unwrap_or("circle");
    let (out, px) = spread::dynspread_image(
        image,
        h,
        w,
        threshold.unwrap_or(0.5),
        max_px,
        shape,
        op,
        false,
    )
    .map_err(err)?;
    with_px(u32_array(&out).into(), px)
}

/// `tf.dynspread` on an aggregate: `{data, px}`, as `spreadAggregate` with the radius chosen
/// like `dynspreadImage` (density over pixels with any non-empty category).
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen(js_name = dynspreadAggregate, unchecked_return_type = "{ data: Uint32Array | Float32Array | Float64Array, px: number }")]
pub fn dynspread_aggregate(
    #[wasm_bindgen(unchecked_param_type = "Uint32Array | Float32Array | Float64Array")]
    agg: JsValue,
    width: f64,
    height: f64,
    threshold: Option<f64>,
    #[wasm_bindgen(js_name = maxPx)] max_px: Option<f64>,
    shape: Option<String>,
    how: Option<String>,
    ncat: Option<f64>,
) -> Result<JsValue, JsError> {
    let (w, h) = dims(width, height)?;
    let layers = to_usize("ncat", ncat.unwrap_or(0.0))?.max(1);
    let max_px = to_usize("maxPx", max_px.unwrap_or(3.0))?;
    let shape = shape.unwrap_or_else(|| "circle".to_owned());
    let threshold = threshold.unwrap_or(0.5);
    let agg = agg_from(&agg)?;
    let op: ArrayOp = how.as_deref().unwrap_or("add").parse().map_err(err)?;
    let (out, px) = agg
        .run(h, w, layers, &Mode::Dynamic(threshold, max_px, &shape), op)
        .map_err(err)?;
    with_px(agg_array(out), px)
}
