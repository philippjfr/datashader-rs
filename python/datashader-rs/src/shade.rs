//! Shading and spreading from datashader-core: `shade`, `shade_categorical`,
//! `set_background`, `spread` and `dynspread` on numpy arrays.

use std::borrow::Cow;

use datashader_core::predominance as core_pred;
use datashader_core::shade::{self as core_shade, Cells, Colormap, How, Rgb, ShadeOptions};
use datashader_core::spread::{self as core_spread, ArrayOp, ImageOp, SpreadMask};
use numpy::{PyArray1, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::value_error;

fn options(
    how: &str,
    alpha: f64,
    min_alpha: f64,
    span: Option<(f64, f64)>,
    rescale_discrete_levels: bool,
    parallel: bool,
) -> PyResult<ShadeOptions> {
    Ok(ShadeOptions {
        how: how.parse::<How>().map_err(value_error)?,
        alpha,
        min_alpha,
        span,
        rescale_discrete_levels,
        parallel,
    })
}

pub(crate) fn colors(list: Vec<Bound<'_, PyAny>>) -> PyResult<Vec<Rgb>> {
    list.iter().map(color).collect()
}

fn color(c: &Bound<'_, PyAny>) -> PyResult<Rgb> {
    if let Ok(s) = c.extract::<String>() {
        return core_shade::parse_color(&s).map_err(value_error);
    }
    let triple = c
        .extract::<(i64, i64, i64)>()
        .ok()
        .or_else(|| match c.extract::<Vec<i64>>() {
            Ok(v) if v.len() == 3 => Some((v[0], v[1], v[2])),
            _ => None,
        });
    if let Some((r, g, b)) = triple {
        let ch = |v: i64| u8::try_from(v).map_err(|_| PyValueError::new_err("Invalid RGB tuple"));
        return Ok([ch(r)?, ch(g)?, ch(b)?]);
    }
    Err(PyTypeError::new_err(format!(
        "Don't know how to convert {c} to RGB"
    )))
}

fn dims2(shape: &[usize]) -> PyResult<(usize, usize)> {
    match shape {
        [h, w] => Ok((*h, *w)),
        _ => Err(PyValueError::new_err("agg must be 2D")),
    }
}

fn image_out<'py>(
    py: Python<'py>,
    data: Vec<u32>,
    h: usize,
    w: usize,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyArray1::from_vec(py, data).reshape([h, w])?.into_any())
}

/// `tf.shade` on a 2D uint32, float32 or float64 array; returns packed RGBA uint32.
///
/// `cmap` is a list of colours (names, '#rrggbb' or (r, g, b)) to interpolate, or a single
/// colour whose alpha ramps from `min_alpha` to `alpha`.
#[pyfunction]
#[pyo3(signature = (agg, cmap, how="eq_hist", alpha=255.0, min_alpha=40.0, span=None, rescale_discrete_levels=false, parallel=false))]
#[allow(clippy::too_many_arguments)]
pub fn shade<'py>(
    py: Python<'py>,
    agg: &Bound<'py, PyAny>,
    cmap: &Bound<'py, PyAny>,
    how: &str,
    alpha: f64,
    min_alpha: f64,
    span: Option<(f64, f64)>,
    rescale_discrete_levels: bool,
    parallel: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let opts = options(
        how,
        alpha,
        min_alpha,
        span,
        rescale_discrete_levels,
        parallel,
    )?;
    let cmap = if cmap.is_instance_of::<pyo3::types::PyString>()
        || cmap.is_instance_of::<pyo3::types::PyTuple>()
    {
        Colormap::Alpha(color(cmap)?)
    } else {
        Colormap::Ramp(colors(cmap.extract()?)?)
    };
    macro_rules! run {
        ($t:ty, $variant:ident) => {
            if let Ok(a) = agg.extract::<PyReadonlyArrayDyn<'py, $t>>() {
                let (h, w) = dims2(a.shape())?;
                let s = &*slice(&a);
                let img = py
                    .detach(|| core_shade::shade(Cells::$variant(s), h, w, &cmap, &opts))
                    .map_err(value_error)?;
                return image_out(py, img.data, h, w);
            }
        };
    }
    run!(u32, U32);
    run!(f64, F64);
    run!(f32, F32);
    Err(PyTypeError::new_err(
        "agg must be a uint32, float32 or float64 array",
    ))
}

/// `tf.shade` on a (height, width, ncat) uint32 count array, mixing `color_key` colours.
#[pyfunction]
#[pyo3(signature = (agg, color_key, how="eq_hist", alpha=255.0, min_alpha=40.0, span=None, color_baseline=None, rescale_discrete_levels=false, parallel=false))]
#[allow(clippy::too_many_arguments)]
pub fn shade_categorical<'py>(
    py: Python<'py>,
    agg: PyReadonlyArrayDyn<'py, u32>,
    color_key: Vec<Bound<'py, PyAny>>,
    how: &str,
    alpha: f64,
    min_alpha: f64,
    span: Option<(f64, f64)>,
    color_baseline: Option<f64>,
    rescale_discrete_levels: bool,
    parallel: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let opts = options(
        how,
        alpha,
        min_alpha,
        span,
        rescale_discrete_levels,
        parallel,
    )?;
    let (h, w, ncat) = match agg.shape() {
        [h, w, n] => (*h, *w, *n),
        _ => return Err(PyValueError::new_err("agg must be 3D")),
    };
    let colors = colors(color_key)?;
    let s = &*slice(&agg);
    let img = py
        .detach(|| core_shade::shade_categorical(s, h, w, ncat, &colors, color_baseline, &opts))
        .map_err(value_error)?;
    image_out(py, img.data, h, w)
}

/// Predominance or entropy shading of a (height, width, ncat) uint32 count array in OKLab:
/// lightness from the per-pixel total, hue and chroma from the dominant category's colour
/// and its purity (`shading="predominance"`, `palette` is the colour key) or from the
/// colormap `palette` at the pixel's entropy (`shading="entropy"`).
#[pyfunction]
#[pyo3(signature = (agg, palette, shading, how="eq_hist", alpha=255.0, span=None, lightness=core_pred::DEFAULT_LIGHTNESS, rescale_discrete_levels=false, parallel=false))]
#[allow(clippy::too_many_arguments)]
pub fn shade_lightness<'py>(
    py: Python<'py>,
    agg: PyReadonlyArrayDyn<'py, u32>,
    palette: Vec<Bound<'py, PyAny>>,
    shading: &str,
    how: &str,
    alpha: f64,
    span: Option<(f64, f64)>,
    lightness: (f64, f64),
    rescale_discrete_levels: bool,
    parallel: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let opts = options(how, alpha, 0.0, span, rescale_discrete_levels, parallel)?;
    let (h, w, ncat) = match agg.shape() {
        [h, w, n] => (*h, *w, *n),
        _ => return Err(PyValueError::new_err("agg must be 3D")),
    };
    let f = match shading {
        "predominance" => core_pred::shade_predominance,
        "entropy" => core_pred::shade_entropy,
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown shading {shading:?}, expected predominance or entropy"
            )))
        }
    };
    let colors = colors(palette)?;
    let s = &*slice(&agg);
    let img = py
        .detach(|| f(s, h, w, ncat, &colors, lightness, &opts))
        .map_err(value_error)?;
    image_out(py, img.data, h, w)
}

/// `tf.set_background`: composite a packed RGBA image over an opaque colour.
#[pyfunction]
pub fn set_background<'py>(
    py: Python<'py>,
    img: PyReadonlyArrayDyn<'py, u32>,
    color: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (h, w) = dims2(img.shape())?;
    let c = self::color(color)?;
    let mut data = img
        .as_array()
        .as_standard_layout()
        .into_owned()
        .into_raw_vec_and_offset()
        .0;
    core_shade::set_background(&mut data, c);
    image_out(py, data, h, w)
}

fn mask(
    shape: &str,
    px: usize,
    custom: Option<PyReadonlyArrayDyn<'_, bool>>,
) -> PyResult<SpreadMask> {
    match custom {
        Some(m) => {
            let size = match m.shape() {
                [a, b] if a == b => *a,
                _ => {
                    return Err(PyValueError::new_err(
                        "mask must be a square 2 dimensional ndarray with odd dimensions.",
                    ))
                }
            };
            let cells = m.as_array().iter().copied().collect();
            SpreadMask::new(size, cells).map_err(value_error)
        }
        None => SpreadMask::from_shape(shape, px).map_err(value_error),
    }
}

fn layers(shape: &[usize]) -> PyResult<(usize, usize, usize)> {
    match shape {
        [h, w] => Ok((*h, *w, 1)),
        [h, w, n] => Ok((*h, *w, *n)),
        _ => Err(PyValueError::new_err("agg must be 2D or 3D")),
    }
}

/// The array's data, copied only when it is not C-contiguous.
fn slice<'a, T: numpy::Element + Copy>(a: &'a PyReadonlyArrayDyn<'_, T>) -> Cow<'a, [T]> {
    match a.is_c_contiguous().then(|| a.as_slice().ok()).flatten() {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(a.as_array().iter().copied().collect()),
    }
}

/// Spreads (`max_px = None`) or dynspreads an aggregate of one dtype.
#[allow(clippy::too_many_arguments)]
fn spread_agg<'py, T>(
    py: Python<'py>,
    arr: PyReadonlyArrayDyn<'py, T>,
    mask: Option<&SpreadMask>,
    dyn_args: (f64, usize, &str),
    how: Option<&str>,
    parallel: bool,
) -> PyResult<(Bound<'py, PyAny>, usize)>
where
    T: numpy::Element + core_spread::SpreadValue,
{
    let shape = arr.shape().to_vec();
    let (h, w, n) = layers(&shape)?;
    let data = slice(&arr);
    let op: ArrayOp = how.unwrap_or("add").parse().map_err(value_error)?;
    let (threshold, max_px, shape_name) = dyn_args;
    let (out, px) = py
        .detach(|| match mask {
            Some(m) => core_spread::spread(&data, h, w, n, m, op, parallel).map(|o| (o, m.px())),
            None => {
                core_spread::dynspread(&data, h, w, n, threshold, max_px, shape_name, op, parallel)
            }
        })
        .map_err(value_error)?;
    let out: Bound<'py, PyArrayDyn<T>> = PyArray1::from_vec(py, out).reshape(shape)?;
    Ok((out.into_any(), px))
}

#[allow(clippy::too_many_arguments)]
fn spread_any<'py>(
    py: Python<'py>,
    arr: &Bound<'py, PyAny>,
    mask: Option<&SpreadMask>,
    dyn_args: (f64, usize, &str),
    how: Option<&str>,
    image: bool,
    parallel: bool,
) -> PyResult<(Bound<'py, PyAny>, usize)> {
    if image {
        let a = arr.extract::<PyReadonlyArrayDyn<'py, u32>>()?;
        let (h, w) = dims2(a.shape())?;
        let data = slice(&a);
        let op: ImageOp = how.unwrap_or("over").parse().map_err(value_error)?;
        let (threshold, max_px, shape_name) = dyn_args;
        let (out, px) = py
            .detach(|| match mask {
                Some(m) => {
                    core_spread::spread_image(&data, h, w, m, op, parallel).map(|o| (o, m.px()))
                }
                None => core_spread::dynspread_image(
                    &data, h, w, threshold, max_px, shape_name, op, parallel,
                ),
            })
            .map_err(value_error)?;
        return Ok((image_out(py, out, h, w)?, px));
    }
    if let Ok(a) = arr.extract::<PyReadonlyArrayDyn<'py, u32>>() {
        return spread_agg(py, a, mask, dyn_args, how, parallel);
    }
    if let Ok(a) = arr.extract::<PyReadonlyArrayDyn<'py, f64>>() {
        return spread_agg(py, a, mask, dyn_args, how, parallel);
    }
    if let Ok(a) = arr.extract::<PyReadonlyArrayDyn<'py, f32>>() {
        return spread_agg(py, a, mask, dyn_args, how, parallel);
    }
    Err(PyTypeError::new_err(
        "agg must be a uint32, float32 or float64 array",
    ))
}

/// `tf.spread`. `image=True` treats a 2D uint32 array as packed RGBA (default operator
/// 'over'); otherwise it is an aggregate (2D, or 3D with categories last; default 'add').
#[pyfunction]
#[pyo3(signature = (arr, px=1, shape="circle", how=None, mask=None, image=false, parallel=false))]
#[allow(clippy::too_many_arguments)]
pub fn spread<'py>(
    py: Python<'py>,
    arr: &Bound<'py, PyAny>,
    px: usize,
    shape: &str,
    how: Option<&str>,
    mask: Option<PyReadonlyArrayDyn<'py, bool>>,
    image: bool,
    parallel: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let m = self::mask(shape, px, mask)?;
    Ok(spread_any(py, arr, Some(&m), (0.0, 0, shape), how, image, parallel)?.0)
}

/// `tf.dynspread`; returns `(spread array, px)`.
#[pyfunction]
#[pyo3(signature = (arr, threshold=0.5, max_px=3, shape="circle", how=None, image=false, parallel=false))]
#[allow(clippy::too_many_arguments)]
pub fn dynspread<'py>(
    py: Python<'py>,
    arr: &Bound<'py, PyAny>,
    threshold: f64,
    max_px: usize,
    shape: &str,
    how: Option<&str>,
    image: bool,
    parallel: bool,
) -> PyResult<(Bound<'py, PyAny>, usize)> {
    spread_any(
        py,
        arr,
        None,
        (threshold, max_px, shape),
        how,
        image,
        parallel,
    )
}

/// The pre-colormap transform: `(values float64 with NaN for empty, (lo, hi))`, or
/// `(all-NaN, (nan, nan))` when every cell is empty.
#[pyfunction]
#[pyo3(signature = (agg, how="eq_hist", span=None, rescale_discrete_levels=false))]
pub fn normalize<'py>(
    py: Python<'py>,
    agg: &Bound<'py, PyAny>,
    how: &str,
    span: Option<(f64, f64)>,
    rescale_discrete_levels: bool,
) -> PyResult<(Bound<'py, PyAny>, (f64, f64))> {
    let how: How = how.parse().map_err(value_error)?;
    macro_rules! run {
        ($t:ty, $variant:ident) => {
            if let Ok(a) = agg.extract::<PyReadonlyArrayDyn<'py, $t>>() {
                let shape = a.shape().to_vec();
                let s = &*slice(&a);
                let n = py
                    .detach(|| {
                        core_shade::normalize(
                            Cells::$variant(s),
                            how,
                            span,
                            rescale_discrete_levels,
                        )
                    })
                    .map_err(value_error)?;
                let (values, span) = match n {
                    Some(n) => (n.values, n.span),
                    None => (vec![f64::NAN; s.len()], (f64::NAN, f64::NAN)),
                };
                let out: Bound<'py, PyArrayDyn<f64>> =
                    PyArray1::from_vec(py, values).reshape(shape)?;
                return Ok((out.into_any(), span));
            }
        };
    }
    run!(u32, U32);
    run!(f64, F64);
    run!(f32, F32);
    Err(PyTypeError::new_err(
        "agg must be a uint32, float32 or float64 array",
    ))
}

/// A robust colour span ``(lo, hi)`` for ``shade(span=...)``: the ``percentiles`` (0 to 100)
/// of the non-empty cells of a 2D uint32, float32 or float64 aggregate (0 counts and NaN are
/// empty), like ``numpy.nanpercentile`` with empty cells as NaN. None when every cell is empty.
#[pyfunction]
#[pyo3(signature = (agg, percentiles=(1.0, 99.0), parallel=false))]
pub fn percentile_span<'py>(
    py: Python<'py>,
    agg: &Bound<'py, PyAny>,
    percentiles: (f64, f64),
    parallel: bool,
) -> PyResult<Option<(f64, f64)>> {
    macro_rules! run {
        ($t:ty, $variant:ident) => {
            if let Ok(a) = agg.extract::<PyReadonlyArrayDyn<'py, $t>>() {
                let s = &*slice(&a);
                return py
                    .detach(|| {
                        core_shade::percentile_span(Cells::$variant(s), percentiles, parallel)
                    })
                    .map_err(value_error);
            }
        };
    }
    run!(u32, U32);
    run!(f64, F64);
    run!(f32, F32);
    Err(PyTypeError::new_err(
        "agg must be a uint32, float32 or float64 array",
    ))
}

/// Parses a colour name or '#rrggbb' to `(r, g, b)`, like `datashader.colors.rgb`.
#[pyfunction]
pub fn rgb(c: &Bound<'_, PyAny>) -> PyResult<(u8, u8, u8)> {
    let [r, g, b] = color(c)?;
    Ok((r, g, b))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(shade, m)?)?;
    m.add_function(wrap_pyfunction!(shade_categorical, m)?)?;
    m.add_function(wrap_pyfunction!(shade_lightness, m)?)?;
    m.add_function(wrap_pyfunction!(set_background, m)?)?;
    m.add_function(wrap_pyfunction!(spread, m)?)?;
    m.add_function(wrap_pyfunction!(dynspread, m)?)?;
    m.add_function(wrap_pyfunction!(normalize, m)?)?;
    m.add_function(wrap_pyfunction!(percentile_span, m)?)?;
    m.add_function(wrap_pyfunction!(rgb, m)?)?;
    Ok(())
}
