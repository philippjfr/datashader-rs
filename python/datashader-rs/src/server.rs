//! Server-side aggregation for clients that shade the aggregate themselves: aggregation of
//! float32 or float64 columns, and the encoder and decoder of the aggregate wire format.

use datashader_core::wire::{self, Codec, DataRef, EncodeOptions, Meta, WireReduction};
use datashader_core::{Canvas, Options, Reduction};
use numpy::{
    PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::value_error;

fn wire_error(e: wire::WireError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Columns of one float type; the core kernels take f32 and f64 without conversion.
enum Columns<'py> {
    F32(
        PyReadonlyArray1<'py, f32>,
        PyReadonlyArray1<'py, f32>,
        Option<PyReadonlyArray1<'py, f32>>,
    ),
    F64(
        PyReadonlyArray1<'py, f64>,
        PyReadonlyArray1<'py, f64>,
        Option<PyReadonlyArray1<'py, f64>>,
    ),
}

fn columns<'py>(
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    values: Option<&Bound<'py, PyAny>>,
) -> PyResult<Columns<'py>> {
    if let (Ok(x), Ok(y)) = (x.extract(), y.extract()) {
        let v = values.map(|v| v.extract()).transpose().map_err(|_| {
            PyValueError::new_err("values must have the same float dtype as x and y")
        })?;
        return Ok(Columns::F32(x, y, v));
    }
    if let (Ok(x), Ok(y)) = (x.extract(), y.extract()) {
        let v = values.map(|v| v.extract()).transpose().map_err(|_| {
            PyValueError::new_err("values must have the same float dtype as x and y")
        })?;
        return Ok(Columns::F64(x, y, v));
    }
    Err(PyValueError::new_err(
        "x and y must be 1D float32 or float64 arrays of the same dtype",
    ))
}

fn canvas_for(
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
    origin: Option<(f64, f64)>,
) -> PyResult<Canvas> {
    match origin {
        Some(o) => Canvas::browser(x_range, y_range, width, height, o),
        None => Canvas::new(x_range, y_range, width, height),
    }
    .map_err(value_error)
}

/// Aggregates float32 or float64 columns on the Rust core.
///
/// `reduction` is count, sum, min, max, mean, count_cat or color_sum. count_cat takes int32
/// `codes` and `ncat` and returns a `(height, width, ncat)` uint32 grid; color_sum also takes
/// `colors` (one colour per category) and returns its `(4, height, width)` uint32 planes, the
/// totals and the red, green and blue sums (`datashader_core::color_sum`).
///
/// With `origin`, `x` and `y` are float32 offsets from that float64 origin and the points are
/// binned with datashader.js's float32 rule (`Canvas::browser`), so the aggregate equals the
/// browser's for points uploaded with the same origin.
#[pyfunction]
#[pyo3(signature = (x, y, x_range, y_range, width, height, reduction, values=None, codes=None, ncat=None, parallel=true, origin=None, colors=None, selection=None))]
#[allow(clippy::too_many_arguments)]
pub fn server_aggregate<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
    reduction: &str,
    values: Option<&Bound<'py, PyAny>>,
    codes: Option<PyReadonlyArray1<'py, i32>>,
    ncat: Option<usize>,
    parallel: bool,
    origin: Option<(f64, f64)>,
    colors: Option<Vec<Bound<'py, PyAny>>>,
    selection: Option<PyRef<'py, crate::selection::Selection>>,
) -> PyResult<Bound<'py, PyAny>> {
    let canvas = canvas_for(x_range, y_range, width, height, origin)?;
    let options = Options {
        parallel,
        ..Options::default()
    };
    let cols = columns(x, y, values)?;
    if origin.is_some() && matches!(cols, Columns::F64(..)) {
        return Err(PyValueError::new_err(
            "with an origin, x and y must be float32 offsets from it",
        ));
    }
    let sel = selection.as_deref().map(|s| &s.0);
    if reduction == "color_sum" {
        if sel.is_some() {
            return Err(PyValueError::new_err("use count_cat for selected rows"));
        }
        let (Some(codes), Some(ncat), Some(colors)) = (codes, ncat, colors) else {
            return Err(PyValueError::new_err(
                "color_sum requires codes, ncat and colors",
            ));
        };
        let colors = crate::shade::colors(colors)?;
        let cs = codes.as_slice()?;
        let grid = match &cols {
            Columns::F32(x, y, _) => {
                let (xs, ys) = (x.as_slice()?, y.as_slice()?);
                py.detach(|| {
                    datashader_core::color_sum::color_sum(
                        xs, ys, cs, ncat, &colors, &canvas, &options,
                    )
                })
            }
            Columns::F64(x, y, _) => {
                let (xs, ys) = (x.as_slice()?, y.as_slice()?);
                py.detach(|| {
                    datashader_core::color_sum::color_sum(
                        xs, ys, cs, ncat, &colors, &canvas, &options,
                    )
                })
            }
        }
        .map_err(value_error)?;
        let shape = grid.shape();
        return Ok(PyArray1::from_vec(py, grid.data).reshape(shape)?.into_any());
    }
    if reduction == "count_cat" {
        let (codes, ncat) = match (codes, ncat) {
            (Some(c), Some(n)) => (c, n),
            _ => return Err(PyValueError::new_err("count_cat requires codes and ncat")),
        };
        let cs = codes.as_slice()?;
        macro_rules! count {
            ($x:expr, $y:expr) => {{
                let (xs, ys) = ($x.as_slice()?, $y.as_slice()?);
                py.detach(|| match sel {
                    Some(s) => datashader_core::selection::count_cat_selected(
                        xs, ys, cs, ncat, s, &canvas, &options,
                    ),
                    None => datashader_core::count_cat(xs, ys, cs, ncat, &canvas, &options),
                })
            }};
        }
        let grid = match &cols {
            Columns::F32(x, y, _) => count!(x, y),
            Columns::F64(x, y, _) => count!(x, y),
        }
        .map_err(value_error)?;
        let shape = grid.shape();
        return Ok(PyArray1::from_vec(py, grid.data).reshape(shape)?.into_any());
    }
    let red: Reduction = reduction.parse().map_err(value_error)?;
    macro_rules! aggregate {
        ($x:expr, $y:expr, $v:expr) => {{
            let (xs, ys) = ($x.as_slice()?, $y.as_slice()?);
            let vs = $v.as_ref().map(|v| v.as_slice()).transpose()?;
            py.detach(|| match sel {
                Some(s) => datashader_core::selection::aggregate_selected(
                    red, xs, ys, vs, s, &canvas, &options,
                ),
                None => datashader_core::aggregate(red, xs, ys, vs, &canvas, &options),
            })
        }};
    }
    let grid = match &cols {
        Columns::F32(x, y, v) => aggregate!(x, y, v),
        Columns::F64(x, y, v) => aggregate!(x, y, v),
    }
    .map_err(value_error)?;
    let shape = grid.shape();
    crate::grid_to_numpy(py, grid.data, shape)
}

/// The per-category counts of the one pixel `(col, row)` (row 0 at the bottom) of the canvas
/// `server_aggregate` would bin into with the same arguments: the breakdown a color_sum
/// aggregate does not keep, for a hover. A `(ncat,)` uint32 array; one scan over the points.
#[pyfunction]
#[pyo3(signature = (x, y, codes, ncat, x_range, y_range, width, height, col, row, origin=None))]
#[allow(clippy::too_many_arguments)]
pub fn server_cell_counts<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    codes: PyReadonlyArray1<'py, i32>,
    ncat: usize,
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
    col: usize,
    row: usize,
    origin: Option<(f64, f64)>,
) -> PyResult<Bound<'py, PyAny>> {
    let canvas = canvas_for(x_range, y_range, width, height, origin)?;
    let cs = codes.as_slice()?;
    let counts = match columns(x, y, None)? {
        Columns::F32(x, y, _) => {
            let (xs, ys) = (x.as_slice()?, y.as_slice()?);
            py.detach(|| {
                datashader_core::color_sum::cell_counts(xs, ys, cs, ncat, &canvas, col, row)
            })
        }
        Columns::F64(x, y, _) => {
            let (xs, ys) = (x.as_slice()?, y.as_slice()?);
            py.detach(|| {
                datashader_core::color_sum::cell_counts(xs, ys, cs, ncat, &canvas, col, row)
            })
        }
    }
    .map_err(value_error)?;
    Ok(PyArray1::from_vec(py, counts).into_any())
}

fn parse_name<T>(kind: &str, name: &str, f: impl Fn(&str) -> Option<T>) -> PyResult<T> {
    f(name).ok_or_else(|| PyValueError::new_err(format!("unknown {kind} {name:?}")))
}

/// Encodes a C-contiguous uint32, float32 or float64 aggregate of shape `(height, width)`
/// or, for count_cat, `(height, width, ncat)` into the aggregate wire format. The summaries
/// `predominance` and `entropy_count` (see `summary`) and the colour sums `color_sum` (see
/// `color_sum`) are `(planes, height, width)` uint32 arrays and need `ncat`.
#[pyfunction]
#[pyo3(signature = (agg, reduction, x_range, y_range, id=0, codec="deflate", level=None, filters=None, ncat=None))]
#[allow(clippy::too_many_arguments)]
pub fn encode_aggregate<'py>(
    py: Python<'py>,
    agg: &Bound<'py, PyAny>,
    reduction: &str,
    x_range: (f64, f64),
    y_range: (f64, f64),
    id: u64,
    codec: &str,
    level: Option<u32>,
    filters: Option<u8>,
    ncat: Option<u32>,
) -> PyResult<Bound<'py, PyBytes>> {
    let reduction = parse_name("reduction", reduction, WireReduction::from_name)?;
    let codec = parse_name("codec", codec, Codec::from_name)?;
    let options = EncodeOptions {
        codec,
        level: level.unwrap_or(codec.default_level()),
        filters,
    };
    fn meta_for(
        shape: &[usize],
        reduction: WireReduction,
        id: u64,
        x_range: (f64, f64),
        y_range: (f64, f64),
        ncat: Option<u32>,
    ) -> PyResult<Meta> {
        let dim = |i: usize| {
            u32::try_from(shape[i]).map_err(|_| PyValueError::new_err("aggregate is too large"))
        };
        if let Some(want) = reduction.planes() {
            let (Some(ncat), [planes, _, _]) = (ncat, shape) else {
                return Err(PyValueError::new_err(
                    "a summary or colour sums are a (planes, height, width) array and need ncat",
                ));
            };
            if *planes != want {
                return Err(PyValueError::new_err(format!(
                    "a {reduction} aggregate has {want} planes, got {planes}"
                )));
            }
            return Ok(Meta {
                reduction,
                width: dim(2)?,
                height: dim(1)?,
                ncat,
                id,
                x_range,
                y_range,
            });
        }
        let ncat = match shape.len() {
            2 => 0,
            3 => dim(2)?,
            n => {
                return Err(PyValueError::new_err(format!(
                    "aggregate must be 2D or 3D, got {n} dimensions"
                )))
            }
        };
        Ok(Meta {
            reduction,
            width: dim(1)?,
            height: dim(0)?,
            ncat,
            id,
            x_range,
            y_range,
        })
    }
    macro_rules! encode_as {
        ($t:ty, $variant:ident) => {
            if let Ok(arr) = agg.extract::<PyReadonlyArrayDyn<'py, $t>>() {
                let meta = meta_for(arr.shape(), reduction, id, x_range, y_range, ncat)?;
                // as_slice also accepts Fortran order, whose memory is not row-major.
                let data = arr
                    .as_slice()
                    .ok()
                    .filter(|_| arr.is_c_contiguous())
                    .ok_or_else(|| PyValueError::new_err("aggregate must be C-contiguous"))?;
                let bytes = py
                    .detach(|| wire::encode(&meta, DataRef::$variant(data), &options))
                    .map_err(wire_error)?;
                return Ok(PyBytes::new(py, &bytes));
            }
        };
    }
    encode_as!(u32, U32);
    encode_as!(f32, F32);
    encode_as!(f64, F64);
    Err(PyValueError::new_err(
        "aggregate must be a uint32, float32 or float64 numpy array",
    ))
}

fn header_dict<'py>(py: Python<'py>, h: &wire::Header) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("version", h.version)?;
    d.set_item("reduction", h.reduction.name())?;
    d.set_item("dtype", h.dtype.name())?;
    d.set_item("codec", h.codec.name())?;
    d.set_item("filters", h.filters)?;
    d.set_item("width", h.width)?;
    d.set_item("height", h.height)?;
    d.set_item("ncat", h.ncat)?;
    d.set_item("id", h.id)?;
    d.set_item("x_range", h.x_range)?;
    d.set_item("y_range", h.y_range)?;
    d.set_item("span", h.span)?;
    d.set_item("raw_bytes", h.raw_bytes)?;
    d.set_item("payload_bytes", h.payload_bytes)?;
    Ok(d)
}

/// Decodes the aggregate wire format into `(array, header)`.
#[pyfunction]
pub fn decode_aggregate<'py>(
    py: Python<'py>,
    data: &[u8],
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyDict>)> {
    let decoded = py.detach(|| wire::decode(data)).map_err(wire_error)?;
    let shape = decoded.header.shape();
    let arr = match decoded.data {
        wire::Data::U32(v) => PyArray1::from_vec(py, v).reshape(shape)?.into_any(),
        wire::Data::F32(v) => PyArray1::from_vec(py, v).reshape(shape)?.into_any(),
        wire::Data::F64(v) => PyArray1::from_vec(py, v).reshape(shape)?.into_any(),
    };
    Ok((arr, header_dict(py, &decoded.header)?))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(server_aggregate, m)?)?;
    m.add_function(wrap_pyfunction!(server_cell_counts, m)?)?;
    m.add_function(wrap_pyfunction!(encode_aggregate, m)?)?;
    m.add_function(wrap_pyfunction!(decode_aggregate, m)?)?;
    m.add("WIRE_VERSION", wire::VERSION)?;
    Ok(())
}
