//! Bindings for datashader-metal, exposed as `datashader_rs._native._metal`.

use std::time::Instant;

use datashader_core::{Canvas, Error as CoreError, Output};
use datashader_metal::{
    self as gpu, Ctx, Error, Mapping, Points, Request, Src, Strategy, Timings, Upload,
};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Budget refusals and bad arguments are `ValueError`; invalid ranges, missing values and
/// device failures stay `RuntimeError` as in the datashader_metal experiment.
fn py_err(e: Error) -> PyErr {
    match &e {
        Error::Memory(_)
        | Error::Invalid(_)
        | Error::Core(CoreError::LengthMismatch { .. } | CoreError::UnknownReduction(_)) => {
            PyValueError::new_err(e.to_string())
        }
        _ => PyRuntimeError::new_err(e.to_string()),
    }
}

fn ctx() -> PyResult<&'static Ctx> {
    gpu::ctx().map_err(py_err)
}

enum Arr<'py> {
    F32(PyReadonlyArray1<'py, f32>),
    F64(PyReadonlyArray1<'py, f64>),
}

impl<'py> Arr<'py> {
    fn extract(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        if let Ok(a) = obj.extract::<PyReadonlyArray1<'py, f32>>() {
            Ok(Self::F32(a))
        } else if let Ok(a) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
            Ok(Self::F64(a))
        } else {
            Err(PyTypeError::new_err(format!(
                "{name} must be a 1D float32 or float64 numpy array"
            )))
        }
    }

    fn src(&self) -> PyResult<Src<'_>> {
        Ok(match self {
            Self::F32(a) => Src::F32(a.as_slice()?),
            Self::F64(a) => Src::F64(a.as_slice()?),
        })
    }
}

fn request(
    reduction: &str,
    strategy: &str,
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
) -> PyResult<Request> {
    Ok(Request {
        red: reduction.parse().map_err(|e| py_err(Error::Core(e)))?,
        strategy: Strategy::parse(strategy).map_err(py_err)?,
        canvas: Canvas::new(x_range, y_range, width, height).map_err(|e| py_err(e.into()))?,
    })
}

fn mapping(s: &str) -> PyResult<Mapping> {
    s.parse().map_err(py_err)
}

fn timings_dict<'py>(
    py: Python<'py>,
    t: &Timings,
    kinds: &[Upload],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("upload", t.upload)?;
    d.set_item("gpu", t.gpu)?;
    d.set_item("gpu_wall", t.gpu_wall)?;
    d.set_item("readback", t.readback)?;
    d.set_item("total", t.total)?;
    d.set_item("inputs", kinds.iter().map(|k| k.name()).collect::<Vec<_>>())?;
    Ok(d)
}

fn finish<'py>(
    py: Python<'py>,
    out: Output,
    t: &Timings,
    kinds: &[Upload],
    req: &Request,
    want_timings: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let arr = crate::grid_to_numpy(py, out, req.canvas.shape())?;
    if want_timings {
        Ok((arr, timings_dict(py, t, kinds)?)
            .into_pyobject(py)?
            .into_any())
    } else {
        Ok(arr)
    }
}

/// Aggregate 2D points on the GPU onto a `(height, width)` grid like `ds.Canvas.points`.
///
/// Inputs are float32 or float64 numpy arrays (float64 is converted to float32 first).
/// `count` returns uint32; the others float64 with NaN for empty bins.
#[pyfunction]
#[pyo3(signature = (x, y, x_range, y_range, width, height, reduction, values=None, strategy="auto", mapping="offset", zero_copy=false, timings=false))]
#[allow(clippy::too_many_arguments)]
fn points_aggregate<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
    reduction: &str,
    values: Option<&Bound<'py, PyAny>>,
    strategy: &str,
    mapping: &str,
    zero_copy: bool,
    timings: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let ctx = ctx()?;
    let req = request(reduction, strategy, x_range, y_range, width, height)?;
    let mapping = self::mapping(mapping)?;
    let (xa, ya) = (Arr::extract(x, "x")?, Arr::extract(y, "y")?);
    let va = values.map(|v| Arr::extract(v, "values")).transpose()?;
    let (xs, ys) = (xa.src()?, ya.src()?);
    let vs = va.as_ref().map(|v| v.src()).transpose()?;

    let (out, t, kinds) = py
        .detach(|| -> Result<_, Error> {
            let t0 = Instant::now();
            let origin = (x_range.0, y_range.0);
            let (pts, kinds) = Points::new(ctx, &xs, &ys, vs.as_ref(), mapping, origin, zero_copy)?;
            let upload = t0.elapsed().as_secs_f64();
            let (out, mut t) = gpu::aggregate(ctx, &pts, &req)?;
            t.upload = upload;
            t.total = t0.elapsed().as_secs_f64();
            Ok((out, t, kinds))
        })
        .map_err(py_err)?;
    finish(py, out, &t, &kinds, &req, timings)
}

/// Per-point cell index (`2**32 - 1` if dropped) under a mapping, for measuring mismatches.
#[pyfunction]
#[pyo3(signature = (x, y, x_range, y_range, width, height, mapping="offset"))]
#[allow(clippy::too_many_arguments)]
fn pixel_indices<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
    mapping: &str,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let ctx = ctx()?;
    let req = request("count", "auto", x_range, y_range, width, height)?;
    let mapping = self::mapping(mapping)?;
    let (xa, ya) = (Arr::extract(x, "x")?, Arr::extract(y, "y")?);
    let (xs, ys) = (xa.src()?, ya.src()?);
    let out = py
        .detach(|| -> Result<_, Error> {
            let origin = (x_range.0, y_range.0);
            let (pts, _) = Points::new(ctx, &xs, &ys, None, mapping, origin, false)?;
            gpu::pixels(ctx, &pts, &req)
        })
        .map_err(py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

/// Points resident on the device, aggregated repeatedly for different ranges and canvases.
#[pyclass]
struct GpuPoints {
    pts: Points,
    kinds: Vec<Upload>,
    upload: f64,
}

#[pymethods]
impl GpuPoints {
    /// With `mapping="offset"` coordinates are stored relative to their minimum, so zooming
    /// into data far from the origin keeps f32 precision. `zero_copy` wraps page-aligned
    /// float32 arrays without copying; the caller must keep them alive and unchanged.
    #[new]
    #[pyo3(signature = (x, y, values=None, mapping="offset", zero_copy=false))]
    fn new(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        values: Option<&Bound<'_, PyAny>>,
        mapping: &str,
        zero_copy: bool,
    ) -> PyResult<Self> {
        let ctx = ctx()?;
        let mapping = self::mapping(mapping)?;
        let (xa, ya) = (Arr::extract(x, "x")?, Arr::extract(y, "y")?);
        let va = values.map(|v| Arr::extract(v, "values")).transpose()?;
        let (xs, ys) = (xa.src()?, ya.src()?);
        let vs = va.as_ref().map(|v| v.src()).transpose()?;
        let (pts, kinds, upload) = py
            .detach(|| -> Result<_, Error> {
                let t0 = Instant::now();
                let origin = if mapping == Mapping::Offset {
                    gpu::data_origin(&xs, &ys)
                } else {
                    (0.0, 0.0)
                };
                let (pts, kinds) =
                    Points::new(ctx, &xs, &ys, vs.as_ref(), mapping, origin, zero_copy)?;
                Ok((pts, kinds, t0.elapsed().as_secs_f64()))
            })
            .map_err(py_err)?;
        Ok(Self { pts, kinds, upload })
    }

    #[getter]
    fn n(&self) -> usize {
        self.pts.n
    }

    #[getter]
    fn origin(&self) -> (f64, f64) {
        self.pts.origin
    }

    /// Seconds spent building the device buffers.
    #[getter]
    fn upload_seconds(&self) -> f64 {
        self.upload
    }

    #[getter]
    fn upload_kinds(&self) -> Vec<&'static str> {
        self.kinds.iter().map(|k| k.name()).collect()
    }

    #[pyo3(signature = (x_range, y_range, width, height, reduction, strategy="auto", timings=false))]
    #[allow(clippy::too_many_arguments)]
    fn aggregate<'py>(
        &self,
        py: Python<'py>,
        x_range: (f64, f64),
        y_range: (f64, f64),
        width: usize,
        height: usize,
        reduction: &str,
        strategy: &str,
        timings: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let ctx = ctx()?;
        let req = request(reduction, strategy, x_range, y_range, width, height)?;
        let (out, t) = py
            .detach(|| gpu::aggregate(ctx, &self.pts, &req))
            .map_err(py_err)?;
        finish(py, out, &t, &[], &req, timings)
    }
}

/// Largest total of Metal buffers a single call or `GpuPoints` may request (default 2 GiB).
/// Larger requests raise `ValueError` before anything is allocated.
#[pyfunction]
#[pyo3(signature = (nbytes=None))]
fn memory_limit(nbytes: Option<usize>) -> usize {
    if let Some(n) = nbytes {
        gpu::set_memory_limit(n);
    }
    gpu::memory_limit()
}

/// Points per command buffer (default 2**25); lowering it splits work into more submissions.
#[pyfunction]
#[pyo3(signature = (points=None))]
fn chunk_points(points: Option<usize>) -> usize {
    if let Some(n) = points {
        gpu::set_chunk(n);
    }
    gpu::chunk_size()
}

/// Device name and limits, or raises if there is no Metal device.
#[pyfunction]
fn device_info(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let c = ctx()?;
    let d = PyDict::new(py);
    d.set_item("name", &c.name)?;
    d.set_item("max_threadgroup_memory", c.max_tg_mem)?;
    d.set_item("page_size", gpu::page_size())?;
    d.set_item("max_buffer_length", c.max_buffer)?;
    d.set_item("recommended_working_set", c.working_set)?;
    d.set_item("memory_limit", gpu::memory_limit())?;
    Ok(d)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(points_aggregate, m)?)?;
    m.add_function(wrap_pyfunction!(pixel_indices, m)?)?;
    m.add_function(wrap_pyfunction!(device_info, m)?)?;
    m.add_function(wrap_pyfunction!(memory_limit, m)?)?;
    m.add_function(wrap_pyfunction!(chunk_points, m)?)?;
    m.add_class::<GpuPoints>()?;
    Ok(())
}
