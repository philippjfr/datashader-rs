//! PyO3 bindings for the Metal aggregation kernels in `gpu`.

mod gpu;

use std::time::Instant;

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::gpu::{
    ctx, nanmin_f32, nanmin_f64, Ctx, Output, Points, Reduction, Request, Src, Strategy, Timings,
    Upload,
};

/// How coordinates are made f32. See the README for the measured mismatch of each.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mapping {
    /// `f32(x)`, shader computes `x * s + t` like datashader.
    F32,
    /// `f32(x)`, shader computes `(x - lo) * s`.
    GpuOffset,
    /// `f32(x - origin)` with the subtraction in f64 during the conversion pass.
    Offset,
}

impl Mapping {
    fn parse(s: &str) -> PyResult<Self> {
        match s {
            "f32" => Ok(Self::F32),
            "gpu_offset" => Ok(Self::GpuOffset),
            "offset" => Ok(Self::Offset),
            _ => Err(PyValueError::new_err(format!("unknown mapping {s:?}"))),
        }
    }

    fn mode(self) -> u32 {
        (self != Self::F32) as u32
    }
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

fn runtime(e: String) -> PyErr {
    PyRuntimeError::new_err(e)
}

/// Allocation refusals are caller errors (too much data for the configured limit).
fn budget(e: String) -> PyErr {
    if e.contains("exceed") {
        PyValueError::new_err(e)
    } else {
        PyRuntimeError::new_err(e)
    }
}

fn check_len(name: &str, n: usize, expected: usize) -> PyResult<()> {
    if n == expected {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "{name} has length {n}, expected {expected}"
        )))
    }
}

fn nanmin(s: &Src) -> f64 {
    match s {
        Src::F32(s) => nanmin_f32(s),
        Src::F64(s) => nanmin_f64(s),
    }
}

/// Uploads the inputs. `origin` is where the coordinates are shifted to (zero for none).
fn make_points(
    ctx: &Ctx,
    x: &Src,
    y: &Src,
    v: Option<&Src>,
    mapping: Mapping,
    origin: (f64, f64),
    zero_copy: bool,
) -> PyResult<(Points, Vec<Upload>)> {
    check_len("y", y.len(), x.len())?;
    if let Some(v) = v {
        check_len("values", v.len(), x.len())?;
    }
    let (ox, oy) = if mapping == Mapping::Offset {
        origin
    } else {
        (0.0, 0.0)
    };
    // Zero-copy arrays add no device memory, but count them anyway to stay conservative.
    let each = x.len() * 4;
    let (bx, kx) = gpu::upload(ctx, x, ox, zero_copy, 0).map_err(budget)?;
    let (by, ky) = gpu::upload(ctx, y, oy, zero_copy, each).map_err(budget)?;
    let mut kinds = vec![kx, ky];
    let bv = match v {
        Some(v) => {
            let (b, k) = gpu::upload(ctx, v, 0.0, zero_copy, 2 * each).map_err(budget)?;
            kinds.push(k);
            Some(b)
        }
        None => None,
    };
    let pts = Points {
        x: bx,
        y: by,
        v: bv,
        n: x.len(),
        origin: (ox, oy),
        mode: mapping.mode(),
    };
    Ok((pts, kinds))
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
        red: Reduction::parse(reduction)
            .ok_or_else(|| PyValueError::new_err(format!("unknown reduction {reduction:?}")))?,
        strategy: Strategy::parse(strategy).map_err(PyValueError::new_err)?,
        x_range,
        y_range,
        width,
        height,
    })
}

fn upload_name(k: Upload) -> &'static str {
    match k {
        Upload::Converted => "converted",
        Upload::Copied => "copied",
        Upload::ZeroCopy => "zero_copy",
    }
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
    d.set_item(
        "inputs",
        kinds.iter().map(|k| upload_name(*k)).collect::<Vec<_>>(),
    )?;
    Ok(d)
}

fn to_numpy<'py>(
    py: Python<'py>,
    out: Output,
    width: usize,
    height: usize,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(match out {
        Output::U32(v) => PyArray1::from_vec(py, v)
            .reshape([height, width])?
            .into_any(),
        Output::F64(v) => PyArray1::from_vec(py, v)
            .reshape([height, width])?
            .into_any(),
    })
}

fn finish<'py>(
    py: Python<'py>,
    out: Output,
    t: &Timings,
    kinds: &[Upload],
    req: &Request,
    want_timings: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let arr = to_numpy(py, out, req.width, req.height)?;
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
    let ctx = ctx().map_err(runtime)?;
    let req = request(reduction, strategy, x_range, y_range, width, height)?;
    let mapping = Mapping::parse(mapping)?;
    let (xa, ya) = (Arr::extract(x, "x")?, Arr::extract(y, "y")?);
    let va = values.map(|v| Arr::extract(v, "values")).transpose()?;
    let (xs, ys) = (xa.src()?, ya.src()?);
    let vs = va.as_ref().map(|v| v.src()).transpose()?;

    let result = py.detach(|| -> PyResult<_> {
        let t0 = Instant::now();
        let (pts, kinds) = make_points(
            ctx,
            &xs,
            &ys,
            vs.as_ref(),
            mapping,
            (x_range.0, y_range.0),
            zero_copy,
        )?;
        let upload = t0.elapsed().as_secs_f64();
        let (out, mut t) = gpu::aggregate(ctx, &pts, &req).map_err(budget)?;
        t.upload = upload;
        t.total = t0.elapsed().as_secs_f64();
        Ok((out, t, kinds))
    })?;
    let (out, t, kinds) = result;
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
    let ctx = ctx().map_err(runtime)?;
    let req = request("count", "auto", x_range, y_range, width, height)?;
    let mapping = Mapping::parse(mapping)?;
    let (xa, ya) = (Arr::extract(x, "x")?, Arr::extract(y, "y")?);
    let (xs, ys) = (xa.src()?, ya.src()?);
    let out = py.detach(|| -> PyResult<_> {
        let (pts, _) = make_points(ctx, &xs, &ys, None, mapping, (x_range.0, y_range.0), false)?;
        gpu::pixels(ctx, &pts, &req).map_err(budget)
    })?;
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
        let ctx = ctx().map_err(runtime)?;
        let mapping = Mapping::parse(mapping)?;
        let (xa, ya) = (Arr::extract(x, "x")?, Arr::extract(y, "y")?);
        let va = values.map(|v| Arr::extract(v, "values")).transpose()?;
        let (xs, ys) = (xa.src()?, ya.src()?);
        let vs = va.as_ref().map(|v| v.src()).transpose()?;
        let (pts, kinds, upload) = py.detach(|| -> PyResult<_> {
            let t0 = Instant::now();
            let origin = if mapping == Mapping::Offset {
                (nanmin(&xs), nanmin(&ys))
            } else {
                (0.0, 0.0)
            };
            let origin = (
                if origin.0.is_finite() { origin.0 } else { 0.0 },
                if origin.1.is_finite() { origin.1 } else { 0.0 },
            );
            let (pts, kinds) = make_points(ctx, &xs, &ys, vs.as_ref(), mapping, origin, zero_copy)?;
            Ok((pts, kinds, t0.elapsed().as_secs_f64()))
        })?;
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
        self.kinds.iter().map(|k| upload_name(*k)).collect()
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
        let ctx = ctx().map_err(runtime)?;
        let req = request(reduction, strategy, x_range, y_range, width, height)?;
        let (out, t) = py
            .detach(|| gpu::aggregate(ctx, &self.pts, &req))
            .map_err(budget)?;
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
    let c = ctx().map_err(runtime)?;
    let d = PyDict::new(py);
    d.set_item("name", &c.name)?;
    d.set_item("max_threadgroup_memory", c.max_tg_mem)?;
    d.set_item("page_size", gpu::page_size())?;
    d.set_item("max_buffer_length", c.max_buffer)?;
    d.set_item("recommended_working_set", c.working_set)?;
    d.set_item("memory_limit", gpu::memory_limit())?;
    Ok(d)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(points_aggregate, m)?)?;
    m.add_function(wrap_pyfunction!(pixel_indices, m)?)?;
    m.add_function(wrap_pyfunction!(device_info, m)?)?;
    m.add_function(wrap_pyfunction!(memory_limit, m)?)?;
    m.add_function(wrap_pyfunction!(chunk_points, m)?)?;
    m.add_class::<GpuPoints>()?;
    Ok(())
}
