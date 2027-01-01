//! Bindings for datashader-wgpu, exposed as `datashader_rs._native._gpu`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use datashader_core::Float;
use datashader_wgpu::{Context, Error, Report};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::selection::Selection;
use crate::{canvas, grid_to_numpy};

/// The shared context, created on first use and dropped when its device is lost so that the
/// next call opens a new one.
static CONTEXT: Mutex<Option<Arc<Context>>> = Mutex::new(None);
/// The memory limit applied to every context this module opens.
static MEMORY_LIMIT: AtomicUsize = AtomicUsize::new(datashader_wgpu::DEFAULT_MEMORY_LIMIT);

fn py_err(e: Error) -> PyErr {
    if matches!(e, Error::DeviceLost(_)) {
        *CONTEXT.lock().unwrap() = None;
    }
    match &e {
        Error::Core(_) | Error::Memory(_) | Error::Unsupported(_) => {
            PyValueError::new_err(e.to_string())
        }
        _ => PyRuntimeError::new_err(e.to_string()),
    }
}

fn context(py: Python<'_>) -> PyResult<Arc<Context>> {
    py.detach(|| {
        let mut slot = CONTEXT.lock().unwrap();
        if let Some(ctx) = slot.as_ref() {
            return Ok(ctx.clone());
        }
        let ctx = Arc::new(Context::new()?);
        ctx.set_memory_limit(MEMORY_LIMIT.load(Ordering::Relaxed));
        *slot = Some(ctx.clone());
        Ok(ctx)
    })
    .map_err(py_err)
}

fn timings_dict<'py>(
    py: Python<'py>,
    upload: Option<f64>,
    r: &Report,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    if let Some(u) = upload {
        d.set_item("upload", u)?;
    }
    d.set_item("aggregate", r.aggregate_ms / 1e3)?;
    d.set_item("readback", r.readback_ms / 1e3)?;
    d.set_item("kernel", r.kernel_ms.map(|ms| ms / 1e3))?;
    Ok(d)
}

fn with_timings<'py>(
    py: Python<'py>,
    grid: Bound<'py, PyAny>,
    timings: Option<(Option<f64>, Report)>,
) -> PyResult<Bound<'py, PyAny>> {
    match timings {
        Some((upload, r)) => Ok((grid, timings_dict(py, upload, &r)?)
            .into_pyobject(py)?
            .into_any()),
        None => Ok(grid),
    }
}

#[allow(clippy::too_many_arguments)]
fn upload<'py, T: Float + numpy::Element>(
    py: Python<'py>,
    ctx: &Context,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    values: Option<&Bound<'py, PyAny>>,
    codes: Option<&[i32]>,
    origin: Option<(f64, f64)>,
    coordinates: &str,
) -> PyResult<datashader_wgpu::Points> {
    let x = x.extract::<PyReadonlyArray1<'py, T>>()?;
    let y = y.extract::<PyReadonlyArray1<'py, T>>()?;
    let v = values
        .map(|v| v.extract::<PyReadonlyArray1<'py, T>>())
        .transpose()?;
    let (xs, ys) = (x.as_slice()?, y.as_slice()?);
    let vs = v.as_ref().map(|v| v.as_slice()).transpose()?;
    py.detach(|| {
        // Parsed first so that an unknown name is rejected whatever it would have matched.
        let projection: datashader_core::Projection = coordinates.parse()?;
        let pts = match (projection, coordinates) {
            (datashader_core::Projection::WebMercator, _) => {
                datashader_wgpu::Points::from_lnglat(ctx, xs, ys, vs, origin)?
            }
            (_, "mercator") => datashader_wgpu::Points::from_mercator(ctx, xs, ys, vs, origin)?,
            _ => datashader_wgpu::Points::with_origin(ctx, xs, ys, vs, origin)?,
        };
        match codes {
            Some(c) => pts.with_codes(ctx, c),
            None => Ok(pts),
        }
    })
    .map_err(py_err)
}

/// Points resident on the GPU, uploaded once and aggregated onto any number of views.
///
/// `x`, `y` and `values` are contiguous 1D arrays, all float32 or all float64; `codes` are
/// int32 category codes for `count_cat`. Coordinates are stored as float32 offsets from
/// `origin` (default: the data minimum), plus their float32 residuals when those are not
/// exact, so deep zooms keep their resolution.
#[pyclass(module = "datashader_rs.gpu", frozen)]
pub(crate) struct Points {
    ctx: Arc<Context>,
    inner: datashader_wgpu::Points,
    has_values: bool,
    has_codes: bool,
    upload_seconds: f64,
    /// The mask of the last selection aggregated, rewritten in place by the next one.
    mask: Mutex<Option<datashader_wgpu::Mask>>,
    /// The labeling pipeline, compiled by the first `assign_label`.
    labeler: OnceLock<datashader_wgpu::Labeler>,
}

impl Points {
    /// Runs `f` with `selection` written to the resident mask; `None` without a selection.
    fn with_mask<T>(
        &self,
        selection: Option<&Selection>,
        f: impl FnOnce(Option<&datashader_wgpu::Mask>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let Some(sel) = selection else { return f(None) };
        let mut slot = self.mask.lock().unwrap();
        match slot.as_mut() {
            Some(m) if m.len() == sel.0.len() => m.update(&self.ctx, &sel.0)?,
            _ => {
                // Drop the old mask before allocating, so both never count against the limit.
                *slot = None;
                *slot = Some(datashader_wgpu::Mask::new(&self.ctx, &sel.0)?);
            }
        }
        f(slot.as_ref())
    }
}

fn filter(mask: Option<&datashader_wgpu::Mask>, unselected: bool) -> datashader_wgpu::Filter<'_> {
    use datashader_wgpu::Filter;
    match (mask, unselected) {
        (None, _) => Filter::All,
        (Some(m), false) => Filter::Selected(m),
        (Some(m), true) => Filter::Unselected(m),
    }
}

#[pymethods]
impl Points {
    #[new]
    #[pyo3(signature = (x, y, values=None, codes=None, origin=None, *, coordinates="cartesian"))]
    fn new<'py>(
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        values: Option<&Bound<'py, PyAny>>,
        codes: Option<PyReadonlyArray1<'py, i32>>,
        origin: Option<(f64, f64)>,
        coordinates: &str,
    ) -> PyResult<Self> {
        let ctx = context(py)?;
        let cs = codes.as_ref().map(|c| c.as_slice()).transpose()?;
        let t = Instant::now();
        let inner = if x.extract::<PyReadonlyArray1<'py, f32>>().is_ok() {
            upload::<f32>(py, &ctx, x, y, values, cs, origin, coordinates)?
        } else if x.extract::<PyReadonlyArray1<'py, f64>>().is_ok() {
            upload::<f64>(py, &ctx, x, y, values, cs, origin, coordinates)?
        } else {
            return Err(PyTypeError::new_err(
                "x must be a contiguous 1D float32 or float64 array",
            ));
        };
        Ok(Self {
            ctx,
            inner,
            has_values: values.is_some(),
            has_codes: codes.is_some(),
            upload_seconds: t.elapsed().as_secs_f64(),
            mask: Mutex::new(None),
            labeler: OnceLock::new(),
        })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        let py_bool = |b: bool| if b { "True" } else { "False" };
        format!(
            "Points(n={}, values={}, codes={})",
            self.inner.len(),
            py_bool(self.has_values),
            py_bool(self.has_codes)
        )
    }

    /// The float64 point subtracted from every coordinate before conversion to float32.
    #[getter]
    fn origin(&self) -> (f64, f64) {
        self.inner.origin()
    }

    #[getter]
    fn has_values(&self) -> bool {
        self.has_values
    }

    #[getter]
    fn has_codes(&self) -> bool {
        self.has_codes
    }

    /// Wall-clock seconds the upload took, including the host-side conversion.
    #[getter]
    fn upload_seconds(&self) -> f64 {
        self.upload_seconds
    }

    /// Aggregate onto a `(height, width)` grid, like `datashader_rs.points_aggregate`.
    ///
    /// `count` returns uint32 (counting non-NaN values when the points have values), the
    /// others float64 with NaN for empty bins. With `timings` returns `(grid, dict)`.
    ///
    /// With a `selection` (a `datashader_rs.Selection` of `len(points)` rows) only the
    /// selected rows are aggregated, or only the others with `unselected=True`. The selection
    /// is written to a mask kept on the GPU; the points are not uploaded again.
    #[pyo3(signature = (
        x_range, y_range, width, height, reduction="count", timings=false,
        selection=None, unselected=false, range_coordinates="mercator",
    ))]
    #[allow(clippy::too_many_arguments)]
    fn aggregate<'py>(
        &self,
        py: Python<'py>,
        x_range: (f64, f64),
        y_range: (f64, f64),
        width: usize,
        height: usize,
        reduction: &str,
        timings: bool,
        selection: Option<PyRef<'py, Selection>>,
        unselected: bool,
        range_coordinates: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let red = crate::reduction(reduction)?;
        let (x_range, y_range) =
            crate::projection::_project_ranges(x_range, y_range, range_coordinates)?;
        let canvas = canvas(x_range, y_range, width, height)?;
        let sel = selection.as_deref();
        let (grid, report) = py
            .detach(|| {
                self.with_mask(sel, |m| {
                    let f = filter(m, unselected);
                    datashader_wgpu::aggregate_filtered(&self.ctx, &self.inner, red, &canvas, f)
                })
            })
            .map_err(py_err)?;
        let shape = grid.shape();
        let out = grid_to_numpy(py, grid.data, shape)?;
        with_timings(py, out, timings.then_some((None, report)))
    }

    /// Per-category count into a `(height, width, ncat)` uint32 grid; codes outside
    /// `0..ncat` are skipped. `ncat` is at most 256. `selection` and `unselected` restrict
    /// the rows as in `aggregate`.
    #[pyo3(signature = (
        ncat, x_range, y_range, width, height, timings=false, selection=None, unselected=false,
        range_coordinates="mercator",
    ))]
    #[allow(clippy::too_many_arguments)]
    fn count_cat<'py>(
        &self,
        py: Python<'py>,
        ncat: usize,
        x_range: (f64, f64),
        y_range: (f64, f64),
        width: usize,
        height: usize,
        timings: bool,
        selection: Option<PyRef<'py, Selection>>,
        unselected: bool,
        range_coordinates: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (x_range, y_range) =
            crate::projection::_project_ranges(x_range, y_range, range_coordinates)?;
        let canvas = canvas(x_range, y_range, width, height)?;
        let sel = selection.as_deref();
        let (grid, report) = py
            .detach(|| {
                self.with_mask(sel, |m| {
                    let f = filter(m, unselected);
                    datashader_wgpu::count_cat_filtered(&self.ctx, &self.inner, ncat, &canvas, f)
                })
            })
            .map_err(py_err)?;
        let shape = grid.shape();
        let out = PyArray1::from_vec(py, grid.data).reshape(shape)?.into_any();
        with_timings(py, out, timings.then_some((None, report)))
    }

    /// `datashader_rs.summary` of `count_cat`, a `(planes, height, width)` uint32 array. The
    /// counts stay on the GPU and two or three words a pixel come back. The predominance
    /// planes equal the CPU's; the entropy is computed in float32, so it can differ by one
    /// step of 4095.
    #[pyo3(signature = (
        ncat, x_range, y_range, width, height, kind="predominance", timings=false,
        range_coordinates="mercator",
    ))]
    #[allow(clippy::too_many_arguments)]
    fn summary<'py>(
        &self,
        py: Python<'py>,
        ncat: usize,
        x_range: (f64, f64),
        y_range: (f64, f64),
        width: usize,
        height: usize,
        kind: &str,
        timings: bool,
        range_coordinates: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let kind = crate::summary_kind(kind)?;
        let (x_range, y_range) =
            crate::projection::_project_ranges(x_range, y_range, range_coordinates)?;
        let canvas = canvas(x_range, y_range, width, height)?;
        let (data, report) = py
            .detach(|| datashader_wgpu::summary(&self.ctx, &self.inner, ncat, &canvas, kind))
            .map_err(py_err)?;
        let out = PyArray1::from_vec(py, data)
            .reshape([kind.planes(), height, width])?
            .into_any();
        with_timings(py, out, timings.then_some((None, report)))
    }

    /// How mixed the categories of each pixel are, like `datashader_rs.mixing` of
    /// `count_cat`: a `(height, width)` float64 grid, NaN for empty pixels. `measure` is
    /// `"entropy"` or `"purity"`. The counts stay on the GPU and are reduced there in float32,
    /// within about 1e-6 of the CPU. `selection` and `unselected` restrict the rows as in
    /// `aggregate`.
    #[pyo3(signature = (
        ncat, x_range, y_range, width, height, measure, timings=false, selection=None,
        unselected=false, range_coordinates="mercator",
    ))]
    #[allow(clippy::too_many_arguments)]
    fn mixing<'py>(
        &self,
        py: Python<'py>,
        ncat: usize,
        x_range: (f64, f64),
        y_range: (f64, f64),
        width: usize,
        height: usize,
        measure: &str,
        timings: bool,
        selection: Option<PyRef<'py, Selection>>,
        unselected: bool,
        range_coordinates: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let m = crate::mixing_measure(measure)?;
        let (x_range, y_range) =
            crate::projection::_project_ranges(x_range, y_range, range_coordinates)?;
        let canvas = canvas(x_range, y_range, width, height)?;
        let sel = selection.as_deref();
        let (grid, report) = py
            .detach(|| {
                self.with_mask(sel, |mask| {
                    let f = filter(mask, unselected);
                    datashader_wgpu::mixing_filtered(&self.ctx, &self.inner, ncat, &canvas, m, f)
                })
            })
            .map_err(py_err)?;
        let shape = grid.shape();
        let out = grid_to_numpy(py, grid.data, shape)?;
        with_timings(py, out, timings.then_some((None, report)))
    }

    /// Live labeling: sets the code of every row of `selection` (a `datashader_rs.Selection`
    /// of `len(points)` rows) to `label`, in place on the GPU, like
    /// `datashader_rs.assign_label`. Only the selection moves (len / 8 bytes); the next
    /// `count_cat` shows the new labels. A negative label leaves the rows out of count_cat,
    /// so -1 works as "unlabeled". The points need codes. Returns the seconds the pass took.
    fn assign_label<'py>(
        &self,
        py: Python<'py>,
        selection: PyRef<'py, Selection>,
        label: i32,
    ) -> PyResult<f64> {
        if !self.has_codes {
            return Err(PyValueError::new_err(
                "assign_label needs points uploaded with codes",
            ));
        }
        let sel = &*selection;
        let report = py
            .detach(|| {
                self.with_mask(Some(sel), |m| {
                    let m = m.expect("with_mask passes the mask of a selection");
                    let labeler = self
                        .labeler
                        .get_or_init(|| datashader_wgpu::Labeler::new(&self.ctx));
                    labeler.assign(&self.ctx, &self.inner, m, label)
                })
            })
            .map_err(py_err)?;
        Ok(report.aggregate_ms / 1e3)
    }

    /// The current codes (the label column) as an int32 array, read back from the GPU, or
    /// None without codes.
    fn read_codes<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<i32>>>> {
        let codes = py
            .detach(|| self.inner.read_codes(&self.ctx))
            .map_err(py_err)?;
        Ok(codes.map(|c| PyArray1::from_vec(py, c)))
    }

    /// Counts every point by whether `selection` selects it: a `(height, width, 2)` uint32
    /// grid of `[unselected, selected]` counts, like `datashader_rs.count_split`, for drawing
    /// the selection over a dimmed base from one aggregate. The points need no codes.
    #[pyo3(signature = (
        selection, x_range, y_range, width, height, timings=false, range_coordinates="mercator",
    ))]
    #[allow(clippy::too_many_arguments)]
    fn count_split<'py>(
        &self,
        py: Python<'py>,
        selection: PyRef<'py, Selection>,
        x_range: (f64, f64),
        y_range: (f64, f64),
        width: usize,
        height: usize,
        timings: bool,
        range_coordinates: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (x_range, y_range) =
            crate::projection::_project_ranges(x_range, y_range, range_coordinates)?;
        let canvas = canvas(x_range, y_range, width, height)?;
        let sel = &*selection;
        let (grid, report) = py
            .detach(|| {
                self.with_mask(Some(sel), |m| {
                    let m = m.expect("with_mask passes the mask of a selection");
                    datashader_wgpu::count_split(&self.ctx, &self.inner, &canvas, m)
                })
            })
            .map_err(py_err)?;
        let shape = grid.shape();
        let out = PyArray1::from_vec(py, grid.data).reshape(shape)?.into_any();
        with_timings(py, out, timings.then_some((None, report)))
    }
}

/// Upload, aggregate and drop the points in one call. See `Points.aggregate`.
#[pyfunction]
#[pyo3(signature = (x, y, x_range, y_range, width, height, reduction, values=None, timings=false, coordinates="cartesian"))]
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
    timings: bool,
    coordinates: &str,
) -> PyResult<Bound<'py, PyAny>> {
    // Validate the view before paying for the upload.
    canvas(x_range, y_range, width, height)?;
    let pts = Points::new(py, x, y, values, None, None, coordinates)?;
    let out = pts.aggregate(
        py, x_range, y_range, width, height, reduction, timings, None, false, "mercator",
    )?;
    if !timings {
        return Ok(out);
    }
    let (grid, t): (Bound<'py, PyAny>, Bound<'py, PyDict>) = out.extract()?;
    t.set_item("upload", pts.upload_seconds)?;
    Ok((grid, t).into_pyobject(py)?.into_any())
}

/// Upload and count per category in one call. See `Points.count_cat`.
#[pyfunction]
#[pyo3(signature = (
    x, y, codes, ncat, x_range, y_range, width, height, *, coordinates="cartesian",
    range_coordinates="mercator",
))]
#[allow(clippy::too_many_arguments)]
fn points_count_cat<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    codes: PyReadonlyArray1<'py, i32>,
    ncat: usize,
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
    coordinates: &str,
    range_coordinates: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (x_range, y_range) =
        crate::projection::_project_ranges(x_range, y_range, range_coordinates)?;
    canvas(x_range, y_range, width, height)?;
    let pts = Points::new(py, x, y, None, Some(codes), None, coordinates)?;
    pts.count_cat(
        py, ncat, x_range, y_range, width, height, false, None, false, "mercator",
    )
}

/// Upload and compute a mixing measure in one call. See `Points.mixing`.
#[pyfunction]
#[pyo3(signature = (
    x, y, codes, ncat, x_range, y_range, width, height, measure, *, coordinates="cartesian",
    range_coordinates="mercator",
))]
#[allow(clippy::too_many_arguments)]
fn points_mixing<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    codes: PyReadonlyArray1<'py, i32>,
    ncat: usize,
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
    measure: &str,
    coordinates: &str,
    range_coordinates: &str,
) -> PyResult<Bound<'py, PyAny>> {
    crate::mixing_measure(measure)?;
    let (x_range, y_range) =
        crate::projection::_project_ranges(x_range, y_range, range_coordinates)?;
    canvas(x_range, y_range, width, height)?;
    let pts = Points::new(py, x, y, None, Some(codes), None, coordinates)?;
    pts.mixing(
        py, ncat, x_range, y_range, width, height, measure, false, None, false, "mercator",
    )
}

/// Adapter name, backend, device type and driver, the memory limit and current allocation.
#[pyfunction]
fn device_info(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let ctx = context(py)?;
    let info = ctx.adapter_info();
    let d = PyDict::new(py);
    d.set_item("name", &info.name)?;
    d.set_item("backend", info.backend.to_str())?;
    d.set_item("device_type", format!("{:?}", info.device_type))?;
    d.set_item("driver", &info.driver)?;
    d.set_item("driver_info", &info.driver_info)?;
    d.set_item("memory_limit", ctx.memory_limit())?;
    d.set_item("allocated", ctx.allocated())?;
    Ok(d)
}

/// Get, or with `nbytes` set, the limit on GPU memory checked before every allocation.
#[pyfunction]
#[pyo3(signature = (nbytes=None))]
fn memory_limit(nbytes: Option<usize>) -> usize {
    if let Some(n) = nbytes {
        MEMORY_LIMIT.store(n, Ordering::Relaxed);
        if let Some(ctx) = CONTEXT.lock().unwrap().as_ref() {
            ctx.set_memory_limit(n);
        }
    }
    MEMORY_LIMIT.load(Ordering::Relaxed)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Points>()?;
    m.add_function(wrap_pyfunction!(points_aggregate, m)?)?;
    m.add_function(wrap_pyfunction!(points_count_cat, m)?)?;
    m.add_function(wrap_pyfunction!(points_mixing, m)?)?;
    m.add_function(wrap_pyfunction!(device_info, m)?)?;
    m.add_function(wrap_pyfunction!(memory_limit, m)?)?;
    m.add("MAX_CATEGORIES", datashader_wgpu::MAX_CATEGORIES)?;
    Ok(())
}
