//! `Quantized`: datashader-core's 16-bit quantized coordinates, for servers that send 4 bytes
//! a point and serve full-precision tiles on deep zoom.

use datashader_core::quant::{self, Quantized as CoreQuantized};
use datashader_core::{Canvas, Float, Grid, Options, Reduction};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::{grid_to_numpy, reduction, value_error};

/// Coordinates quantized to 16 bits per axis over their finite extent, one uint32
/// ``qx | qy << 16`` per point (``0xFFFF`` on an axis marks a NaN or infinite coordinate).
///
/// A code dequantizes to the float32 offset ``q * step`` from ``origin``, exactly, and views
/// bin those offsets with datashader.js's float32 rule, so ``aggregate`` here, the WGSL
/// kernels and the browser give identical grids. A point moves by at most about
/// ``step / 2``. Below ``min_steps`` quantization steps per pixel (``needs_refinement``) a
/// client fetches ``tile_rows(visible_tiles(...))`` at full precision.
#[pyclass(module = "datashader_rs", frozen)]
pub struct Quantized(CoreQuantized);

type Tile<'py> = (u32, u32, Bound<'py, PyArray1<usize>>, Quantized);

/// Pack projected float64 metres as (column, row, source rows, Quantized) per occupied tile.
#[pyfunction]
pub fn quantize_mercator<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    zoom: u32,
) -> PyResult<Vec<Tile<'py>>> {
    let (x, y) = (x.as_slice()?, y.as_slice()?);
    let tiles = py
        .detach(|| quant::quantize_mercator(x, y, zoom))
        .map_err(value_error)?;
    Ok(tiles
        .into_iter()
        .map(|t| {
            (
                t.column,
                t.row,
                PyArray1::from_vec(py, t.rows),
                Quantized(t.points),
            )
        })
        .collect())
}

fn view(
    q: &CoreQuantized,
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
) -> PyResult<Canvas> {
    q.canvas(x_range, y_range, width, height)
        .map_err(value_error)
}

#[pymethods]
impl Quantized {
    /// Quantized points from their parts, e.g. as received from a server.
    #[staticmethod]
    fn from_parts(
        origin: (f64, f64),
        step: (f32, f32),
        codes: PyReadonlyArray1<'_, u32>,
    ) -> PyResult<Self> {
        let codes = codes.as_slice()?.to_vec();
        CoreQuantized::from_parts(origin, step, codes)
            .map(Self)
            .map_err(value_error)
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "Quantized(n={}, origin={:?}, step={:?})",
            self.0.len(),
            self.0.origin(),
            self.0.step()
        )
    }

    /// The float64 coordinate of code 0 on each axis.
    #[getter]
    fn origin(&self) -> (f64, f64) {
        self.0.origin()
    }

    /// Data units per code on each axis (float32).
    #[getter]
    fn step(&self) -> (f32, f32) {
        self.0.step()
    }

    /// The packed codes as a uint32 array (a copy).
    #[getter]
    fn codes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, self.0.codes())
    }

    /// ``(x, y)`` float32 offsets from ``origin`` that the kernels bin, NaN when missing.
    fn dequantize<'py>(
        &self,
        py: Python<'py>,
    ) -> (Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>) {
        let (x, y) = py.detach(|| self.0.dequantize());
        (PyArray1::from_vec(py, x), PyArray1::from_vec(py, y))
    }

    /// Quantization steps per pixel of a view on each axis.
    fn steps_per_pixel(
        &self,
        x_range: (f64, f64),
        y_range: (f64, f64),
        width: usize,
        height: usize,
    ) -> PyResult<(f64, f64)> {
        Ok(self
            .0
            .steps_per_pixel(&view(&self.0, x_range, y_range, width, height)?))
    }

    /// Whether a view has fewer than ``min_steps`` steps per pixel on either axis.
    #[pyo3(signature = (x_range, y_range, width, height, min_steps=quant::DEFAULT_MIN_STEPS))]
    fn needs_refinement(
        &self,
        x_range: (f64, f64),
        y_range: (f64, f64),
        width: usize,
        height: usize,
        min_steps: f64,
    ) -> PyResult<bool> {
        let canvas = view(&self.0, x_range, y_range, width, height)?;
        Ok(self.0.needs_refinement(&canvas, min_steps))
    }

    /// Ids (uint32) of the 256 x 256 code tiles that can hold a point of the view.
    fn visible_tiles<'py>(
        &self,
        py: Python<'py>,
        x_range: (f64, f64),
        y_range: (f64, f64),
        width: usize,
        height: usize,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let canvas = view(&self.0, x_range, y_range, width, height)?;
        Ok(PyArray1::from_vec(py, self.0.visible_tiles(&canvas)))
    }

    /// Rows (uint32, increasing) in any of ``tiles``.
    fn tile_rows<'py>(
        &self,
        py: Python<'py>,
        tiles: PyReadonlyArray1<'py, u32>,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let tiles = tiles.as_slice()?;
        let rows = py.detach(|| self.0.tile_rows(tiles));
        Ok(PyArray1::from_vec(py, rows))
    }

    /// Aggregate the dequantized points onto a view like ``points_aggregate``, with the
    /// browser's float32 pixel rule at ``origin``. ``values`` is float32 or float64.
    #[pyo3(signature = (x_range, y_range, width, height, reduction="count", values=None, parallel=false))]
    #[allow(clippy::too_many_arguments)]
    fn aggregate<'py>(
        &self,
        py: Python<'py>,
        x_range: (f64, f64),
        y_range: (f64, f64),
        width: usize,
        height: usize,
        reduction: &str,
        values: Option<&Bound<'py, PyAny>>,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let red = self::reduction(reduction)?;
        let canvas = view(&self.0, x_range, y_range, width, height)?;
        let opts = if parallel {
            Options::parallel()
        } else {
            Options::serial()
        };
        let grid = match values {
            None => py
                .detach(|| quant::aggregate::<f32>(red, &self.0, None, &canvas, &opts))
                .map_err(value_error)?,
            Some(v) => {
                if let Some(res) = try_aggregate::<f32>(py, red, &self.0, v, &canvas, &opts) {
                    res?
                } else if let Some(res) = try_aggregate::<f64>(py, red, &self.0, v, &canvas, &opts)
                {
                    res?
                } else {
                    return Err(PyTypeError::new_err(
                        "values must be a contiguous 1D float32 or float64 array",
                    ));
                }
            }
        };
        let shape = grid.shape();
        grid_to_numpy(py, grid.data, shape)
    }
}

fn try_aggregate<T: Float + numpy::Element>(
    py: Python<'_>,
    red: Reduction,
    q: &CoreQuantized,
    v: &Bound<'_, PyAny>,
    canvas: &Canvas,
    opts: &Options,
) -> Option<PyResult<Grid>> {
    let a = v.extract::<PyReadonlyArray1<'_, T>>().ok()?;
    Some((|| {
        let s = a.as_slice()?;
        py.detach(|| quant::aggregate(red, q, Some(s), canvas, opts))
            .map_err(value_error)
    })())
}

fn try_quantize<T: Float + numpy::Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
) -> Option<PyResult<Quantized>> {
    let x = x.extract::<PyReadonlyArray1<'_, T>>().ok()?;
    let y = y.extract::<PyReadonlyArray1<'_, T>>().ok()?;
    Some((|| {
        let (xs, ys) = (x.as_slice()?, y.as_slice()?);
        py.detach(|| quant::quantize(xs, ys))
            .map(Quantized)
            .map_err(value_error)
    })())
}

/// Quantize ``x`` and ``y`` (contiguous float32 or float64 arrays) to 16 bits per axis.
#[pyfunction]
pub fn quantize(py: Python<'_>, x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<Quantized> {
    if let Some(res) = try_quantize::<f64>(py, x, y) {
        return res;
    }
    if let Some(res) = try_quantize::<f32>(py, x, y) {
        return res;
    }
    Err(PyTypeError::new_err(
        "x and y must be contiguous 1D arrays, both float32 or both float64",
    ))
}
