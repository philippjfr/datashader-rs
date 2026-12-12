//! `Pyramid`: datashader-core's aggregate pyramid.

use datashader_core::pyramid::{Pyramid as CorePyramid, PyramidKind};
use datashader_core::{Options, Output};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::columns::{with_floats, Column};
use crate::value_error;

/// The whole dataset aggregated once onto a fine square grid and pooled 2x2 into every
/// coarser level, so that the aggregate of a wide view is a copy of cells.
///
/// ``reduction`` is count, sum, min, max, mean or count_cat (with ``codes`` and ``ncat``).
/// The base grid has ``2**bits`` cells a side over ``square=(x0, y0, side)``, by default the
/// square anchored at the data minimum whose side is the larger span. Without ``bits`` the
/// base is the finest that fits ``budget`` bytes (all levels together); an explicit ``bits``
/// whose pyramid takes more than ``budget`` is refused before anything is allocated.
///
/// Every level equals ``points_aggregate`` or ``points_count_cat`` on that level's canvas:
/// bit for bit for counts, min and max, up to summation order for sum and mean.
#[pyclass(module = "datashader_rs", frozen)]
pub struct Pyramid(CorePyramid);

impl Pyramid {
    pub(crate) fn from_core(p: CorePyramid) -> Self {
        Self(p)
    }
}

#[pymethods]
impl Pyramid {
    #[new]
    #[pyo3(signature = (x, y, reduction, values=None, codes=None, ncat=None, square=None, bits=None, budget=256 << 20, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        reduction: &str,
        values: Option<&Bound<'_, PyAny>>,
        codes: Option<PyReadonlyArray1<'_, i32>>,
        ncat: Option<usize>,
        square: Option<(f64, f64, f64)>,
        bits: Option<u32>,
        budget: usize,
        parallel: bool,
    ) -> PyResult<Self> {
        let kind = kind(reduction, ncat)?;
        let (cx, cy) = (Column::extract("x", x)?, Column::extract("y", y)?);
        let cv = values.map(|v| Column::extract("values", v)).transpose()?;
        let cs = codes.as_ref().map(|c| c.as_slice()).transpose()?;
        let options = if parallel {
            Options::parallel()
        } else {
            Options::serial()
        };
        let bits = bits.unwrap_or_else(|| CorePyramid::bits_for_budget(kind, budget));
        let need = CorePyramid::bytes_for(kind, bits);
        if bits <= datashader_core::pyramid::MAX_BITS && need > budget {
            return Err(PyValueError::new_err(format!(
                "a pyramid with bits={bits} takes {need} bytes, more than budget={budget}"
            )));
        }
        let p = with_floats!((&cx, &cy, cv.as_ref()), |xs, ys, vs| py.detach(|| {
            let square = match square {
                Some(s) => s,
                None => CorePyramid::extent(xs, ys).ok_or_else(|| {
                    datashader_core::Error::Invalid("no point has finite coordinates".into())
                })?,
            };
            CorePyramid::build(kind, xs, ys, vs, cs, square, bits, &options)
        }))
        .map_err(value_error)?;
        Ok(Self(p))
    }

    /// Bytes the pyramid that ``Pyramid(..., reduction, ncat=ncat, budget=budget)`` builds
    /// takes, without building it.
    #[staticmethod]
    #[pyo3(signature = (reduction, budget, ncat=None))]
    fn nbytes_for(reduction: &str, budget: usize, ncat: Option<usize>) -> PyResult<usize> {
        let kind = kind(reduction, ncat)?;
        Ok(CorePyramid::bytes_for(
            kind,
            CorePyramid::bits_for_budget(kind, budget),
        ))
    }

    /// ``(x0, y0, side)`` of the square the pyramid covers.
    #[getter]
    fn square(&self) -> (f64, f64, f64) {
        self.0.square()
    }

    /// The base grid has ``2**bits`` cells a side.
    #[getter]
    fn bits(&self) -> u32 {
        self.0.bits()
    }

    /// Bytes held by all levels.
    #[getter]
    fn nbytes(&self) -> usize {
        self.0.bytes()
    }

    /// The cells covering a ``width`` x ``height`` view from the finest level whose cells
    /// are no smaller than a pixel, or None when the base cells are more than
    /// ``max_coarsening`` pixels across or the view misses the data.
    ///
    /// Returns a dict: ``data`` (``(h, w)`` or ``(h, w, ncat)``; uint32 for counts, float64
    /// with NaN for empty cells otherwise), ``x_range`` and ``y_range`` (the whole cells
    /// covered, at least the view) and ``level`` (0 is the base).
    #[pyo3(signature = (x_range, y_range, width, height, max_coarsening=4.0))]
    fn query<'py>(
        &self,
        py: Python<'py>,
        x_range: (f64, f64),
        y_range: (f64, f64),
        width: usize,
        height: usize,
        max_coarsening: f64,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(f) = py.detach(|| {
            self.0
                .query(x_range, y_range, width, height, max_coarsening)
        }) else {
            return Ok(None);
        };
        let shape: Vec<usize> = if f.ncat > 0 {
            vec![f.height, f.width, f.ncat]
        } else {
            vec![f.height, f.width]
        };
        let data = match f.data {
            Output::U32(v) => PyArray1::from_vec(py, v).reshape(shape)?.into_any(),
            Output::F64(v) => PyArray1::from_vec(py, v).reshape(shape)?.into_any(),
        };
        let out = PyDict::new(py);
        out.set_item("data", data)?;
        out.set_item("x_range", f.x_range)?;
        out.set_item("y_range", f.y_range)?;
        out.set_item("level", f.level)?;
        Ok(Some(out))
    }
}

pub(crate) fn kind(reduction: &str, ncat: Option<usize>) -> PyResult<PyramidKind> {
    Ok(if reduction == "count_cat" {
        PyramidKind::CountCat(ncat.ok_or_else(|| PyValueError::new_err("count_cat needs ncat"))?)
    } else {
        PyramidKind::Reduction(reduction.parse().map_err(value_error)?)
    })
}
