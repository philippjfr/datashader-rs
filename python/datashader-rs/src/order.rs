//! `RowOrder`: datashader-core's Morton and Hilbert row permutations.

use datashader_core::index::RowOrder as CoreOrder;
use numpy::{PyArray1, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::selection::Selection;
use crate::value_error;

/// A row permutation that sorts points by Morton-ordered grid cell (``morton``) or along
/// a Hilbert curve (``hilbert``), so a spatial selection
/// over the reordered rows is a few long runs and its ``Selection.encode()`` bytes are
/// small (a 30% lasso over 1e8 rows: 12.5 MB in original order, about 55 KB sorted).
///
/// Build it once from the coordinates, reorder every column with ``apply`` and keep the
/// object to translate selections back to original row numbers with ``to_original`` (and
/// forward with ``to_sorted``). Sorted row ``i`` is original row ``order[i]``. Points
/// with a NaN or infinite coordinate go last, in their original order.
#[pyclass(module = "datashader_rs", frozen)]
pub struct RowOrder(CoreOrder);

fn build<T: datashader_core::Float + numpy::Element>(
    py: Python<'_>,
    x: &Bound<'_, PyArray1<T>>,
    y: &Bound<'_, PyArray1<T>>,
    cells: Option<usize>,
    hilbert: bool,
) -> PyResult<CoreOrder> {
    let (xr, yr) = (x.readonly(), y.readonly());
    let (xs, ys) = (xr.as_slice()?, yr.as_slice()?);
    py.detach(|| match (hilbert, cells) {
        (true, _) => CoreOrder::hilbert(xs, ys),
        (false, Some(c)) => CoreOrder::morton_with_cells(xs, ys, c),
        (false, None) => CoreOrder::morton(xs, ys),
    })
    .map_err(value_error)
}

fn build_any(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    cells: Option<usize>,
    hilbert: bool,
) -> PyResult<CoreOrder> {
    let contiguous = |a: &Bound<'_, PyAny>| {
        a.getattr("flags")
            .and_then(|f| f.get_item("C_CONTIGUOUS"))
            .and_then(|c| c.extract::<bool>())
            .unwrap_or(false)
    };
    if !(contiguous(x) && contiguous(y)) {
        return Err(PyValueError::new_err(
            "x and y must be contiguous 1D numpy arrays",
        ));
    }
    if let (Ok(xa), Ok(ya)) = (x.cast::<PyArray1<f64>>(), y.cast::<PyArray1<f64>>()) {
        return build(py, xa, ya, cells, hilbert);
    }
    if let (Ok(xa), Ok(ya)) = (x.cast::<PyArray1<f32>>(), y.cast::<PyArray1<f32>>()) {
        return build(py, xa, ya, cells, hilbert);
    }
    Err(PyValueError::new_err(
        "x and y must be 1D numpy arrays, both float32 or both float64",
    ))
}

fn gather<'py, T: numpy::Element + Copy + Send + Sync>(
    py: Python<'py>,
    order: &CoreOrder,
    values: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Ok(arr) = values.cast::<PyArray1<T>>() else {
        return Ok(None);
    };
    if !arr.is_contiguous() {
        return Ok(None);
    }
    let r = arr.readonly();
    let src = r.as_slice()?;
    let out = py.detach(|| order.apply(src)).map_err(value_error)?;
    Ok(Some(PyArray1::from_vec(py, out).into_any()))
}

fn rows<T: numpy::Element + Copy>(arr: &Bound<'_, PyAny>) -> Option<PyResult<Vec<u32>>>
where
    u32: TryFrom<T>,
{
    let a = arr.cast::<PyArray1<T>>().ok()?;
    let r = a.readonly();
    let out: Option<Vec<u32>> = r
        .as_array()
        .iter()
        .map(|&v| u32::try_from(v).ok())
        .collect();
    Some(out.ok_or_else(|| PyValueError::new_err("row order has a negative or too large row")))
}

#[pymethods]
impl RowOrder {
    /// Wraps a permutation given as a 1D integer array (``numpy.argsort`` output works):
    /// sorted row ``i`` is original row ``order[i]``. Raises ``ValueError`` unless every
    /// row appears exactly once.
    #[new]
    fn new(py: Python<'_>, order: &Bound<'_, PyAny>) -> PyResult<Self> {
        let arr = py.import("numpy")?.call_method1("asarray", (order,))?;
        macro_rules! try_dtype {
            ($($t:ty),*) => {$(
                if let Some(o) = rows::<$t>(&arr) {
                    let o = o?;
                    return py
                        .detach(|| CoreOrder::from_order(o))
                        .map(Self)
                        .map_err(value_error);
                }
            )*};
        }
        try_dtype!(u32, i64, i32, u64, u16, i16, u8, i8);
        Err(PyTypeError::new_err("order must be a 1D integer array"))
    }

    /// The order of the cells of a ``SpatialIndex`` over ``x`` and ``y`` (contiguous,
    /// both float32 or both float64). ``cells`` sets the number of grid cells, default one
    /// per 8 points; rows within a cell keep their original order.
    #[staticmethod]
    #[pyo3(signature = (x, y, cells=None))]
    fn morton(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        cells: Option<usize>,
    ) -> PyResult<Self> {
        build_any(py, x, y, cells, false).map(Self)
    }

    /// Rows sorted by their distance along a Hilbert curve of order 16 over the extent of
    /// the finite points (contiguous ``x`` and ``y``, both float32 or both float64), equal
    /// distances in row order. Columns reordered by it keep every quadtree cell in one run
    /// of rows; ``HilbertIndex`` indexes them.
    #[staticmethod]
    fn hilbert(py: Python<'_>, x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<Self> {
        build_any(py, x, y, None, true).map(Self)
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    /// The permutation as a uint32 array (a copy): sorted row ``i`` is original row
    /// ``order[i]``.
    #[getter]
    fn order<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, self.0.order())
    }

    /// The inverse permutation as a uint32 array: original row ``j`` is sorted row
    /// ``inverse()[j]``.
    fn inverse<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        let inv = py.detach(|| self.0.inverse());
        PyArray1::from_vec(py, inv)
    }

    /// A column in sorted order, ``values[order]``. Numeric arrays are gathered in
    /// parallel; anything else goes through ``numpy.take``.
    fn apply<'py>(
        &self,
        py: Python<'py>,
        values: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        macro_rules! try_dtype {
            ($($t:ty),*) => {$(
                if let Some(out) = gather::<$t>(py, &self.0, values)? {
                    return Ok(out);
                }
            )*};
        }
        try_dtype!(f32, f64, i8, i16, i32, i64, u8, u16, u32, u64, bool);
        let np = py.import("numpy")?;
        let arr = np.call_method1("asarray", (values,))?;
        let len: usize = arr.len()?;
        if len != self.0.len() {
            return Err(PyValueError::new_err(format!(
                "values has {len} rows, expected {}",
                self.0.len()
            )));
        }
        np.call_method1("take", (arr, self.order(py), 0))
    }

    /// A selection over sorted rows as the same rows in original numbering.
    fn to_original(&self, py: Python<'_>, selection: &Selection) -> PyResult<Selection> {
        py.detach(|| self.0.to_original(&selection.0))
            .map(Selection)
            .map_err(value_error)
    }

    /// A selection over original rows as the same rows in sorted numbering.
    fn to_sorted(&self, py: Python<'_>, selection: &Selection) -> PyResult<Selection> {
        py.detach(|| self.0.to_sorted(&selection.0))
            .map(Selection)
            .map_err(value_error)
    }

    fn __repr__(&self) -> String {
        format!("RowOrder(len={})", self.0.len())
    }
}
