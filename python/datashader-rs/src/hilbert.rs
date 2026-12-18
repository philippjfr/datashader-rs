//! `HilbertIndex`: datashader-core's range index over columns in Hilbert order.

use datashader_core::index::{
    partitions as core_partitions, words_for, Circle, HilbertIndex as CoreIndex, Polygon, Rect,
    Region, RowRange,
};
use datashader_core::Float;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::index::{rings, Coords};
use crate::value_error;

/// Spatial index over coordinates sorted with ``RowOrder.hilbert``: a box query returns a
/// few contiguous row ranges, so reading the rows of a view is a handful of slices rather
/// than a gather over scattered rows.
///
/// Build the order once, reorder every column with ``RowOrder.apply`` (or load columns
/// saved in that order) and build the index over the reordered ``x`` and ``y``; it raises
/// ``ValueError`` when they are not in Hilbert order. It holds one uint32 offset per cell
/// (about half a byte a point) and keeps references to the arrays, like ``SpatialIndex``,
/// whose query methods it shares: ``select_box``, ``select_polygon``, ``select_radius``,
/// ``rows_box`` (sorted here), ``count_box`` and ``nearest``.
#[pyclass(module = "datashader_rs", frozen)]
pub struct HilbertIndex {
    index: CoreIndex,
    coords: Coords,
}

macro_rules! with_xy {
    ($me:expr, $py:expr, |$xs:ident, $ys:ident| $body:expr) => {
        match &$me.coords {
            Coords::F32(xa, ya) => {
                let (xr, yr) = (xa.bind($py).readonly(), ya.bind($py).readonly());
                let ($xs, $ys) = (xr.as_slice()?, yr.as_slice()?);
                $body
            }
            Coords::F64(xa, ya) => {
                let (xr, yr) = (xa.bind($py).readonly(), ya.bind($py).readonly());
                let ($xs, $ys) = (xr.as_slice()?, yr.as_slice()?);
                $body
            }
        }
    };
}

type Pair<'py, T> = (Bound<'py, PyArray1<T>>, Bound<'py, PyArray1<T>>);
type Partitions<'py> = (Bound<'py, PyArray2<u64>>, Bound<'py, PyArray2<f64>>);

fn contiguous_pair<'py, T: numpy::Element>(
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
) -> PyResult<Option<Pair<'py, T>>> {
    match (x.cast::<PyArray1<T>>(), y.cast::<PyArray1<T>>()) {
        (Ok(xa), Ok(ya)) => {
            if !(xa.is_contiguous() && ya.is_contiguous()) {
                return Err(PyValueError::new_err(
                    "coordinate arrays must be contiguous",
                ));
            }
            Ok(Some((xa.clone(), ya.clone())))
        }
        _ => Ok(None),
    }
}

fn ranges_array<'py>(py: Python<'py>, ranges: &[RowRange]) -> Bound<'py, PyArray2<u64>> {
    let flat: Vec<u64> = ranges
        .iter()
        .flat_map(|r| [r.start as u64, r.end as u64])
        .collect();
    PyArray1::from_vec(py, flat)
        .reshape([ranges.len(), 2])
        .expect("2 values per range")
}

impl HilbertIndex {
    fn query<'py, R: Region>(
        &self,
        py: Python<'py>,
        region: &R,
        out: Option<Bound<'py, PyArray1<u64>>>,
    ) -> PyResult<Bound<'py, PyArray1<u64>>> {
        let n = self.index.len();
        let out = match out {
            Some(o) if o.len() != words_for(n) => {
                return Err(PyValueError::new_err(format!(
                    "out has {} words, expected {} for {n} points",
                    o.len(),
                    words_for(n)
                )))
            }
            Some(o) => o,
            None => PyArray1::zeros(py, words_for(n), false),
        };
        {
            let mut rw = out.readwrite();
            let words = rw.as_slice_mut()?;
            with_xy!(self, py, |xs, ys| py
                .detach(|| self.index.select(xs, ys, region, words))
                .map_err(value_error)?);
        }
        Ok(out)
    }
}

fn rect(x_range: (f64, f64), y_range: (f64, f64)) -> Rect {
    Rect::new(x_range.0, y_range.0, x_range.1, y_range.1)
}

#[pymethods]
impl HilbertIndex {
    /// Builds the index over ``x`` and ``y`` in Hilbert order (contiguous, both float32 or
    /// both float64). ``level`` sets a ``2**level`` by ``2**level`` grid (at most 12); the
    /// default has about 8 points per cell.
    #[new]
    #[pyo3(signature = (x, y, level=None))]
    fn new(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        level: Option<u32>,
    ) -> PyResult<Self> {
        fn build<T: Float + numpy::Element>(
            py: Python<'_>,
            xa: &Bound<'_, PyArray1<T>>,
            ya: &Bound<'_, PyArray1<T>>,
            level: Option<u32>,
        ) -> PyResult<CoreIndex> {
            let (xr, yr) = (xa.readonly(), ya.readonly());
            let (xs, ys) = (xr.as_slice()?, yr.as_slice()?);
            py.detach(|| match level {
                Some(l) => CoreIndex::with_level(xs, ys, l),
                None => CoreIndex::new(xs, ys),
            })
            .map_err(value_error)
        }
        if let Some((xa, ya)) = contiguous_pair::<f64>(x, y)? {
            let index = build(py, &xa, &ya, level)?;
            return Ok(Self {
                index,
                coords: Coords::F64(xa.unbind(), ya.unbind()),
            });
        }
        if let Some((xa, ya)) = contiguous_pair::<f32>(x, y)? {
            let index = build(py, &xa, &ya, level)?;
            return Ok(Self {
                index,
                coords: Coords::F32(xa.unbind(), ya.unbind()),
            });
        }
        Err(PyValueError::new_err(
            "x and y must be 1D numpy arrays, both float32 or both float64",
        ))
    }

    fn __len__(&self) -> usize {
        self.index.len()
    }

    /// Bytes held by the index.
    #[getter]
    fn nbytes(&self) -> usize {
        self.index.bytes()
    }

    /// Bits per axis of the index grid.
    #[getter]
    fn level(&self) -> u32 {
        self.index.level()
    }

    /// Fewest ``[start, end)`` row ranges, an ``(n, 2)`` uint64 array in row order, that hold
    /// every point in the box, found without testing a point. They may hold points outside
    /// it: for consumers that bin by position anyway, such as an aggregation over the view.
    fn cover_box<'py>(
        &self,
        py: Python<'py>,
        x_range: (f64, f64),
        y_range: (f64, f64),
    ) -> Bound<'py, PyArray2<u64>> {
        let r = rect(x_range, y_range);
        let ranges = py.detach(|| self.index.cover(&r));
        ranges_array(py, &ranges)
    }

    /// Row ranges holding every point in the box, as ``(ranges, inside)``: an ``(n, 2)``
    /// uint64 array of ``[start, end)`` in row order, and a bool array that is true for the
    /// ranges whose every point is in the box.
    fn ranges_box<'py>(
        &self,
        py: Python<'py>,
        x_range: (f64, f64),
        y_range: (f64, f64),
    ) -> (Bound<'py, PyArray2<u64>>, Bound<'py, PyArray1<bool>>) {
        let r = rect(x_range, y_range);
        let ranges = py.detach(|| self.index.ranges(&r));
        let inside: Vec<bool> = ranges.iter().map(|r| r.inside).collect();
        (ranges_array(py, &ranges), PyArray1::from_vec(py, inside))
    }

    /// Rows with ``x0 <= x <= x1`` and ``y0 <= y <= y1``, as a uint64 bitmask.
    #[pyo3(signature = (x_range, y_range, out=None))]
    fn select_box<'py>(
        &self,
        py: Python<'py>,
        x_range: (f64, f64),
        y_range: (f64, f64),
        out: Option<Bound<'py, PyArray1<u64>>>,
    ) -> PyResult<Bound<'py, PyArray1<u64>>> {
        self.query(py, &rect(x_range, y_range), out)
    }

    /// Rows with ``x0 <= x <= x1`` and ``y0 <= y <= y1`` as a sorted uint32 array.
    fn rows_box<'py>(
        &self,
        py: Python<'py>,
        x_range: (f64, f64),
        y_range: (f64, f64),
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let r = rect(x_range, y_range);
        let rows = with_xy!(self, py, |xs, ys| py.detach(|| self.index.rows(xs, ys, &r)))
            .map_err(value_error)?;
        Ok(PyArray1::from_vec(py, rows))
    }

    /// Number of points in the box; with ``limit``, some number above ``limit`` once the
    /// count exceeds it.
    #[pyo3(signature = (x_range, y_range, limit=None))]
    fn count_box(
        &self,
        py: Python<'_>,
        x_range: (f64, f64),
        y_range: (f64, f64),
        limit: Option<usize>,
    ) -> PyResult<usize> {
        let r = rect(x_range, y_range);
        with_xy!(self, py, |xs, ys| py
            .detach(|| self.index.count(xs, ys, &r, limit)))
        .map_err(value_error)
    }

    /// Rows inside a polygon (even-odd rule), as a uint64 bitmask; see
    /// ``SpatialIndex.select_polygon``.
    /// With ``strict=True`` points exactly on an edge are excluded.
    #[pyo3(signature = (polygon, out=None, *, strict=false))]
    fn select_polygon<'py>(
        &self,
        py: Python<'py>,
        polygon: &Bound<'py, PyAny>,
        out: Option<Bound<'py, PyArray1<u64>>>,
        strict: bool,
    ) -> PyResult<Bound<'py, PyArray1<u64>>> {
        let mut rs = Vec::new();
        rings(polygon, 0, &mut rs)?;
        let poly = Polygon::from_rings(rs).map_err(value_error)?.strict(strict);
        self.query(py, &poly, out)
    }

    /// Rows within Euclidean distance ``r`` of ``(x, y)``, as a uint64 bitmask.
    #[pyo3(signature = (x, y, r, out=None))]
    fn select_radius<'py>(
        &self,
        py: Python<'py>,
        x: f64,
        y: f64,
        r: f64,
        out: Option<Bound<'py, PyArray1<u64>>>,
    ) -> PyResult<Bound<'py, PyArray1<u64>>> {
        let circle = Circle::new(x, y, r).map_err(value_error)?;
        self.query(py, &circle, out)
    }

    /// Rows of the ``k`` points nearest to ``(x, y)``, nearest first and ties by row.
    #[pyo3(signature = (x, y, k, max_dist=None))]
    fn nearest<'py>(
        &self,
        py: Python<'py>,
        x: f64,
        y: f64,
        k: usize,
        max_dist: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let rows = with_xy!(self, py, |xs, ys| self
            .index
            .nearest(xs, ys, x, y, k, max_dist))
        .map_err(value_error)?;
        Ok(PyArray1::from_vec(py, rows))
    }

    fn __repr__(&self) -> String {
        format!(
            "HilbertIndex(len={}, level={})",
            self.index.len(),
            self.index.level()
        )
    }
}

/// Bounds of every chunk of ``rows`` consecutive rows, as ``(ranges, bounds)``: an
/// ``(n, 2)`` uint64 array of ``[start, end)`` and an ``(n, 4)`` float64 array of
/// ``(x0, x1, y0, y1)`` (NaN for a chunk without a finite point). Over columns in Hilbert
/// order the chunks are spatially compact, like row groups of a Hilbert-sorted Parquet file.
/// ``aligned=True`` (columns in Hilbert order only) makes chunks of at most ``rows`` rows that
/// follow the curve's quadtree instead, so that no chunk joins a dense cell with distant points
/// of a sparse one.
#[pyfunction]
#[pyo3(signature = (x, y, rows, aligned=false))]
pub fn partitions<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    rows: usize,
    aligned: bool,
) -> PyResult<Partitions<'py>> {
    fn run<T: Float + numpy::Element>(
        py: Python<'_>,
        xa: &Bound<'_, PyArray1<T>>,
        ya: &Bound<'_, PyArray1<T>>,
        rows: usize,
        aligned: bool,
    ) -> PyResult<Vec<datashader_core::index::RowPartition>> {
        let (xr, yr) = (xa.readonly(), ya.readonly());
        let (xs, ys) = (xr.as_slice()?, yr.as_slice()?);
        py.detach(|| {
            if aligned {
                datashader_core::index::aligned_partitions(xs, ys, rows)
            } else {
                core_partitions(xs, ys, rows)
            }
        })
        .map_err(value_error)
    }
    let parts = if let Some((xa, ya)) = contiguous_pair::<f64>(x, y)? {
        run(py, &xa, &ya, rows, aligned)?
    } else if let Some((xa, ya)) = contiguous_pair::<f32>(x, y)? {
        run(py, &xa, &ya, rows, aligned)?
    } else {
        return Err(PyValueError::new_err(
            "x and y must be 1D numpy arrays, both float32 or both float64",
        ));
    };
    let ranges: Vec<u64> = parts
        .iter()
        .flat_map(|p| [p.start as u64, p.end as u64])
        .collect();
    let bounds: Vec<f64> = parts
        .iter()
        .flat_map(|p| {
            let b = p.bounds;
            if b.x0 > b.x1 {
                [f64::NAN; 4]
            } else {
                [b.x0, b.x1, b.y0, b.y1]
            }
        })
        .collect();
    let n = parts.len();
    Ok((
        PyArray1::from_vec(py, ranges).reshape([n, 2])?,
        PyArray1::from_vec(py, bounds).reshape([n, 4])?,
    ))
}
