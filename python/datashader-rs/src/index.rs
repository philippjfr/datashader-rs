//! `SpatialIndex`: datashader-core's GridIndex over a pair of NumPy coordinate arrays.

use datashader_core::index::{words_for, Circle, Polygon, Rect, Region};
use datashader_core::{Float, GridIndex};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::value_error;

pub(crate) enum Coords {
    F32(Py<PyArray1<f32>>, Py<PyArray1<f32>>),
    F64(Py<PyArray1<f64>>, Py<PyArray1<f64>>),
}

/// Spatial index over point coordinates for box, polygon, radius and nearest-neighbour
/// queries.
///
/// Built once in O(n) from contiguous float32 or float64 arrays, which it keeps references
/// to: modifying them in place afterwards gives wrong selections, so build a new index
/// instead. Points with a NaN or infinite coordinate are never selected.
///
/// Selections are returned as bitmasks of little-endian uint64 words, bit ``i % 64`` of word
/// ``i // 64`` standing for row ``i``; ``np.unpackbits(words.view(np.uint8),
/// bitorder="little")[:n].astype(bool)`` turns one into a boolean mask. Passing ``out`` ORs
/// the rows into an existing bitmask instead.
#[pyclass(module = "datashader_rs", frozen)]
pub struct SpatialIndex {
    pub(crate) index: GridIndex,
    pub(crate) coords: Coords,
}

fn contiguous<'py, T: numpy::Element>(
    a: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyArray1<T>>>> {
    match a.cast::<PyArray1<T>>() {
        Ok(arr) if arr.is_contiguous() => Ok(Some(arr.clone())),
        Ok(_) => Err(PyValueError::new_err(
            "coordinate arrays must be contiguous",
        )),
        Err(_) => Ok(None),
    }
}

fn query<'py, R: Region>(
    py: Python<'py>,
    me: &SpatialIndex,
    region: &R,
    out: Option<Bound<'py, PyArray1<u64>>>,
) -> PyResult<(Bound<'py, PyArray1<u64>>, usize)> {
    let n = me.index.len();
    let out = match out {
        Some(o) => {
            if o.len() != words_for(n) {
                return Err(PyValueError::new_err(format!(
                    "out has {} words, expected {} for {n} points",
                    o.len(),
                    words_for(n)
                )));
            }
            o
        }
        None => PyArray1::zeros(py, words_for(n), false),
    };
    let count = {
        let mut rw = out.readwrite();
        let words = rw.as_slice_mut()?;
        match &me.coords {
            Coords::F32(x, y) => run(
                &me.index,
                x.bind(py).readonly(),
                y.bind(py).readonly(),
                region,
                words,
            ),
            Coords::F64(x, y) => run(
                &me.index,
                x.bind(py).readonly(),
                y.bind(py).readonly(),
                region,
                words,
            ),
        }?
    };
    Ok((out, count))
}

fn run<T: Float + numpy::Element, R: Region>(
    index: &GridIndex,
    x: PyReadonlyArray1<'_, T>,
    y: PyReadonlyArray1<'_, T>,
    region: &R,
    words: &mut [u64],
) -> PyResult<usize> {
    let (xs, ys) = (x.as_slice()?, y.as_slice()?);
    index.select(xs, ys, region, words).map_err(value_error)
}

/// Rings from a polygon given as an `(n, 2)` array, a list of rings or a list of polygons
/// (lists of rings), as in GeoJSON `Polygon` and `MultiPolygon` coordinates.
pub(crate) fn rings(
    obj: &Bound<'_, PyAny>,
    depth: usize,
    out: &mut Vec<Vec<[f64; 2]>>,
) -> PyResult<()> {
    if depth > 3 {
        return Err(PyValueError::new_err("polygon nesting is too deep"));
    }
    if let Ok(ring) = obj.extract::<Vec<[f64; 2]>>() {
        out.push(ring);
        return Ok(());
    }
    let items: Vec<Bound<'_, PyAny>> = obj
        .try_iter()
        .map_err(|_| {
            PyValueError::new_err("polygon must be a sequence of (x, y) vertices or of rings")
        })?
        .collect::<PyResult<_>>()?;
    for item in items {
        rings(&item, depth + 1, out)?;
    }
    Ok(())
}

#[pymethods]
impl SpatialIndex {
    /// Builds the index; ``cells`` sets the number of grid cells (default one per 8 points).
    #[new]
    #[pyo3(signature = (x, y, cells=None))]
    fn new(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        cells: Option<usize>,
    ) -> PyResult<Self> {
        if let (Some(xa), Some(ya)) = (contiguous::<f64>(x)?, contiguous::<f64>(y)?) {
            let index = {
                let (xr, yr) = (xa.readonly(), ya.readonly());
                let (xs, ys) = (xr.as_slice()?, yr.as_slice()?);
                py.detach(|| build_index(xs, ys, cells))
                    .map_err(value_error)?
            };
            return Ok(Self {
                index,
                coords: Coords::F64(xa.unbind(), ya.unbind()),
            });
        }
        if let (Some(xa), Some(ya)) = (contiguous::<f32>(x)?, contiguous::<f32>(y)?) {
            let index = {
                let (xr, yr) = (xa.readonly(), ya.readonly());
                let (xs, ys) = (xr.as_slice()?, yr.as_slice()?);
                py.detach(|| build_index(xs, ys, cells))
                    .map_err(value_error)?
            };
            return Ok(Self {
                index,
                coords: Coords::F32(xa.unbind(), ya.unbind()),
            });
        }
        Err(PyValueError::new_err(
            "x and y must be 1D numpy arrays, both float32 or both float64",
        ))
    }

    /// Number of rows, including points with NaN coordinates.
    fn __len__(&self) -> usize {
        self.index.len()
    }

    /// Bytes held by the index.
    #[getter]
    fn nbytes(&self) -> usize {
        self.index.bytes()
    }

    /// ``(width, height)`` of the grid in cells.
    #[getter]
    fn grid_shape(&self) -> (usize, usize) {
        let [w, h] = self.index.grid_shape();
        (w, h)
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
        let rect = Rect::new(x_range.0, y_range.0, x_range.1, y_range.1);
        Ok(query(py, self, &rect, out)?.0)
    }

    /// Rows with ``x0 <= x <= x1`` and ``y0 <= y <= y1`` as a uint32 array, grouped by grid
    /// cell rather than sorted. Cheaper than ``select_box`` when few rows match.
    fn rows_box<'py>(
        &self,
        py: Python<'py>,
        x_range: (f64, f64),
        y_range: (f64, f64),
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let rect = Rect::new(x_range.0, y_range.0, x_range.1, y_range.1);
        let rows = match &self.coords {
            Coords::F32(xa, ya) => {
                let (xr, yr) = (xa.bind(py).readonly(), ya.bind(py).readonly());
                let (xs, ys) = (xr.as_slice()?, yr.as_slice()?);
                py.detach(|| self.index.rows(xs, ys, &rect))
            }
            Coords::F64(xa, ya) => {
                let (xr, yr) = (xa.bind(py).readonly(), ya.bind(py).readonly());
                let (xs, ys) = (xr.as_slice()?, yr.as_slice()?);
                py.detach(|| self.index.rows(xs, ys, &rect))
            }
        }
        .map_err(value_error)?;
        Ok(PyArray1::from_vec(py, rows))
    }

    /// Number of points with ``x0 <= x <= x1`` and ``y0 <= y <= y1``, without selecting them.
    ///
    /// With ``limit``, counting stops once the count exceeds it and some number above
    /// ``limit`` is returned, so checking a view against a row budget stays cheap however
    /// many points it holds.
    #[pyo3(signature = (x_range, y_range, limit=None))]
    fn count_box(
        &self,
        py: Python<'_>,
        x_range: (f64, f64),
        y_range: (f64, f64),
        limit: Option<usize>,
    ) -> PyResult<usize> {
        let rect = Rect::new(x_range.0, y_range.0, x_range.1, y_range.1);
        match &self.coords {
            Coords::F32(xa, ya) => {
                let (xr, yr) = (xa.bind(py).readonly(), ya.bind(py).readonly());
                let (xs, ys) = (xr.as_slice()?, yr.as_slice()?);
                self.index.count(xs, ys, &rect, limit)
            }
            Coords::F64(xa, ya) => {
                let (xr, yr) = (xa.bind(py).readonly(), ya.bind(py).readonly());
                let (xs, ys) = (xr.as_slice()?, yr.as_slice()?);
                self.index.count(xs, ys, &rect, limit)
            }
        }
        .map_err(value_error)
    }

    /// Rows inside a polygon, as a uint64 bitmask.
    ///
    /// ``polygon`` is an ``(n, 2)`` array of vertices, a list of rings or a list of polygons
    /// (GeoJSON ``Polygon``/``MultiPolygon`` coordinates). All rings are filled with the
    /// even-odd rule, so holes, multipolygons and self-intersecting lassos work as expected.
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
        Ok(query(py, self, &poly, out)?.0)
    }

    /// Rows within Euclidean distance ``r`` of ``(x, y)`` in data units, as a uint64 bitmask.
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
        Ok(query(py, self, &circle, out)?.0)
    }

    /// Rows of the ``k`` points nearest to ``(x, y)``, nearest first and ties by row, as a
    /// uint32 array. With ``max_dist``, only points at most that far away.
    #[pyo3(signature = (x, y, k, max_dist=None))]
    fn nearest<'py>(
        &self,
        py: Python<'py>,
        x: f64,
        y: f64,
        k: usize,
        max_dist: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let rows = match &self.coords {
            Coords::F32(xa, ya) => {
                let (xr, yr) = (xa.bind(py).readonly(), ya.bind(py).readonly());
                self.index
                    .nearest(xr.as_slice()?, yr.as_slice()?, x, y, k, max_dist)
            }
            Coords::F64(xa, ya) => {
                let (xr, yr) = (xa.bind(py).readonly(), ya.bind(py).readonly());
                self.index
                    .nearest(xr.as_slice()?, yr.as_slice()?, x, y, k, max_dist)
            }
        }
        .map_err(value_error)?;
        Ok(PyArray1::from_vec(py, rows))
    }
}

fn build_index<T: Float>(
    x: &[T],
    y: &[T],
    cells: Option<usize>,
) -> Result<GridIndex, datashader_core::Error> {
    match cells {
        Some(c) => GridIndex::with_cells(x, y, c),
        None => GridIndex::new(x, y),
    }
}
