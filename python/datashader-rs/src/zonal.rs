//! `_Zones`: datashader-core's zonal aggregation (points per polygon). The Python `Zones` class
//! in `datashader_rs.zonal` reads GeoArrow, spatialpandas and shapely polygons and pandas or
//! Arrow point columns before calling it.

use std::ops::Range;

use datashader_core::geometry::{Offsets, Vertices};
use datashader_core::zonal::{Rows, ZonalPoints, ZonalValues, Zones, DEFAULT_MAX_CELLS};
use datashader_core::Float;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::columns::{with_floats, Column, FloatSlice};
use crate::lines::OffsetArray;
use crate::selection::Selection;
use crate::{reduction, value_error};

#[derive(FromPyObject)]
pub(crate) enum RowsArg<'py> {
    Ranges(PyReadonlyArray2<'py, u64>),
    Indices(PyReadonlyArray1<'py, u32>),
}

/// Native zones; use `datashader_rs.Zones`.
#[pyclass(module = "datashader_rs", frozen)]
pub struct _Zones {
    zones: Zones,
}

fn offsets<'a>(arrays: &'a [OffsetArray<'_>]) -> PyResult<Vec<Offsets<'a>>> {
    arrays
        .iter()
        .map(|o| {
            Ok(match o {
                OffsetArray::I32(v) => Offsets::I32(v.as_slice()?),
                OffsetArray::I64(v) => Offsets::I64(v.as_slice()?),
            })
        })
        .collect()
}

#[pymethods]
impl _Zones {
    /// Zones from GeoArrow buffers: interleaved ``x`` (with ``y=None``) or separate ``x`` and
    /// ``y`` vertices, and two (rings, polygons) or three (and multipolygons) offset arrays,
    /// innermost first. Zones that ``valid`` leaves out are empty.
    #[new]
    #[pyo3(signature = (x, y, offsets, max_cells=None, valid=None))]
    fn new(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: Option<&Bound<'_, PyAny>>,
        offsets: Vec<OffsetArray<'_>>,
        max_cells: Option<usize>,
        valid: Option<PyRef<'_, Selection>>,
    ) -> PyResult<Self> {
        let cx = Column::extract("x", x)?;
        let cy = y.map(|y| Column::extract("y", y)).transpose()?;
        let levels = self::offsets(&offsets)?;
        let max_cells = max_cells.unwrap_or(DEFAULT_MAX_CELLS);
        fn build<T: Float>(
            v: Vertices<'_, T>,
            levels: &[Offsets<'_>],
            max_cells: usize,
            valid: Option<&datashader_core::selection::Selection>,
        ) -> Result<Zones, datashader_core::Error> {
            match *levels {
                [rings, polygons] => {
                    Zones::with_validity(v, rings, polygons, None, max_cells, valid)
                }
                [rings, polygons, multi] => {
                    Zones::with_validity(v, rings, polygons, Some(multi), max_cells, valid)
                }
                _ => Err(datashader_core::Error::Invalid(format!(
                    "expected 2 or 3 offset arrays for polygons, got {}",
                    levels.len()
                ))),
            }
        }
        let xs = cx.borrow_slice()?;
        let ys = cy.as_ref().map(Column::borrow_slice).transpose()?;
        let valid = valid.as_deref().map(|v| &v.0);
        let zones = py
            .detach(|| match (xs, ys) {
                (FloatSlice::F32(x), None) => {
                    build(Vertices::interleaved(x)?, &levels, max_cells, valid)
                }
                (FloatSlice::F32(x), Some(FloatSlice::F32(y))) => {
                    build(Vertices::separate(x, y)?, &levels, max_cells, valid)
                }
                (x, None) => build(
                    Vertices::interleaved(&x.widen())?,
                    &levels,
                    max_cells,
                    valid,
                ),
                (x, Some(y)) => build(
                    Vertices::separate(&x.widen(), &y.widen())?,
                    &levels,
                    max_cells,
                    valid,
                ),
            })
            .map_err(value_error)?;
        Ok(Self { zones })
    }

    fn __len__(&self) -> usize {
        self.zones.len()
    }

    /// ``(width, height)`` of the zone-id raster in cells.
    #[getter]
    fn grid_shape(&self) -> (usize, usize) {
        let [w, h] = self.zones.grid_shape();
        (w, h)
    }

    /// ``(x0, y0, x1, y1)`` the raster spans, or None without any vertex.
    #[getter]
    fn extent(&self) -> Option<(f64, f64, f64, f64)> {
        self.zones.extent().map(|r| (r.x0, r.y0, r.x1, r.y1))
    }

    /// Raster cells whose points are tested against zone boundaries (or that several zones
    /// cover).
    #[getter]
    fn mixed_cells(&self) -> usize {
        self.zones.mixed_cells()
    }

    /// Bytes held by the raster and its lists.
    #[getter]
    fn nbytes(&self) -> usize {
        self.zones.bytes()
    }

    /// The raster of zone ids, ``(height, width)`` with row 0 at the bottom: a zone id,
    /// 2^32 - 1 where no zone reaches, 2^32 - 2 where boundaries or several zones meet.
    fn raster<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<u32>> {
        let [w, h] = self.zones.grid_shape();
        PyArray1::from_vec(py, self.zones.raster())
            .reshape([h, w])
            .expect("raster has width * height cells")
    }

    /// The zones containing ``(x, y)``, given in the zones' coordinates.
    fn zones_at(&self, x: f64, y: f64) -> Vec<usize> {
        self.zones.zones_at(x, y)
    }

    #[pyo3(signature = (x, y, reduction, values=None, *, units, selection=None, rows=None, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn aggregate<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        reduction: &str,
        values: Option<&Bound<'py, PyAny>>,
        units: (String, String),
        selection: Option<PyRef<'py, Selection>>,
        rows: Option<RowsArg<'py>>,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let red = self::reduction(reduction)?;
        let (cx, cy) = (Column::extract("x", x)?, Column::extract("y", y)?);
        let cv = values.map(|v| Column::extract("values", v)).transpose()?;
        let (ranges, indices) = rows_of(&rows)?;
        let sel = selection.as_deref().map(|s| &s.0);
        let out = with_floats!((&cx, &cy, cv.as_ref()), |xs, ys, vs| py.detach(|| {
            let mut p = points(xs, ys, &units, sel, &ranges, indices, parallel)?;
            if let Some(v) = vs {
                p = p.values(v)?;
            }
            self.zones.aggregate(&p, red)
        }))
        .map_err(value_error)?;
        Ok(match out {
            ZonalValues::Count(c) => PyArray1::from_vec(py, c).into_any(),
            ZonalValues::Float(v) => PyArray1::from_vec(py, v).into_any(),
        })
    }

    #[pyo3(signature = (x, y, codes, ncat, *, units, selection=None, rows=None, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn count_cat<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        codes: PyReadonlyArray1<'py, i32>,
        ncat: usize,
        units: (String, String),
        selection: Option<PyRef<'py, Selection>>,
        rows: Option<RowsArg<'py>>,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray2<u64>>> {
        let (cx, cy) = (Column::extract("x", x)?, Column::extract("y", y)?);
        let codes = codes.as_slice()?;
        let (ranges, indices) = rows_of(&rows)?;
        let sel = selection.as_deref().map(|s| &s.0);
        let out = with_floats!((&cx, &cy, None), |xs, ys, _vs| py.detach(|| {
            let p = points(xs, ys, &units, sel, &ranges, indices, parallel)?;
            self.zones.count_cat(&p, codes, ncat)
        }))
        .map_err(value_error)?;
        Ok(PyArray1::from_vec(py, out)
            .reshape([self.zones.len(), ncat])
            .expect("ncat counts per zone"))
    }

    /// The first zone containing each point, or -1.
    #[pyo3(signature = (x, y, *, units, parallel=true))]
    fn locate<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        units: (String, String),
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let (cx, cy) = (Column::extract("x", x)?, Column::extract("y", y)?);
        let out = with_floats!((&cx, &cy, None), |xs, ys, _vs| py.detach(|| {
            let p = points(xs, ys, &units, None, &None, None, parallel)?;
            let mut out = vec![-1i64; xs.len()];
            self.zones.locate(&p, &mut out)?;
            Ok::<_, datashader_core::Error>(out)
        }))
        .map_err(value_error)?;
        Ok(PyArray1::from_vec(py, out))
    }
}

type RowParts<'a> = (Option<Vec<Range<usize>>>, Option<&'a [u32]>);

fn rows_of<'a>(rows: &'a Option<RowsArg<'_>>) -> PyResult<RowParts<'a>> {
    Ok(match rows {
        None => (None, None),
        Some(RowsArg::Indices(a)) => (None, Some(a.as_slice()?)),
        Some(RowsArg::Ranges(a)) => {
            let a = a.as_array();
            if a.ncols() != 2 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "row ranges must be an (n, 2) array",
                ));
            }
            let ranges = a
                .rows()
                .into_iter()
                .map(|r| r[0] as usize..r[1] as usize)
                .collect();
            (Some(ranges), None)
        }
    })
}

fn points<'a, T: Float>(
    x: &'a [T],
    y: &'a [T],
    units: &(String, String),
    selection: Option<&'a datashader_core::selection::Selection>,
    ranges: &'a Option<Vec<Range<usize>>>,
    indices: Option<&'a [u32]>,
    parallel: bool,
) -> Result<ZonalPoints<'a, T>, datashader_core::Error> {
    let mut p = ZonalPoints::new(x, y)?
        .units(&units.0, &units.1)?
        .parallel(parallel);
    if let Some(s) = selection {
        p = p.selection(s)?;
    }
    if let Some(r) = ranges {
        p = p.rows(Rows::Ranges(r))?;
    } else if let Some(i) = indices {
        p = p.rows(Rows::Indices(i))?;
    }
    Ok(p)
}
