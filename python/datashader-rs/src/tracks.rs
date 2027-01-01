//! `_Tracks`: datashader-core's track index over NumPy columns. The Python `Tracks` class in
//! `datashader_rs.tracks` converts pandas, datetime and categorical columns and projects
//! longitudes and latitudes before building it.

use datashader_core::index::{Circle, Rect};
use datashader_core::selection as core_sel;
use datashader_core::tracks::{
    count_tracks, SegmentRegion, TrackIds, TrackOptions, TrackSummary, TrackTimes, Tracks,
};
use datashader_core::{glyph, Float, Options, Output};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::index::{contiguous_pair, parse_polygon, with_xy, Coords};
use crate::selection::Selection;
use crate::{canvas, grid_to_numpy, reduction, value_error};

#[derive(FromPyObject)]
pub(crate) enum IdArray<'py> {
    I64(PyReadonlyArray1<'py, i64>),
    I32(PyReadonlyArray1<'py, i32>),
}

#[derive(FromPyObject)]
pub(crate) enum TimeArray<'py> {
    I64(PyReadonlyArray1<'py, i64>),
    F64(PyReadonlyArray1<'py, f64>),
}

/// Native track index; use `datashader_rs.Tracks`.
#[pyclass(module = "datashader_rs", frozen)]
pub struct _Tracks {
    tracks: Tracks,
    coords: Coords,
}

impl _Tracks {
    fn region<R: SegmentRegion>(
        &self,
        py: Python<'_>,
        region: &R,
        parallel: bool,
    ) -> PyResult<Selection> {
        let s = with_xy!(&self.coords, py, |xs, ys| py
            .detach(|| self.tracks.select(xs, ys, region, parallel)))
        .map_err(value_error)?;
        Ok(Selection(s))
    }

    fn only<'a>(
        &self,
        tracks: &'a Option<PyRef<'_, Selection>>,
    ) -> Option<&'a core_sel::Selection> {
        tracks.as_deref().map(|s| &s.0)
    }
}

fn summary_dict<'py>(py: Python<'py>, s: &TrackSummary) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("id", s.id)?;
    d.set_item("points", s.points)?;
    d.set_item("parts", s.parts)?;
    d.set_item("first", s.first)?;
    d.set_item("last", s.last)?;
    d.set_item("length", s.length)?;
    Ok(d)
}

#[pymethods]
impl _Tracks {
    #[new]
    #[pyo3(signature = (x, y, ids, times=None, *, codes=false, max_gap=None, max_jump=None, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        ids: IdArray<'_>,
        times: Option<TimeArray<'_>>,
        codes: bool,
        max_gap: Option<f64>,
        max_jump: Option<f64>,
        parallel: bool,
    ) -> PyResult<Self> {
        let ids_slice = match &ids {
            IdArray::I64(a) => TrackIds::I64(a.as_slice()?),
            IdArray::I32(a) if codes => TrackIds::Codes(a.as_slice()?),
            IdArray::I32(a) => TrackIds::I32(a.as_slice()?),
        };
        let times_slice = match &times {
            Some(TimeArray::I64(a)) => Some(TrackTimes::I64(a.as_slice()?)),
            Some(TimeArray::F64(a)) => Some(TrackTimes::F64(a.as_slice()?)),
            None => None,
        };
        let options = TrackOptions {
            max_gap,
            max_jump,
            parallel,
        };
        fn build<T: Float + numpy::Element>(
            py: Python<'_>,
            xa: &Bound<'_, PyArray1<T>>,
            ya: &Bound<'_, PyArray1<T>>,
            ids: TrackIds,
            times: Option<TrackTimes>,
            options: &TrackOptions,
        ) -> PyResult<Tracks> {
            let (xr, yr) = (xa.readonly(), ya.readonly());
            let (xs, ys) = (xr.as_slice()?, yr.as_slice()?);
            py.detach(|| Tracks::build(xs, ys, ids, times, options))
                .map_err(value_error)
        }
        if let Some((xa, ya)) = contiguous_pair::<f64>(x, y)? {
            let tracks = build(py, &xa, &ya, ids_slice, times_slice, &options)?;
            return Ok(Self {
                tracks,
                coords: Coords::F64(xa.unbind(), ya.unbind()),
            });
        }
        if let Some((xa, ya)) = contiguous_pair::<f32>(x, y)? {
            let tracks = build(py, &xa, &ya, ids_slice, times_slice, &options)?;
            return Ok(Self {
                tracks,
                coords: Coords::F32(xa.unbind(), ya.unbind()),
            });
        }
        Err(PyValueError::new_err(
            "x and y must be 1D numpy arrays, both float32 or both float64",
        ))
    }

    fn __len__(&self) -> usize {
        self.tracks.len()
    }

    #[getter]
    fn count(&self) -> usize {
        self.tracks.count()
    }

    #[getter]
    fn num_parts(&self) -> usize {
        self.tracks.num_parts()
    }

    #[getter]
    fn nbytes(&self) -> usize {
        self.tracks.memory_bytes()
    }

    #[getter]
    fn ids<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        PyArray1::from_slice(py, self.tracks.ids())
    }

    #[getter]
    fn order<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<u32>>> {
        self.tracks.order().map(|o| PyArray1::from_slice(py, o))
    }

    fn rows_of<'py>(&self, py: Python<'py>, track: usize) -> PyResult<Bound<'py, PyArray1<u32>>> {
        if track >= self.tracks.count() {
            return Err(PyValueError::new_err("track index out of range"));
        }
        let rows: Vec<u32> = self.tracks.rows_of(track).map(|r| r as u32).collect();
        Ok(PyArray1::from_vec(py, rows))
    }

    #[pyo3(signature = (x_range, y_range, width, height, reduction="count", values=None, codes=None, ncat=0, parallel=false, selection=None, tracks=None))]
    #[allow(clippy::too_many_arguments)]
    fn aggregate<'py>(
        &self,
        py: Python<'py>,
        x_range: (f64, f64),
        y_range: (f64, f64),
        width: usize,
        height: usize,
        reduction: &str,
        values: Option<PyReadonlyArray1<'py, f64>>,
        codes: Option<PyReadonlyArray1<'py, i32>>,
        ncat: usize,
        parallel: bool,
        selection: Option<PyRef<'py, Selection>>,
        tracks: Option<PyRef<'py, Selection>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let canvas = canvas(x_range, y_range, width, height)?;
        let options = Options {
            parallel,
            ..Options::serial()
        };
        let values = values.as_ref().map(|a| a.as_slice()).transpose()?;
        let codes = codes.as_ref().map(|a| a.as_slice()).transpose()?;
        let sel = selection.as_deref().map(|s| &s.0);
        let only = self.only(&tracks);
        let distinct = reduction == "count_tracks";
        let red = if distinct {
            datashader_core::Reduction::Count
        } else {
            self::reduction(reduction)?
        };
        let data = with_xy!(&self.coords, py, |xs, ys| py.detach(|| {
            let mut lines = self.tracks.lines(xs, ys)?;
            if let Some(o) = only {
                lines = lines.only(o)?;
            }
            if distinct {
                count_tracks(&lines, &canvas, &options, sel).map(|g| g.data)
            } else if let Some(c) = codes {
                glyph::count_cat(&lines, c, ncat, &canvas, &options, sel)
                    .map(|g| Output::U32(g.data))
            } else {
                glyph::aggregate(&lines, red, values, &canvas, &options, sel).map(|g| g.data)
            }
        }))
        .map_err(value_error)?;
        if codes.is_some() && !distinct {
            grid_to_numpy(py, data, [height, width, ncat])
        } else {
            grid_to_numpy(py, data, [height, width])
        }
    }

    #[pyo3(signature = (x_range, y_range, parallel=true))]
    fn select_box(
        &self,
        py: Python<'_>,
        x_range: (f64, f64),
        y_range: (f64, f64),
        parallel: bool,
    ) -> PyResult<Selection> {
        let (x0, x1) = (x_range.0.min(x_range.1), x_range.0.max(x_range.1));
        let (y0, y1) = (y_range.0.min(y_range.1), y_range.0.max(y_range.1));
        self.region(py, &Rect::new(x0, y0, x1, y1), parallel)
    }

    /// `coordinates="lnglat"` projects the polygon's vertices from degrees to Web Mercator
    /// metres; its edges stay straight in metres.
    #[pyo3(signature = (polygon, coordinates=None, parallel=true))]
    fn select_polygon(
        &self,
        py: Python<'_>,
        polygon: &Bound<'_, PyAny>,
        coordinates: Option<&str>,
        parallel: bool,
    ) -> PyResult<Selection> {
        let projection = crate::projection::parse(coordinates.unwrap_or("cartesian"))?;
        let poly = parse_polygon(polygon)?
            .projected(projection)
            .map_err(value_error)?;
        self.region(py, &poly, parallel)
    }

    #[pyo3(signature = (x, y, r, parallel=true))]
    fn select_radius(
        &self,
        py: Python<'_>,
        x: f64,
        y: f64,
        r: f64,
        parallel: bool,
    ) -> PyResult<Selection> {
        let circle = Circle::new(x, y, r).map_err(value_error)?;
        self.region(py, &circle, parallel)
    }

    fn expand(&self, py: Python<'_>, rows: PyRef<'_, Selection>) -> PyResult<Selection> {
        let rows = &rows.0;
        py.detach(|| self.tracks.expand(rows))
            .map(Selection)
            .map_err(value_error)
    }

    fn rows(&self, py: Python<'_>, tracks: PyRef<'_, Selection>) -> PyResult<Selection> {
        let tracks = &tracks.0;
        py.detach(|| self.tracks.rows(tracks))
            .map(Selection)
            .map_err(value_error)
    }

    fn selected_ids<'py>(
        &self,
        py: Python<'py>,
        tracks: PyRef<'py, Selection>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let ids = self.tracks.selected_ids(&tracks.0).map_err(value_error)?;
        Ok(PyArray1::from_vec(py, ids))
    }

    fn with_ids(&self, ids: PyReadonlyArray1<'_, i64>) -> PyResult<Selection> {
        Ok(Selection(self.tracks.with_ids(ids.as_slice()?)))
    }

    fn nearest(
        &self,
        py: Python<'_>,
        x: f64,
        y: f64,
        max_dist: f64,
    ) -> PyResult<Option<(usize, f64)>> {
        with_xy!(&self.coords, py, |xs, ys| self
            .tracks
            .nearest(xs, ys, x, y, max_dist))
        .map_err(value_error)
    }

    #[pyo3(signature = (track, ground=false))]
    fn summary<'py>(
        &self,
        py: Python<'py>,
        track: usize,
        ground: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let s = with_xy!(&self.coords, py, |xs, ys| self
            .tracks
            .summary(xs, ys, track, ground))
        .map_err(value_error)?;
        summary_dict(py, &s)
    }

    /// Columns `id`, `points`, `parts`, `first`, `last` and `length` over all tracks.
    #[pyo3(signature = (ground=false, parallel=true))]
    fn summaries<'py>(
        &self,
        py: Python<'py>,
        ground: bool,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let all = with_xy!(&self.coords, py, |xs, ys| py
            .detach(|| self.tracks.summaries(xs, ys, ground, parallel)))
        .map_err(value_error)?;
        let d = PyDict::new(py);
        d.set_item("id", PyArray1::from_iter(py, all.iter().map(|s| s.id)))?;
        d.set_item(
            "points",
            PyArray1::from_iter(py, all.iter().map(|s| s.points as u64)),
        )?;
        d.set_item(
            "parts",
            PyArray1::from_iter(py, all.iter().map(|s| s.parts as u64)),
        )?;
        d.set_item(
            "first",
            PyArray1::from_iter(py, all.iter().map(|s| s.first as u64)),
        )?;
        d.set_item(
            "last",
            PyArray1::from_iter(py, all.iter().map(|s| s.last as u64)),
        )?;
        d.set_item(
            "length",
            PyArray1::from_iter(py, all.iter().map(|s| s.length)),
        )?;
        Ok(d)
    }
}
