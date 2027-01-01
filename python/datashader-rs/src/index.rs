//! `SpatialIndex`: datashader-core's GridIndex over a pair of NumPy coordinate arrays.

use datashader_core::index::{
    words_for, Circle, Coordinates, Geographic, Haversine, Polygon, Rect, Region,
    DEFAULT_POINTS_PER_CELL,
};
use datashader_core::{Float, GridIndex, Projection};
use numpy::{PyArray1, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyList, PyString, PyTuple};

use crate::value_error;

pub(crate) enum Coords {
    F32(Py<PyArray1<f32>>, Py<PyArray1<f32>>),
    F64(Py<PyArray1<f64>>, Py<PyArray1<f64>>),
}

macro_rules! with_xy {
    ($coords:expr, $py:expr, |$xs:ident, $ys:ident| $body:expr) => {
        match $coords {
            $crate::index::Coords::F32(xa, ya) => {
                let (xr, yr) = (xa.bind($py).readonly(), ya.bind($py).readonly());
                let ($xs, $ys) = (xr.as_slice()?, yr.as_slice()?);
                $body
            }
            $crate::index::Coords::F64(xa, ya) => {
                let (xr, yr) = (xa.bind($py).readonly(), ya.bind($py).readonly());
                let ($xs, $ys) = (xr.as_slice()?, yr.as_slice()?);
                $body
            }
        }
    };
}
pub(crate) use with_xy;

pub(crate) type Pair<'py, T> = (Bound<'py, PyArray1<T>>, Bound<'py, PyArray1<T>>);

pub(crate) fn contiguous_pair<'py, T: numpy::Element>(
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

pub(crate) fn out_words<'py>(
    py: Python<'py>,
    n: usize,
    out: Option<Bound<'py, PyArray1<u64>>>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    match out {
        Some(o) if o.len() != words_for(n) => Err(PyValueError::new_err(format!(
            "out has {} words, expected {} for {n} points",
            o.len(),
            words_for(n)
        ))),
        Some(o) => Ok(o),
        None => Ok(PyArray1::zeros(py, words_for(n), false)),
    }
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

fn query<'py, R: Region + ?Sized>(
    py: Python<'py>,
    me: &SpatialIndex,
    region: &R,
    out: Option<Bound<'py, PyArray1<u64>>>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let out = out_words(py, me.index.len(), out)?;
    {
        let mut rw = out.readwrite();
        let words = rw.as_slice_mut()?;
        with_xy!(&me.coords, py, |xs, ys| me
            .index
            .select(xs, ys, region, words)
            .map_err(value_error)?);
    }
    Ok(out)
}

fn wkb(obj: &Bound<'_, PyAny>) -> Option<PyResult<Polygon>> {
    if let Ok(bytes) = obj.cast::<PyBytes>() {
        return Some(Polygon::from_wkb(bytes.as_bytes()).map_err(value_error));
    }
    let bytes = obj.cast::<PyByteArray>().ok()?;
    Some(Polygon::from_wkb(&bytes.to_vec()).map_err(value_error))
}

pub(crate) fn parse_polygon(obj: &Bound<'_, PyAny>) -> PyResult<Polygon> {
    if let Some(polygon) = wkb(obj) {
        return polygon;
    }
    if let Ok(s) = obj.cast::<PyString>() {
        let text = s.to_str()?.trim_start();
        return if text.starts_with('{') {
            Polygon::from_geojson(text)
        } else {
            Polygon::from_wkt(text)
        }
        .map_err(value_error);
    }
    if obj.is_instance_of::<PyDict>() {
        let mut rs = Vec::new();
        geojson(obj, true, &mut rs)?;
        return Polygon::from_rings(rs).map_err(value_error);
    }
    match obj.getattr("wkb") {
        Ok(bytes) => {
            return wkb(&bytes).unwrap_or_else(|| {
                Err(pyo3::exceptions::PyTypeError::new_err(
                    "the wkb attribute must be bytes or bytearray",
                ))
            })
        }
        Err(e) if e.is_instance_of::<pyo3::exceptions::PyAttributeError>(obj.py()) => (),
        Err(e) => return Err(e),
    }
    let mut rs = Vec::new();
    rings(obj, 0, &mut rs)?;
    Polygon::from_rings(rs).map_err(value_error)
}

fn not_geojson() -> PyErr {
    PyValueError::new_err(
        "expected a GeoJSON Polygon, MultiPolygon, Feature or FeatureCollection with finite \
         coordinates",
    )
}

/// Rings of a GeoJSON dict, read in place: as fast as nested lists, where serializing
/// the dict for datashader-core's reader would cost several times the query.
fn geojson(obj: &Bound<'_, PyAny>, top: bool, out: &mut Vec<Vec<[f64; 2]>>) -> PyResult<()> {
    let d = obj.cast::<PyDict>().map_err(|_| not_geojson())?;
    let item = |key: &str| d.get_item(key)?.ok_or_else(not_geojson);
    let kind: String = item("type")?.extract().map_err(|_| not_geojson())?;
    match (kind.as_str(), top) {
        ("FeatureCollection", true) => {
            for feature in items(item("features")?)? {
                let f = feature.cast::<PyDict>().map_err(|_| not_geojson())?;
                let is_feature = f
                    .get_item("type")?
                    .is_some_and(|t| t.extract::<String>().is_ok_and(|t| t == "Feature"));
                if !is_feature {
                    return Err(not_geojson());
                }
                geojson(
                    &f.get_item("geometry")?.ok_or_else(not_geojson)?,
                    false,
                    out,
                )?;
            }
            Ok(())
        }
        ("Feature", true) => geojson(&item("geometry")?, false, out),
        ("Polygon", _) => geojson_polygon(item("coordinates")?, out),
        ("MultiPolygon", _) => {
            for polygon in items(item("coordinates")?)? {
                geojson_polygon(polygon, out)?;
            }
            Ok(())
        }
        _ => Err(not_geojson()),
    }
}

/// Items of a JSON array. Strings, bytes and mappings are iterable in Python but not arrays.
fn items<'py>(v: Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if v.is_instance_of::<PyString>()
        || v.is_instance_of::<PyBytes>()
        || v.is_instance_of::<PyByteArray>()
        || v.is_instance_of::<PyDict>()
    {
        return Err(not_geojson());
    }
    v.try_iter()
        .map_err(|_| not_geojson())?
        .collect::<PyResult<_>>()
}

/// A finite JSON number: `bool` is an `int` in Python but not a number in JSON.
fn ordinate(v: &Bound<'_, PyAny>) -> PyResult<f64> {
    if let Ok(f) = v.cast::<PyFloat>() {
        let x = f.value();
        return if x.is_finite() {
            Ok(x)
        } else {
            Err(not_geojson())
        };
    }
    if v.is_instance_of::<PyBool>() {
        return Err(not_geojson());
    }
    match v.extract::<f64>() {
        Ok(x) if x.is_finite() => Ok(x),
        _ => Err(not_geojson()),
    }
}

/// Positions may carry a third or fourth ordinate, which the selection ignores.
fn position(p: &Bound<'_, PyAny>) -> PyResult<[f64; 2]> {
    let xy = |x: PyResult<Bound<'_, PyAny>>, y: PyResult<Bound<'_, PyAny>>| {
        Ok([ordinate(&x?)?, ordinate(&y?)?])
    };
    // Lists and tuples (json.loads, __geo_interface__) without collecting each position.
    if let Ok(list) = p.cast::<PyList>() {
        return match list.len() {
            ..2 => Err(not_geojson()),
            _ => xy(list.get_item(0), list.get_item(1)),
        };
    }
    if let Ok(tuple) = p.cast::<PyTuple>() {
        return match tuple.len() {
            ..2 => Err(not_geojson()),
            _ => xy(tuple.get_item(0), tuple.get_item(1)),
        };
    }
    match &items(p.clone())?[..] {
        [x, y, ..] => Ok([ordinate(x)?, ordinate(y)?]),
        _ => Err(not_geojson()),
    }
}

fn geojson_polygon(coords: Bound<'_, PyAny>, out: &mut Vec<Vec<[f64; 2]>>) -> PyResult<()> {
    for ring in items(coords)? {
        let positions = items(ring)?;
        // Same rules as datashader-core's GeoJSON reader: three or more finite vertices.
        if positions.len() < 3 {
            return Err(not_geojson());
        }
        let ring = positions
            .into_iter()
            .map(|p| position(&p))
            .collect::<PyResult<_>>()?;
        out.push(ring);
    }
    Ok(())
}

/// Rings from a polygon given as an `(n, 2)` array, a list of rings or a list of polygons
/// (lists of rings), as in GeoJSON `Polygon` and `MultiPolygon` coordinates.
fn rings(obj: &Bound<'_, PyAny>, depth: usize, out: &mut Vec<Vec<[f64; 2]>>) -> PyResult<()> {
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

fn range(r: Option<Rect>) -> ((f64, f64), (f64, f64)) {
    let inf = f64::INFINITY;
    r.map_or(((-inf, inf), (-inf, inf)), |r| ((r.x0, r.x1), (r.y0, r.y1)))
}

/// ``(x_range, y_range)`` of a polygon in any form ``select_polygon`` takes, so file-backed
/// services can read only the row groups that may hold its points.
#[pyfunction]
#[pyo3(signature = (polygon, *, range_coordinates=None))]
pub(crate) fn _polygon_bounds(
    polygon: &Bound<'_, PyAny>,
    range_coordinates: Option<&str>,
) -> PyResult<((f64, f64), (f64, f64))> {
    Ok(range(
        geo_polygon(parse_polygon(polygon)?, range_coordinates)?.bounds(),
    ))
}

/// A polygon as `select_polygon` tests it: in the points' units, or for
/// `range_coordinates="lnglat"` in degrees over points in Web Mercator metres.
pub(crate) fn geo_polygon(
    polygon: Polygon,
    range_coordinates: Option<&str>,
) -> PyResult<Box<dyn Region>> {
    let projection: Projection = range_coordinates
        .unwrap_or("cartesian")
        .parse()
        .map_err(value_error)?;
    Ok(match projection {
        Projection::None => Box::new(polygon),
        Projection::WebMercator => Box::new(Geographic::new(polygon, Coordinates::WebMercator)),
    })
}

/// ``(x_range, y_range)`` that can hold the points of ``select_radius_meters``; longitude
/// is unbounded, as the data may wrap around the world.
#[pyfunction]
#[pyo3(signature = (lon, lat, meters, *, coordinates="lnglat"))]
pub(crate) fn _radius_meters_bounds(
    lon: f64,
    lat: f64,
    meters: f64,
    coordinates: &str,
) -> PyResult<((f64, f64), (f64, f64))> {
    let cap = Haversine::new(lon, lat, meters, coordinates.parse().map_err(value_error)?)
        .map_err(value_error)?;
    Ok(range(cap.bounds()))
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
        fn build<T: Float + numpy::Element>(
            py: Python<'_>,
            xa: &Bound<'_, PyArray1<T>>,
            ya: &Bound<'_, PyArray1<T>>,
            cells: Option<usize>,
        ) -> PyResult<GridIndex> {
            let (xr, yr) = (xa.readonly(), ya.readonly());
            let (xs, ys) = (xr.as_slice()?, yr.as_slice()?);
            py.detach(|| {
                GridIndex::with_cells(xs, ys, cells.unwrap_or(xs.len() / DEFAULT_POINTS_PER_CELL))
            })
            .map_err(value_error)
        }
        if let Some((xa, ya)) = contiguous_pair::<f64>(x, y)? {
            let index = build(py, &xa, &ya, cells)?;
            return Ok(Self {
                index,
                coords: Coords::F64(xa.unbind(), ya.unbind()),
            });
        }
        if let Some((xa, ya)) = contiguous_pair::<f32>(x, y)? {
            let index = build(py, &xa, &ya, cells)?;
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
        query(py, self, &rect, out)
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
        let rows = with_xy!(&self.coords, py, |xs, ys| py
            .detach(|| self.index.rows(xs, ys, &rect)))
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
        with_xy!(&self.coords, py, |xs, ys| self
            .index
            .count(xs, ys, &rect, limit))
        .map_err(value_error)
    }

    /// Rows inside a polygon, as a uint64 bitmask.
    ///
    /// ``polygon`` is an ``(n, 2)`` array of vertices, a list of rings or a list of polygons
    /// (GeoJSON ``Polygon``/``MultiPolygon`` coordinates), a GeoJSON dict or string,
    /// WKT text, WKB bytes or a geometry with a .wkb attribute. All rings use the
    /// even-odd rule, so holes, multipolygons and self-intersecting lassos work as expected.
    /// With ``strict=True`` points exactly on an edge are excluded.
    ///
    /// ``range_coordinates="lnglat"`` reads the polygon in longitude and latitude degrees and
    /// tests it against points in Web Mercator metres (as ``coordinates="lnglat"`` stores
    /// them), so it selects what it would on the unprojected points. By default (or
    /// ``"mercator"``/``"cartesian"``) the polygon is in the units of the points.
    #[pyo3(signature = (polygon, out=None, *, strict=false, range_coordinates=None))]
    fn select_polygon<'py>(
        &self,
        py: Python<'py>,
        polygon: &Bound<'py, PyAny>,
        out: Option<Bound<'py, PyArray1<u64>>>,
        strict: bool,
        range_coordinates: Option<&str>,
    ) -> PyResult<Bound<'py, PyArray1<u64>>> {
        let region = geo_polygon(parse_polygon(polygon)?.strict(strict), range_coordinates)?;
        query(py, self, &*region, out)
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
        query(py, self, &circle, out)
    }

    /// Rows within a great-circle radius in meters of (lon, lat) in degrees, on points in
    /// degrees (``coordinates="lnglat"``) or Web Mercator metres (``"mercator"``).
    #[pyo3(signature = (lon, lat, meters, out=None, *, coordinates="lnglat"))]
    fn select_radius_meters<'py>(
        &self,
        py: Python<'py>,
        lon: f64,
        lat: f64,
        meters: f64,
        out: Option<Bound<'py, PyArray1<u64>>>,
        coordinates: &str,
    ) -> PyResult<Bound<'py, PyArray1<u64>>> {
        let cap = Haversine::new(lon, lat, meters, coordinates.parse().map_err(value_error)?)
            .map_err(value_error)?;
        query(py, self, &cap, out)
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
        let rows = with_xy!(&self.coords, py, |xs, ys| self
            .index
            .nearest(xs, ys, x, y, k, max_dist))
        .map_err(value_error)?;
        Ok(PyArray1::from_vec(py, rows))
    }
}
