//! PyO3 bindings for datashader-core, datashader-wgpu behind the `gpu` feature and the
//! datashader-cuda prototype behind the `cuda` feature.

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "gpu")]
mod gpu;
mod shade;

mod columns;
mod downsample;
mod geoarrow;
mod geometry;
mod hilbert;
mod index;
mod labels;
mod lines;
mod order;
mod parquet;
mod projection;
mod pyramid;
mod quant;
mod query;
mod raster;
mod selection;
mod server;
mod stats;
mod tiles;
mod time;
mod tracks;
mod zonal;

use columns::{grid3, with_floats, Column};
use datashader_core::mixing::SummaryKind;
use datashader_core::{
    Canvas, CategoricalGrid, Error, Float, Mixing, Options, Output, Reduction, Strategy,
};
use numpy::ndarray::IntoDimension;
use numpy::{
    PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray3, PyReadwriteArray1,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(crate) fn value_error(e: Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn canvas(x_range: (f64, f64), y_range: (f64, f64), w: usize, h: usize) -> PyResult<Canvas> {
    Canvas::new(x_range, y_range, w, h).map_err(value_error)
}

pub(crate) fn reduction(name: &str) -> PyResult<Reduction> {
    name.parse().map_err(value_error)
}

pub(crate) fn grid_to_numpy<'py, D: IntoDimension>(
    py: Python<'py>,
    out: Output,
    shape: D,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(match out {
        Output::U32(v) => PyArray1::from_vec(py, v).reshape(shape)?.into_any(),
        Output::F64(v) => PyArray1::from_vec(py, v).reshape(shape)?.into_any(),
    })
}

pub(crate) fn count_cat_sel<T: Float>(
    xs: &[T],
    ys: &[T],
    cs: &[i32],
    ncat: usize,
    sel: Option<&datashader_core::selection::Selection>,
    canvas: &Canvas,
    options: &Options,
) -> Result<CategoricalGrid, Error> {
    match sel {
        Some(s) => {
            datashader_core::selection::count_cat_selected(xs, ys, cs, ncat, s, canvas, options)
        }
        None => datashader_core::count_cat(xs, ys, cs, ncat, canvas, options),
    }
}

#[allow(clippy::too_many_arguments)]
fn count_cat_grid<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    codes: PyReadonlyArray1<'py, i32>,
    ncat: usize,
    canvas: &Canvas,
    parallel: bool,
    selection: Option<PyRef<'py, selection::Selection>>,
) -> PyResult<CategoricalGrid> {
    let (cx, cy) = (Column::extract("x", x)?, Column::extract("y", y)?);
    let cs = codes.as_slice()?;
    let options = Options {
        parallel,
        ..Options::default()
    };
    let sel = selection.as_deref().map(|s| &s.0);
    with_floats!((&cx, &cy, None), |xs, ys, _vs| py
        .detach(|| count_cat_sel(xs, ys, cs, ncat, sel, canvas, &options)))
    .map_err(value_error)
}

/// Aggregate 2D points onto a `(height, width)` grid like `ds.Canvas.points`.
///
/// Set `coordinates="lnglat"` to project degrees. Ranges are metres unless
/// `range_coordinates="lnglat"` is set as well.
/// `reduction` is one of count, sum, min, max, mean. `count` returns uint32 and the
/// others float64 with NaN for empty bins. Arrays must be contiguous float32 or float64;
/// when all of them are float32 they are aggregated without a conversion. With a
/// `selection`, only the selected rows are aggregated (`strategy` is then ignored).
#[pyfunction]
#[pyo3(signature = (x, y, x_range, y_range, width, height, reduction, values=None, parallel=false, strategy="auto", selection=None, *, coordinates="cartesian", range_coordinates="mercator"))]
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
    parallel: bool,
    strategy: &str,
    selection: Option<PyRef<'py, selection::Selection>>,
    coordinates: &str,
    range_coordinates: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let red = self::reduction(reduction)?;
    let strategy = Strategy::parse(strategy).map_err(value_error)?;
    let (x_range, y_range) = projection::_project_ranges(x_range, y_range, range_coordinates)?;
    let canvas = canvas(x_range, y_range, width, height)?;
    let (x, y) = projection::columns(py, x, y, coordinates)?;
    let (cx, cy) = (Column::extract("x", &x)?, Column::extract("y", &y)?);
    let cv = values.map(|v| Column::extract("values", v)).transpose()?;
    let options = Options { parallel, strategy };
    let sel = selection.as_deref().map(|s| &s.0);
    let grid = with_floats!((&cx, &cy, cv.as_ref()), |xs, ys, vs| py.detach(
        || match sel {
            Some(s) => {
                datashader_core::selection::aggregate_selected(
                    red, xs, ys, vs, s, &canvas, &options,
                )
            }
            None => datashader_core::aggregate(red, xs, ys, vs, &canvas, &options),
        }
    ))
    .map_err(value_error)?;
    let shape = grid.shape();
    grid_to_numpy(py, grid.data, shape)
}

/// Per-category count into a `(height, width, ncat)` uint32 grid.
///
/// `codes` are int32 category codes; negative or `>= ncat` codes are skipped. With a
/// `selection`, only the selected rows are counted.
#[pyfunction]
#[pyo3(signature = (x, y, codes, ncat, x_range, y_range, width, height, parallel=false, selection=None, *, coordinates="cartesian", range_coordinates="mercator"))]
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
    parallel: bool,
    selection: Option<PyRef<'py, selection::Selection>>,
    coordinates: &str,
    range_coordinates: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (x_range, y_range) = projection::_project_ranges(x_range, y_range, range_coordinates)?;
    let canvas = canvas(x_range, y_range, width, height)?;
    let (x, y) = projection::columns(py, x, y, coordinates)?;
    let grid = count_cat_grid(py, &x, &y, codes, ncat, &canvas, parallel, selection)?;
    let shape = grid.shape();
    Ok(PyArray1::from_vec(py, grid.data).reshape(shape)?.into_any())
}

pub(crate) fn mixing_measure(name: &str) -> PyResult<Mixing> {
    name.parse().map_err(value_error)
}

/// How mixed the categories of each pixel of a `(height, width, ncat)` uint32 count grid
/// are, as a `(height, width)` float64 grid with NaN for empty pixels. `measure` is
/// `"entropy"` (Shannon entropy of the category shares divided by `ln(ncat)`, 0 for a pure
/// pixel, 1 when all `ncat` categories are equally represented) or `"purity"` (the share of
/// the most frequent category).
#[pyfunction]
fn mixing<'py>(
    py: Python<'py>,
    counts: PyReadonlyArray3<'py, u32>,
    measure: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let m = mixing_measure(measure)?;
    let ([h, w, ncat], data) = grid3(&counts);
    let out = if ncat == 0 {
        vec![f64::NAN; h * w]
    } else {
        py.detach(|| m.cells(&data, ncat)).map_err(value_error)?
    };
    Ok(PyArray1::from_vec(py, out).reshape([h, w])?.into_any())
}

pub(crate) fn summary_kind(name: &str) -> PyResult<SummaryKind> {
    match name {
        "predominance" => Ok(SummaryKind::Predominance),
        "entropy" => Ok(SummaryKind::Entropy),
        _ => Err(PyValueError::new_err(format!(
            "unknown summary {name:?}, expected predominance or entropy"
        ))),
    }
}

/// What the predominance or entropy shading needs of a `(height, width, ncat)` uint32 count
/// grid, as a `(planes, height, width)` uint32 array. `"predominance"`: the totals, the
/// totals minus the largest counts, and the dominant categories (the first with the largest
/// count). `"entropy"`: the totals and the normalised entropies scaled to 0-4095. Empty pixels
/// are 0 in every plane. The aggregate wire format sends them as `predominance` and
/// `entropy_count`. At most 256 categories.
#[pyfunction]
#[pyo3(signature = (counts, kind="predominance"))]
fn summary<'py>(
    py: Python<'py>,
    counts: PyReadonlyArray3<'py, u32>,
    kind: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let kind = summary_kind(kind)?;
    let ([h, w, ncat], data) = grid3(&counts);
    let out = py
        .detach(|| datashader_core::mixing::summary(&data, ncat, kind, true))
        .map_err(value_error)?;
    Ok(PyArray1::from_vec(py, out)
        .reshape([kind.planes(), h, w])?
        .into_any())
}

/// The colour sums of a `(height, width, ncat)` uint32 count grid: a `(4, height, width)`
/// uint32 array with the totals and the sums of the red, green and blue components (0-255) of
/// `colors[k]` over the counts, what count_cat's default colour mixing needs of each pixel
/// (datashader-core's `CategoricalGrid::color_sum`). `colors` holds one colour per category,
/// names, '#rrggbb' or `(r, g, b)`. The aggregate wire format sends it as `color_sum`.
#[pyfunction]
fn color_sum<'py>(
    py: Python<'py>,
    counts: PyReadonlyArray3<'py, u32>,
    colors: Vec<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let colors = shade::colors(colors)?;
    let [height, width, ncat] = <[usize; 3]>::try_from(counts.shape()).expect("3-d array");
    let grid = datashader_core::CategoricalGrid {
        data: counts.as_array().iter().copied().collect(),
        height,
        width,
        ncat,
    };
    let sums = py.detach(|| grid.color_sum(&colors)).map_err(value_error)?;
    let shape = sums.shape();
    Ok(PyArray1::from_vec(py, sums.data).reshape(shape)?.into_any())
}

/// `mixing(points_count_cat(...), measure)` in one call, without returning the counts.
#[pyfunction]
#[pyo3(signature = (
    x, y, codes, ncat, x_range, y_range, width, height, measure, parallel=false, selection=None,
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
    parallel: bool,
    selection: Option<PyRef<'py, selection::Selection>>,
) -> PyResult<Bound<'py, PyAny>> {
    let m = mixing_measure(measure)?;
    let canvas = canvas(x_range, y_range, width, height)?;
    let counts = count_cat_grid(py, x, y, codes, ncat, &canvas, parallel, selection)?;
    let grid = py.detach(|| counts.mixing(m));
    let shape = grid.shape();
    grid_to_numpy(py, grid.data, shape)
}

/// Count every point by whether `selection` selects it: a `(height, width, 2)` uint32 grid
/// of `[unselected, selected]` counts, for drawing a selection over a dimmed base from one
/// aggregate. Same grid as `datashader_rs.gpu.Points.count_split`.
#[pyfunction]
#[pyo3(signature = (x, y, selection, x_range, y_range, width, height, parallel=false))]
#[allow(clippy::too_many_arguments)]
fn points_count_split<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    selection: PyRef<'py, selection::Selection>,
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
    parallel: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let canvas = canvas(x_range, y_range, width, height)?;
    let (cx, cy) = (Column::extract("x", x)?, Column::extract("y", y)?);
    let options = Options {
        parallel,
        ..Options::default()
    };
    let sel = &selection.0;
    let grid = with_floats!((&cx, &cy, None), |xs, ys, _vs| py.detach(|| {
        datashader_core::selection::count_split(xs, ys, sel, &canvas, &options)
    }))
    .map_err(value_error)?;
    let shape = grid.shape();
    Ok(PyArray1::from_vec(py, grid.data).reshape(shape)?.into_any())
}

/// Live labeling: set `codes[i] = label` for every row of `selection` in place and return
/// how many codes changed. `codes` is a writable contiguous int32 array of `len(selection)`
/// rows, the label column `points_count_cat` reads; a negative label leaves rows out of it,
/// so -1 works as "unlabeled". Same result as `datashader_rs.gpu.Points.assign_label`.
#[pyfunction]
fn assign_label(
    py: Python<'_>,
    mut codes: PyReadwriteArray1<'_, i32>,
    selection: PyRef<'_, selection::Selection>,
    label: i32,
) -> PyResult<usize> {
    let cs = codes.as_slice_mut()?;
    let sel = &selection.0;
    py.detach(|| datashader_core::selection::assign_label(cs, sel, label))
        .map_err(value_error)
}

/// The explicit strategy that `strategy="auto"` would run, e.g. `"tiled_packed"`.
#[pyfunction]
#[pyo3(signature = (x, y, x_range, y_range, width, height, reduction, parallel=true))]
#[allow(clippy::too_many_arguments)]
fn auto_strategy(
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
    reduction: &str,
    parallel: bool,
) -> PyResult<String> {
    let red = self::reduction(reduction)?;
    let canvas = canvas(x_range, y_range, width, height)?;
    let (cx, cy) = (Column::extract("x", x)?, Column::extract("y", y)?);
    let strategy = with_floats!((&cx, &cy, None), |xs, ys, _vs| {
        datashader_core::auto_strategy(red, xs, ys, &canvas, parallel)
    })
    .map_err(value_error)?;
    Ok(strategy.to_string())
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(lines::_lines, m)?)?;
    m.add_function(wrap_pyfunction!(geometry::_geometry, m)?)?;
    geoarrow::register(m)?;
    m.add_function(wrap_pyfunction!(points_aggregate, m)?)?;
    m.add_function(wrap_pyfunction!(points_count_cat, m)?)?;
    m.add_function(wrap_pyfunction!(points_count_split, m)?)?;
    m.add_function(wrap_pyfunction!(mixing, m)?)?;
    m.add_function(wrap_pyfunction!(summary, m)?)?;
    m.add_function(wrap_pyfunction!(color_sum, m)?)?;
    m.add_function(wrap_pyfunction!(points_mixing, m)?)?;
    m.add_function(wrap_pyfunction!(assign_label, m)?)?;
    m.add_function(wrap_pyfunction!(auto_strategy, m)?)?;
    m.add_function(wrap_pyfunction!(selection::select, m)?)?;
    m.add_function(wrap_pyfunction!(query::query, m)?)?;
    m.add_function(wrap_pyfunction!(columns::_ipc_layout, m)?)?;
    m.add_function(wrap_pyfunction!(parquet::_parquet_layout, m)?)?;
    m.add_function(wrap_pyfunction!(parquet::_parquet_key_value, m)?)?;
    m.add_function(wrap_pyfunction!(parquet::_parquet_codes, m)?)?;
    m.add_function(wrap_pyfunction!(parquet::_parquet_floats, m)?)?;
    m.add_class::<parquet::ParquetWriter>()?;
    m.add_class::<parquet::PyramidBuilder>()?;
    m.add_class::<selection::Selection>()?;
    m.add_class::<index::SpatialIndex>()?;
    m.add_function(wrap_pyfunction!(index::_polygon_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(index::_radius_meters_bounds, m)?)?;
    m.add_class::<tracks::_Tracks>()?;
    m.add_class::<zonal::_Zones>()?;
    m.add_class::<hilbert::HilbertIndex>()?;
    m.add_function(wrap_pyfunction!(hilbert::partitions, m)?)?;
    m.add_class::<order::RowOrder>()?;
    m.add_class::<pyramid::Pyramid>()?;
    m.add_class::<quant::Quantized>()?;
    m.add_function(wrap_pyfunction!(projection::lnglat_to_meters, m)?)?;
    m.add_function(wrap_pyfunction!(projection::_project_axis, m)?)?;
    m.add_function(wrap_pyfunction!(projection::_project_ranges, m)?)?;
    m.add_function(wrap_pyfunction!(quant::quantize_mercator, m)?)?;
    m.add_function(wrap_pyfunction!(quant::quantize, m)?)?;
    m.add_function(wrap_pyfunction!(downsample::_downsample, m)?)?;
    m.add_function(wrap_pyfunction!(downsample::_validate_sorted, m)?)?;
    m.add_function(wrap_pyfunction!(downsample::_visible_range, m)?)?;
    m.add_function(wrap_pyfunction!(downsample::_sum4_lanes, m)?)?;
    m.add_function(wrap_pyfunction!(raster::_raster, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    server::register(m)?;
    stats::register(m)?;
    let tiles_mod = PyModule::new(m.py(), "_tiles")?;
    tiles::register(&tiles_mod)?;
    m.add_submodule(&tiles_mod)?;
    time::register(m)?;
    labels::register(m)?;
    let tf = PyModule::new(m.py(), "_tf")?;
    shade::register(&tf)?;
    m.add_submodule(&tf)?;
    #[cfg(feature = "gpu")]
    {
        let sub = PyModule::new(m.py(), "_gpu")?;
        gpu::register(&sub)?;
        m.add_submodule(&sub)?;
    }
    #[cfg(feature = "cuda")]
    {
        let sub = PyModule::new(m.py(), "_cuda")?;
        cuda::register(&sub)?;
        m.add_submodule(&sub)?;
    }
    Ok(())
}
