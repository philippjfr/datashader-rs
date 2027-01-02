//! WebAssembly bindings for [`datashader_core`]: datashader's 2D point aggregation for the
//! browser and Node.
//!
//! Points live in WASM memory in a [`Points`] object, written once from JavaScript and then
//! aggregated for any view and canvas size without copying them again. Coordinates are stored
//! as `float32` or `float64`, optionally as offsets from a `float64` origin so that `float32`
//! keeps its resolution for data far from zero. Results come back as JavaScript typed arrays
//! (row-major, row 0 is the bottom of the y range): `Uint32Array` counts with 0 for empty
//! cells, and `Float32Array` (or `Float64Array`) values with NaN for empty cells.
//!
//! `shade`, `shadeCategorical`, `spreadImage`, `spreadAggregate`, `dynspreadImage`,
//! `dynspreadAggregate` and `setBackground` turn aggregates into images like datashader's
//! transfer functions.
//!
//! Everything runs on the calling thread. Errors are thrown as JavaScript `Error`s.

mod shade;

pub use crate::shade::*;

use datashader_core::category_passes::CategoryOrder;
use datashader_core::mixing::SummaryKind;
use datashader_core::shade::Rgb;
use datashader_core::{Canvas, Mixing, Options, Output, Reduction};
use js_sys::{Float32Array, Float64Array, Int32Array, Uint32Array};
use std::cell::RefCell;
use wasm_bindgen::prelude::*;

mod downsample;
mod labels;
mod order;
mod select;
mod selection;
mod stats;
mod time;
mod tracks;
mod wire;
mod zonal;

pub use downsample::{downsample_f32, downsample_f64};
pub use labels::{label_anchors, label_parents, place_labels};
pub use order::RowOrder;
pub use selection::Selection;
pub use tracks::Tracks;
pub use wire::decompress_zstd;
pub use zonal::Zones;

/// Default cap on the bytes of one aggregate, the same as datashader.js.
pub const DEFAULT_MEMORY_LIMIT: f64 = (512u64 << 20) as f64;

/// Storage type of the coordinates and values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F64,
}

impl Dtype {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "float32" => Ok(Self::F32),
            "float64" => Ok(Self::F64),
            _ => Err(format!(
                "unknown dtype {name:?}, expected 'float32' or 'float64'"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "float32",
            Self::F64 => "float64",
        }
    }

    fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F64 => 8,
        }
    }
}

/// What [`Points::run_selected`] computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Agg {
    Reduce(Reduction),
    CountCat,
    /// The colour sums of count_cat with the colour key set by `setColorKey`: four planes of
    /// totals and red, green and blue sums (datashader-core's `color_sum`).
    ColorSum,
    /// How mixed the categories of each pixel are (`entropy` or `purity`), from the
    /// count_cat aggregate.
    Mixing(Mixing),
    /// The `predominance` or `entropy_count` summary of count_cat (datashader-core's
    /// `mixing::summary`), built in category-ordered passes without the count_cat aggregate.
    Summary(SummaryKind),
    /// Every row counted by whether the selection holds it, `[unselected, selected]` per cell
    /// (datashader-core's `count_split`). Needs a selection; not a name `parse` accepts.
    CountSplit,
}

impl Agg {
    pub fn parse(name: &str) -> Result<Self, String> {
        if name == "count_cat" {
            return Ok(Self::CountCat);
        }
        if name == "color_sum" {
            return Ok(Self::ColorSum);
        }
        if name == "predominance" {
            return Ok(Self::Summary(SummaryKind::Predominance));
        }
        if name == "entropy_count" {
            return Ok(Self::Summary(SummaryKind::Entropy));
        }
        if let Ok(m) = name.parse() {
            return Ok(Self::Mixing(m));
        }
        name.parse().map(Self::Reduce).map_err(|_| {
            format!(
                "unknown agg {name:?}, expected one of count, sum, mean, min, max, count_cat, \
                 color_sum, entropy, purity, predominance, entropy_count"
            )
        })
    }
}

struct Columns<T> {
    x: Vec<T>,
    y: Vec<T>,
    values: Option<Vec<T>>,
}

enum Coords {
    F32(Columns<f32>),
    F64(Columns<f64>),
}

fn alloc<T: Copy>(len: usize, fill: T) -> Result<Vec<T>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        let bytes = (len as u64).saturating_mul(std::mem::size_of::<T>() as u64);
        format!(
            "could not allocate {} MB in WASM memory for {len} points",
            bytes >> 20
        )
    })?;
    v.resize(len, fill);
    Ok(v)
}

impl<T: Copy> Columns<T> {
    fn new(len: usize, has_values: bool, nan: T) -> Result<Self, String> {
        Ok(Self {
            x: alloc(len, nan)?,
            y: alloc(len, nan)?,
            values: if has_values {
                Some(alloc(len, nan)?)
            } else {
                None
            },
        })
    }
}

pub(crate) fn check_write(name: &str, start: usize, src: usize, len: usize) -> Result<(), String> {
    match start.checked_add(src) {
        Some(end) if end <= len => Ok(()),
        _ => Err(format!(
            "writing {src} {name} at {start} overruns the {len} points"
        )),
    }
}

fn non_nan_bounds<T: datashader_core::Float>(a: &[T]) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for v in a {
        let v = v.to_f64();
        // NaN fails both comparisons and is skipped.
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    (lo, hi)
}

/// Points resident in WASM memory, aggregated with `aggregate`.
///
/// JavaScript fills the columns once, either with the `setX`/`setY`/`setValues`/
/// `setCategories` copies or by writing through the live `x()`/`y()`/`values()`/
/// `categories()` views. Unwritten coordinates are NaN and unwritten category codes -1, so
/// they are dropped. Call `free()` to release the memory.
#[wasm_bindgen]
pub struct Points {
    coords: Coords,
    codes: Option<Vec<i32>>,
    ncat: usize,
    len: usize,
    origin_x: f64,
    origin_y: f64,
    projection: datashader_core::Projection,
    /// Created with 'lnglat' or 'mercator' coordinates, so stored as Web Mercator metres.
    map: bool,
    /// Spatial index over the stored coordinates, built by the first selection query and
    /// dropped by `setX`/`setY`.
    index: Option<datashader_core::GridIndex>,
    /// The category colours of color_sum, set by `setColorKey`.
    color_key: Vec<Rgb>,
    /// The rows grouped by category, built by the first summary aggregate and dropped when
    /// the codes may have changed.
    order: RefCell<Option<CategoryOrder>>,
    /// The timestamps of `setTimes`.
    times: Option<time::Times>,
}

impl Points {
    /// Allocates `len` points; `ncat > 0` adds a category code column.
    pub fn try_new(
        len: usize,
        dtype: Dtype,
        has_values: bool,
        ncat: usize,
    ) -> Result<Self, String> {
        let coords = match dtype {
            Dtype::F32 => Coords::F32(Columns::new(len, has_values, f32::NAN)?),
            Dtype::F64 => Coords::F64(Columns::new(len, has_values, f64::NAN)?),
        };
        let codes = if ncat > 0 {
            Some(alloc(len, -1i32)?)
        } else {
            None
        };
        Ok(Self {
            coords,
            codes,
            ncat,
            len,
            origin_x: 0.0,
            origin_y: 0.0,
            projection: Default::default(),
            map: false,
            index: None,
            color_key: Vec::new(),
            order: RefCell::new(None),
            times: None,
        })
    }

    pub fn dtype_kind(&self) -> Dtype {
        match self.coords {
            Coords::F32(_) => Dtype::F32,
            Coords::F64(_) => Dtype::F64,
        }
    }

    /// Writes `src - origin` into the x (`axis = 0`) or y (`axis = 1`) column from `start`.
    pub fn write_coords(&mut self, axis: usize, src: &[f64], start: usize) -> Result<(), String> {
        let name = if axis == 0 { "x" } else { "y" };
        check_write(name, start, src.len(), self.len)?;
        self.index = None;
        let o = if axis == 0 {
            self.origin_x
        } else {
            self.origin_y
        };
        match &mut self.coords {
            Coords::F32(c) => {
                let dst = if axis == 0 { &mut c.x } else { &mut c.y };
                for (d, s) in dst[start..start + src.len()].iter_mut().zip(src) {
                    *d = (s - o) as f32;
                }
            }
            Coords::F64(c) => {
                let dst = if axis == 0 { &mut c.x } else { &mut c.y };
                for (d, s) in dst[start..start + src.len()].iter_mut().zip(src) {
                    *d = if axis == 0 {
                        self.projection.x(*s)
                    } else {
                        self.projection.y(*s)
                    } - o;
                }
            }
        }
        Ok(())
    }

    pub fn write_values(&mut self, src: &[f64], start: usize) -> Result<(), String> {
        check_write("values", start, src.len(), self.len)?;
        let missing = || "these points were created without values".to_owned();
        match &mut self.coords {
            Coords::F32(c) => {
                let dst = c.values.as_mut().ok_or_else(missing)?;
                for (d, s) in dst[start..start + src.len()].iter_mut().zip(src) {
                    *d = *s as f32;
                }
            }
            Coords::F64(c) => {
                let dst = c.values.as_mut().ok_or_else(missing)?;
                dst[start..start + src.len()].copy_from_slice(src);
            }
        }
        Ok(())
    }

    pub fn write_categories(&mut self, src: &[i32], start: usize) -> Result<(), String> {
        check_write("categories", start, src.len(), self.len)?;
        let dst = self
            .codes
            .as_mut()
            .ok_or("these points were created without categories (ncat = 0)")?;
        dst[start..start + src.len()].copy_from_slice(src);
        self.order.take();
        Ok(())
    }

    /// `[x_min, x_max, y_min, y_max]` of the non-NaN coordinates, origin included.
    pub fn data_bounds(&self) -> [f64; 4] {
        let ((x0, x1), (y0, y1)) = match &self.coords {
            Coords::F32(c) => (non_nan_bounds(&c.x), non_nan_bounds(&c.y)),
            Coords::F64(c) => (non_nan_bounds(&c.x), non_nan_bounds(&c.y)),
        };
        [
            x0 + self.origin_x,
            x1 + self.origin_x,
            y0 + self.origin_y,
            y1 + self.origin_y,
        ]
    }

    /// Bytes of the resident columns.
    pub fn bytes(&self) -> usize {
        let per = self.dtype_kind().bytes();
        self.len
            * (per * (2 + self.has_values() as usize)
                + if self.codes.is_some() { 4 } else { 0 }
                + if self.times.is_some() { 8 } else { 0 })
    }

    /// Aggregates onto a `width` by `height` canvas over absolute data ranges, over the rows
    /// of `selection` only or all rows for `None`.
    ///
    /// `memory_limit` caps the bytes of the aggregate (4 per count cell and category, 8 per
    /// float cell, which datashader-core computes in `f64`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_selected(
        &self,
        agg: Agg,
        selection: Option<&datashader_core::selection::Selection>,
        x_range: (f64, f64),
        y_range: (f64, f64),
        width: usize,
        height: usize,
        memory_limit: f64,
    ) -> Result<Output, String> {
        let needs_codes = match agg {
            Agg::CountCat => Some("count_cat"),
            Agg::ColorSum => Some("color_sum"),
            Agg::Mixing(m) => Some(m.name()),
            Agg::Summary(kind) => Some(summary_name(kind)),
            Agg::CountSplit | Agg::Reduce(_) => None,
        };
        if let Some(name) = needs_codes {
            if self.codes.is_none() {
                return Err(format!("agg '{name}' needs points created with ncat > 0"));
            }
        }
        let (per_cell, what) = match agg {
            Agg::CountCat => (
                4.0 * self.ncat as f64,
                format!("{height}x{width}x{}", self.ncat),
            ),
            Agg::ColorSum => {
                if self.color_key.len() < self.ncat {
                    return Err(format!(
                        "agg 'color_sum' needs a colour per category: setColorKey with {} colours, got {}",
                        self.ncat,
                        self.color_key.len()
                    ));
                }
                (16.0, format!("4x{height}x{width}"))
            }
            Agg::Mixing(_) => (
                // The counts are built first, then reduced to one f64 per cell.
                4.0 * self.ncat as f64 + 8.0,
                format!("{height}x{width}x{}", self.ncat),
            ),
            Agg::Summary(kind) => {
                // The planes, the scratch plane and the list of touched cells, and for entropy
                // the f64 entropy sums.
                let words = kind.planes() + 2;
                let extra = if kind == SummaryKind::Entropy {
                    8.0
                } else {
                    0.0
                };
                (
                    4.0 * words as f64 + extra,
                    format!("{}x{height}x{width}", kind.planes()),
                )
            }
            Agg::CountSplit => {
                if selection.is_none() {
                    return Err("count_split needs a selection".into());
                }
                (8.0, format!("{height}x{width}x2"))
            }
            Agg::Reduce(r) => {
                if r.needs_values() && !self.has_values() {
                    return Err(format!("agg '{r}' needs points created with values"));
                }
                let per = if r == Reduction::Count { 4.0 } else { 8.0 };
                (per, format!("{height}x{width}"))
            }
        };
        let bytes = per_cell * width as f64 * height as f64;
        if bytes > memory_limit {
            let mb = |b: f64| (b / (1u64 << 20) as f64).round() as u64;
            return Err(format!(
                "aggregate {what} needs {} MB, over the memory limit of {} MB \
                 (raise the limit, shrink the canvas or use fewer categories)",
                mb(bytes),
                mb(memory_limit),
            ));
        }
        let canvas = self.canvas(x_range, y_range, width, height)?;
        match &self.coords {
            Coords::F32(c) => self.reduce(agg, c, selection, &canvas),
            Coords::F64(c) => self.reduce(agg, c, selection, &canvas),
        }
        .map_err(core_err)
    }
}

impl Points {
    fn category_cells(
        &self,
        [x_min, x_max, y_min, y_max]: [f64; 4],
        width: f64,
        height: f64,
        selection: Option<&Selection>,
    ) -> Result<Uint32Array, JsError> {
        use datashader_core::category_passes::category_cells;
        if self.codes.is_none() {
            return Err(js_err(
                "categoryCells needs points created with ncat > 0".into(),
            ));
        }
        let canvas = self
            .canvas(
                (x_min, x_max),
                (y_min, y_max),
                to_usize("width", width)?,
                to_usize("height", height)?,
            )
            .map_err(js_err)?;
        let order = self.category_order().map_err(err)?;
        let order = order.as_ref().expect("built by category_order");
        let sel = selection.map(|s| &s.0);
        let parts = match &self.coords {
            Coords::F32(c) => category_cells(&c.x, &c.y, order, &canvas, sel),
            Coords::F64(c) => category_cells(&c.x, &c.y, order, &canvas, sel),
        }
        .map_err(err)?;
        let packed = [&parts.starts[..], &parts.cells, &parts.counts].concat();
        Ok(Uint32Array::from(&packed[..]))
    }
}

fn summary_name(kind: SummaryKind) -> &'static str {
    match kind {
        SummaryKind::Predominance => "predominance",
        SummaryKind::Entropy => "entropy_count",
    }
}

impl Points {
    /// The cached [`CategoryOrder`] of the codes, built on first use.
    fn category_order(
        &self,
    ) -> Result<std::cell::Ref<'_, Option<CategoryOrder>>, datashader_core::Error> {
        if self.order.borrow().is_none() {
            let codes = self.codes.as_deref().expect("checked by caller");
            *self.order.borrow_mut() = Some(CategoryOrder::new(codes, self.ncat)?);
        }
        Ok(self.order.borrow())
    }

    /// The canvas of a view in absolute units.
    fn canvas(
        &self,
        x_range: (f64, f64),
        y_range: (f64, f64),
        width: usize,
        height: usize,
    ) -> Result<Canvas, String> {
        // Float32 points bin with datashader.js's float32 rule on their offsets, so WASM,
        // the JS CPU loop, WebGPU and a server using the same origin agree cell for cell.
        // Float64 points keep the core's float64 rule on bounds relative to the origin.
        let (ox, oy) = (self.origin_x, self.origin_y);
        match self.coords {
            Coords::F32(_) => Canvas::browser(x_range, y_range, width, height, (ox, oy)),
            Coords::F64(_) => Canvas::new(
                (x_range.0 - ox, x_range.1 - ox),
                (y_range.0 - oy, y_range.1 - oy),
                width,
                height,
            ),
        }
        .map_err(|e| match e {
            datashader_core::Error::NoBins => "width and height must be positive".to_owned(),
            _ => format!(
                "invalid ranges x ({}, {}), y ({}, {}): bounds must be finite with min < max",
                num(x_range.0),
                num(x_range.1),
                num(y_range.0),
                num(y_range.1)
            ),
        })
    }

    /// The per-category counts of the pixel `(col, row)` of a view (row 0 at `y_range.0`),
    /// binned as `run_selected` bins them.
    pub fn cell_counts(
        &self,
        x_range: (f64, f64),
        y_range: (f64, f64),
        width: usize,
        height: usize,
        col: usize,
        row: usize,
    ) -> Result<Vec<u32>, String> {
        use datashader_core::color_sum::cell_counts;
        let codes = self
            .codes
            .as_deref()
            .ok_or("cellCounts needs points created with ncat > 0")?;
        let canvas = self.canvas(x_range, y_range, width, height)?;
        match &self.coords {
            Coords::F32(c) => cell_counts(&c.x, &c.y, codes, self.ncat, &canvas, col, row),
            Coords::F64(c) => cell_counts(&c.x, &c.y, codes, self.ncat, &canvas, col, row),
        }
        .map_err(core_err)
    }

    fn reduce<T: datashader_core::Float>(
        &self,
        agg: Agg,
        c: &Columns<T>,
        selection: Option<&datashader_core::selection::Selection>,
        canvas: &Canvas,
    ) -> Result<Output, datashader_core::Error> {
        use datashader_core::selection::{aggregate_selected, count_cat_selected, count_split};
        let opts = Options::serial();
        let values = c.values.as_deref();
        Ok(match (agg, selection) {
            (Agg::CountCat | Agg::Mixing(_), sel) => {
                let codes = self.codes.as_deref().expect("checked in run_selected");
                let grid = match sel {
                    Some(s) => count_cat_selected(&c.x, &c.y, codes, self.ncat, s, canvas, &opts),
                    None => datashader_core::count_cat(&c.x, &c.y, codes, self.ncat, canvas, &opts),
                }?;
                match agg {
                    Agg::Mixing(m) => grid.mixing(m).data,
                    _ => Output::U32(grid.data),
                }
            }
            (Agg::ColorSum, sel) => {
                use datashader_core::color_sum::color_sum;
                use datashader_core::selection::color_sum_selected;
                let codes = self.codes.as_deref().expect("checked in run_selected");
                let key = &self.color_key;
                let grid = match sel {
                    Some(s) => {
                        color_sum_selected(&c.x, &c.y, codes, self.ncat, key, s, canvas, &opts)
                    }
                    None => color_sum(&c.x, &c.y, codes, self.ncat, key, canvas, &opts),
                }?;
                Output::U32(grid.data)
            }
            (Agg::Summary(kind), sel) => {
                use datashader_core::category_passes::summary_by_category;
                let order = self.category_order()?;
                let order = order.as_ref().expect("built by category_order");
                Output::U32(summary_by_category(&c.x, &c.y, order, kind, canvas, sel)?)
            }
            (Agg::CountSplit, Some(s)) => {
                Output::U32(count_split(&c.x, &c.y, s, canvas, &opts)?.data)
            }
            (Agg::CountSplit, None) => unreachable!("checked in run_selected"),
            (Agg::Reduce(r), Some(s)) => {
                aggregate_selected(r, &c.x, &c.y, values, s, canvas, &opts)?.data
            }
            (Agg::Reduce(r), None) => {
                datashader_core::aggregate(r, &c.x, &c.y, values, canvas, &opts)?.data
            }
        })
    }
}

/// Formats a number for an error message. Formatting in JavaScript keeps Rust's float
/// formatting code, a sizeable part of the binary, out of the .wasm.
fn num(v: f64) -> String {
    #[cfg(target_arch = "wasm32")]
    return js_sys::Number::from(v)
        .to_string_with_radix(10)
        .map(String::from)
        .unwrap_or_default();
    #[cfg(not(target_arch = "wasm32"))]
    return v.to_string();
}

/// The message of a datashader-core error, without its `Display` impl, which formats floats.
fn core_err(e: datashader_core::Error) -> String {
    use datashader_core::Error as E;
    match e {
        E::NoBins => "width and height must be positive".to_owned(),
        E::InvalidRange { lo, hi } => format!("invalid range ({}, {})", num(lo), num(hi)),
        E::LengthMismatch {
            name,
            len,
            expected,
        } => format!("{name} has length {len}, expected {expected}"),
        E::MissingValues(r) => format!("{r} requires values"),
        E::BufferLimit { needed, limit, .. } => {
            format!("aggregation needs {needed} bytes of buffers, above the limit of {limit}")
        }
        E::Invalid(msg) => msg,
        E::InvalidColor(c) => format!("unknown color {c:?}"),
        E::InvalidSelection(msg) | E::InvalidQuery(msg) => msg,
        _ => "aggregation failed".to_owned(),
    }
}

fn js_err(msg: String) -> JsError {
    JsError::new(&msg)
}

fn err(e: datashader_core::Error) -> JsError {
    js_err(core_err(e))
}

fn opt_pair<T>(a: Option<T>, b: Option<T>, msg: &str) -> Result<Option<(T, T)>, JsError> {
    match (a, b) {
        (Some(lo), Some(hi)) => Ok(Some((lo, hi))),
        (None, None) => Ok(None),
        _ => Err(JsError::new(msg)),
    }
}

fn set_prop(o: &js_sys::Object, key: &str, v: impl Into<JsValue>) -> Result<(), JsError> {
    js_sys::Reflect::set(o, &key.into(), &v.into())
        .map(|_| ())
        .map_err(|_| JsError::new("Reflect.set failed"))
}

fn halves_to_words(halves: &[u32]) -> Vec<u64> {
    halves
        .chunks_exact(2)
        .map(|h| h[0] as u64 | (h[1] as u64) << 32)
        .collect()
}

fn to_usize(name: &str, v: f64) -> Result<usize, JsError> {
    if v >= 0.0 && v.fract() == 0.0 && v <= u32::MAX as f64 {
        Ok(v as usize)
    } else {
        Err(js_err(format!(
            "{name} must be a non-negative integer, got {}",
            num(v)
        )))
    }
}

#[wasm_bindgen]
impl Points {
    /// Allocates `length` points stored as `dtype` ('float32' by default). `hasValues` adds
    /// a values column (needed by sum, mean, min and max) and `ncat > 0` a column of
    /// category codes for count_cat. `coordinates` is 'cartesian' (the default), 'mercator'
    /// for Web Mercator metres or 'lnglat' for longitude and latitude in degrees, which
    /// setX and setY project to metres. Both map coordinates need (and default to) float64
    /// storage, so street-level views bin exactly; aggregate ranges are then metres (see
    /// `projectRanges` for ranges in degrees).
    #[wasm_bindgen(constructor)]
    pub fn new(
        length: f64,
        dtype: Option<String>,
        #[wasm_bindgen(js_name = hasValues)] has_values: Option<bool>,
        ncat: Option<f64>,
        coordinates: Option<String>,
    ) -> Result<Points, JsError> {
        let len = to_usize("length", length)?;
        let coordinates = coordinates.as_deref().unwrap_or("cartesian");
        let projection = coordinates.parse().map_err(err)?;
        let geo = coordinates != "cartesian";
        let default = if geo { "float64" } else { "float32" };
        let dtype = Dtype::parse(dtype.as_deref().unwrap_or(default)).map_err(js_err)?;
        if geo && dtype == Dtype::F32 {
            return Err(JsError::new(
                "'lnglat' and 'mercator' coordinates need float64 storage",
            ));
        }
        let ncat = to_usize("ncat", ncat.unwrap_or(0.0))?;
        let mut points =
            Self::try_new(len, dtype, has_values.unwrap_or(false), ncat).map_err(js_err)?;
        points.projection = projection;
        points.map = geo;
        Ok(points)
    }

    #[wasm_bindgen(getter)]
    pub fn length(&self) -> f64 {
        self.len as f64
    }

    #[wasm_bindgen(getter, unchecked_return_type = "'float32' | 'float64'")]
    pub fn dtype(&self) -> String {
        self.dtype_kind().name().to_owned()
    }

    #[wasm_bindgen(getter, js_name = hasValues)]
    pub fn has_values(&self) -> bool {
        match &self.coords {
            Coords::F32(c) => c.values.is_some(),
            Coords::F64(c) => c.values.is_some(),
        }
    }

    #[wasm_bindgen(getter)]
    pub fn ncat(&self) -> f64 {
        self.ncat as f64
    }

    #[wasm_bindgen(getter, js_name = hasCategories)]
    pub fn has_categories(&self) -> bool {
        self.codes.is_some()
    }

    /// Bytes of WASM memory held by the columns.
    #[wasm_bindgen(getter, js_name = byteLength)]
    pub fn byte_length(&self) -> f64 {
        self.bytes() as f64
    }

    /// The x origin subtracted by `setX`; aggregate ranges are absolute.
    #[wasm_bindgen(getter, js_name = originX)]
    pub fn origin_x(&self) -> f64 {
        self.origin_x
    }

    #[wasm_bindgen(setter, js_name = originX)]
    pub fn set_origin_x(&mut self, v: f64) {
        self.origin_x = v;
    }

    #[wasm_bindgen(getter, js_name = originY)]
    pub fn origin_y(&self) -> f64 {
        self.origin_y
    }

    #[wasm_bindgen(setter, js_name = originY)]
    pub fn set_origin_y(&mut self, v: f64) {
        self.origin_y = v;
    }

    /// Copies `src - originX` into the x column from index `start` (default 0). `src` is any
    /// numeric typed array or Array; it passes through a temporary float64 buffer in WASM
    /// memory, so very large inputs are best written in chunks of a few million.
    #[wasm_bindgen(js_name = setX)]
    pub fn set_x(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] src: &[f64],
        start: Option<f64>,
    ) -> Result<(), JsError> {
        let start = to_usize("start", start.unwrap_or(0.0))?;
        self.write_coords(0, src, start).map_err(js_err)
    }

    /// Copies `src - originY` into the y column from index `start` (default 0).
    #[wasm_bindgen(js_name = setY)]
    pub fn set_y(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] src: &[f64],
        start: Option<f64>,
    ) -> Result<(), JsError> {
        let start = to_usize("start", start.unwrap_or(0.0))?;
        self.write_coords(1, src, start).map_err(js_err)
    }

    /// Copies `src` into the values column from index `start` (default 0).
    #[wasm_bindgen(js_name = setValues)]
    pub fn set_values(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] src: &[f64],
        start: Option<f64>,
    ) -> Result<(), JsError> {
        let start = to_usize("start", start.unwrap_or(0.0))?;
        self.write_values(src, start).map_err(js_err)
    }

    /// Copies category codes from index `start` (default 0). Codes outside `[0, ncat)` are
    /// skipped by count_cat; Uint32 codes above 2^31 wrap to negative and are skipped too.
    #[wasm_bindgen(js_name = setCategories)]
    pub fn set_categories(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] src: &[i32],
        start: Option<f64>,
    ) -> Result<(), JsError> {
        let start = to_usize("start", start.unwrap_or(0.0))?;
        self.write_categories(src, start).map_err(js_err)
    }

    /// A live view of the x column (offsets from `originX`). Writes go straight into WASM
    /// memory. The view is detached when WASM memory grows, which any allocation can cause,
    /// so take it right before writing and do not keep it.
    #[wasm_bindgen(unchecked_return_type = "Float32Array | Float64Array")]
    pub fn x(&mut self) -> JsValue {
        match &mut self.coords {
            Coords::F32(c) => f32_view(&mut c.x),
            Coords::F64(c) => f64_view(&mut c.x),
        }
    }

    /// A live view of the y column; see `x()`.
    #[wasm_bindgen(unchecked_return_type = "Float32Array | Float64Array")]
    pub fn y(&mut self) -> JsValue {
        match &mut self.coords {
            Coords::F32(c) => f32_view(&mut c.y),
            Coords::F64(c) => f64_view(&mut c.y),
        }
    }

    /// A live view of the values column, or undefined without values; see `x()`.
    #[wasm_bindgen(unchecked_return_type = "Float32Array | Float64Array | undefined")]
    pub fn values(&mut self) -> JsValue {
        match &mut self.coords {
            Coords::F32(c) => c
                .values
                .as_mut()
                .map_or(JsValue::UNDEFINED, |v| f32_view(v)),
            Coords::F64(c) => c
                .values
                .as_mut()
                .map_or(JsValue::UNDEFINED, |v| f64_view(v)),
        }
    }

    /// A live view of the category codes, or undefined without categories; see `x()`.
    #[wasm_bindgen(unchecked_return_type = "Int32Array | undefined")]
    pub fn categories(&mut self) -> JsValue {
        // Writes through the view would leave the category order stale.
        self.order.take();
        match &mut self.codes {
            // SAFETY: the view aliases the Vec's buffer, which lives as long as `self`; the
            // docs tell callers not to keep it across WASM calls.
            Some(c) => unsafe { Int32Array::view_mut_raw(c.as_mut_ptr(), c.len()) }.into(),
            None => JsValue::UNDEFINED,
        }
    }

    /// `[xMin, xMax, yMin, yMax]` of the non-NaN coordinates in absolute units
    /// (`[Infinity, -Infinity, ...]` without any).
    pub fn bounds(&self) -> Float64Array {
        Float64Array::from(&self.data_bounds()[..])
    }

    /// Sets the category colours that agg 'color_sum' mixes: `[r0, g0, b0, r1, ...]`, one
    /// triple per category.
    #[wasm_bindgen(js_name = setColorKey)]
    pub fn set_color_key(&mut self, colors: &[u8]) -> Result<(), JsError> {
        if !colors.len().is_multiple_of(3) {
            return Err(JsError::new("the colour key holds r, g, b triples"));
        }
        self.color_key = colors.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        Ok(())
    }

    /// The per-category counts of the cell `(col, row)` of the `width` by `height` canvas over
    /// the absolute ranges (row 0 at `yMin`), counted from the points as count_cat bins them:
    /// the breakdown that a color_sum aggregate does not keep. A scan over every point.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = cellCounts)]
    pub fn cell_counts_js(
        &self,
        #[wasm_bindgen(js_name = xMin)] x_min: f64,
        #[wasm_bindgen(js_name = xMax)] x_max: f64,
        #[wasm_bindgen(js_name = yMin)] y_min: f64,
        #[wasm_bindgen(js_name = yMax)] y_max: f64,
        width: f64,
        height: f64,
        col: f64,
        row: f64,
    ) -> Result<Uint32Array, JsError> {
        let counts = self
            .cell_counts(
                (x_min, x_max),
                (y_min, y_max),
                to_usize("width", width)?,
                to_usize("height", height)?,
                to_usize("col", col)?,
                to_usize("row", row)?,
            )
            .map_err(js_err)?;
        Ok(Uint32Array::from(&counts[..]))
    }

    /// The non-zero count of every category and pixel of a view (datashader-core's
    /// `category_cells`), for a worker that merges these from several shards and builds a
    /// predominance or entropy summary with `summaryOfCells`. Packed into one array: the
    /// `ncat + 1` category starts, then the cells, then the counts.
    #[wasm_bindgen(js_name = categoryCells)]
    pub fn category_cells_js(
        &self,
        #[wasm_bindgen(js_name = xMin)] x_min: f64,
        #[wasm_bindgen(js_name = xMax)] x_max: f64,
        #[wasm_bindgen(js_name = yMin)] y_min: f64,
        #[wasm_bindgen(js_name = yMax)] y_max: f64,
        width: f64,
        height: f64,
    ) -> Result<Uint32Array, JsError> {
        self.category_cells([x_min, x_max, y_min, y_max], width, height, None)
    }

    /// `categoryCells` of the rows of `selection` only.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = categoryCellsSelected)]
    pub fn category_cells_selected_js(
        &self,
        selection: &Selection,
        #[wasm_bindgen(js_name = xMin)] x_min: f64,
        #[wasm_bindgen(js_name = xMax)] x_max: f64,
        #[wasm_bindgen(js_name = yMin)] y_min: f64,
        #[wasm_bindgen(js_name = yMax)] y_max: f64,
        width: f64,
        height: f64,
    ) -> Result<Uint32Array, JsError> {
        self.category_cells([x_min, x_max, y_min, y_max], width, height, Some(selection))
    }

    /// Aggregates the points onto a `width` by `height` canvas over the absolute ranges.
    ///
    /// `agg` is one of count, sum, mean, min, max, count_cat, color_sum, entropy or purity.
    /// count returns a Uint32Array (0 = empty; with values it counts only non-NaN values),
    /// count_cat a Uint32Array of `height * width * ncat` with the categories of a pixel
    /// contiguous, color_sum a Uint32Array of four `height * width` planes (totals, then the
    /// red, green and blue sums of the colours set with `setColorKey`), and the others a Float32Array with NaN for empty cells. entropy and purity
    /// measure how mixed the categories of each pixel are (see datashader-core's `Mixing`). Row 0 is `yMin`. The arrays are JavaScript
    /// copies, independent of WASM memory. `memoryLimit` (bytes, default 512 MiB) caps the
    /// size of the aggregate.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(unchecked_return_type = "Uint32Array | Float32Array")]
    pub fn aggregate(
        &self,
        agg: &str,
        #[wasm_bindgen(js_name = xMin)] x_min: f64,
        #[wasm_bindgen(js_name = xMax)] x_max: f64,
        #[wasm_bindgen(js_name = yMin)] y_min: f64,
        #[wasm_bindgen(js_name = yMax)] y_max: f64,
        width: f64,
        height: f64,
        #[wasm_bindgen(js_name = memoryLimit)] memory_limit: Option<f64>,
    ) -> Result<JsValue, JsError> {
        let parsed = Agg::parse(agg).map_err(js_err)?;
        let cells = self.aggregate_agg(
            parsed,
            [x_min, x_max, y_min, y_max],
            width,
            height,
            memory_limit,
            None,
        )?;
        Ok(cells_f32(cells))
    }

    /// Like `aggregate`, but float reductions return a Float64Array, the precision
    /// datashader-core computes in.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = aggregateF64, unchecked_return_type = "Uint32Array | Float64Array")]
    pub fn aggregate_f64(
        &self,
        agg: &str,
        #[wasm_bindgen(js_name = xMin)] x_min: f64,
        #[wasm_bindgen(js_name = xMax)] x_max: f64,
        #[wasm_bindgen(js_name = yMin)] y_min: f64,
        #[wasm_bindgen(js_name = yMax)] y_max: f64,
        width: f64,
        height: f64,
        #[wasm_bindgen(js_name = memoryLimit)] memory_limit: Option<f64>,
    ) -> Result<JsValue, JsError> {
        let parsed = Agg::parse(agg).map_err(js_err)?;
        let cells = self.aggregate_agg(
            parsed,
            [x_min, x_max, y_min, y_max],
            width,
            height,
            memory_limit,
            None,
        )?;
        Ok(cells_f64(cells))
    }
}

impl Points {
    pub(crate) fn aggregate_agg(
        &self,
        agg: Agg,
        [x_min, x_max, y_min, y_max]: [f64; 4],
        width: f64,
        height: f64,
        memory_limit: Option<f64>,
        selection: Option<&Selection>,
    ) -> Result<Output, JsError> {
        let width = to_usize("width", width)?;
        let height = to_usize("height", height)?;
        let limit = memory_limit.unwrap_or(DEFAULT_MEMORY_LIMIT);
        let sel = selection.map(|s| &s.0);
        self.run_selected(
            agg,
            sel,
            (x_min, x_max),
            (y_min, y_max),
            width,
            height,
            limit,
        )
        .map_err(js_err)
    }
}

/// Counts as a `Uint32Array`, values narrowed to a `Float32Array`.
fn cells_f32(cells: Output) -> JsValue {
    match cells {
        Output::U32(v) => Uint32Array::from(&v[..]).into(),
        Output::F64(v) => {
            let narrow: Vec<f32> = v.iter().map(|&c| c as f32).collect();
            Float32Array::from(&narrow[..]).into()
        }
    }
}

/// Counts as a `Uint32Array`, values as a `Float64Array`.
fn cells_f64(cells: Output) -> JsValue {
    match cells {
        Output::U32(v) => Uint32Array::from(&v[..]).into(),
        Output::F64(v) => Float64Array::from(&v[..]).into(),
    }
}

fn f32_view(v: &mut [f32]) -> JsValue {
    // SAFETY: see `Points::categories`.
    unsafe { Float32Array::view_mut_raw(v.as_mut_ptr(), v.len()) }.into()
}

fn f64_view(v: &mut [f64]) -> JsValue {
    // SAFETY: see `Points::categories`.
    unsafe { Float64Array::view_mut_raw(v.as_mut_ptr(), v.len()) }.into()
}

/// The `predominance` or `entropy_count` summary planes of the merged `categoryCells` of
/// `ncat` categories on a canvas of `cells` pixels: what `aggregate` returns for those agg
/// names over all the rows the cells came from. `packed` holds the starts, then the cells,
/// then the counts, as `categoryCells` packs them.
#[wasm_bindgen(js_name = summaryOfCells)]
pub fn summary_of_cells_js(
    packed: &[u32],
    ncat: f64,
    cells: f64,
    agg: &str,
) -> Result<Uint32Array, JsError> {
    use datashader_core::category_passes::{summary_of_cells, CategoryCells};
    let kind = match Agg::parse(agg).map_err(js_err)? {
        Agg::Summary(kind) => kind,
        _ => {
            return Err(js_err(format!(
                "summaryOfCells builds predominance or entropy_count, not {agg}"
            )))
        }
    };
    let ncat = to_usize("ncat", ncat)?;
    let cells = to_usize("cells", cells)?;
    let m = packed.len().saturating_sub(ncat + 1) / 2;
    if packed.len() != ncat + 1 + 2 * m {
        return Err(js_err("packed category cells have the wrong length".into()));
    }
    let parts = CategoryCells {
        starts: packed[..=ncat].to_vec(),
        cells: packed[ncat + 1..ncat + 1 + m].to_vec(),
        counts: packed[ncat + 1 + m..].to_vec(),
    };
    let out = summary_of_cells(&parts, cells, kind).map_err(err)?;
    Ok(Uint32Array::from(&out[..]))
}

/// The default `memoryLimit` of `Points.aggregate` in bytes (512 MiB, as in datashader.js).
#[wasm_bindgen(js_name = defaultMemoryLimit)]
pub fn default_memory_limit() -> f64 {
    DEFAULT_MEMORY_LIMIT
}

/// Writes the `measure` (`entropy` or `purity`) of every pixel of a count_cat aggregate
/// (`ncat` contiguous counts per pixel) into `out`, one value per pixel with NaN for empty
/// pixels. For callers that merge partial count_cat aggregates themselves, such as the
/// datashader-js worker backend.
#[wasm_bindgen(js_name = mixingInto)]
pub fn mixing_into(
    out: &mut [f32],
    counts: &[u32],
    ncat: usize,
    measure: &str,
) -> Result<(), JsError> {
    let m: Mixing = measure.parse().map_err(err)?;
    let cells = m.cells(counts, ncat).map_err(err)?;
    if out.len() != cells.len() {
        return Err(js_err(format!(
            "out has {} elements, the aggregate {}",
            out.len(),
            cells.len()
        )));
    }
    for (o, c) in out.iter_mut().zip(cells) {
        *o = c as f32;
    }
    Ok(())
}

/// `[x0, x1, y0, y1]` in Web Mercator metres of ranges given in `coordinates`: 'lnglat'
/// degrees (latitudes clamped to the Web Mercator square, 85.0511 degrees), or 'mercator' and
/// 'cartesian' as they are.
#[wasm_bindgen(js_name = projectRanges)]
pub fn project_ranges(
    coordinates: &str,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
) -> Result<Float64Array, JsError> {
    let p: datashader_core::Projection = coordinates.parse().map_err(err)?;
    let ((a, b), (c, d)) = p.ranges((x0, x1), (y0, y1));
    Ok(Float64Array::from(&[a, b, c, d][..]))
}

/// Web Mercator metres of longitudes (`latitude` false) or latitudes (`latitude` true) in
/// degrees, by datashader's `lnglat_to_meters`.
#[wasm_bindgen(js_name = lngLatToMeters)]
pub fn lnglat_to_meters(values: &[f64], latitude: bool) -> Float64Array {
    let mut out = vec![0.0; values.len()];
    datashader_core::Projection::WebMercator.project_into(values, latitude, &mut out, false);
    Float64Array::from(&out[..])
}

/// The crate version.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filled(dtype: Dtype, x: &[f64], y: &[f64], v: Option<&[f64]>) -> Points {
        let mut p = Points::try_new(x.len(), dtype, v.is_some(), 0).unwrap();
        p.write_coords(0, x, 0).unwrap();
        p.write_coords(1, y, 0).unwrap();
        if let Some(v) = v {
            p.write_values(v, 0).unwrap();
        }
        p
    }

    #[test]
    fn count_and_mean_match_core() {
        let x = [0.1, 0.2, 0.9, f64::NAN, 1.0];
        let y = [0.1, 0.15, 0.9, 0.5, 1.0];
        let v = [1.0, 2.0, 5.0, 7.0, f64::NAN];
        for dtype in [Dtype::F32, Dtype::F64] {
            let p = filled(dtype, &x, &y, Some(&v));
            let c = p
                .run_selected(
                    Agg::Reduce(Reduction::Count),
                    None,
                    (0.0, 1.0),
                    (0.0, 1.0),
                    2,
                    2,
                    1e9,
                )
                .unwrap();
            // The point at (1, 1) has a NaN value and count with values skips it.
            assert_eq!(c, Output::U32(vec![2, 0, 0, 1]));
            let Output::F64(m) = p
                .run_selected(
                    Agg::Reduce(Reduction::Mean),
                    None,
                    (0.0, 1.0),
                    (0.0, 1.0),
                    2,
                    2,
                    1e9,
                )
                .unwrap()
            else {
                panic!("mean is f64")
            };
            assert_eq!(m[0], 1.5);
            assert!(m[1].is_nan() && m[2].is_nan());
        }
    }

    #[test]
    fn origin_shifts_ranges() {
        let x = [1e9 + 0.25, 1e9 + 0.75];
        let y = [-5.0, 5.0];
        let mut p = Points::try_new(2, Dtype::F32, false, 0).unwrap();
        p.origin_x = 1e9;
        p.write_coords(0, &x, 0).unwrap();
        p.write_coords(1, &y, 0).unwrap();
        let c = p
            .run_selected(
                Agg::Reduce(Reduction::Count),
                None,
                (1e9, 1e9 + 1.0),
                (-5.0, 5.0),
                2,
                1,
                1e9,
            )
            .unwrap();
        assert_eq!(c, Output::U32(vec![1, 1]));
        assert_eq!(p.data_bounds(), [1e9 + 0.25, 1e9 + 0.75, -5.0, 5.0]);
    }

    #[test]
    fn lnglat_points_project_on_write() {
        let mut p = Points::try_new(3, Dtype::F64, false, 0).unwrap();
        p.projection = datashader_core::Projection::WebMercator;
        p.write_coords(0, &[-10.0, 10.0, 10.0], 0).unwrap();
        p.write_coords(1, &[-45.0, 45.0, 86.0], 0).unwrap();
        let h = datashader_core::projection::HALF_WORLD;
        let c = p
            .run_selected(
                Agg::Reduce(Reduction::Count),
                None,
                (-h, h),
                (-h, h),
                2,
                2,
                1e9,
            )
            .unwrap();
        // The third point is north of the square.
        assert_eq!(c, Output::U32(vec![1, 0, 0, 1]));
    }

    #[test]
    fn count_cat_and_unwritten_points() {
        let mut p = Points::try_new(4, Dtype::F64, false, 2).unwrap();
        p.write_coords(0, &[0.0, 0.0, 1.0], 0).unwrap();
        p.write_coords(1, &[0.0, 0.0, 1.0], 0).unwrap();
        p.write_categories(&[0, 1, 5], 0).unwrap();
        let c = p
            .run_selected(Agg::CountCat, None, (0.0, 1.0), (0.0, 1.0), 1, 1, 1e9)
            .unwrap();
        // Code 5 is out of range and the fourth point was never written.
        assert_eq!(c, Output::U32(vec![1, 1]));
    }

    #[test]
    fn color_sum_and_cell_counts() {
        for dtype in [Dtype::F32, Dtype::F64] {
            let mut p = Points::try_new(6, dtype, false, 3).unwrap();
            p.write_coords(0, &[0.1, 0.2, 0.3, 0.9, 0.95, 0.5], 0)
                .unwrap();
            p.write_coords(1, &[0.5, 0.5, 0.5, 0.5, 0.5, 0.5], 0)
                .unwrap();
            p.write_categories(&[0, 1, 1, 2, -1, 2], 0).unwrap();
            let run =
                |p: &Points| p.run_selected(Agg::ColorSum, None, (0.0, 1.0), (0.0, 1.0), 2, 1, 1e9);
            assert!(run(&p).unwrap_err().contains("setColorKey"));
            p.set_color_key(&[255, 0, 0, 0, 255, 0, 0, 0, 10]).unwrap();
            // Planes: totals, red, green, blue over the two pixels.
            let want = vec![3, 2, 255, 0, 510, 0, 0, 20];
            assert_eq!(run(&p).unwrap(), Output::U32(want));
            let r = ((0.0, 1.0), (0.0, 1.0));
            assert_eq!(p.cell_counts(r.0, r.1, 2, 1, 0, 0).unwrap(), vec![1, 2, 0]);
            assert_eq!(p.cell_counts(r.0, r.1, 2, 1, 1, 0).unwrap(), vec![0, 0, 2]);
            assert!(p.cell_counts(r.0, r.1, 2, 1, 2, 0).is_err());
        }
    }

    #[test]
    fn summaries_match_count_cat_and_follow_new_codes() {
        use datashader_core::mixing::summary;
        for dtype in [Dtype::F32, Dtype::F64] {
            let n = 500;
            let mut p = Points::try_new(n, dtype, false, 4).unwrap();
            let x: Vec<f64> = (0..n).map(|i| (i * 37 % 101) as f64 / 100.0).collect();
            let y: Vec<f64> = (0..n).map(|i| (i * 53 % 89) as f64 / 88.0).collect();
            p.write_coords(0, &x, 0).unwrap();
            p.write_coords(1, &y, 0).unwrap();
            let codes: Vec<i32> = (0..n).map(|i| (i * i % 7) as i32 - 2).collect();
            p.write_categories(&codes, 0).unwrap();
            let check = |p: &Points| {
                let run = |agg| {
                    p.run_selected(agg, None, (0.0, 1.0), (0.0, 1.0), 9, 7, 1e9)
                        .unwrap()
                };
                let Output::U32(cube) = run(Agg::CountCat) else {
                    panic!()
                };
                for kind in [SummaryKind::Predominance, SummaryKind::Entropy] {
                    let want = summary(&cube, 4, kind, false).unwrap();
                    assert_eq!(run(Agg::Summary(kind)), Output::U32(want), "{kind:?}");
                }
            };
            check(&p);
            p.write_categories(&[3; 50], 100).unwrap();
            check(&p);
            let small = p.run_selected(
                Agg::Summary(SummaryKind::Entropy),
                None,
                (0.0, 1.0),
                (0.0, 1.0),
                9,
                7,
                100.0,
            );
            assert!(small.unwrap_err().contains("memory limit"));
        }
    }

    #[test]
    fn mixing() {
        let mut p = Points::try_new(3, Dtype::F32, false, 2).unwrap();
        p.write_coords(0, &[0.1, 0.2, 0.9], 0).unwrap();
        p.write_coords(1, &[0.5, 0.5, 0.5], 0).unwrap();
        p.write_categories(&[0, 1, 1], 0).unwrap();
        let run = |agg: &str| {
            p.run_selected(
                Agg::parse(agg).unwrap(),
                None,
                (0.0, 1.0),
                (0.0, 1.0),
                3,
                1,
                1e9,
            )
        };
        let Output::F64(e) = run("entropy").unwrap() else {
            panic!("entropy gives floats")
        };
        assert!((e[0] - 1.0).abs() < 1e-12);
        assert!(e[1].is_nan());
        assert_eq!(e[2], 0.0);
        let Output::F64(pu) = run("purity").unwrap() else {
            panic!("purity gives floats")
        };
        assert_eq!(pu[0], 0.5);
        assert_eq!(pu[2], 1.0);
    }

    #[test]
    fn mixing_into_counts() {
        let mut out = [0.0f32; 3];
        mixing_into(&mut out, &[1, 1, 0, 0, 0, 2], 2, "purity").unwrap();
        assert_eq!(out[0], 0.5);
        assert!(out[1].is_nan());
        assert_eq!(out[2], 1.0);
        mixing_into(&mut out, &[1, 1, 0, 0, 0, 2], 2, "entropy").unwrap();
        assert!((out[0] - 1.0).abs() < 1e-6 && out[2] == 0.0);
    }

    #[test]
    fn errors() {
        let mut p = Points::try_new(2, Dtype::F32, false, 0).unwrap();
        assert!(p.write_coords(0, &[0.0; 3], 0).is_err());
        assert!(p.write_coords(0, &[0.0], 2).is_err());
        assert!(p.write_values(&[0.0], 0).is_err());
        assert!(p.write_categories(&[0], 0).is_err());
        let run = |agg, w, limit| p.run_selected(agg, None, (0.0, 1.0), (0.0, 1.0), w, 1, limit);
        assert!(run(Agg::Reduce(Reduction::Sum), 1, 1e9)
            .unwrap_err()
            .contains("values"));
        assert!(run(Agg::CountCat, 1, 1e9).unwrap_err().contains("ncat"));
        assert!(run(Agg::Reduce(Reduction::Count), 0, 1e9).is_err());
        assert!(run(Agg::Reduce(Reduction::Count), 1000, 100.0)
            .unwrap_err()
            .contains("memory limit"));
        assert!(p
            .run_selected(
                Agg::Reduce(Reduction::Count),
                None,
                (1.0, 1.0),
                (0.0, 1.0),
                1,
                1,
                1e9
            )
            .is_err());
        assert!(run(Agg::Mixing(Mixing::Entropy), 1, 1e9)
            .unwrap_err()
            .contains("ncat"));
        assert!(Agg::parse("median").is_err());
        assert!(Dtype::parse("int8").is_err());
    }
}
