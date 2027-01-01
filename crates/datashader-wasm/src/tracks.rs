//! [`Tracks`]: paths built from points that share a track id (AIS ship positions, say), with
//! whole-track selection. See `datashader_core::tracks`.

use datashader_core::index::{Circle, Polygon, Rect};
use datashader_core::tracks::{
    count_tracks, SegmentRegion, TrackIds, TrackOptions, TrackTimes, Tracks as CoreTracks,
};
use datashader_core::{glyph, Canvas, Options, Output, Projection, Reduction};
use js_sys::{BigInt64Array, Float64Array, Int32Array, Uint32Array};
use wasm_bindgen::prelude::*;

use crate::selection::Selection;
use crate::{cells_f32, cells_f64, err, js_err, set_prop, to_usize, DEFAULT_MEMORY_LIMIT};

/// Tracks over columns copied into WASM memory: coordinates as float64 (projected to Web
/// Mercator metres for 'lnglat'), plus optional values and category codes. Built once; the
/// index holds one `u32` per row only when the rows are not already grouped by id and
/// ordered by time.
///
/// Aggregates draw each part of a track as a path, a segment taking the value and category
/// of its first point, as datashader's `Canvas.line` over the ordered points with NaN rows at
/// the breaks. `count_tracks` counts the tracks crossing each pixel. Selections over tracks
/// (from `selectBox`, `selectPolygon`, `selectRadius`, `expand` and `withIds`) have one bit
/// per track; `rows` widens one to every row of those tracks, and passing one as `tracks` to
/// `aggregate` draws only those tracks. Call `free()` to release the memory.
#[wasm_bindgen]
pub struct Tracks {
    x: Vec<f64>,
    y: Vec<f64>,
    values: Option<Vec<f64>>,
    codes: Option<Vec<i32>>,
    ncat: usize,
    index: CoreTracks,
    ground: bool,
}

fn ids_of(v: &JsValue) -> Result<(Vec<i64>, Vec<i32>, u8), JsError> {
    if let Some(a) = v.dyn_ref::<BigInt64Array>() {
        return Ok((a.to_vec(), vec![], 0));
    }
    if let Some(a) = v.dyn_ref::<Int32Array>() {
        return Ok((vec![], a.to_vec(), 1));
    }
    let not_integer = || js_err("ids must be integers".into());
    let int = |v: f64| {
        (v.fract() == 0.0 && v.is_finite())
            .then_some(v as i64)
            .ok_or_else(not_integer)
    };
    let ids = if let Some(a) = v.dyn_ref::<Float64Array>() {
        a.to_vec().into_iter().map(int).collect::<Result<_, _>>()?
    } else if js_sys::Array::is_array(v) || v.is_object() {
        // Numbers and BigInts may mix in one Array: ids past 2^53 only fit a BigInt.
        js_sys::Array::from(v)
            .iter()
            .map(|e| {
                if e.is_bigint() {
                    i64::try_from(e).map_err(|_| js_err("ids must fit in 64 bits".into()))
                } else {
                    e.as_f64().ok_or_else(not_integer).and_then(int)
                }
            })
            .collect::<Result<_, _>>()?
    } else {
        return Err(js_err(
            "ids must be a typed array or an Array of integers".into(),
        ));
    };
    Ok((ids, vec![], 0))
}

enum Times {
    I64(Vec<i64>),
    F64(Vec<f64>),
}

fn times_of(v: &JsValue) -> Result<Option<Times>, JsError> {
    if v.is_undefined() || v.is_null() {
        return Ok(None);
    }
    if let Some(a) = v.dyn_ref::<BigInt64Array>() {
        return Ok(Some(Times::I64(a.to_vec())));
    }
    if let Some(a) = v.dyn_ref::<Float64Array>() {
        return Ok(Some(Times::F64(a.to_vec())));
    }
    if js_sys::Array::is_array(v) || v.is_object() {
        return Ok(Some(Times::F64(
            js_sys::Array::from(v)
                .iter()
                .map(|e| e.as_f64().unwrap_or(f64::NAN))
                .collect(),
        )));
    }
    Err(js_err(
        "times must be a BigInt64Array, a Float64Array or an Array of numbers".into(),
    ))
}

impl Tracks {
    fn canvas(
        &self,
        [x_min, x_max, y_min, y_max]: [f64; 4],
        width: f64,
        height: f64,
        cells_per_pixel: usize,
        bytes: usize,
    ) -> Result<Canvas, JsError> {
        let (w, h) = (to_usize("width", width)?, to_usize("height", height)?);
        if (w * h * cells_per_pixel * bytes) as f64 > DEFAULT_MEMORY_LIMIT {
            return Err(js_err("aggregate exceeds the memory limit".into()));
        }
        Canvas::new((x_min, x_max), (y_min, y_max), w, h).map_err(err)
    }

    fn track_sel<'a>(
        &self,
        tracks: Option<&'a Selection>,
    ) -> Option<&'a datashader_core::selection::Selection> {
        tracks.map(|s| &s.0)
    }

    fn run(
        &self,
        agg: &str,
        bounds: [f64; 4],
        width: f64,
        height: f64,
        tracks: Option<&Selection>,
    ) -> Result<Output, JsError> {
        let canvas = self.canvas(bounds, width, height, 1, 8)?;
        let mut lines = self.index.lines(&self.x, &self.y).map_err(err)?;
        if let Some(t) = self.track_sel(tracks) {
            lines = lines.only(t).map_err(err)?;
        }
        let options = Options::serial();
        if agg == "count_tracks" {
            return count_tracks(&lines, &canvas, &options, None)
                .map(|g| g.data)
                .map_err(err);
        }
        let red: Reduction = agg.parse().map_err(err)?;
        let values = self.values.as_deref();
        glyph::aggregate(&lines, red, values, &canvas, &options, None)
            .map(|g| g.data)
            .map_err(err)
    }

    fn select_region<R: SegmentRegion>(&self, region: &R) -> Result<Selection, JsError> {
        self.index
            .select(&self.x, &self.y, region, false)
            .map(Selection)
            .map_err(err)
    }
}

#[wasm_bindgen]
impl Tracks {
    /// Builds tracks from `x`, `y` and the track id of each row: a `BigInt64Array` or
    /// integer numbers, or an `Int32Array` of category codes in which a negative code is a
    /// missing id. `times` (a `BigInt64Array` of epoch nanoseconds or milliseconds, or float
    /// numbers) orders each track; without it rows keep their order. A track breaks where
    /// consecutive points are more than `maxGap` apart in time (in the unit of `times`) or
    /// `maxJump` apart in the coordinates (Web Mercator metres for 'lnglat' and 'mercator').
    /// `coordinates` is 'cartesian' (the default), 'mercator' or 'lnglat'.
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] x: &[f64],
        #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] y: &[f64],
        #[wasm_bindgen(unchecked_param_type = "BigInt64Array | Int32Array | ArrayLike<number>")]
        ids: JsValue,
        #[wasm_bindgen(unchecked_param_type = "BigInt64Array | ArrayLike<number> | null")]
        times: Option<JsValue>,
        #[wasm_bindgen(js_name = maxGap)] max_gap: Option<f64>,
        #[wasm_bindgen(js_name = maxJump)] max_jump: Option<f64>,
        coordinates: Option<String>,
    ) -> Result<Tracks, JsError> {
        let coordinates = coordinates.as_deref().unwrap_or("cartesian");
        let projection: Projection = coordinates.parse().map_err(err)?;
        if x.len() != y.len() {
            return Err(js_err("x and y differ in length".into()));
        }
        let (mut px, mut py) = (x.to_vec(), y.to_vec());
        if projection != Projection::None {
            projection.project_into(x, false, &mut px, false);
            projection.project_into(y, true, &mut py, false);
        }
        let (ids64, codes, kind) = ids_of(&ids)?;
        let times = times.map(|t| times_of(&t)).transpose()?.flatten();
        let track_ids = if kind == 1 {
            TrackIds::Codes(&codes)
        } else {
            TrackIds::I64(&ids64)
        };
        let track_times = match &times {
            Some(Times::I64(t)) => Some(TrackTimes::I64(t)),
            Some(Times::F64(t)) => Some(TrackTimes::F64(t)),
            None => None,
        };
        let options = TrackOptions {
            max_gap,
            max_jump,
            parallel: false,
        };
        let index = CoreTracks::build(&px, &py, track_ids, track_times, &options).map_err(err)?;
        Ok(Tracks {
            x: px,
            y: py,
            values: None,
            codes: None,
            ncat: 0,
            index,
            ground: coordinates != "cartesian",
        })
    }

    /// Number of rows.
    #[wasm_bindgen(getter)]
    pub fn length(&self) -> f64 {
        self.index.len() as f64
    }

    /// Number of tracks.
    #[wasm_bindgen(getter)]
    pub fn count(&self) -> f64 {
        self.index.count() as f64
    }

    /// Number of parts after breaking at gaps and jumps.
    #[wasm_bindgen(getter, js_name = numParts)]
    pub fn num_parts(&self) -> f64 {
        self.index.num_parts() as f64
    }

    /// Bytes of WASM memory held by the columns and the index.
    #[wasm_bindgen(getter, js_name = byteLength)]
    pub fn byte_length(&self) -> f64 {
        (8 * (self.x.len() + self.y.len() + self.values.as_ref().map_or(0, Vec::len))
            + 4 * self.codes.as_ref().map_or(0, Vec::len)
            + self.index.memory_bytes()) as f64
    }

    /// The id (or category code) of each track, in order of first appearance.
    #[wasm_bindgen(getter)]
    pub fn ids(&self) -> BigInt64Array {
        BigInt64Array::from(self.index.ids())
    }

    /// The rows of one track in track order.
    #[wasm_bindgen(js_name = rowsOf)]
    pub fn rows_of(&self, track: f64) -> Result<Uint32Array, JsError> {
        let t = to_usize("track", track)?;
        if t >= self.index.count() {
            return Err(js_err("track out of range".into()));
        }
        let rows: Vec<u32> = self.index.rows_of(t).map(|r| r as u32).collect();
        Ok(Uint32Array::from(&rows[..]))
    }

    /// The values for sum, mean, min and max, one per row.
    #[wasm_bindgen(js_name = setValues)]
    pub fn set_values(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] src: &[f64],
    ) -> Result<(), JsError> {
        if src.len() != self.index.len() {
            return Err(js_err("values must have one entry per row".into()));
        }
        self.values = Some(src.to_vec());
        Ok(())
    }

    /// Category codes in `0..ncat` for `countCat`, one per row.
    #[wasm_bindgen(js_name = setCategories)]
    pub fn set_categories(&mut self, codes: &[i32], ncat: f64) -> Result<(), JsError> {
        if codes.len() != self.index.len() {
            return Err(js_err("codes must have one entry per row".into()));
        }
        self.codes = Some(codes.to_vec());
        self.ncat = to_usize("ncat", ncat)?;
        Ok(())
    }

    /// Aggregates onto a `height x width` canvas: 'count', 'sum', 'min', 'max', 'mean' (of
    /// the values) or 'count_tracks'. Counts as a `Uint32Array`, values as a `Float32Array`
    /// with NaN for empty cells.
    #[allow(clippy::too_many_arguments)]
    pub fn aggregate(
        &self,
        agg: &str,
        #[wasm_bindgen(js_name = xMin)] x_min: f64,
        #[wasm_bindgen(js_name = xMax)] x_max: f64,
        #[wasm_bindgen(js_name = yMin)] y_min: f64,
        #[wasm_bindgen(js_name = yMax)] y_max: f64,
        width: f64,
        height: f64,
    ) -> Result<JsValue, JsError> {
        self.run(agg, [x_min, x_max, y_min, y_max], width, height, None)
            .map(cells_f32)
    }

    /// `aggregate` of only the tracks selected in `tracks` (a selection over tracks), the
    /// others skipped without reading their rows: the highlight of a whole-track selection.
    #[wasm_bindgen(js_name = aggregateSelected)]
    #[allow(clippy::too_many_arguments)]
    pub fn aggregate_selected(
        &self,
        tracks: &Selection,
        agg: &str,
        #[wasm_bindgen(js_name = xMin)] x_min: f64,
        #[wasm_bindgen(js_name = xMax)] x_max: f64,
        #[wasm_bindgen(js_name = yMin)] y_min: f64,
        #[wasm_bindgen(js_name = yMax)] y_max: f64,
        width: f64,
        height: f64,
    ) -> Result<JsValue, JsError> {
        self.run(
            agg,
            [x_min, x_max, y_min, y_max],
            width,
            height,
            Some(tracks),
        )
        .map(cells_f32)
    }

    /// `aggregate` with values as a `Float64Array`.
    #[wasm_bindgen(js_name = aggregateF64)]
    #[allow(clippy::too_many_arguments)]
    pub fn aggregate_f64(
        &self,
        agg: &str,
        #[wasm_bindgen(js_name = xMin)] x_min: f64,
        #[wasm_bindgen(js_name = xMax)] x_max: f64,
        #[wasm_bindgen(js_name = yMin)] y_min: f64,
        #[wasm_bindgen(js_name = yMax)] y_max: f64,
        width: f64,
        height: f64,
    ) -> Result<JsValue, JsError> {
        self.run(agg, [x_min, x_max, y_min, y_max], width, height, None)
            .map(cells_f64)
    }

    /// `aggregateSelected` with values as a `Float64Array`.
    #[wasm_bindgen(js_name = aggregateSelectedF64)]
    #[allow(clippy::too_many_arguments)]
    pub fn aggregate_selected_f64(
        &self,
        tracks: &Selection,
        agg: &str,
        #[wasm_bindgen(js_name = xMin)] x_min: f64,
        #[wasm_bindgen(js_name = xMax)] x_max: f64,
        #[wasm_bindgen(js_name = yMin)] y_min: f64,
        #[wasm_bindgen(js_name = yMax)] y_max: f64,
        width: f64,
        height: f64,
    ) -> Result<JsValue, JsError> {
        self.run(
            agg,
            [x_min, x_max, y_min, y_max],
            width,
            height,
            Some(tracks),
        )
        .map(cells_f64)
    }

    /// Segment counts per category, `height x width x ncat` with the categories of a pixel
    /// contiguous.
    #[wasm_bindgen(js_name = countCat)]
    pub fn count_cat(
        &self,
        #[wasm_bindgen(js_name = xMin)] x_min: f64,
        #[wasm_bindgen(js_name = xMax)] x_max: f64,
        #[wasm_bindgen(js_name = yMin)] y_min: f64,
        #[wasm_bindgen(js_name = yMax)] y_max: f64,
        width: f64,
        height: f64,
    ) -> Result<Uint32Array, JsError> {
        self.count_cat_of([x_min, x_max, y_min, y_max], width, height, None)
    }

    /// `countCat` of only the tracks selected in `tracks`.
    #[wasm_bindgen(js_name = countCatSelected)]
    #[allow(clippy::too_many_arguments)]
    pub fn count_cat_selected(
        &self,
        tracks: &Selection,
        #[wasm_bindgen(js_name = xMin)] x_min: f64,
        #[wasm_bindgen(js_name = xMax)] x_max: f64,
        #[wasm_bindgen(js_name = yMin)] y_min: f64,
        #[wasm_bindgen(js_name = yMax)] y_max: f64,
        width: f64,
        height: f64,
    ) -> Result<Uint32Array, JsError> {
        self.count_cat_of([x_min, x_max, y_min, y_max], width, height, Some(tracks))
    }
}

impl Tracks {
    fn count_cat_of(
        &self,
        bounds: [f64; 4],
        width: f64,
        height: f64,
        tracks: Option<&Selection>,
    ) -> Result<Uint32Array, JsError> {
        let codes = self
            .codes
            .as_deref()
            .ok_or_else(|| js_err("countCat needs setCategories first".into()))?;
        let canvas = self.canvas(bounds, width, height, self.ncat.max(1), 4)?;
        let mut lines = self.index.lines(&self.x, &self.y).map_err(err)?;
        if let Some(t) = self.track_sel(tracks) {
            lines = lines.only(t).map_err(err)?;
        }
        let grid = glyph::count_cat(&lines, codes, self.ncat, &canvas, &Options::serial(), None)
            .map_err(err)?;
        Ok(Uint32Array::from(&grid.data[..]))
    }
}

#[wasm_bindgen]
impl Tracks {
    /// The tracks with a segment in the box, bounds included, as a selection over tracks.
    #[wasm_bindgen(js_name = selectBox)]
    pub fn select_box(
        &self,
        #[wasm_bindgen(js_name = xMin)] x_min: f64,
        #[wasm_bindgen(js_name = xMax)] x_max: f64,
        #[wasm_bindgen(js_name = yMin)] y_min: f64,
        #[wasm_bindgen(js_name = yMax)] y_max: f64,
    ) -> Result<Selection, JsError> {
        self.select_region(&Rect::new(
            x_min.min(x_max),
            y_min.min(y_max),
            x_min.max(x_max),
            y_min.max(y_max),
        ))
    }

    /// The tracks with a segment that meets the polygon: interleaved `[x0, y0, x1, y1, ...]`
    /// coordinates with optional ring offsets, filled with the even-odd rule.
    #[wasm_bindgen(js_name = selectPolygon)]
    pub fn select_polygon(
        &self,
        #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] coords: &[f64],
        #[wasm_bindgen(js_name = ringOffsets)] ring_offsets: Option<Vec<u32>>,
    ) -> Result<Selection, JsError> {
        let poly = Polygon::from_interleaved(coords, ring_offsets.as_deref().unwrap_or(&[]))
            .map_err(err)?;
        self.select_region(&poly)
    }

    /// The tracks with a segment within `r` of `(cx, cy)`.
    #[wasm_bindgen(js_name = selectRadius)]
    pub fn select_radius(&self, cx: f64, cy: f64, r: f64) -> Result<Selection, JsError> {
        let c = Circle::new(cx, cy, r).map_err(err)?;
        self.select_region(&c)
    }

    /// The tracks with a selected row (a selection over rows, such as a predicate's).
    pub fn expand(&self, rows: &Selection) -> Result<Selection, JsError> {
        self.index.expand(&rows.0).map(Selection).map_err(err)
    }

    /// Every row of the selected tracks, as a selection over rows.
    pub fn rows(&self, tracks: &Selection) -> Result<Selection, JsError> {
        self.index.rows(&tracks.0).map(Selection).map_err(err)
    }

    /// The ids of the selected tracks.
    #[wasm_bindgen(js_name = selectedIds)]
    pub fn selected_ids(&self, tracks: &Selection) -> Result<BigInt64Array, JsError> {
        let ids = self.index.selected_ids(&tracks.0).map_err(err)?;
        Ok(BigInt64Array::from(&ids[..]))
    }

    /// The tracks with the given ids, as a selection over tracks.
    #[wasm_bindgen(js_name = withIds)]
    pub fn with_ids(&self, ids: JsValue) -> Result<Selection, JsError> {
        let (ids64, codes, kind) = ids_of(&ids)?;
        let ids64 = if kind == 1 {
            codes.iter().map(|&c| c as i64).collect()
        } else {
            ids64
        };
        Ok(Selection(self.index.with_ids(&ids64)))
    }

    /// The index of the track nearest to `(x, y)` within `maxDist`, or -1.
    pub fn nearest(
        &self,
        x: f64,
        y: f64,
        #[wasm_bindgen(js_name = maxDist)] max_dist: f64,
    ) -> Result<f64, JsError> {
        Ok(self
            .index
            .nearest(&self.x, &self.y, x, y, max_dist)
            .map_err(err)?
            .map_or(-1.0, |(t, _)| t as f64))
    }

    /// `{id, points, parts, first, last, length}` of one track: `first` and `last` are its
    /// first and last rows in time order, and `length` is in metres on the ground for map
    /// coordinates, in data units otherwise.
    pub fn summary(&self, track: f64) -> Result<js_sys::Object, JsError> {
        let t = to_usize("track", track)?;
        let s = self
            .index
            .summary(&self.x, &self.y, t, self.ground)
            .map_err(err)?;
        let o = js_sys::Object::new();
        set_prop(&o, "id", js_sys::BigInt::from(s.id))?;
        set_prop(&o, "points", s.points as f64)?;
        set_prop(&o, "parts", s.parts as f64)?;
        set_prop(&o, "first", s.first as f64)?;
        set_prop(&o, "last", s.last as f64)?;
        set_prop(&o, "length", s.length)?;
        Ok(o)
    }
}
