//! Statistics over the selected rows of [`Points`]: column summaries, category counts,
//! histograms and per-pixel aggregates of the selection.

use datashader_core::selection::{self as core, Column};
use js_sys::{Float64Array, Object, Reflect};
use wasm_bindgen::prelude::*;

use crate::{
    cells_f32, cells_f64, core_err, js_err, to_usize, Coords, Points, Selection,
    DEFAULT_MEMORY_LIMIT,
};

/// Resident absolute values, uploaded once for repeated range queries.
#[wasm_bindgen]
pub struct Histogram {
    values: Vec<f64>,
    categories: Option<Vec<i32>>,
    weights: Option<Vec<f64>>,
    ncat: usize,
}

#[wasm_bindgen]
impl Histogram {
    #[wasm_bindgen(constructor)]
    pub fn new(
        values: Vec<f64>,
        categories: Option<Vec<i32>>,
        ncat: usize,
        weights: Option<Vec<f64>>,
    ) -> Self {
        Self {
            values,
            categories,
            ncat,
            weights,
        }
    }

    /// Bin-major counts followed, for weighted data, by bin-major sums.
    pub fn rebin(&self, bins: f64, lo: f64, hi: f64) -> Result<Vec<f64>, JsError> {
        let bins = to_usize("bins", bins)?;
        let h = core::histogram_bins(
            &self.values,
            bins,
            (lo, hi),
            self.categories.as_deref().map(|c| (c, self.ncat)),
            self.weights.as_deref(),
            false,
        )
        .map_err(|e| js_err(core_err(e)))?;
        Ok(h.counts
            .into_iter()
            .map(f64::from)
            .chain(h.sums.into_iter().flatten())
            .collect())
    }
}

/// One stored column, borrowed with its type.
enum Col<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
    I32(&'a [i32]),
}

impl Points {
    /// The column named `column` and the origin its stored values are offsets from.
    fn column(&self, column: &str) -> Result<(Col<'_>, f64), JsError> {
        let missing = |what: &str| js_err(format!("these points were created without {what}"));
        Ok(match (column, &self.coords) {
            ("x", Coords::F32(c)) => (Col::F32(&c.x), self.origin_x),
            ("x", Coords::F64(c)) => (Col::F64(&c.x), self.origin_x),
            ("y", Coords::F32(c)) => (Col::F32(&c.y), self.origin_y),
            ("y", Coords::F64(c)) => (Col::F64(&c.y), self.origin_y),
            ("values", Coords::F32(c)) => (
                Col::F32(c.values.as_deref().ok_or_else(|| missing("values"))?),
                0.0,
            ),
            ("values", Coords::F64(c)) => (
                Col::F64(c.values.as_deref().ok_or_else(|| missing("values"))?),
                0.0,
            ),
            ("categories", _) => (
                Col::I32(self.codes.as_deref().ok_or_else(|| missing("categories"))?),
                0.0,
            ),
            _ => {
                return Err(js_err(format!(
                    "unknown column {column:?}, expected x, y, values or categories"
                )))
            }
        })
    }
}

fn stats_of<T: Column>(v: &[T], s: &Selection) -> Result<core::ColumnStats, JsError> {
    core::column_stats(v, &s.0, false).map_err(|e| js_err(core_err(e)))
}

fn histogram_of<T: Column>(
    v: &[T],
    s: &Selection,
    bins: usize,
    range: (f64, f64),
) -> Result<Vec<u64>, JsError> {
    core::histogram(v, &s.0, bins, range, false).map_err(|e| js_err(core_err(e)))
}

fn quantiles_of<T: Column>(v: &[T], s: &Selection, qs: &[f64]) -> Result<Vec<f64>, JsError> {
    core::quantiles(v, &s.0, qs, false).map_err(|e| js_err(core_err(e)))
}

fn set(o: &Object, key: &str, v: f64) -> Result<(), JsError> {
    Reflect::set(o, &key.into(), &v.into())
        .map(|_| ())
        .map_err(|_| JsError::new("Reflect.set failed"))
}

fn counts_array(counts: &[u64]) -> Float64Array {
    let v: Vec<f64> = counts.iter().map(|&c| c as f64).collect();
    let out = Float64Array::new_with_length(v.len() as u32);
    out.copy_from(&v);
    out
}

#[wasm_bindgen]
impl Points {
    /// Summary of one column ('x', 'y', 'values' or 'categories') over the rows of
    /// `selection`: `{count, nanCount, sum, mean, min, max}`, where `count` is the selected
    /// rows with a non-NaN value. Mean, min and max are NaN when there are none. x and y
    /// report absolute coordinates.
    #[wasm_bindgen(
        js_name = columnStats,
        unchecked_return_type = "{count: number, nanCount: number, sum: number, mean: number, min: number, max: number}"
    )]
    pub fn column_stats(&self, column: &str, selection: &Selection) -> Result<Object, JsError> {
        let (col, origin) = self.column(column)?;
        let s = match col {
            Col::F32(v) => stats_of(v, selection)?,
            Col::F64(v) => stats_of(v, selection)?,
            Col::I32(v) => stats_of(v, selection)?,
        };
        let o = Object::new();
        set(&o, "count", s.count as f64)?;
        set(&o, "nanCount", s.nan_count as f64)?;
        set(&o, "sum", s.sum + origin * s.count as f64)?;
        set(&o, "mean", s.mean() + origin)?;
        set(&o, "min", s.min + origin)?;
        set(&o, "max", s.max + origin)?;
        Ok(o)
    }

    /// The quantiles `qs` (each in [0, 1]) of the non-NaN values of one column ('x', 'y',
    /// 'values' or 'categories') over the rows of `selection` (`Selection.full(n)` for every
    /// row): a Float64Array, like `numpy.nanquantile`. NaN where there are no values. x and y
    /// are absolute coordinates.
    pub fn quantiles(
        &self,
        column: &str,
        qs: &[f64],
        selection: &Selection,
    ) -> Result<Float64Array, JsError> {
        let (col, origin) = self.column(column)?;
        let s = selection;
        let mut q = match col {
            Col::F32(v) => quantiles_of(v, s, qs)?,
            Col::F64(v) => quantiles_of(v, s, qs)?,
            Col::I32(v) => quantiles_of(v, s, qs)?,
        };
        q.iter_mut().for_each(|v| *v += origin);
        let out = Float64Array::new_with_length(q.len() as u32);
        out.copy_from(&q);
        Ok(out)
    }

    /// A robust colour span `[lo, hi]` for `shade`: the percentiles `lo` and `hi` (0 to 100)
    /// of one column over the rows of `selection` (`Selection.full(n)` for every row), so the
    /// colormap covers that population without a few outliers washing it out. Use it with mean, min
    /// or max of the same column. `undefined` when there are no values.
    #[wasm_bindgen(js_name = percentileSpan, unchecked_return_type = "[number, number] | undefined")]
    pub fn percentile_span(
        &self,
        column: &str,
        lo: f64,
        hi: f64,
        selection: &Selection,
    ) -> Result<JsValue, JsError> {
        if !((0.0..=100.0).contains(&lo) && (0.0..=100.0).contains(&hi) && lo <= hi) {
            return Err(js_err(
                "percentiles must be between 0 and 100 with lo <= hi".into(),
            ));
        }
        let q = self.quantiles(column, &[lo / 100.0, hi / 100.0], selection)?;
        let (a, b) = (q.get_index(0), q.get_index(1));
        Ok(if a.is_finite() && b.is_finite() {
            js_sys::Array::of2(&a.into(), &b.into()).into()
        } else {
            JsValue::UNDEFINED
        })
    }

    /// The number of selected rows per category, a Float64Array of length `ncat`. Rows with
    /// unwritten (-1) or out-of-range codes are not counted.
    #[wasm_bindgen(js_name = categoryCounts)]
    pub fn category_counts(&self, selection: &Selection) -> Result<Float64Array, JsError> {
        let codes = self
            .codes
            .as_deref()
            .ok_or_else(|| js_err("these points were created without categories".into()))?;
        let counts = core::category_counts(codes, self.ncat, &selection.0, false)
            .map_err(|e| js_err(core_err(e)))?;
        Ok(counts_array(&counts))
    }

    /// Counts of the selected values of one column in `bins` equal-width bins over
    /// `[lo, hi]`, a Float64Array: the last bin includes `hi`, and NaN and values outside the
    /// range are not counted, like `numpy.histogram`. For x and y the range is absolute.
    pub fn histogram(
        &self,
        column: &str,
        selection: &Selection,
        bins: f64,
        lo: f64,
        hi: f64,
    ) -> Result<Float64Array, JsError> {
        let bins = to_usize("bins", bins)?;
        if bins as f64 * 8.0 > DEFAULT_MEMORY_LIMIT {
            return Err(js_err(format!(
                "{bins} bins need more than the {DEFAULT_MEMORY_LIMIT} byte memory limit"
            )));
        }
        let (col, origin) = self.column(column)?;
        let range = (lo - origin, hi - origin);
        let counts = match col {
            Col::F32(v) => histogram_of(v, selection, bins, range)?,
            Col::F64(v) => histogram_of(v, selection, bins, range)?,
            Col::I32(v) => histogram_of(v, selection, bins, range)?,
        };
        Ok(counts_array(&counts))
    }

    /// `aggregate` over the rows of `selection` only: the same arrays as aggregating points
    /// that hold just those rows.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(
        js_name = aggregateSelected,
        unchecked_return_type = "Uint32Array | Float32Array"
    )]
    pub fn aggregate_selected(
        &self,
        selection: &Selection,
        agg: &str,
        #[wasm_bindgen(js_name = xMin)] x_min: f64,
        #[wasm_bindgen(js_name = xMax)] x_max: f64,
        #[wasm_bindgen(js_name = yMin)] y_min: f64,
        #[wasm_bindgen(js_name = yMax)] y_max: f64,
        width: f64,
        height: f64,
        #[wasm_bindgen(js_name = memoryLimit)] memory_limit: Option<f64>,
    ) -> Result<JsValue, JsError> {
        let cells = self.aggregate_cells(
            agg,
            x_min,
            x_max,
            y_min,
            y_max,
            width,
            height,
            memory_limit,
            Some(selection),
        )?;
        Ok(cells_f32(cells))
    }

    /// Counts every row by whether `selection` holds it: a Uint32Array of
    /// `height * width * 2` with `[unselected, selected]` per cell, for drawing a selection
    /// over a dimmed base from one aggregate. Rows are counted whatever their values.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = countSplit, unchecked_return_type = "Uint32Array")]
    pub fn count_split(
        &self,
        selection: &Selection,
        #[wasm_bindgen(js_name = xMin)] x_min: f64,
        #[wasm_bindgen(js_name = xMax)] x_max: f64,
        #[wasm_bindgen(js_name = yMin)] y_min: f64,
        #[wasm_bindgen(js_name = yMax)] y_max: f64,
        width: f64,
        height: f64,
        #[wasm_bindgen(js_name = memoryLimit)] memory_limit: Option<f64>,
    ) -> Result<JsValue, JsError> {
        let cells = self.aggregate_agg(
            crate::Agg::CountSplit,
            [x_min, x_max, y_min, y_max],
            width,
            height,
            memory_limit,
            Some(selection),
        )?;
        Ok(cells_f32(cells))
    }

    /// Like `aggregateSelected`, but float reductions return a Float64Array.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(
        js_name = aggregateSelectedF64,
        unchecked_return_type = "Uint32Array | Float64Array"
    )]
    pub fn aggregate_selected_f64(
        &self,
        selection: &Selection,
        agg: &str,
        #[wasm_bindgen(js_name = xMin)] x_min: f64,
        #[wasm_bindgen(js_name = xMax)] x_max: f64,
        #[wasm_bindgen(js_name = yMin)] y_min: f64,
        #[wasm_bindgen(js_name = yMax)] y_max: f64,
        width: f64,
        height: f64,
        #[wasm_bindgen(js_name = memoryLimit)] memory_limit: Option<f64>,
    ) -> Result<JsValue, JsError> {
        let cells = self.aggregate_cells(
            agg,
            x_min,
            x_max,
            y_min,
            y_max,
            width,
            height,
            memory_limit,
            Some(selection),
        )?;
        Ok(cells_f64(cells))
    }

    /// Like `aggregate`, but writes the cells into `out` instead of returning a new array:
    /// a Uint32Array for counts, a Float32Array or Float64Array for the float reductions, of
    /// exactly the aggregate's length. For callers that reuse their buffers, since touching a
    /// fresh array of a few MB can cost more than the aggregation that fills it.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = aggregateInto)]
    pub fn aggregate_into(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Uint32Array | Float32Array | Float64Array")]
        out: &JsValue,
        agg: &str,
        #[wasm_bindgen(js_name = xMin)] x_min: f64,
        #[wasm_bindgen(js_name = xMax)] x_max: f64,
        #[wasm_bindgen(js_name = yMin)] y_min: f64,
        #[wasm_bindgen(js_name = yMax)] y_max: f64,
        width: f64,
        height: f64,
        #[wasm_bindgen(js_name = memoryLimit)] memory_limit: Option<f64>,
    ) -> Result<(), JsError> {
        let parsed = crate::Agg::parse(agg).map_err(js_err)?;
        let view = [x_min, x_max, y_min, y_max];
        let cells = self.aggregate_agg(parsed, view, width, height, memory_limit, None)?;
        write_cells(out, agg, cells)
    }

    /// `aggregateInto` over the rows of `selection` (`aggregateSelected`), or for agg
    /// `count_split` every row counted by whether it is selected (`countSplit`).
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = aggregateSelectedInto)]
    pub fn aggregate_selected_into(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Uint32Array | Float32Array | Float64Array")]
        out: &JsValue,
        selection: &Selection,
        agg: &str,
        #[wasm_bindgen(js_name = xMin)] x_min: f64,
        #[wasm_bindgen(js_name = xMax)] x_max: f64,
        #[wasm_bindgen(js_name = yMin)] y_min: f64,
        #[wasm_bindgen(js_name = yMax)] y_max: f64,
        width: f64,
        height: f64,
        #[wasm_bindgen(js_name = memoryLimit)] memory_limit: Option<f64>,
    ) -> Result<(), JsError> {
        let parsed = if agg == "count_split" {
            crate::Agg::CountSplit
        } else {
            crate::Agg::parse(agg).map_err(js_err)?
        };
        let view = [x_min, x_max, y_min, y_max];
        let cells =
            self.aggregate_agg(parsed, view, width, height, memory_limit, Some(selection))?;
        write_cells(out, agg, cells)
    }
}

/// Copies `cells` into the typed array `out`, narrowing float64 values for a Float32Array.
fn write_cells(out: &JsValue, agg: &str, cells: crate::Cells) -> Result<(), JsError> {
    let len = match &cells {
        crate::Cells::U32(v) => v.len(),
        crate::Cells::F64(v) => v.len(),
    };
    let out_len = Reflect::get(out, &"length".into())
        .ok()
        .and_then(|l| l.as_f64());
    if out_len != Some(len as f64) {
        return Err(js_err(format!(
            "out must be a typed array of length {len} for this aggregate"
        )));
    }
    match cells {
        crate::Cells::U32(v) => out
            .dyn_ref::<js_sys::Uint32Array>()
            .ok_or_else(|| js_err(format!("agg '{agg}' needs a Uint32Array")))?
            .copy_from(&v),
        crate::Cells::F64(v) => {
            if let Some(a) = out.dyn_ref::<Float64Array>() {
                a.copy_from(&v);
            } else if let Some(a) = out.dyn_ref::<js_sys::Float32Array>() {
                let narrow: Vec<f32> = v.iter().map(|&c| c as f32).collect();
                a.copy_from(&narrow);
            } else {
                return Err(js_err(format!(
                    "agg '{agg}' needs a Float32Array or Float64Array"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::{Agg, Cells, Dtype, Points};
    use datashader_core::selection::Selection;
    use datashader_core::Reduction;

    #[test]
    fn selected_run_matches_subset() {
        let n = 1000;
        let x: Vec<f64> = (0..n).map(|i| 1e6 + (i % 37) as f64 / 37.0).collect();
        let y: Vec<f64> = (0..n).map(|i| (i % 23) as f64 / 23.0).collect();
        let v: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let sel = Selection::from_indices(n, &[1, 5, 64, 65, 500, 999]).unwrap();
        let rows: Vec<usize> = sel.iter().map(|i| i as usize).collect();
        let pick = |a: &[f64]| rows.iter().map(|&i| a[i]).collect::<Vec<_>>();
        for dtype in [Dtype::F32, Dtype::F64] {
            let mut all = Points::try_new(n, dtype, true, 0).unwrap();
            let mut sub = Points::try_new(rows.len(), dtype, true, 0).unwrap();
            for p in [&mut all, &mut sub] {
                p.origin_x = 1e6;
            }
            all.write_coords(0, &x, 0).unwrap();
            all.write_coords(1, &y, 0).unwrap();
            all.write_values(&v, 0).unwrap();
            sub.write_coords(0, &pick(&x), 0).unwrap();
            sub.write_coords(1, &pick(&y), 0).unwrap();
            sub.write_values(&pick(&v), 0).unwrap();
            for r in Reduction::ALL {
                let (xr, yr) = ((1e6, 1e6 + 1.0), (0.0, 1.0));
                let got = all
                    .run_selected(Agg::Reduce(r), Some(&sel), xr, yr, 8, 6, 1e9)
                    .unwrap();
                let want = sub.run(Agg::Reduce(r), xr, yr, 8, 6, 1e9).unwrap();
                let bits = |c: &Cells| match c {
                    Cells::U32(v) => v.iter().map(|&x| x as u64).collect::<Vec<_>>(),
                    Cells::F64(v) => v.iter().map(|x| x.to_bits()).collect(),
                };
                assert_eq!(bits(&got), bits(&want), "{dtype:?} {r}");
                if let Cells::U32(c) = got {
                    assert_eq!(c.iter().sum::<u32>(), 6);
                }
            }
            let (xr, yr) = ((1e6, 1e6 + 1.0), (0.0, 1.0));
            let split = all.run_selected(Agg::CountSplit, Some(&sel), xr, yr, 8, 6, 1e9);
            let Cells::U32(split) = split.unwrap() else {
                panic!("count_split gives counts")
            };
            let count = |s: &Selection| match all.run_selected(
                Agg::Reduce(Reduction::Count),
                Some(s),
                xr,
                yr,
                8,
                6,
                1e9,
            ) {
                Ok(Cells::U32(c)) => c,
                _ => panic!("count gives counts"),
            };
            let (on, off) = (count(&sel), count(&sel.not()));
            for c in 0..48 {
                assert_eq!(
                    [split[2 * c], split[2 * c + 1]],
                    [off[c], on[c]],
                    "{dtype:?}"
                );
            }
            assert!(all.run(Agg::CountSplit, xr, yr, 8, 6, 1e9).is_err());
        }
    }
}
