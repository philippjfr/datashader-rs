//! [`Selection`]: the datashader-core row bitmask for JavaScript, and predicate selections
//! over the columns of [`Points`].

use datashader_core::selection::{self as core, Predicate};
use js_sys::{BigUint64Array, Uint32Array, Uint8Array};
use wasm_bindgen::prelude::*;

use crate::{core_err, js_err, to_usize, Coords, Points};

/// A set of rows `0..length` as a bitmask in WASM memory: bit `i % 64` of 64-bit word
/// `i / 64` is row `i`. Binary operations need selections of the same length. Call `free()`
/// to release the memory.
#[wasm_bindgen]
#[derive(Clone)]
pub struct Selection(pub(crate) core::Selection);

impl Selection {
    fn same_length(&self, other: &Selection) -> Result<(), JsError> {
        if self.0.len() != other.0.len() {
            return Err(js_err(format!(
                "selections of {} and {} rows cannot be combined",
                self.0.len(),
                other.0.len()
            )));
        }
        Ok(())
    }

    fn row(&self, i: f64) -> Result<usize, JsError> {
        let i = to_usize("row", i)?;
        if i >= self.0.len() {
            return Err(js_err(format!(
                "row {i} is out of range for {} rows",
                self.0.len()
            )));
        }
        Ok(i)
    }
}

#[wasm_bindgen]
impl Selection {
    /// No rows selected out of `length`.
    #[wasm_bindgen(constructor)]
    pub fn new(length: f64) -> Result<Selection, JsError> {
        let len = to_usize("length", length)?;
        Ok(Self(core::Selection::new(len)))
    }

    /// All `length` rows selected.
    pub fn full(length: f64) -> Result<Selection, JsError> {
        let len = to_usize("length", length)?;
        Ok(Self(core::Selection::full(len)))
    }

    /// The rows in `indices`, in any order.
    #[wasm_bindgen(js_name = fromIndices)]
    pub fn from_indices(
        length: f64,
        #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] indices: &[u32],
    ) -> Result<Selection, JsError> {
        let len = to_usize("length", length)?;
        core::Selection::from_indices(len, indices)
            .map(Self)
            .map_err(|e| js_err(core_err(e)))
    }

    /// A selection from its words as 32-bit halves (`words()` of another selection, or a
    /// GPU readback): `2 * ceil(length / 64)` of them, low half first.
    #[wasm_bindgen(js_name = fromWords)]
    pub fn from_words(length: f64, words: &[u32]) -> Result<Selection, JsError> {
        let len = to_usize("length", length)?;
        let n = len.div_ceil(64);
        if words.len() != 2 * n {
            return Err(js_err(format!(
                "{} rows need {} 32-bit words, got {}",
                len,
                2 * n,
                words.len()
            )));
        }
        let words = words
            .chunks_exact(2)
            .map(|p| p[0] as u64 | (p[1] as u64) << 32)
            .collect();
        core::Selection::from_words(len, words)
            .map(Self)
            .map_err(|e| js_err(core_err(e)))
    }

    /// Reads the bytes of `encode()`, from this or any other implementation. Throws, before
    /// allocating, if they describe more than `maxLength` rows: pass the row count of the
    /// data the selection applies to, since a few bytes can describe billions of rows.
    pub fn decode(
        bytes: &[u8],
        #[wasm_bindgen(js_name = maxLength)] max_length: f64,
    ) -> Result<Selection, JsError> {
        let max_len = to_usize("maxLength", max_length)?;
        core::Selection::decode(bytes, max_len)
            .map(Self)
            .map_err(|e| js_err(core_err(e)))
    }

    /// The compressed wire format (`docs/selection-format.md`), byte for byte the same as
    /// datashader-core and datashader-rs produce.
    pub fn encode(&self) -> Uint8Array {
        Uint8Array::from(&self.0.encode()[..])
    }

    #[wasm_bindgen(getter)]
    pub fn length(&self) -> f64 {
        self.0.len() as f64
    }

    /// The number of selected rows.
    pub fn count(&self) -> f64 {
        self.0.count() as f64
    }

    pub fn any(&self) -> bool {
        self.0.any()
    }

    pub fn none(&self) -> bool {
        self.0.none()
    }

    pub fn get(&self, row: f64) -> Result<bool, JsError> {
        Ok(self.0.get(self.row(row)?))
    }

    /// Selects (default) or deselects one row.
    pub fn set(&mut self, row: f64, selected: Option<bool>) -> Result<(), JsError> {
        let i = self.row(row)?;
        self.0.set(i, selected.unwrap_or(true));
        Ok(())
    }

    /// Selects (default) or deselects the rows `start <= i < end`.
    #[wasm_bindgen(js_name = setRange)]
    pub fn set_range(
        &mut self,
        start: f64,
        end: f64,
        selected: Option<bool>,
    ) -> Result<(), JsError> {
        let (start, end) = (to_usize("start", start)?, to_usize("end", end)?);
        if end > self.0.len() {
            return Err(js_err(format!(
                "range end {end} is out of range for {} rows",
                self.0.len()
            )));
        }
        self.0.set_range(start..end, selected.unwrap_or(true));
        Ok(())
    }

    /// Keeps only the rows also in `other` (in place).
    pub fn and(&mut self, other: &Selection) -> Result<(), JsError> {
        self.same_length(other)?;
        self.0.and_assign(&other.0);
        Ok(())
    }

    /// Adds the rows of `other` (in place).
    pub fn or(&mut self, other: &Selection) -> Result<(), JsError> {
        self.same_length(other)?;
        self.0.or_assign(&other.0);
        Ok(())
    }

    /// Toggles the rows of `other` (in place).
    pub fn xor(&mut self, other: &Selection) -> Result<(), JsError> {
        self.same_length(other)?;
        self.0.xor_assign(&other.0);
        Ok(())
    }

    /// Removes the rows of `other` (in place).
    #[wasm_bindgen(js_name = andNot)]
    pub fn and_not(&mut self, other: &Selection) -> Result<(), JsError> {
        self.same_length(other)?;
        self.0.andnot_assign(&other.0);
        Ok(())
    }

    /// Selects exactly the rows that were not selected (in place).
    pub fn invert(&mut self) {
        self.0.invert();
    }

    /// An independent copy.
    #[wasm_bindgen(js_name = clone)]
    pub fn clone_js(&self) -> Selection {
        self.clone()
    }

    pub fn equals(&self, other: &Selection) -> bool {
        self.0 == other.0
    }

    /// The selected rows, ascending, as a JavaScript copy.
    #[wasm_bindgen(js_name = toIndices)]
    pub fn to_indices(&self) -> Uint32Array {
        Uint32Array::from(&self.0.to_indices()[..])
    }

    /// A live view of the words as 32-bit halves, low half first (what a WebGPU storage
    /// buffer of `array<u32>` holds). Writes go straight into WASM memory; bits past `length`
    /// should stay zero, though every method ignores them. The view is detached when WASM memory grows, so take it right before
    /// use and do not keep it.
    pub fn words(&mut self) -> Uint32Array {
        let w = self.0.words_mut();
        // SAFETY: the view aliases the words, which live as long as `self` and are never
        // resized; wasm32 is little-endian, so each u64 is its low u32 then its high u32.
        unsafe { Uint32Array::view_mut_raw(w.as_mut_ptr().cast(), 2 * w.len()) }
    }

    /// A live view of the 64-bit words; see `words()`.
    pub fn words64(&mut self) -> BigUint64Array {
        let w = self.0.words_mut();
        // SAFETY: see `words`.
        unsafe { BigUint64Array::view_mut_raw(w.as_mut_ptr(), w.len()) }
    }
}

fn select_column<T: core::Column>(v: &[T], p: &Predicate) -> Selection {
    Selection(core::select(v, p, false))
}

#[wasm_bindgen]
impl Points {
    /// The rows where a test on one column holds: `column` is 'x', 'y', 'values' or
    /// 'categories', `op` one of gt, ge, lt, le, between (inclusive), isnan, notnan or in, and
    /// `args` its numbers (one threshold, `[lo, hi]`, none, or the category codes). x and y
    /// compare their absolute values. NaN fails every test but isnan; unwritten categories
    /// are -1.
    pub fn select(
        &self,
        column: &str,
        op: &str,
        #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] args: Option<Vec<f64>>,
    ) -> Result<Selection, JsError> {
        let args = args.unwrap_or_default();
        let p = Predicate::from_op(op, &args).map_err(|e| js_err(core_err(e)))?;
        if matches!(column, "x" | "y") && matches!(p, Predicate::In(_)) {
            return Err(js_err(
                "predicate 'in' applies to 'categories' or 'values'".into(),
            ));
        }
        let origin = match column {
            "x" => self.origin_x,
            "y" => self.origin_y,
            _ => 0.0,
        };
        // Coordinates are stored as offsets from the origin, so shift the thresholds rather
        // than every value. For float32 offsets the shifted threshold is compared in f64
        // against the exact stored values, which is as exact as the storage allows.
        let o = origin;
        let p = match p {
            p if o == 0.0 => p,
            Predicate::Gt(t) => Predicate::Gt(t - o),
            Predicate::Ge(t) => Predicate::Ge(t - o),
            Predicate::Lt(t) => Predicate::Lt(t - o),
            Predicate::Le(t) => Predicate::Le(t - o),
            Predicate::Between(a, b) => Predicate::Between(a - o, b - o),
            p => p,
        };
        let missing = |what: &str| js_err(format!("these points were created without {what}"));
        Ok(match (column, &self.coords) {
            ("x", Coords::F32(c)) => select_column(&c.x, &p),
            ("x", Coords::F64(c)) => select_column(&c.x, &p),
            ("y", Coords::F32(c)) => select_column(&c.y, &p),
            ("y", Coords::F64(c)) => select_column(&c.y, &p),
            ("values", Coords::F32(c)) => {
                select_column(c.values.as_deref().ok_or_else(|| missing("values"))?, &p)
            }
            ("values", Coords::F64(c)) => {
                select_column(c.values.as_deref().ok_or_else(|| missing("values"))?, &p)
            }
            ("categories", _) => select_column(
                self.codes.as_deref().ok_or_else(|| missing("categories"))?,
                &p,
            ),
            _ => {
                return Err(js_err(format!(
                    "unknown column {column:?}, expected x, y, values or categories"
                )))
            }
        })
    }

    /// Live labeling: sets the category code of every row of `selection` to `label` in place
    /// (datashader-core's `assign_label`) and returns how many codes changed. The next
    /// count_cat shows the new labels; a negative label leaves the rows out of it, so -1 works
    /// as "unlabeled". The selection must cover the allocated rows.
    #[wasm_bindgen(js_name = assignLabel)]
    pub fn assign_label(&mut self, selection: &Selection, label: i32) -> Result<f64, JsError> {
        self.order.take();
        let codes = self
            .codes
            .as_deref_mut()
            .ok_or_else(|| js_err("these points were created without categories".into()))?;
        core::assign_label(codes, &selection.0, label)
            .map(|n| n as f64)
            .map_err(|e| js_err(core_err(e)))
    }
}
