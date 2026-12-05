//! [`RowOrder`]: datashader-core's Morton row permutation for JavaScript.

use datashader_core::index::RowOrder as CoreOrder;
use js_sys::{Float32Array, Float64Array, Int32Array, Uint32Array, Uint8Array};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

use crate::selection::Selection;
use crate::{core_err, js_err, Points};

/// A row permutation that sorts points by Morton-ordered grid cell, so spatial selections
/// over the reordered rows are a few long runs and `Selection.encode()` stays small. Sorted
/// row `i` is original row `order[i]`; points with a NaN or infinite coordinate go last.
/// Reorder each column with `apply` before uploading it, and translate selections with
/// `toOriginal` and `toSorted`. Call `free()` to release the memory.
#[wasm_bindgen]
pub struct RowOrder(CoreOrder);

macro_rules! gather {
    ($order:expr, $values:expr, $($arr:ty),*) => {$(
        if let Some(a) = $values.dyn_ref::<$arr>() {
            let out = $order.apply(&a.to_vec()).map_err(|e| js_err(core_err(e)))?;
            return Ok(<$arr>::from(&out[..]).into());
        }
    )*};
}

#[wasm_bindgen]
impl RowOrder {
    /// Wraps a permutation: sorted row `i` is original row `order[i]`. Throws unless every
    /// row appears exactly once.
    #[wasm_bindgen(js_name = fromOrder)]
    pub fn from_order(
        #[wasm_bindgen(unchecked_param_type = "ArrayLike<number>")] order: Vec<u32>,
    ) -> Result<RowOrder, JsError> {
        CoreOrder::from_order(order)
            .map(Self)
            .map_err(|e| js_err(core_err(e)))
    }

    #[wasm_bindgen(getter)]
    pub fn length(&self) -> f64 {
        self.0.len() as f64
    }

    /// The permutation, a copy.
    pub fn order(&self) -> Uint32Array {
        Uint32Array::from(self.0.order())
    }

    /// The inverse permutation: original row `j` is sorted row `inverse()[j]`.
    pub fn inverse(&self) -> Uint32Array {
        Uint32Array::from(&self.0.inverse()[..])
    }

    /// A column in sorted order, as a new typed array of the same type.
    #[wasm_bindgen(
        unchecked_return_type = "Float32Array | Float64Array | Int32Array | Uint32Array | Uint8Array"
    )]
    pub fn apply(
        &self,
        #[wasm_bindgen(
            unchecked_param_type = "Float32Array | Float64Array | Int32Array | Uint32Array | Uint8Array"
        )]
        values: JsValue,
    ) -> Result<JsValue, JsError> {
        gather!(
            self.0,
            values,
            Float32Array,
            Float64Array,
            Int32Array,
            Uint32Array,
            Uint8Array
        );
        Err(js_err(
            "values must be a Float32Array, Float64Array, Int32Array, Uint32Array or Uint8Array"
                .to_owned(),
        ))
    }

    /// A selection over sorted rows as the same rows in original numbering.
    #[wasm_bindgen(js_name = toOriginal)]
    pub fn to_original(&self, selection: &Selection) -> Result<Selection, JsError> {
        self.0
            .to_original(&selection.0)
            .map(Selection)
            .map_err(|e| js_err(core_err(e)))
    }

    /// A selection over original rows as the same rows in sorted numbering.
    #[wasm_bindgen(js_name = toSorted)]
    pub fn to_sorted(&self, selection: &Selection) -> Result<Selection, JsError> {
        self.0
            .to_sorted(&selection.0)
            .map(Selection)
            .map_err(|e| js_err(core_err(e)))
    }
}

#[wasm_bindgen]
impl Points {
    /// The Morton order of these points' spatial index (built on demand, see `buildIndex`).
    #[wasm_bindgen(js_name = rowOrder)]
    pub fn row_order(&mut self) -> Result<RowOrder, JsError> {
        let index = self.ensure_index().map_err(js_err)?;
        Ok(RowOrder(CoreOrder::from_index(index)))
    }
}
