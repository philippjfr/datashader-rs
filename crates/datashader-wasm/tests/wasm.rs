//! Runs in Node with `wasm-pack test --node crates/datashader-wasm`.
#![cfg(target_arch = "wasm32")]

use datashader_wasm::Points;
use js_sys::{Float32Array, Uint32Array};
use wasm_bindgen::JsCast;
use wasm_bindgen_test::wasm_bindgen_test;

fn points() -> Points {
    let mut p = Points::new(3.0, None, Some(true), Some(2.0)).unwrap();
    p.set_x(&[0.1, 0.9, 0.9], None).unwrap();
    p.set_y(&[0.1, 0.9, 0.9], None).unwrap();
    p.set_values(&[1.0, 2.0, 4.0], None).unwrap();
    p.set_categories(&[0, 1, 1], None).unwrap();
    p
}

#[wasm_bindgen_test]
fn returns_typed_arrays() {
    let p = points();
    let count = p
        .aggregate("count", 0.0, 1.0, 0.0, 1.0, 2.0, 2.0, None)
        .unwrap();
    let count: Uint32Array = count.dyn_into().unwrap();
    assert_eq!(count.to_vec(), [1, 0, 0, 2]);
    let mean = p
        .aggregate("mean", 0.0, 1.0, 0.0, 1.0, 2.0, 2.0, None)
        .unwrap();
    let mean: Float32Array = mean.dyn_into().unwrap();
    assert_eq!(mean.get_index(3), 3.0);
    assert!(mean.get_index(1).is_nan());
    let cat = p
        .aggregate("count_cat", 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, None)
        .unwrap();
    assert_eq!(cat.dyn_into::<Uint32Array>().unwrap().to_vec(), [1, 2]);
}

#[wasm_bindgen_test]
fn views_alias_wasm_memory() {
    let mut p = points();
    let x: Float32Array = p.x().dyn_into().unwrap();
    x.set_index(0, 5.0);
    let count = p
        .aggregate("count", 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, None)
        .unwrap();
    assert_eq!(count.dyn_into::<Uint32Array>().unwrap().to_vec(), [2]);
}

#[wasm_bindgen_test]
fn errors_are_js_errors() {
    let p = points();
    assert!(p
        .aggregate("median", 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, None)
        .is_err());
    assert!(p
        .aggregate("count", 0.0, 1.0, 0.0, 1.0, 1e4, 1e4, Some(1e6))
        .is_err());
}
