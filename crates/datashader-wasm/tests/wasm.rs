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

#[wasm_bindgen_test]
fn decompress_zstd_works_and_validates() {
    // Valid empty zstd frame (0 decoded bytes).
    let empty_frame = [0x28u8, 0xb5, 0x2f, 0xfd, 0x20, 0x00, 0x01, 0x00, 0x00];
    let out = datashader_wasm::decompress_zstd(&empty_frame, 0.0).unwrap();
    assert_eq!(out.length(), 0);
    assert!(datashader_wasm::decompress_zstd(&empty_frame, 4.0).is_err());
    assert!(datashader_wasm::decompress_zstd(&[1, 2, 3, 4], 4.0).is_err());
}
