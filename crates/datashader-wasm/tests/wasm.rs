//! Runs in Node with `wasm-pack test --node crates/datashader-wasm`.
#![cfg(target_arch = "wasm32")]

use wasm_bindgen_test::wasm_bindgen_test;

#[wasm_bindgen_test]
fn decompress_zstd_works_and_validates() {
    // Valid empty zstd frame (0 decoded bytes).
    let empty_frame = [0x28u8, 0xb5, 0x2f, 0xfd, 0x20, 0x00, 0x01, 0x00, 0x00];
    let out = datashader_wasm::decompress_zstd(&empty_frame, 0.0).unwrap();
    assert_eq!(out.length(), 0);
    assert!(datashader_wasm::decompress_zstd(&empty_frame, 4.0).is_err());
    assert!(datashader_wasm::decompress_zstd(&[1, 2, 3, 4], 4.0).is_err());
}
