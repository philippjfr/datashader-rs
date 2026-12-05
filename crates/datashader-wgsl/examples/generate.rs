//! Writes js/datashader-js/src/wgsl.js from the shaders in this crate.
//!
//! cargo run -p datashader-wgsl --example generate

fn main() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../js/datashader-js/src/wgsl.js"
    );
    std::fs::write(path, datashader_wgsl::js_module()).expect("write wgsl.js");
    println!("wrote {path}");
}
