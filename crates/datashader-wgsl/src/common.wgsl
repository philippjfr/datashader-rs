// Shared helpers concatenated into modules that use them (see crates/datashader-wgsl/src/lib.rs).

// Order-preserving float -> u32 key: unsigned comparison of keys matches float comparison.
fn f2key(f: f32) -> u32 {
  let b = bitcast<u32>(f);
  return select(b ^ 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

fn key2f(k: u32) -> f32 {
  return bitcast<f32>(select(~k, k ^ 0x80000000u, (k & 0x80000000u) != 0u));
}

// `v != v` is not a reliable NaN test: compilers may assume floats are never NaN and fold it
// away (NVIDIA's Vulkan driver does), so test the bits.
fn is_nan(v: f32) -> bool {
  return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u;
}
