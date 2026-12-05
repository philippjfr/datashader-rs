// Point aggregation kernels, ported from the WebGPU backend in js/datashader-js/src/datashader.js.
// One thread per point of a chunk; every entry point shares the bind group layout in lib.rs.

// Layout must match `Params` in lib.rs.
struct Params {
  n: u32,       // points in this chunk
  offset: u32,  // first point of the chunk in the point buffers
  width: u32,
  height: u32,
  xlo: f32, xhi: f32, xscale: f32, ncat: u32,
  ylo: f32, yhi: f32, yscale: f32, vscale: f32,
  has_values: u32, _p0: u32, _p1: u32, _p2: u32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> xs: array<f32>;
@group(0) @binding(2) var<storage, read> ys: array<f32>;
// A single NaN when the points have no values.
@group(0) @binding(3) var<storage, read> vs: array<f32>;
// Category codes as u32; negative i32 codes become large values and are skipped.
@group(0) @binding(4) var<storage, read> codes: array<u32>;
@group(0) @binding(5) var<storage, read_write> out: array<atomic<u32>>;

const WORKGROUP: u32 = 256u;
const SKIP: u32 = 0xFFFFFFFFu;
// Retry bound for the float32 compare-and-swap add; an update that loses this many races is
// dropped and counted in the last slot of `out`.
const MAX_CAS_RETRIES: u32 = 64u;

// Order-preserving float -> u32 key: unsigned comparison of keys matches float comparison.
fn f2key(f: f32) -> u32 {
  let b = bitcast<u32>(f);
  return select(b ^ 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

// Index of point i of this chunk in the point buffers, or SKIP past the end.
fn point(gid: vec3<u32>) -> u32 {
  let i = gid.x;
  let g = P.offset + i;
  if (i >= P.n || g >= arrayLength(&xs) || g >= arrayLength(&ys)) { return SKIP; }
  return g;
}

// Row-major cell of point g, or SKIP when it is NaN or outside the ranges. Mirrors
// Point._build_extend on coordinates shifted by the f64 origin: inclusive bounds, max() sends
// the tiny negatives from rounding to 0, min() folds the upper bound into the last bin.
fn cell(g: u32) -> u32 {
  let x = xs[g];
  let y = ys[g];
  // NaN fails every comparison in principle, but a compiler that assumes no NaN may fold
  // that (see is_nan), so test the bits too.
  if (is_nan(x) || is_nan(y)) { return SKIP; }
  if (!(P.xlo <= x && x <= P.xhi && P.ylo <= y && y <= P.yhi)) { return SKIP; }
  let fx = floor((x - P.xlo) * P.xscale);
  let fy = floor((y - P.ylo) * P.yscale);
  let xi = min(u32(max(fx, 0.0)), P.width - 1u);
  let yi = min(u32(max(fy, 0.0)), P.height - 1u);
  return yi * P.width + xi;
}

// `v != v` is not a reliable NaN test: drivers may fold it to false (NVIDIA's Vulkan driver
// does), so test the bits.
fn is_nan(v: f32) -> bool {
  return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u;
}

fn is_inf(v: f32) -> bool {
  return (bitcast<u32>(v) & 0x7fffffffu) == 0x7f800000u;
}

// Whether point g has a value that is not NaN. Callers read vs[g] only after this, which
// also bounds-checks g. (A NaN constant would be simpler, but Chrome's WGSL compiler rejects
// NaN in constant expressions.)
fn has_value(g: u32) -> bool {
  return g < arrayLength(&vs) && !is_nan(vs[g]);
}

@compute @workgroup_size(WORKGROUP)
fn count(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = point(gid);
  if (g == SKIP) { return; }
  let c = cell(g);
  if (c == SKIP || c >= arrayLength(&out)) { return; }
  if (P.has_values != 0u && !has_value(g)) { return; }
  atomicAdd(&out[c], 1u);
}

// Cell-major [cell][cat] so one pixel's categories are contiguous, as in datashader-core.
@compute @workgroup_size(WORKGROUP)
fn count_cat(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = point(gid);
  if (g == SKIP || g >= arrayLength(&codes)) { return; }
  let c = cell(g);
  if (c == SKIP) { return; }
  let k = codes[g];
  if (k >= P.ncat) { return; }
  let j = c * P.ncat + k;
  if (j >= arrayLength(&out)) { return; }
  atomicAdd(&out[j], 1u);
}

// Empty cells stay 0: max stores the key, min stores the inverted key so that atomicMax
// works for both and a zeroed buffer means "no value".
@compute @workgroup_size(WORKGROUP)
fn max_key(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = point(gid);
  if (g == SKIP) { return; }
  let c = cell(g);
  if (c == SKIP || c >= arrayLength(&out)) { return; }
  if (!has_value(g)) { return; }
  let v = vs[g];
  atomicMax(&out[c], f2key(v));
}

@compute @workgroup_size(WORKGROUP)
fn min_key(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = point(gid);
  if (g == SKIP) { return; }
  let c = cell(g);
  if (c == SKIP || c >= arrayLength(&out)) { return; }
  if (!has_value(g)) { return; }
  let v = vs[g];
  atomicMax(&out[c], ~f2key(v));
}

// Sum as a float32 compare-and-swap loop, as in datashader.js. Cell c holds [sum bits, count];
// the last slot counts updates dropped after MAX_CAS_RETRIES lost races.
@compute @workgroup_size(WORKGROUP)
fn sum_cas(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = point(gid);
  if (g == SKIP) { return; }
  let c = cell(g);
  let last = arrayLength(&out) - 1u;
  if (c == SKIP || 2u * c + 1u >= last) { return; }
  if (!has_value(g)) { return; }
  let v = vs[g];
  var old = atomicLoad(&out[2u * c]);
  var done = false;
  for (var k = 0u; k < MAX_CAS_RETRIES; k = k + 1u) {
    let r = atomicCompareExchangeWeak(&out[2u * c], old, bitcast<u32>(bitcast<f32>(old) + v));
    if (r.exchanged) { done = true; break; }
    old = r.old_value;
  }
  if (done) {
    atomicAdd(&out[2u * c + 1u], 1u);
  } else {
    atomicAdd(&out[last], 1u);
  }
}

// Sum in 64-bit fixed point from two u32 atomics, so it is exact and independent of order.
// The host picks vscale, a power of two with |v| * vscale < 2^31 for every value, so the
// product is exact in f32 and rounds to an i32. Cell c holds [lo, hi, count, flags]: the low
// word is added first and its carry goes into the high word with the sign extension. Additions
// mod 2^64 commute, so the final words are the exact two's complement sum once all threads
// finish. Infinite values set flag bit 0 (+inf) or 1 (-inf) instead; the host resolves them to
// +inf, -inf, or NaN when both appear, like numpy's nansum.
@compute @workgroup_size(WORKGROUP)
fn sum_fixed(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = point(gid);
  if (g == SKIP) { return; }
  let c = cell(g);
  if (c == SKIP || 4u * c + 3u >= arrayLength(&out)) { return; }
  if (!has_value(g)) { return; }
  let v = vs[g];
  atomicAdd(&out[4u * c + 2u], 1u);
  if (is_inf(v)) {
    atomicOr(&out[4u * c + 3u], select(2u, 1u, v > 0.0));
    return;
  }
  let q = i32(round(v * P.vscale));
  let lo = bitcast<u32>(q);
  let old = atomicAdd(&out[4u * c], lo);
  let carry = select(0u, 1u, old + lo < old);
  let hi = select(0u, 0xFFFFFFFFu, q < 0) + carry;
  if (hi != 0u) {
    atomicAdd(&out[4u * c + 1u], hi);
  }
}
