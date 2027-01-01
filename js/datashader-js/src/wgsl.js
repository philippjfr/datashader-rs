// Generated from crates/datashader-wgsl/src/*.wgsl by
// `cargo run -p datashader-wgsl --bin gen_wgsl`. Do not edit.

export const AGGREGATE_WGSL = `// Point aggregation kernels, shared by the browser host (datashader-js) and the native wgpu host
// (datashader-wgpu). One thread per point of a chunk; every entry point uses the same bind group.
//
// Coordinates are f32 offsets from an f64 origin (hi), optionally with the f32 residual of that
// rounding (lo) for views narrower than the f32 spacing of the hi part. With QUANT they are u16
// codes instead (datashader_core::quant), and with ROWS a subset of the rows at full precision.
// Bounds-checked indices and no loops, so a dispatch is O(points) whatever the data.

// Layout (80 bytes) must match the hosts: \`Params\` in datashader-wgpu, \`aggregateGpu\` in datashader.js.
struct Params {
  n: u32,       // points in this chunk
  offset: u32,  // first point of the chunk in the point buffers
  width: u32,
  height: u32,
  // View bounds relative to the origin, split into an f32 and the f32 of the remainder, so
  // xlo + xlo_lo is the f64 bound to about 48 bits. The lo parts are read only with PRECISE.
  xlo: f32, xhi: f32, xscale: f32, ncat: u32,
  // vexp: fixed-point exponent of sum, see sum_fixed(); cell_cat: the cell it counts.
  ylo: f32, yhi: f32, yscale: f32, vexp: i32,
  xlo_lo: f32, xhi_lo: f32, ylo_lo: f32, yhi_lo: f32,
  // QUANT only: word of \`aux\` where the refined-tile bitmask starts (the point count), and
  // the f32 bits of the quantization step on each axis.
  flags: u32, tiles: u32, qstep_x: u32, qstep_y: u32,
};

// count counts non-NaN values instead of points, like ds.count('col').
const HAS_VALUES: u32 = 1u;
// Read the coordinate residuals in \`lo\`.
const PRECISE: u32 = 2u;
// Aggregate only the rows whose bit in \`mask\` is set (with MASK_INVERT, only those whose bit is
// clear), so a selection is drawn or aggregated without touching the point buffers.
const MASK: u32 = 4u;
const MASK_INVERT: u32 = 8u;
// count_cat with the mask bit as the category instead of \`codes\`: [cell][unselected, selected].
// The host sets ncat = 2; MASK and MASK_INVERT still filter.
const MASK_CATEGORY: u32 = 16u;
// Coordinates are \`aux[g] = qx | qy << 16\`, dequantized as f32(q) * step; points in a tile whose
// bit is set in the bitmask at aux[P.tiles..] are skipped (a ROWS pass bins them instead).
const QUANT: u32 = 32u;
// Point i of xs, ys and lo is row aux[i] of vs, codes and mask: refined rows at full precision.
const ROWS: u32 = 64u;
// Thread i takes point codes[P.offset + i] instead of point P.offset + i: the summary kernels
// bind the rows ordered by category (datashader_core::category_passes) in place of the codes.
const ORDER: u32 = 128u;
// Never set by the hosts: \`P.flags & ZERO\` is 0 at run time but unknown to the compiler, see
// opaque().
const ZERO: u32 = 0x80000000u;

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> xs: array<f32>;
@group(0) @binding(2) var<storage, read> ys: array<f32>;
// A placeholder when the points have no values. color_sum reads the colour key here instead:
// r, g, b of category k (0 to 255) at 3k, 3k + 1 and 3k + 2.
@group(0) @binding(3) var<storage, read> vs: array<f32>;
// Category codes as u32; negative codes wrap to large values and are skipped by \`k >= ncat\`.
@group(0) @binding(4) var<storage, read> codes: array<u32>;
// count, count_cat: one counter per cell (count_cat cell-major, [cell][cat]).
// color_sum: four planes of width * height counters, the totals then the r, g and b sums.
// cell_cat: ncat counters, the categories of the one cell P.vexp.
// min, max: one order-preserving key per cell, 0 = empty (see min_key()).
// sum: SUM_STRIDE words per cell, see sum_fixed().
@group(0) @binding(5) var<storage, read_write> out: array<atomic<u32>>;
// (x, y) residuals: the f32 of (coordinate - origin - hi) per point; a placeholder unless PRECISE.
@group(0) @binding(6) var<storage, read> lo: array<vec2<f32>>;
// Row bitmask: bit (g & 31) of word g / 32 is row g, the bytes of datashader-core's Selection.
// Rows past its end read as unselected. A placeholder unless MASK or MASK_CATEGORY.
@group(0) @binding(7) var<storage, read> mask: array<u32>;
// QUANT: packed codes then the tile bitmask; ROWS: row of each point. A placeholder otherwise.
@group(0) @binding(8) var<storage, read> aux: array<u32>;

// Index of this thread's point in the coordinate buffers (xs, ys, lo, or aux with QUANT);
// point() returns the row, which indexes vs, codes and mask.
var<private> pc: u32;

const WORKGROUP: u32 = 256u;
const SKIP: u32 = 0xFFFFFFFFu;
const SUM_STRIDE: u32 = 5u;
const MISSING: u32 = 0xFFFFu;
const TILE_SHIFT: u32 = 8u;

fn is_inf(v: f32) -> bool {
  return (bitcast<u32>(v) & 0x7fffffffu) == 0x7f800000u;
}

// Row of this thread's point, or SKIP; sets pc. Hosts may dispatch in 2D to stay under the
// per-dimension workgroup limit.
fn point(gid: vec3<u32>, nw: vec3<u32>) -> u32 {
  let i = gid.y * nw.x * WORKGROUP + gid.x;
  var c = P.offset + i;
  if (i >= P.n) { return SKIP; }
  if ((P.flags & ORDER) != 0u) {
    if (c >= arrayLength(&codes)) { return SKIP; }
    c = codes[c];
  }
  var g = c;
  if ((P.flags & QUANT) != 0u) {
    if (c >= P.tiles || c >= arrayLength(&aux)) { return SKIP; }
  } else {
    if (c >= arrayLength(&xs) || c >= arrayLength(&ys)) { return SKIP; }
    if ((P.flags & ROWS) != 0u) {
      if (c >= arrayLength(&aux)) { return SKIP; }
      g = aux[c];
    }
  }
  if ((P.flags & MASK) != 0u && selected(g) == ((P.flags & MASK_INVERT) != 0u)) { return SKIP; }
  pc = c;
  return g;
}

fn selected(g: u32) -> bool {
  let w = g >> 5u;
  return w < arrayLength(&mask) && ((mask[w] >> (g & 31u)) & 1u) != 0u;
}

// Whether tile t is refined; tiles past the bitmask are not.
fn refined(t: u32) -> bool {
  let w = P.tiles + (t >> 5u);
  return w < arrayLength(&aux) && ((aux[w] >> (t & 31u)) & 1u) != 0u;
}

// \`v\`, hidden from the optimizer. Metal compiles with fast math, which may rewrite
// (x - lo) + (r - lo_lo) as (x + r) - (lo + lo_lo) and so drop the residuals: points up to an
// f32 ulp of the offsets outside a bound then land in the edge pixel. XOR with a flag bit the
// compiler cannot know is clear keeps each difference as computed (as select.wgsl does).
fn opaque(v: f32) -> f32 {
  return bitcast<f32>(bitcast<u32>(v) ^ (P.flags & ZERO));
}

// Row-major cell of point g, or SKIP when it is NaN or outside the view. Follows datashader's
// Point._build_extend: inclusive bounds, floor((v - lo) * scale), the upper bound folded into
// the last bin. The distance to each bound is (hi - bound) + (lo residual - bound residual):
// near the view hi and the bound are within a factor of two, so their difference is exact,
// and the residuals restore the bits that the f32 offsets lost far from the origin.
fn cell(g: u32) -> u32 {
  var x: f32;
  var y: f32;
  if ((P.flags & QUANT) != 0u) {
    let w = aux[pc];
    let qx = w & 0xFFFFu;
    let qy = w >> 16u;
    if (qx == MISSING || qy == MISSING) { return SKIP; }
    if (refined((qy >> TILE_SHIFT) * 256u + (qx >> TILE_SHIFT))) { return SKIP; }
    // The step has at most 8 significant bits, so these products are exact: no rounding for
    // a fused multiply-add to skip, and the bits match datashader_core::quant::offset.
    x = f32(qx) * bitcast<f32>(P.qstep_x);
    y = f32(qy) * bitcast<f32>(P.qstep_y);
  } else {
    x = xs[pc];
    y = ys[pc];
  }
  if (is_nan(x) || is_nan(y)) { return SKIP; }
  // Without PRECISE both points and bounds are the rounded f32 offsets, so a point at a bound
  // compares equal to it; the residuals of one without the other would break that.
  var r = vec2<f32>(0.0);
  var b = vec4<f32>(0.0);
  if ((P.flags & PRECISE) != 0u && (P.flags & QUANT) == 0u && pc < arrayLength(&lo)) {
    r = lo[pc];
    b = vec4<f32>(P.xlo_lo, P.xhi_lo, P.ylo_lo, P.yhi_lo);
  }
  let dx = opaque(x - P.xlo) + opaque(r.x - b.x);
  let ux = opaque(x - P.xhi) + opaque(r.x - b.y);
  let dy = opaque(y - P.ylo) + opaque(r.y - b.z);
  let uy = opaque(y - P.yhi) + opaque(r.y - b.w);
  if (!(dx >= 0.0 && ux <= 0.0 && dy >= 0.0 && uy <= 0.0)) { return SKIP; }
  // max() sends tiny negatives from rounding to 0; min() folds the upper bound into the last bin.
  let xi = min(u32(max(floor(dx * P.xscale), 0.0)), P.width - 1u);
  let yi = min(u32(max(floor(dy * P.yscale), 0.0)), P.height - 1u);
  return yi * P.width + xi;
}

// Whether point g has a value that is not NaN; also bounds-checks g against \`vs\`.
fn has_value(g: u32) -> bool {
  return g < arrayLength(&vs) && !is_nan(vs[g]);
}

@compute @workgroup_size(WORKGROUP)
fn count(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let g = point(gid, nw);
  if (g == SKIP) { return; }
  let c = cell(g);
  if (c == SKIP || c >= arrayLength(&out)) { return; }
  if ((P.flags & HAS_VALUES) != 0u && !has_value(g)) { return; }
  atomicAdd(&out[c], 1u);
}

// Cell-major [cell][cat], so one pixel's categories are contiguous for the shade pass.
@compute @workgroup_size(WORKGROUP)
fn count_cat(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let g = point(gid, nw);
  if (g == SKIP) { return; }
  let by_mask = (P.flags & MASK_CATEGORY) != 0u;
  if (!by_mask && g >= arrayLength(&codes)) { return; }
  let c = cell(g);
  if (c == SKIP) { return; }
  var k: u32;
  if (by_mask) {
    k = select(0u, 1u, selected(g));
  } else {
    k = codes[g];
  }
  if (k >= P.ncat) { return; }
  let j = c * P.ncat + k;
  if (j >= arrayLength(&out)) { return; }
  atomicAdd(&out[j], 1u);
}

// Colour sums: what count_cat shaded with the default colour mixing needs, in four planes
// whatever ncat (datashader_core::color_sum).
@compute @workgroup_size(WORKGROUP)
fn color_sum(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let g = point(gid, nw);
  if (g == SKIP || g >= arrayLength(&codes)) { return; }
  let c = cell(g);
  if (c == SKIP) { return; }
  let k = codes[g];
  if (k >= P.ncat || 3u * k + 2u >= arrayLength(&vs)) { return; }
  let n = P.width * P.height;
  if (c >= n || 3u * n + c >= arrayLength(&out)) { return; }
  atomicAdd(&out[c], 1u);
  atomicAdd(&out[n + c], u32(vs[3u * k]));
  atomicAdd(&out[2u * n + c], u32(vs[3u * k + 1u]));
  atomicAdd(&out[3u * n + c], u32(vs[3u * k + 2u]));
}

// The per-category counts of the one cell P.vexp, for a hover over a color_sum aggregate.
@compute @workgroup_size(WORKGROUP)
fn cell_cat(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let g = point(gid, nw);
  if (g == SKIP || g >= arrayLength(&codes)) { return; }
  if (cell(g) != bitcast<u32>(P.vexp)) { return; }
  let k = codes[g];
  if (k >= P.ncat || k >= arrayLength(&out)) { return; }
  atomicAdd(&out[k], 1u);
}

// Empty cells stay 0: max stores the key, min the inverted key, so both use atomicMax on a
// zeroed buffer. Neither key can be 0 for a non-NaN value.
@compute @workgroup_size(WORKGROUP)
fn max_key(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let g = point(gid, nw);
  if (g == SKIP) { return; }
  let c = cell(g);
  if (c == SKIP || c >= arrayLength(&out) || !has_value(g)) { return; }
  atomicMax(&out[c], f2key(vs[g]));
}

@compute @workgroup_size(WORKGROUP)
fn min_key(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let g = point(gid, nw);
  if (g == SKIP) { return; }
  let c = cell(g);
  if (c == SKIP || c >= arrayLength(&out) || !has_value(g)) { return; }
  atomicMax(&out[c], ~f2key(vs[g]));
}

// Sum (and mean) in 96-bit fixed point from three u32 atomics, exact and independent of order.
// WGSL has no float atomics; integer adds commute, so no update is lost under contention.
//
// The host picks vexp so that |v| * 2^vexp < 2^62 for every finite value, which makes
// q = round(v * 2^vexp) an exact i64 (v * 2^vexp is exact in f32). q is split into two u32
// words and added, sign-extended, into the 96-bit two's complement accumulator [w0, w1, w2]:
// each word's carry goes into the next, and adds mod 2^96 commute, so the words are exact
// once all threads finish. 2^32 values of magnitude below 2^62 cannot overflow 2^95. Values
// down to max|v| * 2^-38 keep all 24 bits; smaller ones lose bits below max|v| * 2^-62.
//
// Cell c holds [w0, w1, w2, count, flags]. Infinite values set flag 1 (+inf) or 2 (-inf)
// instead; hosts resolve both to NaN, like numpy's nansum.
@compute @workgroup_size(WORKGROUP)
fn sum_fixed(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let g = point(gid, nw);
  if (g == SKIP) { return; }
  let c = cell(g);
  if (c == SKIP || !has_value(g)) { return; }
  let base = SUM_STRIDE * c;
  if (base + 4u >= arrayLength(&out)) { return; }
  let v = vs[g];
  atomicAdd(&out[base + 3u], 1u);
  if (is_inf(v)) {
    atomicOr(&out[base + 4u], select(1u, 2u, (bitcast<u32>(v) & 0x80000000u) != 0u));
    return;
  }
  let s = round(ldexp(v, P.vexp));
  let a = abs(s);
  // a < 2^62 has at most 24 significant bits, so the split into 2^32 * hi + lo is exact.
  let hi_f = floor(a * 2.3283064365386963e-10);
  let lo_f = a - hi_f * 4294967296.0;
  var w0 = u32(lo_f);
  var w1 = u32(hi_f);
  let neg = s < 0.0;
  if (neg) {
    w0 = ~w0 + 1u;
    w1 = ~w1 + select(0u, 1u, w0 == 0u);
  }
  let old0 = atomicAdd(&out[base], w0);
  let c0 = select(0u, 1u, old0 + w0 < old0);
  // w1 + c0 can wrap to 0, which carries one into w2 without touching w1.
  let t = w1 + c0;
  var c1 = select(0u, 1u, t < w1);
  if (t != 0u) {
    let old1 = atomicAdd(&out[base + 1u], t);
    c1 = c1 + select(0u, 1u, old1 + t < old1);
  }
  let top = select(0u, 0xFFFFFFFFu, neg) + c1;
  if (top != 0u) {
    atomicAdd(&out[base + 2u], top);
  }
}

// Predominance and entropy summaries without the count_cat aggregate, one category at a time
// (datashader_core::category_passes). The host binds the rows of the category, P.vexp, in
// category order (ORDER) and dispatches *_count, which counts them into a scratch plane, then
// *_merge over the same rows: the first thread to reach a cell takes its count out of the
// scratch plane (atomicExchange with 0), so exactly one thread per touched cell folds it into
// the summary planes, with no other thread touching that cell during the dispatch. Folding the
// categories in order breaks ties and adds entropy terms as mixing.wgsl does. *_finish then
// turns the planes into those of mixing.wgsl's summary modes, one thread per cell.
//
// Predominance planes: totals, largest counts, dominant categories, scratch.
// Entropy planes: totals (counted first with \`count\` over all the ordered rows), -sum p ln p
// as f32 bits, scratch.
const PRED_SCRATCH: u32 = 3u;
const ENT_SCRATCH: u32 = 2u;
const ENTROPY_SCALE: u32 = 4095u;

// The cell of this thread's point, or SKIP; n is the cells of the canvas.
fn summary_cell(gid: vec3<u32>, nw: vec3<u32>, n: u32) -> u32 {
  let g = point(gid, nw);
  if (g == SKIP) { return SKIP; }
  let c = cell(g);
  if (c >= n) { return SKIP; }
  return c;
}

fn scratch_add(gid: vec3<u32>, nw: vec3<u32>, plane: u32) {
  let n = P.width * P.height;
  let c = summary_cell(gid, nw, n);
  if (c == SKIP || plane * n + c >= arrayLength(&out)) { return; }
  atomicAdd(&out[plane * n + c], 1u);
}

@compute @workgroup_size(WORKGROUP)
fn pred_count(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  scratch_add(gid, nw, PRED_SCRATCH);
}

@compute @workgroup_size(WORKGROUP)
fn ent_count(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  scratch_add(gid, nw, ENT_SCRATCH);
}

@compute @workgroup_size(WORKGROUP)
fn pred_merge(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let n = P.width * P.height;
  let c = summary_cell(gid, nw, n);
  if (c == SKIP || PRED_SCRATCH * n + c >= arrayLength(&out)) { return; }
  let v = atomicExchange(&out[PRED_SCRATCH * n + c], 0u);
  if (v == 0u) { return; }
  atomicStore(&out[c], atomicLoad(&out[c]) + v);
  if (v > atomicLoad(&out[n + c])) {
    atomicStore(&out[n + c], v);
    atomicStore(&out[2u * n + c], bitcast<u32>(P.vexp));
  }
}

@compute @workgroup_size(WORKGROUP)
fn ent_merge(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let n = P.width * P.height;
  let c = summary_cell(gid, nw, n);
  if (c == SKIP || ENT_SCRATCH * n + c >= arrayLength(&out)) { return; }
  let v = atomicExchange(&out[ENT_SCRATCH * n + c], 0u);
  let total = atomicLoad(&out[c]);
  if (v == 0u || total == 0u) { return; }
  let p = f32(v) / f32(total);
  let h = bitcast<f32>(atomicLoad(&out[n + c])) - p * log(p);
  atomicStore(&out[n + c], bitcast<u32>(h));
}

// Index of a one-thread-per-cell dispatch, or SKIP past the canvas.
fn summary_index(gid: vec3<u32>, nw: vec3<u32>) -> u32 {
  let i = gid.y * nw.x * WORKGROUP + gid.x;
  let n = P.width * P.height;
  if (i >= n || n + i >= arrayLength(&out)) { return SKIP; }
  return i;
}

@compute @workgroup_size(WORKGROUP)
fn pred_finish(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = summary_index(gid, nw);
  if (i == SKIP) { return; }
  let n = P.width * P.height;
  atomicStore(&out[n + i], atomicLoad(&out[i]) - atomicLoad(&out[n + i]));
}

@compute @workgroup_size(WORKGROUP)
fn ent_finish(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = summary_index(gid, nw);
  if (i == SKIP) { return; }
  let n = P.width * P.height;
  var e = 0.0;
  if (P.ncat >= 2u) {
    e = clamp(bitcast<f32>(atomicLoad(&out[n + i])) / log(f32(P.ncat)), 0.0, 1.0);
  }
  let q = u32(floor(e * f32(ENTROPY_SCALE) + 0.5));
  atomicStore(&out[n + i], select(0u, q, atomicLoad(&out[i]) != 0u));
}

// Shared helpers concatenated into modules that use them (see crates/datashader-wgsl/src/lib.rs).

// Order-preserving float -> u32 key: unsigned comparison of keys matches float comparison.
fn f2key(f: f32) -> u32 {
  let b = bitcast<u32>(f);
  return select(b ^ 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

fn key2f(k: u32) -> f32 {
  return bitcast<f32>(select(~k, k ^ 0x80000000u, (k & 0x80000000u) != 0u));
}

// \`v != v\` is not a reliable NaN test: compilers may assume floats are never NaN and fold it
// away (NVIDIA's Vulkan driver does), so test the bits.
fn is_nan(v: f32) -> bool {
  return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u;
}
`;

export const HISTOGRAM_WGSL = `// Compare the bits of absolute f64 values to host-computed f64 edges. Rounding
// either to f32 moves rows on an edge, especially on narrow zooms.
@group(0) @binding(0) var<storage, read> x: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> codes: array<u32>;
@group(0) @binding(2) var<storage, read> edges: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> counts: array<atomic<u32>>;

fn key(v: vec2<u32>) -> vec2<u32> {
  if (v.x == 0u && v.y == 0x80000000u) { return vec2<u32>(0u, 0x80000000u); }
  if (v.y >= 0x80000000u) { return ~v; }
  return vec2<u32>(v.x, v.y | 0x80000000u);
}

fn less(a: vec2<u32>, b: vec2<u32>) -> bool {
  return a.y < b.y || (a.y == b.y && a.x < b.x);
}

const WORKGROUP: u32 = 256u;

@compute @workgroup_size(WORKGROUP)
fn rebin(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = gid.x + gid.y * nw.x * WORKGROUP;
  if (i >= arrayLength(&x) || arrayLength(&edges) < 2u) { return; }
  let bins = arrayLength(&edges) - 1u;
  let v = key(x[i]);
  if (less(v, key(edges[0])) || less(key(edges[bins]), v)) { return; }
  let ncat = arrayLength(&counts) / bins;
  var c = 0u;
  if (ncat > 1u) {
    if (i >= arrayLength(&codes)) { return; }
    c = codes[i];
    if (c >= ncat) { return; }
  }
  var a = 0u;
  var b = bins;
  for (var k = 0u; k < 24u && b - a > 1u; k++) {
    let mid = (a + b) / 2u;
    if (less(v, key(edges[mid]))) { b = mid; } else { a = mid; }
  }
  let cell = a * ncat + c;
  if (cell < arrayLength(&counts)) { atomicAdd(&counts[cell], 1u); }
}
`;

export const RESOLVE_WGSL = `// Turns the raw accumulators of aggregate.wgsl into one f32 per cell (NaN = empty), for hosts
// that shade or read back on the device. Count aggregates need no resolve.

struct RP {
  n: u32,         // cells
  mode: u32,      // 0 sum, 1 mean, 2 min, 3 max
  nan_bits: u32,  // 0x7fc00000: WGSL rejects NaN and infinite constants, a uniform is legal
  vexp: i32,      // the fixed-point exponent the sum was accumulated with
};

@group(0) @binding(0) var<uniform> R: RP;
// min_key / max_key: one key per cell. sum_fixed: [w0, w1, w2, count, flags] per cell.
@group(0) @binding(1) var<storage, read> raw: array<u32>;
@group(0) @binding(2) var<storage, read_write> res: array<f32>;

const WORKGROUP: u32 = 256u;
const SUM_STRIDE: u32 = 5u;

// The 96-bit two's complement integer [w0, w1, w2] as f32. Converting the magnitude avoids the
// cancellation of summing signed words for small negative sums.
fn fixed_to_f32(w0: u32, w1: u32, w2: u32) -> f32 {
  let neg = (w2 & 0x80000000u) != 0u;
  var m0 = w0;
  var m1 = w1;
  var m2 = w2;
  if (neg) {
    m0 = ~w0 + 1u;
    let c0 = select(0u, 1u, m0 == 0u);
    m1 = ~w1 + c0;
    let c1 = select(0u, 1u, c0 == 1u && m1 == 0u);
    m2 = ~w2 + c1;
  }
  let m = (f32(m2) * 18446744073709551616.0 + f32(m1) * 4294967296.0) + f32(m0);
  return select(m, -m, neg);
}

@compute @workgroup_size(WORKGROUP)
fn resolve(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = gid.y * nw.x * WORKGROUP + gid.x;
  if (i >= R.n || i >= arrayLength(&res)) { return; }
  var v = bitcast<f32>(R.nan_bits);
  if (R.mode >= 2u) {
    if (i < arrayLength(&raw) && raw[i] != 0u) {
      v = key2f(select(raw[i], ~raw[i], R.mode == 2u));
    }
  } else {
    let b = SUM_STRIDE * i;
    if (b + 4u < arrayLength(&raw) && raw[b + 3u] != 0u) {
      let flags = raw[b + 4u];
      if (flags == 3u) {
        // +inf and -inf: v stays NaN.
      } else if (flags != 0u) {
        v = bitcast<f32>((R.nan_bits & 0x7f800000u) | select(0u, 0x80000000u, flags == 2u));
      } else {
        // Divide before scaling so a mean of values near the f32 maximum cannot overflow.
        let s = fixed_to_f32(raw[b], raw[b + 1u], raw[b + 2u]);
        v = ldexp(select(s, s / f32(raw[b + 3u]), R.mode == 1u), -R.vexp);
      }
    }
  }
  res[i] = v;
}

// Shared helpers concatenated into modules that use them (see crates/datashader-wgsl/src/lib.rs).

// Order-preserving float -> u32 key: unsigned comparison of keys matches float comparison.
fn f2key(f: f32) -> u32 {
  let b = bitcast<u32>(f);
  return select(b ^ 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

fn key2f(k: u32) -> f32 {
  return bitcast<f32>(select(~k, k ^ 0x80000000u, (k & 0x80000000u) != 0u));
}

// \`v != v\` is not a reliable NaN test: compilers may assume floats are never NaN and fold it
// away (NVIDIA's Vulkan driver does), so test the bits.
fn is_nan(v: f32) -> bool {
  return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u;
}
`;

export const MIXING_WGSL = `// Per-pixel mixing of a count_cat aggregate ([cell][cat] counters, see aggregate.wgsl). Modes
// 0 and 1 write one f32 per cell (as its bits), NaN for empty cells: the entropy of the
// category shares divided by ln(ncat), or the share of the dominant category. Modes 2 and 3
// write summaries, planes of n words: 2 the totals, the totals minus the largest counts and
// the dominant categories; 3 the totals and the entropies in 12 bits. datashader-core's
// Mixing and mixing::summary are the reference.

struct MP {
  n: u32,         // cells
  ncat: u32,
  mode: u32,      // 0 entropy, 1 purity, 2 predominance summary, 3 entropy summary
  nan_bits: u32,  // 0x7fc00000: WGSL rejects NaN constants, a uniform is legal
};

@group(0) @binding(0) var<uniform> M: MP;
@group(0) @binding(1) var<storage, read> counts: array<u32>;
@group(0) @binding(2) var<storage, read_write> res: array<u32>;

const WORKGROUP: u32 = 256u;
// Bound on the category loops; hosts cap ncat far below it.
const MIX_MAX_CATEGORIES: u32 = 65536u;
const ENTROPY_SCALE: u32 = 4095u;

@compute @workgroup_size(WORKGROUP)
fn mix(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = gid.y * nw.x * WORKGROUP + gid.x;
  let summary = M.mode >= 2u;
  if (i >= M.n || i >= arrayLength(&res)) { return; }
  // Planes: 3 for the predominance summary, 2 for the entropy one.
  let planes = select(2u, 3u, M.mode == 2u);
  if (summary && (planes - 1u) * M.n + i >= arrayLength(&res)) { return; }
  let ncat = min(M.ncat, MIX_MAX_CATEGORIES);
  let base = i * ncat;
  // u32 cannot wrap: hosts upload fewer than 2^32 points (Points.n is u32), so no pixel holds
  // more.
  var total = 0u;
  var top = 0u;
  var dom = 0u;
  for (var k = 0u; k < ncat; k++) {
    let j = base + k;
    if (j >= arrayLength(&counts)) { break; }
    total += counts[j];
    if (counts[j] > top) {
      top = counts[j];
      dom = k;
    }
  }
  if (total == 0u) {
    if (summary) {
      for (var p = 0u; p < planes; p++) { res[p * M.n + i] = 0u; }
    } else {
      res[i] = M.nan_bits;
    }
    return;
  }
  if (M.mode == 2u) {
    res[i] = total;
    res[M.n + i] = total - top;
    res[2u * M.n + i] = dom;
    return;
  }
  let n = f32(total);
  if (M.mode == 1u) {
    res[i] = bitcast<u32>(f32(top) / n);
    return;
  }
  var e = 0.0;
  if (ncat >= 2u) {
    var h = 0.0;
    for (var k = 0u; k < ncat; k++) {
      let j = base + k;
      if (j >= arrayLength(&counts)) { break; }
      let c = counts[j];
      if (c > 0u) {
        let p = f32(c) / n;
        h -= p * log(p);
      }
    }
    e = clamp(h / log(f32(ncat)), 0.0, 1.0);
  }
  if (summary) {
    res[i] = total;
    res[M.n + i] = u32(floor(e * f32(ENTROPY_SCALE) + 0.5));
    return;
  }
  res[i] = bitcast<u32>(e);
}
`;

export const SHADE_WGSL = `// GPU shading for datashader-js: transfer function, eq_hist and colormap lookup on the device.
// Entry points, all sharing one bind group (layout in gpu_shade.js):
//   reduce:    min / max of the unmasked cells (order-preserving u32 keys, atomic min/max)
//   histogram: histogram of offset data into HIST_BINS bins (eq_hist only)
//   scan:      one workgroup scans the bins, compacts non-empty bins into a CDF table and the
//              bin centers, and publishes the eq_hist output span
//   shade:     per pixel: transform, CDF lookup (binary search + lerp, like np.interp),
//              normalize by the span, LUT lookup with interpolation, write packed RGBA
//   totals, cat_shade: the categorical (count_cat) variants
//   pct_hist, pct_scan, pct_finish: percentile span (has_span == 2), an exact radix select
//              over order-preserving keys: one round on the high 16 bits for all four ranks,
//              then one round on the low 16 bits per rank, then numpy's linear interpolation
//   light_shade: predominance and entropy shading of count_cat in OKLab
// The aggregate buffer is u32 (count) or f32 (NaN = empty), a flat height x width array.

const HIST_BINS = 65536;
const WG = 256;
const ENTROPY_SCALE: u32 = 4095u;

struct SP {
  n: u32,           // cells
  width: u32,
  height: u32,
  how: u32,         // 0 linear, 1 log, 2 cbrt, 3 eq_hist
  is_uint: u32,     // 1 for count aggregates (0 = empty), 0 for f32 (NaN = empty)
  has_span: u32,    // 0 data min / max, 1 span_lo..span_hi, 2 percentiles q_lo..q_hi
  has_bg: u32,
  ncat: u32,        // 0 for 2D aggregates, else the category count of a cell-major buffer
  span_lo: f32,
  span_hi: f32,
  nan_bits: u32,    // 0x7fc00000, WGSL has no NaN literal
  min_alpha: f32,
  bg: vec4<f32>,
  alpha: f32,
  baseline: f32,
  has_baseline: u32,
  // light_shade: 1 predominance, 2 entropy; 3 and 4 the same from the predominance and
  // entropy summaries (datashader-core mixing::summary), whose planes agg_f holds instead of counts.
  // cat_shade: 0 from the counts, 5 from colour sums (datashader-core color_sum).
  shading: u32,
  // Percentiles as quantile * 2^32 (fixed point), q_full bit 0 / 1 when q_lo / q_hi is 1.
  q_lo: u32,
  q_hi: u32,
  q_full: u32,
  light_lo: f32,    // OKLab lightness of the sparsest and densest pixels (light_shade)
  light_hi: f32,
  // Sums of the colour key's r, g and b over the categories (shading 5). Scalars: a vec3
  // would be aligned to 16 bytes and grow the struct.
  key_r: f32,
  key_g: f32,
  key_b: f32,
};

@group(0) @binding(0) var<uniform> SP_: SP;
// read_write so the categorical totals pass can fill it; every other pass only reads.
@group(0) @binding(1) var<storage, read_write> agg_u: array<u32>;
@group(0) @binding(2) var<storage, read> agg_f: array<f32>;
// stats[0] = min key, stats[1] = max key (order-preserving keys of the raw values),
// stats[2] = unmasked cells, then the percentile state at the PCT_* offsets.
@group(0) @binding(3) var<storage, read_write> stats: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> hist: array<atomic<u32>>;
// table: [0, HIST_BINS) CDF per compact level (f32), [HIST_BINS, 2 HIST_BINS) level centers (f32),
// [2 HIST_BINS] = level count, [2 HIST_BINS + 1] = eq_hist span lo, [2 HIST_BINS + 2] = span hi
@group(0) @binding(5) var<storage, read_write> table: array<f32>;
@group(0) @binding(6) var<storage, read> lut: array<u32>;   // 256 packed rgb (r | g << 8 | b << 16)
// Packed straight-alpha RGBA (r | g << 8 | b << 16 | a << 24), row 0 = y_min. The spread and
// present passes (gpu_spread.js) consume it, so shading never touches the target.
@group(0) @binding(7) var<storage, read_write> out_px: array<u32>;

const PCT_STAGE = 3u;   // 0: high-16-bit round, 1..4: low-16-bit round of rank stage - 1
const PCT_PREFIX = 4u;  // [4] high 16 bits of each rank's key
const PCT_RESID = 8u;   // [4] rank within its high-16-bit bucket
const PCT_KEY = 12u;    // [4] key of each rank: lo prev, lo next, hi prev, hi next
const PCT_SPAN = 16u;   // [2] f32 bits of the span
const PCT_VALID = 18u;  // 1 when the span is finite with lo <= hi
const SHADE_STATS_LEN = 20u; // u32 words of the stats buffer

// Raw value of cell i as f32 and whether it is masked (empty).
fn is_masked(i: u32) -> bool {
  if (SP_.is_uint == 1u) { return agg_u[i] == 0u; }
  // Bit test: WGSL implementations may assume floats are never NaN and fold v != v away.
  return (bitcast<u32>(agg_f[i]) & 0x7fffffffu) > 0x7f800000u;
}
fn raw_value(i: u32) -> f32 {
  if (SP_.is_uint == 1u) { return f32(agg_u[i]); }
  return agg_f[i];
}
// Integer aggregates spanning fewer than HIST_BINS values use exact one-value bins, like
// datashader's _eq_hist_integer. Decided on the device because min/max are computed there.
fn exact_hist() -> bool {
  if (SP_.is_uint != 1u) { return false; }
  let lo = key2f(atomicLoad(&stats[0]));
  let hi = key2f(atomicLoad(&stats[1]));
  return hi - lo < f32(HIST_BINS);
}
fn cell_index(gid: vec3<u32>, nw: vec3<u32>) -> u32 {
  return gid.y * nw.x * WG + gid.x;
}

// Pack 0..255 channel values (already rounded or truncated by the caller).
fn pack_px(rgb: vec3<f32>, a: f32) -> u32 {
  let q = vec4<u32>(clamp(vec4<f32>(rgb, a), vec4<f32>(0.0), vec4<f32>(255.0)));
  return q.x | (q.y << 8u) | (q.z << 16u) | (q.w << 24u);
}

fn transform(v: f32, offset: f32) -> f32 {
  var d = v - offset;
  if (SP_.how == 1u) { return log(1.0 + d); }
  if (SP_.how == 2u) { return pow(max(d, 0.0), 1.0 / 3.0); }
  return d;
}

fn eq_lookup(x: f32) -> f32 {
  let n = u32(table[(2 * HIST_BINS)]);
  if (n == 0u) { return 0.0; }
  let first = table[HIST_BINS];
  let last = table[HIST_BINS + n - 1u];
  if (n == 1u || x <= first) { return table[0]; }
  if (x >= last) { return table[n - 1u]; }
  // Binary search for the interval, bounded by log2(HIST_BINS) iterations.
  var a = 0u;
  var b = n - 1u;
  for (var it = 0u; it < 17u; it = it + 1u) {
    if (b - a <= 1u) { break; }
    let m = (a + b) >> 1u;
    if (table[HIST_BINS + m] <= x) { a = m; } else { b = m; }
  }
  let xa = table[HIST_BINS + a];
  let xb = table[HIST_BINS + b];
  return table[a] + (table[b] - table[a]) * (x - xa) / (xb - xa);
}

// Normalized value in [0, 1] of cell i (raw already unmasked), following datashader's
// _interpolate. Shared by the colormap pass and the categorical alpha.
fn normalized(raw: f32) -> f32 {
  let vmin = key2f(atomicLoad(&stats[0]));
  let vmax = key2f(atomicLoad(&stats[1]));
  if (SP_.how == 3u) {
    let lo = table[(2 * HIST_BINS + 1)];
    let hi = table[(2 * HIST_BINS + 2)];
    // Exact bins are centered on (value - min); binned centers are absolute values.
    let key = select(raw, raw - vmin, exact_hist());
    let v = eq_lookup(key);
    // Zero span: np.interp on a flat span returns the last entry.
    return select(1.0, (v - lo) / (hi - lo), hi > lo);
  }
  var offset = vmin;
  var x = raw;
  var lo = 0.0;
  var hi = 0.0;
  var has = SP_.has_span == 1u;
  var slo = SP_.span_lo;
  var shi = SP_.span_hi;
  if (SP_.has_span == 2u) {
    // Without a finite span (every cell empty, infinite percentiles) fall back to min / max.
    has = atomicLoad(&stats[PCT_VALID]) == 1u;
    slo = bitcast<f32>(atomicLoad(&stats[PCT_SPAN]));
    shi = bitcast<f32>(atomicLoad(&stats[PCT_SPAN + 1u]));
  }
  if (has) {
    offset = slo;
    x = clamp(raw, slo, shi);
    lo = transform(slo, slo);
    hi = transform(shi, slo);
  } else {
    lo = transform(vmin, vmin);
    hi = transform(vmax, vmin);
  }
  let v = transform(x, offset);
  return select(1.0, (v - lo) / (hi - lo), hi > lo);
}

// Pass 1: min / max over unmasked cells. A workgroup reduces in shared memory, then one
// thread per workgroup issues the global atomics.

var<workgroup> wmin: array<u32, WG>;
var<workgroup> wmax: array<u32, WG>;
var<workgroup> wcnt: array<u32, WG>;

@compute @workgroup_size(WG)
fn reduce(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32,
        @builtin(num_workgroups) nw: vec3<u32>) {
  let i = cell_index(gid, nw);
  var kmin = 0xFFFFFFFFu;
  var kmax = 0u;
  var cnt = 0u;
  if (i < SP_.n && !is_masked(i)) {
    let k = f2key(raw_value(i));
    kmin = k;
    kmax = k;
    cnt = 1u;
  }
  wmin[li] = kmin;
  wmax[li] = kmax;
  wcnt[li] = cnt;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s >> 1u) {
    if (li < s) {
      wmin[li] = min(wmin[li], wmin[li + s]);
      wmax[li] = max(wmax[li], wmax[li + s]);
      wcnt[li] = wcnt[li] + wcnt[li + s];
    }
    workgroupBarrier();
  }
  if (li == 0u) {
    if (wmin[0] != 0xFFFFFFFFu) { atomicMin(&stats[0], wmin[0]); }
    if (wmax[0] != 0u) { atomicMax(&stats[1], wmax[0]); }
    if (wcnt[0] != 0u) { atomicAdd(&stats[2], wcnt[0]); }
  }
}

// Pass 2: histogram of the offset data. Integers with a narrow range use exact bins
// (value - min), like datashader's _eq_hist_integer; otherwise HIST_BINS equal-width bins over
// [min, max] with the last bin closed, like numpy.histogram.

fn bin_of(v: f32, lo: f32, hi: f32) -> u32 {
  if (exact_hist()) {
    return min(u32(max(v - lo, 0.0)), (HIST_BINS - 1));
  }
  let w = (hi - lo) / f32(HIST_BINS);
  if (!(w > 0.0)) { return 0u; }
  return min(u32(max(floor((v - lo) / w), 0.0)), (HIST_BINS - 1));
}

@compute @workgroup_size(WG)
fn histogram(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = cell_index(gid, nw);
  if (i >= SP_.n || is_masked(i)) { return; }
  let lo = key2f(atomicLoad(&stats[0]));
  let hi = key2f(atomicLoad(&stats[1]));
  atomicAdd(&hist[bin_of(raw_value(i), lo, hi)], 1u);
}

// Pass 3: a single workgroup scans the bins. Each thread owns a contiguous run of bins:
// it counts its non-empty bins and its cell total, a shared-memory scan gives the running
// offsets, then it writes the compacted CDF and centers. Loops are bounded by the run length.

const RUN: u32 = (HIST_BINS / WG);
var<workgroup> sum_scan: array<u32, WG>;
var<workgroup> lvl_scan: array<u32, WG>;

@compute @workgroup_size(WG)
fn scan(@builtin(local_invocation_index) li: u32) {
  let lo = key2f(atomicLoad(&stats[0]));
  let hi = key2f(atomicLoad(&stats[1]));
  let base = li * RUN;
  var total = 0u;
  var levels = 0u;
  for (var k = 0u; k < RUN; k = k + 1u) {
    let c = atomicLoad(&hist[base + k]);
    total = total + c;
    levels = levels + select(0u, 1u, c > 0u);
  }
  sum_scan[li] = total;
  lvl_scan[li] = levels;
  workgroupBarrier();
  // Hillis-Steele inclusive scan, log2(WG) bounded steps.
  for (var off = 1u; off < WG; off = off << 1u) {
    var a = 0u;
    var b = 0u;
    if (li >= off) { a = sum_scan[li - off]; b = lvl_scan[li - off]; }
    workgroupBarrier();
    sum_scan[li] = sum_scan[li] + a;
    lvl_scan[li] = lvl_scan[li] + b;
    workgroupBarrier();
  }
  let grand = f32(sum_scan[(WG - 1)]);
  var run_sum = sum_scan[li] - total;
  var run_lvl = lvl_scan[li] - levels;
  let w = (hi - lo) / f32(HIST_BINS);
  for (var k = 0u; k < RUN; k = k + 1u) {
    let c = atomicLoad(&hist[base + k]);
    if (c > 0u) {
      run_sum = run_sum + c;
      if (run_lvl < HIST_BINS) {
        table[run_lvl] = f32(run_sum) / grand;
        // Exact bins are centered on their integer value, binned ones at the bin middle.
        let idx = f32(base + k);
        table[HIST_BINS + run_lvl] = select(lo + (idx + 0.5) * w, idx, exact_hist());
      }
      run_lvl = run_lvl + 1u;
    }
  }
  if (li == (WG - 1)) {
    let n_levels = lvl_scan[(WG - 1)];
    table[(2 * HIST_BINS)] = f32(n_levels);
    // Output span of datashader's eq_hist: min and max of the equalized data.
    table[(2 * HIST_BINS + 1)] = table[0];
    table[(2 * HIST_BINS + 2)] = 1.0;
  }
}

// Percentile span: numpy's quantile(method='linear') of the unmasked cells, found exactly
// on the device. Ranks follow numpy: virtual index (n - 1) q, previous = floor, next =
// previous + 1, both n - 1 at or past the end. q is fixed point, so the virtual index is the
// exact 64-bit product (n - 1) * q_fixed / 2^32.

fn mul_wide(a: u32, b: u32) -> vec2<u32> {
  let a0 = a & 0xffffu;
  let a1 = a >> 16u;
  let b0 = b & 0xffffu;
  let b1 = b >> 16u;
  let p00 = a0 * b0;
  let p01 = a0 * b1;
  let p10 = a1 * b0;
  let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
  let lo = (p00 & 0xffffu) | (mid << 16u);
  let hi = a1 * b1 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
  return vec2<u32>(hi, lo);
}

// (previous rank, next rank, fraction * 2^32) for n >= 1 values.
fn pct_plan(q: u32, full: bool, n: u32) -> vec3<u32> {
  let m = max(n, 1u) - 1u;
  if (full) { return vec3<u32>(m, m, 0u); }
  let v = mul_wide(m, q);
  if (v.x >= m) { return vec3<u32>(m, m, 0u); }
  return vec3<u32>(v.x, v.x + 1u, v.y);
}

@compute @workgroup_size(WG)
fn pct_hist(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = cell_index(gid, nw);
  if (i >= SP_.n || is_masked(i)) { return; }
  let key = f2key(raw_value(i));
  let s = atomicLoad(&stats[PCT_STAGE]);
  if (s == 0u) {
    atomicAdd(&hist[key >> 16u], 1u);
    return;
  }
  let j = min(s - 1u, 3u);
  if ((key >> 16u) == atomicLoad(&stats[PCT_PREFIX + j])) {
    atomicAdd(&hist[key & 0xffffu], 1u);
  }
}

var<workgroup> pct_stage: u32;
var<workgroup> pct_rank: array<u32, 4>;

// One workgroup finds the bin holding each pending rank: all four ranks' high 16 bits in
// stage 0, then the low 16 bits of rank stage - 1. Loops are bounded by RUN and the 4 ranks.
@compute @workgroup_size(WG)
fn pct_scan(@builtin(local_invocation_index) li: u32) {
  if (li == 0u) {
    let st = atomicLoad(&stats[PCT_STAGE]);
    pct_stage = st;
    if (st == 0u) {
      let n = atomicLoad(&stats[2]);
      let a = pct_plan(SP_.q_lo, (SP_.q_full & 1u) != 0u, n);
      let b = pct_plan(SP_.q_hi, (SP_.q_full & 2u) != 0u, n);
      pct_rank[0] = a.x;
      pct_rank[1] = a.y;
      pct_rank[2] = b.x;
      pct_rank[3] = b.y;
    } else {
      pct_rank[0] = atomicLoad(&stats[PCT_RESID + min(st - 1u, 3u)]);
    }
  }
  workgroupBarrier();
  let s = pct_stage;
  let base = li * RUN;
  var total = 0u;
  for (var k = 0u; k < RUN; k = k + 1u) {
    total = total + atomicLoad(&hist[base + k]);
  }
  sum_scan[li] = total;
  workgroupBarrier();
  for (var off = 1u; off < WG; off = off << 1u) {
    var a = 0u;
    if (li >= off) { a = sum_scan[li - off]; }
    workgroupBarrier();
    sum_scan[li] = sum_scan[li] + a;
    workgroupBarrier();
  }
  let start = sum_scan[li] - total;
  let end = sum_scan[li];
  let nr = select(1u, 4u, s == 0u);
  for (var r = 0u; r < 4u; r = r + 1u) {
    if (r >= nr) { break; }
    let rank = pct_rank[r];
    if (rank < start || rank >= end) { continue; }
    var c = start;
    for (var k = 0u; k < RUN; k = k + 1u) {
      let h = atomicLoad(&hist[base + k]);
      if (rank < c + h) {
        if (s == 0u) {
          atomicStore(&stats[PCT_PREFIX + r], base + k);
          atomicStore(&stats[PCT_RESID + r], rank - c);
        } else {
          let j = min(s - 1u, 3u);
          let key = (atomicLoad(&stats[PCT_PREFIX + j]) << 16u) | (base + k);
          atomicStore(&stats[PCT_KEY + j], key);
        }
        break;
      }
      c = c + h;
    }
  }
  if (li == 0u) { atomicStore(&stats[PCT_STAGE], s + 1u); }
}

fn finite_f32(v: f32) -> bool {
  return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

// numpy's _lerp between the two ranks of each percentile, in f32.
@compute @workgroup_size(1)
fn pct_finish() {
  let n = atomicLoad(&stats[2]);
  var ok = n > 0u;
  var span = array<f32, 2>(0.0, 0.0);
  for (var r = 0u; r < 2u; r = r + 1u) {
    let q = select(SP_.q_lo, SP_.q_hi, r == 1u);
    let p = pct_plan(q, (SP_.q_full & (1u << r)) != 0u, n);
    let a = key2f(atomicLoad(&stats[PCT_KEY + 2u * r]));
    let b = key2f(atomicLoad(&stats[PCT_KEY + 2u * r + 1u]));
    var v = a;
    if (p.y != p.x) {
      let t = f32(p.z) * (1.0 / 4294967296.0);
      let d = b - a;
      v = select(a + d * t, b - d * (1.0 - t), t >= 0.5);
    }
    span[r] = v;
    ok = ok && finite_f32(v);
  }
  ok = ok && span[0] <= span[1];
  atomicStore(&stats[PCT_SPAN], bitcast<u32>(span[0]));
  atomicStore(&stats[PCT_SPAN + 1u], bitcast<u32>(span[1]));
  atomicStore(&stats[PCT_VALID], select(0u, 1u, ok));
}

// Pass 4: shade each pixel. Row 0 of the aggregate (y_min) is drawn at the bottom.

fn unpack_rgb(p: u32) -> vec3<f32> {
  return vec3<f32>(f32(p & 255u), f32((p >> 8u) & 255u), f32((p >> 16u) & 255u));
}

fn lut_color(t: f32) -> vec3<f32> {
  let pos = clamp(t, 0.0, 1.0) * 255.0;
  let k = min(u32(floor(pos)), 254u);
  let w = pos - f32(k);
  let ca = unpack_rgb(lut[k]);
  let cb = unpack_rgb(lut[k + 1u]);
  return (ca + (cb - ca) * w) / 255.0;
}

@compute @workgroup_size(16, 16)
fn shade(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= SP_.width || gid.y >= SP_.height) { return; }
  let i = gid.y * SP_.width + gid.x;
  if (i >= SP_.n || i >= arrayLength(&out_px)) { return; }
  if (is_masked(i)) {
    // Empty cells stay transparent; the present pass applies the background after spread.
    out_px[i] = 0u;
    return;
  }
  // lut_color is in 0..1; round to nearest like the CPU shade.
  out_px[i] = pack_px(floor(lut_color(normalized(raw_value(i))) * 255.0 + 0.5), 255.0);
}

// Categorical mode. Categorical passes reuse the 2D bind group slots: binding 1 holds the
// per-cell totals as u32 (agg_u), binding 2 the cell-major category counts (cell * ncat + k),
// read as f32 bits and bitcast back, and binding 6 the packed colour key (r | g << 8 | b << 16).

fn cat_count(j: u32) -> u32 { return bitcast<u32>(agg_f[j]); }
fn cat_len() -> u32 { return arrayLength(&agg_f); }

// Totals pass: one thread per cell sums its ncat counts. Loop bounded by ncat (<= 256).

@compute @workgroup_size(WG)
fn totals(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = cell_index(gid, nw);
  if (i >= SP_.n || i >= arrayLength(&agg_u)) { return; }
  if (SP_.shading >= 3u) {
    // A summary's first plane holds the totals.
    agg_u[i] = select(0u, cat_count(i), i < cat_len());
    return;
  }
  let base = i * SP_.ncat;
  var sum = 0u;
  for (var k = 0u; k < min(SP_.ncat, 256u); k = k + 1u) {
    let j = base + k;
    if (j < cat_len()) { sum = sum + cat_count(j); }
  }
  agg_u[i] = sum;
}

// Colour mixing, a transcription of datashader's _colorize for count aggregates:
//   baseline = nanmin(all cells) (0 here since counts include empty cells, or color_baseline)
//   rgb = sum_k (count_k - baseline) * color_k / sum_k (count_k - baseline), truncated to u8
//   alpha = interp(normalized(total), [0, 1], [min_alpha, alpha]) with left 0, right 255

@compute @workgroup_size(16, 16)
fn cat_shade(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= SP_.width || gid.y >= SP_.height) { return; }
  let i = gid.y * SP_.width + gid.x;
  if (i >= SP_.n || i >= arrayLength(&out_px)) { return; }
  let total = agg_u[i];
  if (total == 0u) {
    out_px[i] = 0u;
    return;
  }
  let base = i * SP_.ncat;
  let baseline = select(0.0, SP_.baseline, SP_.has_baseline == 1u);
  let t = normalized(f32(total));
  // interp(a_scaled, [lo, hi], [min_alpha, alpha]): t is already normalized into [0, 1].
  let a = floor(SP_.min_alpha + (SP_.alpha - SP_.min_alpha) * clamp(t, 0.0, 1.0));
  if (SP_.shading == 5u) {
    // Planes 1 to 3 hold sum_k count_k * colour_k. With a baseline that clips no count (the
    // host only sends those) the weighted sums are rgb_sum - baseline * key_sum over
    // total - baseline * ncat.
    let n = SP_.n;
    var sum = vec3<f32>(0.0);
    if (3u * n + i < cat_len()) {
      sum = vec3<f32>(f32(cat_count(n + i)), f32(cat_count(2u * n + i)), f32(cat_count(3u * n + i)));
    }
    let key = vec3<f32>(SP_.key_r, SP_.key_g, SP_.key_b);
    let w = f32(total) - baseline * f32(SP_.ncat);
    let s = sum - baseline * key;
    let rgb = select(floor(key / f32(max(SP_.ncat, 1u))), floor(s / w), w > 0.0);
    out_px[i] = pack_px(rgb, a);
    return;
  }
  var acc = vec3<f32>(0.0);
  var wsum = 0.0;
  var pacc = vec3<f32>(0.0);
  for (var k = 0u; k < min(SP_.ncat, 256u); k = k + 1u) {
    let j = base + k;
    if (j >= cat_len()) { break; }
    // Explicit baseline clips negatives to 0 like datashader.
    let c = max(f32(cat_count(j)) - baseline, 0.0);
    let col = unpack_rgb(lut[k]);
    acc = acc + c * col;
    wsum = wsum + c;
    pacc = pacc + col;
  }
  // Datashader casts rgb_sum / color_total to uint8 (truncation). Pixels whose weights all
  // vanish after the baseline fall back to the mean colour of the categories.
  let rgb = select(floor(pacc / f32(max(SP_.ncat, 1u))), floor(acc / wsum), wsum > 0.0);
  out_px[i] = pack_px(rgb, a);
}

// OKLab lightness shading of count_cat aggregates (datashader_core::predominance). Same
// bindings as cat_shade. Lightness comes from the normalised total; hue and chroma from
// binding 6, which holds for shading 1 (predominance) four f32 words per category (cos h,
// sin h, chroma, unused), and for shading 2 (entropy) a 256-entry packed colormap.

fn srgb_to_linear(c: f32) -> f32 {
  return select(pow((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045);
}
fn linear_to_srgb(c: f32) -> f32 {
  return select(1.055 * pow(c, 1.0 / 2.4) - 0.055, 12.92 * c, c <= 0.0031308);
}
fn cbrt_pos(x: f32) -> f32 {
  return select(0.0, pow(x, 1.0 / 3.0), x > 0.0);
}
fn oklab_to_linear(lab: vec3<f32>) -> vec3<f32> {
  let l = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
  let m = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
  let s = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
  let lms = vec3<f32>(l * l * l, m * m * m, s * s * s);
  return vec3<f32>(
    4.0767416621 * lms.x - 3.3077115913 * lms.y + 0.2309699292 * lms.z,
    -1.2684380046 * lms.x + 2.6097574011 * lms.y - 0.3413193965 * lms.z,
    -0.0041960863 * lms.x - 0.7034186147 * lms.y + 1.7076147010 * lms.z);
}
// a and b of an sRGB colour given in 0..255.
fn rgb_to_ab(rgb: vec3<f32>) -> vec2<f32> {
  let r = srgb_to_linear(rgb.x / 255.0);
  let g = srgb_to_linear(rgb.y / 255.0);
  let b = srgb_to_linear(rgb.z / 255.0);
  let l = cbrt_pos(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  let m = cbrt_pos(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  let s = cbrt_pos(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return vec2<f32>(1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
                   0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s);
}
const GAMUT_EPS: f32 = 1e-5;
fn in_gamut(c: vec3<f32>) -> bool {
  return all(c >= vec3<f32>(-GAMUT_EPS)) && all(c <= vec3<f32>(1.0 + GAMUT_EPS));
}
// Lightness l, hue direction dir and chroma c; the chroma is bisected into sRGB (16 steps).
fn oklch_px(l: f32, dir: vec2<f32>, c: f32) -> vec3<f32> {
  var rgb = oklab_to_linear(vec3<f32>(l, c * dir));
  if (!in_gamut(rgb)) {
    var lo = 0.0;
    var hi = c;
    for (var it = 0u; it < 16u; it = it + 1u) {
      let mid = 0.5 * (lo + hi);
      if (in_gamut(oklab_to_linear(vec3<f32>(l, mid * dir)))) { lo = mid; } else { hi = mid; }
    }
    rgb = oklab_to_linear(vec3<f32>(l, lo * dir));
  }
  let c01 = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
  return floor(vec3<f32>(linear_to_srgb(c01.x), linear_to_srgb(c01.y), linear_to_srgb(c01.z)) * 255.0 + 0.5);
}

@compute @workgroup_size(16, 16)
fn light_shade(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= SP_.width || gid.y >= SP_.height) { return; }
  let i = gid.y * SP_.width + gid.x;
  if (i >= SP_.n || i >= arrayLength(&out_px)) { return; }
  let total = agg_u[i];
  if (total == 0u) {
    out_px[i] = 0u;
    return;
  }
  let ncat = min(SP_.ncat, 256u);
  let base = i * SP_.ncat;
  var dir = vec2<f32>(0.0);
  var chroma = 0.0;
  if (SP_.shading == 1u || SP_.shading == 3u) {
    // Dominant category (first of the largest) and its purity.
    var best = 0u;
    var kmax = 0u;
    if (SP_.shading == 3u) {
      // Summary planes: totals minus the largest count, then the dominant category.
      let other = select(total, cat_count(SP_.n + i), SP_.n + i < cat_len());
      best = total - min(other, total);
      kmax = min(select(0u, cat_count(2u * SP_.n + i), 2u * SP_.n + i < cat_len()), max(ncat, 1u) - 1u);
    } else {
      for (var k = 0u; k < ncat; k = k + 1u) {
        let j = base + k;
        if (j >= cat_len()) { break; }
        let c = cat_count(j);
        if (c > best) { best = c; kmax = k; }
      }
    }
    var s = 1.0;
    if (ncat >= 2u) {
      let floor_p = 1.0 / f32(ncat);
      s = clamp((f32(best) / f32(total) - floor_p) / (1.0 - floor_p), 0.0, 1.0);
    }
    let w = kmax * 4u;
    if (w + 2u < arrayLength(&lut)) {
      dir = vec2<f32>(bitcast<f32>(lut[w]), bitcast<f32>(lut[w + 1u]));
      chroma = bitcast<f32>(lut[w + 2u]) * s;
    }
  } else {
    // Normalised entropy of the category shares, then the colormap at it.
    var e = 0.0;
    if (SP_.shading == 4u) {
      // Summary plane: the entropy in 12 bits.
      let q = select(0u, cat_count(SP_.n + i), SP_.n + i < cat_len());
      e = f32(min(q, ENTROPY_SCALE)) / f32(ENTROPY_SCALE);
    } else {
      var h = 0.0;
      let n = f32(total);
      for (var k = 0u; k < ncat; k = k + 1u) {
        let j = base + k;
        if (j >= cat_len()) { break; }
        let c = cat_count(j);
        if (c > 0u) {
          let p = f32(c) / n;
          h = h - p * log(p);
        }
      }
      if (ncat >= 2u) { e = clamp(h / log(f32(ncat)), 0.0, 1.0); }
    }
    let ab = rgb_to_ab(floor(lut_color(e) * 255.0 + 0.5));
    chroma = length(ab);
    if (chroma > 0.0) { dir = ab / chroma; }
  }
  let t = clamp(normalized(f32(total)), 0.0, 1.0);
  let l = SP_.light_lo + (SP_.light_hi - SP_.light_lo) * t;
  out_px[i] = pack_px(oklch_px(l, dir, chroma), SP_.alpha);
}

// Shared helpers concatenated into modules that use them (see crates/datashader-wgsl/src/lib.rs).

// Order-preserving float -> u32 key: unsigned comparison of keys matches float comparison.
fn f2key(f: f32) -> u32 {
  let b = bitcast<u32>(f);
  return select(b ^ 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

fn key2f(k: u32) -> f32 {
  return bitcast<f32>(select(~k, k ^ 0x80000000u, (k & 0x80000000u) != 0u));
}

// \`v != v\` is not a reliable NaN test: compilers may assume floats are never NaN and fold it
// away (NVIDIA's Vulkan driver does), so test the bits.
fn is_nan(v: f32) -> bool {
  return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u;
}
`;

export const SPREAD_WGSL = `// GPU spread, dynspread and the final present pass for datashader-js.
//
// Image pipeline (all on the device, no readback):
//   shade -> packed straight-alpha RGBA (u32, datashader's layout r | g << 8 | b << 16 | a << 24)
//         -> [spread] -> present (background compositing, premultiply, write the target texture)
// Datashader applies set_background after spread, so spread never sees the background.
//
// Spread is a gather: each output pixel composites the sources inside its stencil in the same
// order datashader's scatter kernel visits them (source pixels in row-major order), which makes
// the order-dependent 'over', 'saturate' and 'source' operators identical.
//
// The storage texture format cannot be an override: hosts replace \`rgba8unorm\` in the
// \`out_tex\` declaration with the target's format (see SPREAD_TEXTURE_DECL in the crate).

const SPREAD_MAX_PX = 16;

struct SpP {
  n: u32,
  width: u32,
  height: u32,
  px_fixed: u32,    // px used when dyn == 0
  how: u32,         // 0 over, 1 add, 2 saturate, 3 source
  square: u32,      // 1 for the square stencil
  max_px: u32,      // dynspread upper bound (<= SPREAD_MAX_PX)
  dyn: u32,         // 1: px comes from px_buf[0] (dynspread)
  threshold: f32,
  has_bg: u32,
  premul: u32,
  row0: u32,        // first image row of this band (bands keep each submission short)
  bg: vec4<f32>,
  rows: u32,        // rows in this band
  _p1: u32, _p2: u32, _p3: u32,
};
@group(0) @binding(0) var<uniform> SPP: SpP;
@group(0) @binding(1) var<storage, read_write> src_px: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_px: array<u32>;
// px_buf[0] = chosen px; px_buf[1 + 2*(px-1)] = non-empty count, [2 + 2*(px-1)] = has-neighbour
// count for candidate px = 1..max_px (radius 2*px, datashader's _rgb_density argument).
@group(0) @binding(3) var<storage, read_write> px_buf: array<atomic<u32>>;
@group(0) @binding(4) var out_tex: texture_storage_2d<rgba8unorm, write>;

fn alpha_of(p: u32) -> u32 { return (p >> 24u) & 255u; }

fn unpack(p: u32) -> vec4<f32> {
  return vec4<f32>(f32(p & 255u), f32((p >> 8u) & 255u), f32((p >> 16u) & 255u), f32((p >> 24u) & 255u)) / 255.0;
}

// combine_scaled: truncate each channel of r * 255 and clamp to 255.
fn pack(c: vec4<f32>) -> u32 {
  let q = vec4<u32>(min(c * 255.0, vec4<f32>(255.0)));
  return q.x | (q.y << 8u) | (q.z << 16u) | (q.w << 24u);
}

fn composite(s: u32, d: u32) -> u32 {
  let sc = unpack(s);
  let dc = unpack(d);
  let sa = sc.w;
  let da = dc.w;
  if (SPP.how == 3u) { return select(d, s, alpha_of(s) != 0u); }
  var a = 0.0;
  var rgb = vec3<f32>(0.0);
  if (SPP.how == 0u) {
    let factor = 1.0 - sa;
    a = sa + da * factor;
    if (a == 0.0) { return 0u; }
    rgb = (sc.xyz * sa + dc.xyz * da * factor) / a;
  } else if (SPP.how == 1u) {
    a = min(1.0, sa + da);
    if (a == 0.0) { return 0u; }
    rgb = (sc.xyz * sa + dc.xyz * da) / a;
  } else {
    a = min(1.0, sa + da);
    if (a == 0.0) { return 0u; }
    let factor = min(sa, 1.0 - da);
    rgb = (sc.xyz * factor + dc.xyz * da) / a;
  }
  return pack(vec4<f32>(rgb, a));
}

// Datashader's _circle_mask(r): sqrt(dx^2 + dy^2) <= r + 0.5, compared in squared form.
fn in_stencil(dx: i32, dy: i32, px: i32) -> bool {
  if (SPP.square == 1u) { return true; }
  let lim = f32(px) + 0.5;
  return f32(dx * dx + dy * dy) <= lim * lim;
}

// Gather spread: output (X, Y) composites the sources (y, x) with |dy|, |dx| <= px in row-major
// source order, skipping transparent sources and starting from 0 (transparent), as the scatter
// kernel does against a zero-initialised buffer. The loops walk dy then dx ascending, which is
// that source order.

@compute @workgroup_size(16, 16)
fn spread(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= SPP.width || gid.y >= SPP.rows) { return; }
  let row = SPP.row0 + gid.y;
  if (row >= SPP.height) { return; }
  let i = row * SPP.width + gid.x;
  if (i >= SPP.n || i >= arrayLength(&dst_px) || i >= arrayLength(&src_px)) { return; }
  var px = i32(SPP.px_fixed);
  if (SPP.dyn == 1u) { px = i32(atomicLoad(&px_buf[0])); }
  px = min(px, SPREAD_MAX_PX);
  let X = i32(gid.x);
  let Y = i32(row);
  let W = i32(SPP.width);
  let H = i32(SPP.height);
  var acc = 0u;
  if (px <= 0) {
    dst_px[i] = src_px[i];
    return;
  }
  // Bounded: at most (2 * SPREAD_MAX_PX + 1)^2 iterations.
  for (var dy = -SPREAD_MAX_PX; dy <= SPREAD_MAX_PX; dy = dy + 1) {
    if (dy < -px || dy > px) { continue; }
    let y = Y + dy;
    if (y < 0 || y >= H) { continue; }
    for (var dx = -SPREAD_MAX_PX; dx <= SPREAD_MAX_PX; dx = dx + 1) {
      if (dx < -px || dx > px) { continue; }
      let x = X + dx;
      if (x < 0 || x >= W) { continue; }
      // The source at (y, x) writes to (Y, X) through mask[Y - y + px, X - x + px], which is
      // symmetric, so the stencil test uses the offset.
      if (!in_stencil(dx, dy, px)) { continue; }
      let s = src_px[u32(y * W + x)];
      if (alpha_of(s) == 0u) { continue; }
      acc = select(composite(s, acc), s, acc == 0u);
    }
  }
  dst_px[i] = acc;
}

// Density pass for dynspread, image form (_rgb_density(arr, px * 2)): for each candidate px,
// a non-empty pixel counts, and it has a neighbour when another non-empty pixel lies in the
// square of half-width 2 * px around it. One thread per pixel, loops bounded by 2 * max_px.

@compute @workgroup_size(16, 16)
fn density(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= SPP.width || gid.y >= SPP.rows) { return; }
  let row = SPP.row0 + gid.y;
  if (row >= SPP.height) { return; }
  let i = row * SPP.width + gid.x;
  if (i >= SPP.n || i >= arrayLength(&src_px)) { return; }
  if (alpha_of(src_px[i]) == 0u) { return; }
  let X = i32(gid.x);
  let Y = i32(row);
  let W = i32(SPP.width);
  let H = i32(SPP.height);
  let maxp = i32(min(SPP.max_px, SPREAD_MAX_PX));
  for (var px = 1; px <= SPREAD_MAX_PX; px = px + 1) {
    if (px > maxp) { break; }
    atomicAdd(&px_buf[u32(1 + 2 * (px - 1))], 1u);
    let r = 2 * px;
    var neighbors = 0u;
    // Bounded by (4 * SPREAD_MAX_PX + 1)^2; stops at the second hit like the reference.
    for (var y = max(0, Y - r); y < min(Y + r + 1, H); y = y + 1) {
      for (var x = max(0, X - r); x < min(X + r + 1, W); x = x + 1) {
        if (alpha_of(src_px[u32(y * W + x)]) != 0u) {
          neighbors = neighbors + 1u;
          if (neighbors > 1u) { break; }
        }
      }
      if (neighbors > 1u) { break; }
    }
    if (neighbors > 1u) { atomicAdd(&px_buf[u32(2 + 2 * (px - 1))], 1u); }
  }
}

// Selection: datashader's loop. density = has_neighbors / cnt (inf when cnt == 0); the first px
// with density > threshold stops the search and px - 1 is used; otherwise max_px.

@compute @workgroup_size(1)
fn choose_px() {
  var chosen = 0u;
  let maxp = min(SPP.max_px, SPREAD_MAX_PX);
  for (var px = 1u; px <= SPREAD_MAX_PX; px = px + 1u) {
    if (px > maxp) { break; }
    chosen = px;
    let cnt = atomicLoad(&px_buf[1u + 2u * (px - 1u)]);
    let nb = atomicLoad(&px_buf[2u + 2u * (px - 1u)]);
    // Empty image: density is infinity, which exceeds every threshold.
    var exceeds = true;
    if (cnt > 0u) { exceeds = f32(nb) / f32(cnt) > SPP.threshold; }
    if (exceeds) {
      chosen = px - 1u;
      break;
    }
  }
  atomicStore(&px_buf[0], chosen);
}

// Present: composite over the background (tf.set_background, 'over' onto an opaque colour),
// premultiply for the swapchain when asked, and write the target texture. Row 0 of the packed
// image is y_min, drawn at the bottom of the texture.

@compute @workgroup_size(16, 16)
fn present(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= SPP.width || gid.y >= SPP.height) { return; }
  let src_row = SPP.height - 1u - gid.y;
  let i = src_row * SPP.width + gid.x;
  if (i >= SPP.n || i >= arrayLength(&src_px)) { return; }
  let c = unpack(src_px[i]);
  var rgb = c.xyz;
  var a = c.w;
  if (SPP.has_bg == 1u) {
    // set_background composites the image over the background; an empty pixel becomes the
    // background itself, and the result is opaque.
    rgb = rgb * a + SPP.bg.xyz * (1.0 - a);
    a = 1.0;
  } else if (SPP.premul == 1u) {
    rgb = rgb * a;
  }
  textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(rgb, a));
}
`;

export const SELECT_WGSL = `// Spatial selection kernels: the rows of resident points inside a box, a circle or a polygon,
// written into a bitmask (bit i of u32 word i / 32 is row i, the layout of datashader-core's
// Selection). Shared by datashader-js (WebGPU) and datashader-wgpu (native).
//
// Points are the f32 offsets from the origin of aggregate.wgsl, with their f32 residuals when
// the host has them. Query coordinates are split the same way (hi + lo, relative to the
// origin), so each comparison is (point hi - query hi) + (point lo - query lo): exact enough to
// agree with datashader-core's f64 tests except for points within f32 rounding of the boundary.
//
// One thread per row. A workgroup collects its 256 bits in workgroup memory and ORs each
// non-zero word into the mask once, so a dense selection costs 8 global atomics per workgroup
// and an empty one none. Hosts clear the mask first, or keep it to add to a selection.

// Layout (64 bytes) must match the hosts: \`SelectParams\` in datashader-wgpu, \`gpu_select.js\`.
struct Params {
  n: u32,       // rows in this chunk
  offset: u32,  // first row of the chunk; a multiple of 32
  flags: u32,
  nedges: u32,
  // box: (x0, y0, x1, y1); circle: (cx, cy, unused, r * r). Relative to the origin.
  a: vec4<f32>,
  // f32 residuals of \`a\`: the f64 value is a + a_lo.
  a_lo: vec4<f32>,
  // Polygon strips: strip of y is floor((y - sy0) * sscale), clamped to 0..nstrips - 1.
  nstrips: u32, sy0: f32, sscale: f32,
  zero: u32,    // always 0, see opaque()
};

// Read the point residuals in \`lo\`.
const PRECISE: u32 = 2u;
// Most polygon edges a query may have; also bounds the per-point loop.
const MAX_EDGES: u32 = 65536u;
const WORKGROUP: u32 = 256u;

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> xs: array<f32>;
@group(0) @binding(2) var<storage, read> ys: array<f32>;
// (x, y) residuals per point; a placeholder unless PRECISE.
@group(0) @binding(3) var<storage, read> lo: array<vec2<f32>>;
// Polygon edges, two vec4 each: (ax, ay, by, bx - ax) and (ax_lo, ay_lo, by_lo, by - ay), with
// ay <= by. A placeholder for box and circle.
@group(0) @binding(4) var<storage, read> edges: array<vec4<f32>>;
// nstrips + 1 offsets into the edge ids that follow them: strip s lists the edges whose y range
// (plus a margin) overlaps it. A placeholder for box and circle.
@group(0) @binding(5) var<storage, read> strips: array<u32>;
@group(0) @binding(6) var<storage, read_write> mask: array<atomic<u32>>;

var<workgroup> bits: array<atomic<u32>, 8>;

struct Point {
  ok: bool,
  p: vec2<f32>,
  r: vec2<f32>,
};

// Row g's offset and residual; not ok for rows past the chunk or the buffers and NaN points.
fn load(g: u32, i: u32) -> Point {
  var pt: Point;
  if (i >= P.n || g >= arrayLength(&xs) || g >= arrayLength(&ys)) { return pt; }
  pt.p = vec2<f32>(xs[g], ys[g]);
  if (is_nan(pt.p.x) || is_nan(pt.p.y)) { return pt; }
  if ((P.flags & PRECISE) != 0u && g < arrayLength(&lo)) {
    pt.r = lo[g];
  }
  pt.ok = true;
  return pt;
}

// \`v\`, hidden from the optimizer. Metal compiles with fast math, which may rewrite
// (p - q) + (r - q_lo) as (p + r) - (q + q_lo) and so drop the residuals: points up to an f32
// ulp of the offsets away from the boundary then land on the wrong side. XOR with a uniform the
// compiler cannot know is zero keeps each difference as computed.
fn opaque(v: f32) -> f32 {
  return bitcast<f32>(bitcast<u32>(v) ^ P.zero);
}

// Point minus query coordinate (hi, lo), to about 48 bits.
fn diff(p: f32, r: f32, q: f32, q_lo: f32) -> f32 {
  return opaque(p - q) + opaque(r - q_lo);
}

fn in_box(pt: Point) -> bool {
  return diff(pt.p.x, pt.r.x, P.a.x, P.a_lo.x) >= 0.0 && diff(pt.p.x, pt.r.x, P.a.z, P.a_lo.z) <= 0.0
      && diff(pt.p.y, pt.r.y, P.a.y, P.a_lo.y) >= 0.0 && diff(pt.p.y, pt.r.y, P.a.w, P.a_lo.w) <= 0.0;
}

fn in_circle(pt: Point) -> bool {
  let dx = diff(pt.p.x, pt.r.x, P.a.x, P.a_lo.x);
  let dy = diff(pt.p.y, pt.r.y, P.a.y, P.a_lo.y);
  return dx * dx + dy * dy <= P.a.w;
}

// Even-odd rule with datashader-core's half-open crossing test: the ray towards +x crosses
// upward edge (a, b) when ay <= y < by and the point is left of it.
fn in_polygon(pt: Point) -> bool {
  if (P.nstrips == 0u) { return false; }
  let s = min(u32(max(floor((pt.p.y - P.sy0) * P.sscale), 0.0)), P.nstrips - 1u);
  if (s + 1u >= arrayLength(&strips)) { return false; }
  let ne = min(min(P.nedges, MAX_EDGES), arrayLength(&edges) / 2u);
  let end = min(strips[s + 1u], arrayLength(&strips));
  let start = min(strips[s], end);
  var inside = false;
  for (var k = start; k < end && k - start < MAX_EDGES; k++) {
    let e = strips[k];
    if (e >= ne) { continue; }
    let h = edges[2u * e];
    let l = edges[2u * e + 1u];
    let ty = diff(pt.p.y, pt.r.y, h.y, l.y);
    let tb = diff(pt.p.y, pt.r.y, h.z, l.z);
    if (ty >= 0.0 && tb < 0.0) {
      let tx = diff(pt.p.x, pt.r.x, h.x, l.x);
      if (h.w * ty - tx * l.w > 0.0) { inside = !inside; }
    }
  }
  return inside;
}

// Collects the workgroup's bits and ORs them into the mask. Called in uniform control flow.
fn flush(sel: bool, lid: u32, first: u32) {
  if (sel) {
    atomicOr(&bits[lid / 32u], 1u << (lid % 32u));
  }
  workgroupBarrier();
  if (lid < WORKGROUP / 32u) {
    let w = atomicLoad(&bits[lid]);
    let word = first / 32u + lid;
    if (w != 0u && word < arrayLength(&mask)) {
      atomicOr(&mask[word], w);
    }
  }
}

// Workgroups may be dispatched in 2D to stay under the per-dimension limit.
fn first_row(wid: vec3<u32>, nw: vec3<u32>) -> u32 {
  return (wid.y * nw.x + wid.x) * WORKGROUP;
}

@compute @workgroup_size(WORKGROUP)
fn select_box(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
              @builtin(local_invocation_index) lid: u32) {
  let i0 = first_row(wid, nw);
  let pt = load(P.offset + i0 + lid, i0 + lid);
  flush(pt.ok && in_box(pt), lid, P.offset + i0);
}

@compute @workgroup_size(WORKGROUP)
fn select_radius(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
                 @builtin(local_invocation_index) lid: u32) {
  let i0 = first_row(wid, nw);
  let pt = load(P.offset + i0 + lid, i0 + lid);
  flush(pt.ok && in_circle(pt), lid, P.offset + i0);
}

@compute @workgroup_size(WORKGROUP)
fn select_polygon(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
                  @builtin(local_invocation_index) lid: u32) {
  let i0 = first_row(wid, nw);
  let pt = load(P.offset + i0 + lid, i0 + lid);
  flush(pt.ok && in_polygon(pt), lid, P.offset + i0);
}

// Shared helpers concatenated into modules that use them (see crates/datashader-wgsl/src/lib.rs).

// Order-preserving float -> u32 key: unsigned comparison of keys matches float comparison.
fn f2key(f: f32) -> u32 {
  let b = bitcast<u32>(f);
  return select(b ^ 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

fn key2f(k: u32) -> f32 {
  return bitcast<f32>(select(~k, k ^ 0x80000000u, (k & 0x80000000u) != 0u));
}

// \`v != v\` is not a reliable NaN test: compilers may assume floats are never NaN and fold it
// away (NVIDIA's Vulkan driver does), so test the bits.
fn is_nan(v: f32) -> bool {
  return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u;
}
`;

export const WHERE_WGSL = `// Predicate selection on a resident column: the rows whose value passes a test, written into a
// bitmask (bit i of u32 word i / 32 is row i, as in select.wgsl). Shared by datashader-js
// (WebGPU) and datashader-wgpu (native).
//
// The column is raw 32-bit words, either f32 values or i32 category codes. Every test compares
// order-preserving u32 keys of those words (see \`key\`), never floats, so subnormals cannot be
// flushed to zero and -0 equals +0, as in datashader-core's f64 comparisons. Hosts turn a
// threshold into the inclusive key range of the values that pass (\`f32_key_range\`/\`i32_key_range\`
// in datashader-wgsl, \`f32KeyRange\`/\`i32KeyRange\` in gpu_select.js), which makes the result exact.
//
// One thread per mask word: it tests 32 rows and writes the word, so no atomics are needed.
// The mask is fully overwritten for the rows of the chunk.

// Layout (32 bytes) must match the hosts: \`WhereParams\` in datashader-wgpu, \`gpu_select.js\`.
struct Params {
  n: u32,       // rows in this chunk
  offset: u32,  // first row of the chunk; a multiple of 32
  mode: u32,
  flags: u32,
  lo: u32,      // inclusive key range for RANGE
  hi: u32,
  nmembers: u32,
  _p0: u32,
};

// Keys in [lo, hi].
const RANGE: u32 = 0u;
// Keys in the sorted \`members\` list.
const IN: u32 = 1u;
// f32 NaN.
const ISNAN: u32 = 2u;
const NOTNAN: u32 = 3u;
// \`flags\` bit: the column holds i32 codes rather than f32 values.
const INT: u32 = 1u;
// Most members of an IN test; also bounds the binary search to 17 steps.
const MAX_MEMBERS: u32 = 65536u;
const WORKGROUP: u32 = 256u;

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> column: array<u32>;
// Sorted keys of an IN test; a placeholder otherwise.
@group(0) @binding(2) var<storage, read> members: array<u32>;
@group(0) @binding(3) var<storage, read_write> mask: array<u32>;

// Order-preserving key of an f32 (with -0 mapped to +0) or i32 bit pattern. NaNs of either
// sign land outside the keys of -inf..+inf, so no range of ordinary values contains them.
fn key(w: u32) -> u32 {
  if ((P.flags & INT) != 0u) {
    return w ^ 0x80000000u;
  }
  if (w == 0x80000000u) {
    return 0x80000000u;
  }
  if ((w & 0x80000000u) != 0u) {
    return ~w;
  }
  return w | 0x80000000u;
}

fn is_member(k: u32) -> bool {
  let m = min(min(P.nmembers, MAX_MEMBERS), arrayLength(&members));
  var lo = 0u;
  var hi = m;
  for (var step = 0u; step < 17u && lo < hi; step++) {
    let mid = (lo + hi) / 2u;
    let v = members[mid];
    if (v == k) {
      return true;
    }
    if (v < k) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }
  return false;
}

fn test(w: u32) -> bool {
  switch P.mode {
    case RANGE: {
      let k = key(w);
      return P.lo <= k && k <= P.hi;
    }
    case IN: {
      return is_member(key(w));
    }
    case ISNAN: {
      return (P.flags & INT) == 0u && (w & 0x7fffffffu) > 0x7f800000u;
    }
    case NOTNAN: {
      return (P.flags & INT) != 0u || (w & 0x7fffffffu) <= 0x7f800000u;
    }
    default: {
      return false;
    }
  }
}

@compute @workgroup_size(WORKGROUP)
fn select_where(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
                @builtin(local_invocation_index) lid: u32) {
  // Workgroups may be dispatched in 2D to stay under the per-dimension limit.
  let word = (wid.y * nw.x + wid.x) * WORKGROUP + lid;
  let first = word * 32u;
  if (first >= P.n) { return; }
  let out = P.offset / 32u + word;
  if (out >= arrayLength(&mask)) { return; }
  let count = min(P.n - first, 32u);
  var bits = 0u;
  for (var j = 0u; j < count; j++) {
    let g = P.offset + first + j;
    if (g < arrayLength(&column) && test(column[g])) {
      bits |= 1u << j;
    }
  }
  mask[out] = bits;
}
`;

export const WINDOW_WGSL = `// Time-window selection on a resident timestamp column: the rows with lo <= t <= hi, written
// into a bitmask (bit i of u32 word i / 32 is row i, as in where.wgsl). Shared by datashader-js
// (WebGPU) and datashader-wgpu (native).
//
// Timestamps are int64 (a count of seconds, milliseconds, microseconds or nanoseconds since the
// Unix epoch). WGSL has no 64-bit integers, so the column is stored as two u32 planes, the low
// and the high word of each value, each the size of a coordinate column. A value compares as the
// pair (hi ^ 0x80000000, lo) in lexicographic order, which is the order of the signed 64-bit
// values, so the test is exact over the whole int64 range and agrees bit for bit with
// datashader-core's integer comparison. Hosts turn a half-open window [t0, t1) into the
// inclusive keys of t0 and t1 - 1 (\`window_keys\` in datashader-wgsl, \`windowBounds\` and
// \`timeKey\` in datashader-js time.js).
//
// One thread per mask word: it tests 32 rows. With AND or AND_NOT the word is combined with
// the mask already there (a selection uploaded first), so a window and a selection filter an
// aggregation together without a round trip through the CPU.

// Layout (32 bytes) must match the hosts: \`WindowParams\` in datashader-wgpu, gpu_window.js.
struct Params {
  n: u32,       // rows in this chunk
  offset: u32,  // first row of the chunk; a multiple of 32
  flags: u32,
  _p0: u32,
  lo: vec2<u32>,  // key of the inclusive lower bound: (low word, high word ^ 0x80000000)
  hi: vec2<u32>,  // key of the inclusive upper bound
};

// Keep only the rows whose bit is already set in the mask.
const AND: u32 = 1u;
// Keep only the rows whose bit is clear in the mask.
const AND_NOT: u32 = 2u;
const WORKGROUP: u32 = 256u;

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> times_lo: array<u32>;
@group(0) @binding(2) var<storage, read> times_hi: array<u32>;
@group(0) @binding(3) var<storage, read_write> mask: array<u32>;

// a <= b for keys (low word, high word).
fn key_le(a: vec2<u32>, b: vec2<u32>) -> bool {
  return a.y < b.y || (a.y == b.y && a.x <= b.x);
}

@compute @workgroup_size(WORKGROUP)
fn select_window(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
                 @builtin(local_invocation_index) lid: u32) {
  // Workgroups may be dispatched in 2D to stay under the per-dimension limit.
  let word = (wid.y * nw.x + wid.x) * WORKGROUP + lid;
  let first = word * 32u;
  if (first >= P.n) { return; }
  let out = P.offset / 32u + word;
  if (out >= arrayLength(&mask)) { return; }
  let count = min(P.n - first, 32u);
  var bits = 0u;
  for (var j = 0u; j < count; j++) {
    let g = P.offset + first + j;
    if (g < arrayLength(&times_lo) && g < arrayLength(&times_hi)) {
      let k = vec2<u32>(times_lo[g], times_hi[g] ^ 0x80000000u);
      if (key_le(P.lo, k) && key_le(k, P.hi)) {
        bits |= 1u << j;
      }
    }
  }
  if ((P.flags & AND) != 0u) {
    bits &= mask[out];
  } else if ((P.flags & AND_NOT) != 0u) {
    bits &= ~mask[out];
  }
  mask[out] = bits;
}
`;

export const LABEL_WGSL = `// Live labeling: write \`label\` into the resident category codes of every row a mask selects
// (bit i of u32 word i / 32 is row i, as in select.wgsl). Shared by datashader-js (WebGPU) and
// datashader-wgpu (native); datashader-core's \`assign_label\` is the reference.
//
// One thread per mask word: it writes up to 32 codes and touches nothing else, so no atomics
// are needed and the points are never re-uploaded.

// Layout (16 bytes) must match the hosts: \`LabelParams\` in datashader-wgpu, \`gpu_label.js\`.
struct Params {
  n: u32,       // rows in this chunk
  offset: u32,  // first row of the chunk; a multiple of 32
  label: u32,   // the i32 label's bits
  _p0: u32,
};

const WORKGROUP: u32 = 256u;

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> mask: array<u32>;
@group(0) @binding(2) var<storage, read_write> codes: array<u32>;

@compute @workgroup_size(WORKGROUP)
fn assign_label(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
                @builtin(local_invocation_index) lid: u32) {
  let word = (wid.y * nw.x + wid.x) * WORKGROUP + lid;
  let first = word * 32u;
  if (first >= P.n) { return; }
  let w = P.offset / 32u + word;
  if (w >= arrayLength(&mask)) { return; }
  let count = min(P.n - first, 32u);
  // Bits past the chunk's rows are dropped, so a stray tail bit in the last word is ignored.
  var bits = mask[w];
  if (count < 32u) { bits &= (1u << count) - 1u; }
  for (var j = 0u; j < 32u && bits != 0u; j++) {
    let b = firstTrailingBit(bits);
    let g = P.offset + first + b;
    if (g < arrayLength(&codes)) { codes[g] = P.label; }
    bits &= bits - 1u;
  }
}
`;

export const WORKGROUP = 256;
export const ENTROPY_SCALE = 4095;
export const SUM_STRIDE = 5;
export const MIX_ENTROPY = 0;
export const MIX_PURITY = 1;
export const MIX_PREDOMINANCE = 2;
export const MIX_ENTROPY_SUMMARY = 3;
export const FLAG_HAS_VALUES = 1;
export const FLAG_PRECISE = 2;
export const FLAG_MASK = 4;
export const FLAG_MASK_INVERT = 8;
export const FLAG_MASK_CATEGORY = 16;
export const FLAG_QUANT = 32;
export const FLAG_ROWS = 64;
export const FLAG_ORDER = 128;
export const FIXED_BITS = 62;
export const HIST_BINS = 65536;
export const SHADE_STATS_LEN = 20;
export const SPREAD_MAX_PX = 16;
export const SELECT_MAX_EDGES = 65536;
export const SELECT_MAX_STRIPS = 4096;
export const WHERE_RANGE = 0;
export const WHERE_IN = 1;
export const WHERE_ISNAN = 2;
export const WHERE_NOTNAN = 3;
export const WHERE_FLAG_INT = 1;
export const WHERE_MAX_MEMBERS = 65536;
export const WINDOW_AND = 1;
export const WINDOW_AND_NOT = 2;
export const SPREAD_TEXTURE_DECL = 'texture_storage_2d<rgba8unorm, write>';
