// Point aggregation kernels, shared by the browser host (datashader-js) and the native wgpu host
// (datashader-wgpu). One thread per point of a chunk; every entry point uses the same bind group.
//
// Coordinates are f32 offsets from an f64 origin (hi), optionally with the f32 residual of that
// rounding (lo) for views narrower than the f32 spacing of the hi part. With QUANT they are u16
// codes instead (datashader_core::quant), and with ROWS a subset of the rows at full precision.
// Bounds-checked indices and no loops, so a dispatch is O(points) whatever the data.

// Layout (80 bytes) must match the hosts: `Params` in datashader-wgpu, `aggregateGpu` in datashader.js.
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
  // QUANT only: word of `aux` where the refined-tile bitmask starts (the point count), and
  // the f32 bits of the quantization step on each axis.
  flags: u32, tiles: u32, qstep_x: u32, qstep_y: u32,
};

// count counts non-NaN values instead of points, like ds.count('col').
const HAS_VALUES: u32 = 1u;
// Read the coordinate residuals in `lo`.
const PRECISE: u32 = 2u;
// Aggregate only the rows whose bit in `mask` is set (with MASK_INVERT, only those whose bit is
// clear), so a selection is drawn or aggregated without touching the point buffers.
const MASK: u32 = 4u;
const MASK_INVERT: u32 = 8u;
// count_cat with the mask bit as the category instead of `codes`: [cell][unselected, selected].
// The host sets ncat = 2; MASK and MASK_INVERT still filter.
const MASK_CATEGORY: u32 = 16u;
// Coordinates are `aux[g] = qx | qy << 16`, dequantized as f32(q) * step; points in a tile whose
// bit is set in the bitmask at aux[P.tiles..] are skipped (a ROWS pass bins them instead).
const QUANT: u32 = 32u;
// Point i of xs, ys and lo is row aux[i] of vs, codes and mask: refined rows at full precision.
const ROWS: u32 = 64u;
// Thread i takes point codes[P.offset + i] instead of point P.offset + i: the summary kernels
// bind the rows ordered by category (datashader_core::category_passes) in place of the codes.
const ORDER: u32 = 128u;
// Never set by the hosts: `P.flags & ZERO` is 0 at run time but unknown to the compiler, see
// opaque().
const ZERO: u32 = 0x80000000u;

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> xs: array<f32>;
@group(0) @binding(2) var<storage, read> ys: array<f32>;
// A placeholder when the points have no values. color_sum reads the colour key here instead:
// r, g, b of category k (0 to 255) at 3k, 3k + 1 and 3k + 2.
@group(0) @binding(3) var<storage, read> vs: array<f32>;
// Category codes as u32; negative codes wrap to large values and are skipped by `k >= ncat`.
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

// `v`, hidden from the optimizer. Metal compiles with fast math, which may rewrite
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

// Whether point g has a value that is not NaN; also bounds-checks g against `vs`.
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
// Entropy planes: totals (counted first with `count` over all the ordered rows), -sum p ln p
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
