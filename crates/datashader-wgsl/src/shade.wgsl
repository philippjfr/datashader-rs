// GPU shading for datashader-js: transfer function, eq_hist and colormap lookup on the device.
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

fn f2key(f: f32) -> u32 {
  let b = bitcast<u32>(f);
  return select(b ^ 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}
fn key2f(k: u32) -> f32 {
  return bitcast<f32>(select(~k, k ^ 0x80000000u, (k & 0x80000000u) != 0u));
}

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

fn eq_lookup(v: f32) -> f32 {
  let n = u32(table[(2 * HIST_BINS)]);
  if (n == 0u) { return 0.0; }
  let x = v;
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

fn lut_color(t: f32) -> vec3<f32> {
  let pos = clamp(t, 0.0, 1.0) * 255.0;
  let k = min(u32(floor(pos)), 254u);
  let w = pos - f32(k);
  let a = lut[k];
  let b = lut[k + 1u];
  let ca = vec3<f32>(f32(a & 255u), f32((a >> 8u) & 255u), f32((a >> 16u) & 255u));
  let cb = vec3<f32>(f32(b & 255u), f32((b >> 8u) & 255u), f32((b >> 16u) & 255u));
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
fn ckey_at(k: u32) -> u32 { return lut[k]; }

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
    let p = ckey_at(k);
    acc = acc + c * vec3<f32>(f32(p & 255u), f32((p >> 8u) & 255u), f32((p >> 16u) & 255u));
    wsum = wsum + c;
    pacc = pacc + vec3<f32>(f32(p & 255u), f32((p >> 8u) & 255u), f32((p >> 16u) & 255u));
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
      e = f32(min(q, 4095u)) / 4095.0;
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
