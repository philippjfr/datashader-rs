// GPU shading for datashader.js: transfer function, eq_hist and colormap lookup entirely on
// the device, drawing to a WebGPU canvas. Imported by datashader.js, which owns the context.
//
// Pipeline per frame (all in one command buffer, no readback):
//   1. reduce:   min / max of the unmasked cells (order-preserving u32 keys, atomic min/max)
//   2. hist:     histogram of offset data into HIST_BINS bins (eq_hist only)
//   3. scan:     one workgroup scans the bins, compacts non-empty bins into a CDF table and the
//                bin centers, and publishes the eq_hist output span
//   4. shade:    per pixel: transform, CDF lookup (binary search + lerp, like np.interp),
//                normalize by the span, LUT lookup with interpolation, write rgba8unorm
// The aggregate buffer is u32 (count) or f32 (NaN = empty). The layout is a flat
// height x width array so a trailing category axis can be added later.

export const HIST_BINS = 65536;
const WG = 256;
const SHADE_MAX_DISPATCH_X = 65535;

const HOW = { linear: 0, log: 1, cbrt: 2, eq_hist: 3 };

// Parameter block shared by every pass (uniform, 64 bytes).
const wgslCommon = (_format) => /* wgsl */ `
struct SP {
  n: u32,           // cells
  width: u32,
  height: u32,
  how: u32,         // 0 linear, 1 log, 2 cbrt, 3 eq_hist
  is_uint: u32,     // 1 for count aggregates (0 = empty), 0 for f32 (NaN = empty)
  has_span: u32,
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
  _unused2: u32,
};

@group(0) @binding(0) var<uniform> SP_: SP;
// read_write so the categorical totals pass can fill it; every other pass only reads.
@group(0) @binding(1) var<storage, read_write> agg_u: array<u32>;
@group(0) @binding(2) var<storage, read> agg_f: array<f32>;
// stats[0] = min key, stats[1] = max key (order-preserving keys of the raw values)
@group(0) @binding(3) var<storage, read_write> stats: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> hist: array<atomic<u32>>;
// table: [0, HIST_BINS) CDF per compact level (f32), [HIST_BINS, 2 HIST_BINS) level centers (f32),
// [2 HIST_BINS] = level count, [2 HIST_BINS + 1] = eq_hist span lo, [2 HIST_BINS + 2] = span hi
@group(0) @binding(5) var<storage, read_write> table: array<f32>;
@group(0) @binding(6) var<storage, read> lut: array<u32>;   // 256 packed rgb (r | g << 8 | b << 16)
// Packed straight-alpha RGBA (r | g << 8 | b << 16 | a << 24), row 0 = y_min. The spread and
// present passes (datashader_gpu_spread.js) consume it, so shading never touches the target.
@group(0) @binding(7) var<storage, read_write> out_px: array<u32>;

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
  return hi - lo < ${HIST_BINS}.0;
}
fn cell_index(gid: vec3<u32>, nw: vec3<u32>) -> u32 {
  return gid.y * nw.x * ${WG}u + gid.x;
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
  let n = u32(table[${2 * HIST_BINS}u]);
  if (n == 0u) { return 0.0; }
  let x = v;
  let first = table[${HIST_BINS}u];
  let last = table[${HIST_BINS}u + n - 1u];
  if (n == 1u || x <= first) { return table[0]; }
  if (x >= last) { return table[n - 1u]; }
  // Binary search for the interval, bounded by log2(HIST_BINS) iterations.
  var a = 0u;
  var b = n - 1u;
  for (var it = 0u; it < 17u; it = it + 1u) {
    if (b - a <= 1u) { break; }
    let m = (a + b) >> 1u;
    if (table[${HIST_BINS}u + m] <= x) { a = m; } else { b = m; }
  }
  let xa = table[${HIST_BINS}u + a];
  let xb = table[${HIST_BINS}u + b];
  return table[a] + (table[b] - table[a]) * (x - xa) / (xb - xa);
}

// Normalized value in [0, 1] of cell i (raw already unmasked), following datashader's
// _interpolate. Shared by the colormap pass and the categorical alpha.
fn normalized(raw: f32) -> f32 {
  let vmin = key2f(atomicLoad(&stats[0]));
  let vmax = key2f(atomicLoad(&stats[1]));
  if (SP_.how == 3u) {
    let lo = table[${2 * HIST_BINS + 1}u];
    let hi = table[${2 * HIST_BINS + 2}u];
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
  if (SP_.has_span == 1u) {
    offset = SP_.span_lo;
    x = clamp(raw, SP_.span_lo, SP_.span_hi);
    lo = transform(SP_.span_lo, SP_.span_lo);
    hi = transform(SP_.span_hi, SP_.span_lo);
  } else {
    lo = transform(vmin, vmin);
    hi = transform(vmax, vmin);
  }
  let v = transform(x, offset);
  return select(1.0, (v - lo) / (hi - lo), hi > lo);
}

`;

// Pass 1: min / max over unmasked cells. A workgroup reduces in shared memory, then one
// thread per workgroup issues the global atomics.
const WGSL_REDUCE = /* wgsl */ `
var<workgroup> wmin: array<u32, ${WG}>;
var<workgroup> wmax: array<u32, ${WG}>;

@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32,
        @builtin(num_workgroups) nw: vec3<u32>) {
  let i = cell_index(gid, nw);
  var kmin = 0xFFFFFFFFu;
  var kmax = 0u;
  if (i < SP_.n && !is_masked(i)) {
    let k = f2key(raw_value(i));
    kmin = k;
    kmax = k;
  }
  wmin[li] = kmin;
  wmax[li] = kmax;
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s = s >> 1u) {
    if (li < s) {
      wmin[li] = min(wmin[li], wmin[li + s]);
      wmax[li] = max(wmax[li], wmax[li + s]);
    }
    workgroupBarrier();
  }
  if (li == 0u) {
    if (wmin[0] != 0xFFFFFFFFu) { atomicMin(&stats[0], wmin[0]); }
    if (wmax[0] != 0u) { atomicMax(&stats[1], wmax[0]); }
  }
}`;

// Pass 2: histogram of the offset data. Integers with a narrow range use exact bins
// (value - min), like datashader's _eq_hist_integer; otherwise HIST_BINS equal-width bins over
// [min, max] with the last bin closed, like numpy.histogram.
const WGSL_HIST = /* wgsl */ `
fn bin_of(v: f32, lo: f32, hi: f32) -> u32 {
  if (exact_hist()) {
    return min(u32(max(v - lo, 0.0)), ${HIST_BINS - 1}u);
  }
  let w = (hi - lo) / ${HIST_BINS}.0;
  if (!(w > 0.0)) { return 0u; }
  return min(u32(max(floor((v - lo) / w), 0.0)), ${HIST_BINS - 1}u);
}

@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = cell_index(gid, nw);
  if (i >= SP_.n || is_masked(i)) { return; }
  let lo = key2f(atomicLoad(&stats[0]));
  let hi = key2f(atomicLoad(&stats[1]));
  atomicAdd(&hist[bin_of(raw_value(i), lo, hi)], 1u);
}`;

// Pass 3: a single workgroup scans the bins. Each thread owns a contiguous run of bins:
// it counts its non-empty bins and its cell total, a shared-memory scan gives the running
// offsets, then it writes the compacted CDF and centers. Loops are bounded by the run length.
const WGSL_SCAN = /* wgsl */ `
const RUN: u32 = ${HIST_BINS / WG}u;
var<workgroup> sum_scan: array<u32, ${WG}>;
var<workgroup> lvl_scan: array<u32, ${WG}>;

@compute @workgroup_size(${WG})
fn main(@builtin(local_invocation_index) li: u32) {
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
  for (var off = 1u; off < ${WG}u; off = off << 1u) {
    var a = 0u;
    var b = 0u;
    if (li >= off) { a = sum_scan[li - off]; b = lvl_scan[li - off]; }
    workgroupBarrier();
    sum_scan[li] = sum_scan[li] + a;
    lvl_scan[li] = lvl_scan[li] + b;
    workgroupBarrier();
  }
  let grand = f32(sum_scan[${WG - 1}]);
  var run_sum = sum_scan[li] - total;
  var run_lvl = lvl_scan[li] - levels;
  let w = (hi - lo) / ${HIST_BINS}.0;
  for (var k = 0u; k < RUN; k = k + 1u) {
    let c = atomicLoad(&hist[base + k]);
    if (c > 0u) {
      run_sum = run_sum + c;
      if (run_lvl < ${HIST_BINS}u) {
        table[run_lvl] = f32(run_sum) / grand;
        // Exact bins are centered on their integer value, binned ones at the bin middle.
        let idx = f32(base + k);
        table[${HIST_BINS}u + run_lvl] = select(lo + (idx + 0.5) * w, idx, exact_hist());
      }
      run_lvl = run_lvl + 1u;
    }
  }
  if (li == ${WG - 1}u) {
    let n_levels = lvl_scan[${WG - 1}];
    table[${2 * HIST_BINS}u] = f32(n_levels);
    // Output span of datashader's eq_hist: min and max of the equalized data.
    table[${2 * HIST_BINS + 1}u] = table[0];
    table[${2 * HIST_BINS + 2}u] = 1.0;
  }
}`;

// Pass 4: shade each pixel. Row 0 of the aggregate (y_min) is drawn at the bottom.
const WGSL_SHADE = /* wgsl */ `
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
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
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
}`;


// Categorical mode. `cats` is the cell-major (cell * ncat + k) u32 buffer, `totals` the u32
// per-cell sum over categories (agg_u in the shared passes points at it), `ckey` the packed
// category colours (r | g << 8 | b << 16).
// Categorical buffers reuse the 2D bind group slots (WebGPU allows 8 storage buffers per
// stage here): binding 1 holds the per-cell totals as u32 (agg_u), binding 2 the category
// counts, read as f32 bits and bitcast back, and binding 6 the packed colour key.
const WGSL_CAT_BINDINGS = /* wgsl */ `
fn cat_count(j: u32) -> u32 { return bitcast<u32>(agg_f[j]); }
fn cat_len() -> u32 { return arrayLength(&agg_f); }
fn ckey_at(k: u32) -> u32 { return lut[k]; }
`;

// Totals pass: one thread per cell sums its ncat counts. Loop bounded by ncat (<= 256).
const WGSL_TOTALS = /* wgsl */ `
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = cell_index(gid, nw);
  if (i >= SP_.n || i >= arrayLength(&agg_u)) { return; }
  let base = i * SP_.ncat;
  var sum = 0u;
  for (var k = 0u; k < min(SP_.ncat, 256u); k = k + 1u) {
    let j = base + k;
    if (j < cat_len()) { sum = sum + cat_count(j); }
  }
  agg_u[i] = sum;
}`;

// Colour mixing, a transcription of datashader's _colorize for count aggregates:
//   baseline = nanmin(all cells) (0 here since counts include empty cells, or color_baseline)
//   rgb = sum_k (count_k - baseline) * color_k / sum_k (count_k - baseline), truncated to u8
//   alpha = interp(normalized(total), [0, 1], [min_alpha, alpha]) with left 0, right 255
const WGSL_CAT_SHADE = /* wgsl */ `
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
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
  let t = normalized(f32(total));
  // interp(a_scaled, [lo, hi], [min_alpha, alpha]): t is already normalized into [0, 1].
  let a = floor(SP_.min_alpha + (SP_.alpha - SP_.min_alpha) * clamp(t, 0.0, 1.0));
  out_px[i] = pack_px(rgb, a);
}`;

// ---------------------------------------------------------------------------

function packLut(table) {
  const out = new Uint32Array(256);
  for (let i = 0; i < 256; i++) out[i] = table[i][0] | (table[i][1] << 8) | (table[i][2] << 16);
  return out;
}

function hexRgb(h) {
  return [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
}

/** Resources and pipelines for GPU shading, created lazily per GpuContext. */
// `texture` is a GPUTexture or a function returning one; the format is known from the context
// without acquiring a swapchain texture.
function textureFormat(texture, ctx) {
  return typeof texture === 'function' ? ctx.canvasFormat : texture.format;
}

export class GpuShader {
  constructor(ctx) {
    this.ctx = ctx;
    const { device } = ctx;
    const C = GPUShaderStage.COMPUTE;
    const storage = (binding, type) => ({ binding, visibility: C, buffer: { type } });
    this.layouts = new Map();
    this.storage = storage;
    this.C = C;
    // Pipelines depend on the target texture format (the storage texture type is baked into
    // the shader), so they are created on first use per format.
    this.bundles = new Map();
    this.lutBuffers = new Map();
    this.paramBuf = ctx.buffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.statsBuf = ctx.buffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.histBuf = ctx.buffer({
      size: HIST_BINS * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.tableBuf = ctx.buffer({
      size: (2 * HIST_BINS + 4) * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.dummy = ctx.buffer({ size: 16, usage: GPUBufferUsage.STORAGE });
    this.targets = new Map();
    this.canvasCtx = new WeakMap();
  }

  layoutFor(format) {
    let l = this.layouts.get(format);
    if (!l) {
      const { device } = this.ctx;
      const { C, storage } = this;
      const bind = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          storage(1, 'storage'),
          storage(2, 'read-only-storage'),
          storage(3, 'storage'),
          storage(4, 'storage'),
          storage(5, 'storage'),
          storage(6, 'read-only-storage'),
          storage(7, 'storage'),
        ],
      });
      l = { bind, pipeline: device.createPipelineLayout({ bindGroupLayouts: [bind] }) };
      this.layouts.set(format, l);
    }
    return l;
  }

  pipelinesFor(format) {
    let p = this.bundles.get(format);
    if (!p) {
      const { device } = this.ctx;
      const make = (code) =>
        device.createComputePipeline({
          layout: this.layoutFor(format).pipeline,
          compute: {
            module: device.createShaderModule({ code: wgslCommon(format) + code }),
            entryPoint: 'main',
          },
        });
      const makeCat = (code) =>
        device.createComputePipeline({
          layout: this.layoutFor(format).pipeline,
          compute: {
            module: device.createShaderModule({
              code: wgslCommon(format) + WGSL_CAT_BINDINGS + code,
            }),
            entryPoint: 'main',
          },
        });
      p = {
        reduce: make(WGSL_REDUCE),
        hist: make(WGSL_HIST),
        scan: make(WGSL_SCAN),
        shade: make(WGSL_SHADE),
        totals: makeCat(WGSL_TOTALS),
        catShade: makeCat(WGSL_CAT_SHADE),
      };

      this.bundles.set(format, p);
    }
    return p;
  }

  /** Packed colour-key buffer (r | g << 8 | b << 16 per category), cached by content. */
  colorKeyBuffer(colors) {
    const key = colors.map((c) => c.join(',')).join(';');
    let buf = this.lutBuffers.get(`ck:${key}`);
    if (!buf) {
      const packed = new Uint32Array(Math.max(4, colors.length));
      colors.forEach((c, i) => (packed[i] = c[0] | (c[1] << 8) | (c[2] << 16)));
      buf = this.ctx.buffer({ size: packed.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      this.ctx.device.queue.writeBuffer(buf, 0, packed);
      this.lutBuffers.set(`ck:${key}`, buf);
    }
    return buf;
  }

  /** Per-cell totals buffer sized for n cells, reused across frames. */
  totals(n) {
    if (!this._totals || this._totals.size < n * 4) {
      this._totals?.destroy();
      this._totals = this.ctx.buffer({ size: Math.max(16, n * 4), usage: GPUBufferUsage.STORAGE });
    }
    return this._totals;
  }

  /**
   * Categorical counterpart of encode(): totals pass, then the same min/max/eq_hist machinery
   * on the totals, then colour mixing. `colors` is an array of [r, g, b] per category.
   */
  async encodeCategorical(agg, texture, { colors, how, span, background, alpha = 255, minAlpha = 40, baseline = null, timing = false, premultiplied = false, spread = null }) {
    const { ctx } = this;
    const { device } = ctx;
    if (!(how in HOW)) throw new Error(`unknown how '${how}'`);
    if (span && how === 'eq_hist') throw new Error('span is not (yet) valid to use with eq_hist');
    const ncat = agg.ncat;
    if (!(ncat >= 1) || agg.gpu.type !== 'u32') throw new Error('categorical shading needs a count_cat aggregate');
    if (colors.length < ncat) {
      throw new Error(`Insufficient colors provided (${colors.length}) for the categorical fields available (${ncat})`);
    }
    const n = agg.width * agg.height;
    if (agg.gpu.buffer.size < n * ncat * 4) throw new Error('aggregate buffer smaller than width * height * ncat');
    const totals = this.totals(n);

    const u = new ArrayBuffer(80);
    const u32 = new Uint32Array(u);
    const f32 = new Float32Array(u);
    // Layout follows SP in WGSL: 12 words, bg vec4 at 16 bytes, then alpha, baseline, flags.
    u32.set([n, agg.width, agg.height, HOW[how], 1, span ? 1 : 0, 0, ncat]);
    f32[8] = span ? span[0] : 0;
    f32[9] = span ? span[1] : 0;
    u32[10] = 0x7fc00000;
    f32[11] = minAlpha;
    f32[16] = alpha;
    f32[17] = baseline ?? 0;
    u32[18] = baseline === null ? 0 : 1;
    device.queue.writeBuffer(this.paramBuf, 0, u);
    device.queue.writeBuffer(this.statsBuf, 0, new Uint32Array([0xffffffff, 0, 0, 0]));
    if (how === 'eq_hist') device.queue.writeBuffer(this.histBuf, 0, new Uint32Array(HIST_BINS));

    const format = textureFormat(texture, ctx);
    const pipelines = this.pipelinesFor(format);
    const bufs = this.ctx.spread.buffers(n);
    const ckey = this.colorKeyBuffer(colors.slice(0, ncat));
    const bind = device.createBindGroup({
      layout: this.layoutFor(format).bind,
      entries: [
        { binding: 0, resource: { buffer: this.paramBuf } },
        { binding: 1, resource: { buffer: totals } },
        { binding: 2, resource: { buffer: agg.gpu.buffer } },
        { binding: 3, resource: { buffer: this.statsBuf } },
        { binding: 4, resource: { buffer: this.histBuf } },
        { binding: 5, resource: { buffer: this.tableBuf } },
        { binding: 6, resource: { buffer: ckey } },
        { binding: 7, resource: { buffer: bufs[0] } },
      ],
    });
    const enc = device.createCommandEncoder();
    const ts = timing ? this.timestamps() : null;
    const run = (name, x, y = 1) => {
      // Timestamps bracket the final present pass only (see encodePostPasses); shade and
      // spread are separate submissions.
      const pass = enc.beginComputePass();
      pass.setPipeline(pipelines[name]);
      pass.setBindGroup(0, bind);
      pass.dispatchWorkgroups(x, y, 1);
      pass.end();
    };
    const groups = Math.ceil(n / WG);
    const gx = Math.min(groups, SHADE_MAX_DISPATCH_X);
    const gy = Math.ceil(groups / gx);
    run('totals', gx, gy);
    if (!span || how === 'eq_hist') run('reduce', gx, gy);
    if (how === 'eq_hist') {
      run('hist', gx, gy);
      run('scan', 1);
    }
    run('catShade', Math.ceil(agg.width / 16), Math.ceil(agg.height / 16));
    device.queue.submit([enc.finish()]);
    const post = await this.encodePostPasses(texture, bufs, agg, { spread, background, premultiplied, ts });
    return { ts, ...post };
  }

  /** Query set plus resolve and read buffers, created once. Null without timestamp-query. */
  timestamps() {
    const { ctx } = this;
    if (!ctx.device.features.has('timestamp-query')) return null;
    if (!this._ts) {
      this._ts = {
        set: ctx.device.createQuerySet({ type: 'timestamp', count: 2 }),
        resolve: ctx.buffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
        read: ctx.buffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
      };
    }
    return this._ts;
  }

  lut(cmap, tables) {
    const key = typeof cmap === 'string' ? cmap : JSON.stringify(cmap);
    let buf = this.lutBuffers.get(key);
    if (!buf) {
      const table = typeof cmap === 'string' ? tables[cmap] : cmap;
      if (!table) throw new Error(`unknown cmap '${cmap}'`);
      const packed = packLut(table.length === 256 ? table : resample(table));
      buf = this.ctx.buffer({ size: 1024, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      this.ctx.device.queue.writeBuffer(buf, 0, packed);
      this.lutBuffers.set(key, buf);
    }
    return buf;
  }

  /** Offscreen rgba8unorm storage texture of the given size, reused across frames. */
  target(width, height) {
    const key = `${width}x${height}`;
    let t = this.targets.get(key);
    if (!t) {
      for (const old of this.targets.values()) old.destroy();
      this.targets.clear();
      t = this.ctx.device.createTexture({
        size: [width, height],
        format: 'rgba8unorm',
        usage:
          GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.targets.set(key, t);
    }
    return t;
  }

  /**
   * Record and submit the shading passes for a GPU-resident aggregate into `texture`.
   * Returns without waiting; the caller awaits `queue.onSubmittedWorkDone()` if it needs timing.
   */
  async encode(agg, texture, { cmap, how, span, background, tables, timing = false, premultiplied = false, spread = null }) {
    const { ctx } = this;
    const { device } = ctx;
    if (!(how in HOW)) throw new Error(`unknown how '${how}'`);
    if (span && how === 'eq_hist') throw new Error('span is not (yet) valid to use with eq_hist');
    const isUint = agg.gpu.type === 'u32';
    const n = agg.width * agg.height;
    // The shaders index the aggregate by cell count only (a dummy buffer backs the unused
    // binding), so the buffer must cover width * height cells.
    if (agg.gpu.buffer.size < n * 4) throw new Error('aggregate buffer smaller than width * height');
    const lutBuf = this.lut(cmap, tables);

    const u = new ArrayBuffer(80);
    const u32 = new Uint32Array(u);
    const f32 = new Float32Array(u);
    u32.set([n, agg.width, agg.height, HOW[how], isUint ? 1 : 0, span ? 1 : 0, 0, 0]);
    f32[8] = span ? span[0] : 0;
    f32[9] = span ? span[1] : 0;
    u32[10] = 0x7fc00000;
    device.queue.writeBuffer(this.paramBuf, 0, u);
    device.queue.writeBuffer(this.statsBuf, 0, new Uint32Array([0xffffffff, 0, 0, 0]));
    if (how === 'eq_hist') device.queue.writeBuffer(this.histBuf, 0, new Uint32Array(HIST_BINS));

    const aggBuf = agg.gpu.buffer;
    const format = textureFormat(texture, ctx);
    const pipelines = this.pipelinesFor(format);
    const bufs = this.ctx.spread.buffers(n);
    const bind = device.createBindGroup({
      layout: this.layoutFor(format).bind,
      entries: [
        { binding: 0, resource: { buffer: this.paramBuf } },
        { binding: 1, resource: { buffer: isUint ? aggBuf : this.dummy } },
        { binding: 2, resource: { buffer: isUint ? this.dummy : aggBuf } },
        { binding: 3, resource: { buffer: this.statsBuf } },
        { binding: 4, resource: { buffer: this.histBuf } },
        { binding: 5, resource: { buffer: this.tableBuf } },
        { binding: 6, resource: { buffer: lutBuf } },
        { binding: 7, resource: { buffer: bufs[0] } },
      ],
    });
    const enc = device.createCommandEncoder();
    // GPU time of the whole shade sequence, when the device has timestamp-query.
    const ts = timing ? this.timestamps() : null;
    const run = (name, x, y = 1) => {
      // Timestamps bracket the final present pass only (see encodePostPasses); shade and
      // spread are separate submissions.
      const pass = enc.beginComputePass();
      pass.setPipeline(pipelines[name]);
      pass.setBindGroup(0, bind);
      pass.dispatchWorkgroups(x, y, 1);
      pass.end();
    };
    const groups = Math.ceil(n / WG);
    const gx = Math.min(groups, SHADE_MAX_DISPATCH_X);
    const gy = Math.ceil(groups / gx);
    if (!span || how === 'eq_hist') run('reduce', gx, gy);
    if (how === 'eq_hist') {
      run('hist', gx, gy);
      run('scan', 1);
    }
    run('shade', Math.ceil(agg.width / 16), Math.ceil(agg.height / 16));
    device.queue.submit([enc.finish()]);
    const post = await this.encodePostPasses(texture, bufs, agg, { spread, background, premultiplied, ts });
    return { ts, ...post };
  }

  /**
   * Spread / dynspread selection / present passes after shade, recorded into `enc`. The
   * timestamp write ends on the last pass so gpu_ms covers shade, spread and present.
   */
  /**
   * Spread, dynspread selection and present, each submitted on its own (spread in row bands)
   * so no submission runs long. The shade passes were submitted before this is called. The
   * timestamp query set spans the last pass only (the present), so gpu_ms covers it, not the
   * whole frame; wall time covers everything.
   */
  async encodePostPasses(texture, bufs, agg, { spread, background, premultiplied, ts }) {
    const { ctx } = this;
    const { device } = ctx;
    // newPass hands out a one-pass recorder; flush submits it and waits for the GPU.
    const newPass = (last = false) => {
      const enc = device.createCommandEncoder();
      return {
        enc,
        last,
        pass(pipeline, bindGroup, x, y) {
          const desc = {};
          if (ts && last) desc.timestampWrites = { querySet: ts.set, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
          const p = enc.beginComputePass(desc);
          p.setPipeline(pipeline);
          p.setBindGroup(0, bindGroup);
          p.dispatchWorkgroups(x, y, 1);
          p.end();
        },
      };
    };
    const flush = async (rec, last = false) => {
      if (ts && last) {
        rec.enc.resolveQuerySet(ts.set, 0, 2, ts.resolve, 0);
        rec.enc.copyBufferToBuffer(ts.resolve, 0, ts.read, 0, 16);
      }
      device.queue.submit([rec.enc.finish()]);
      await ctx.workDone();
    };
    return ctx.spread.encodePost(texture, bufs, {
      width: agg.width,
      height: agg.height,
      spread,
      background,
      premultiplied,
      newPass,
      flush,
    });
  }
}

function resample(table) {
  const out = [];
  for (let i = 0; i < 256; i++) {
    const pos = (i / 255) * (table.length - 1);
    const k = Math.min(Math.floor(pos), table.length - 2);
    const w = pos - k;
    out.push([0, 1, 2].map((c) => Math.round(table[k][c] + (table[k + 1][c] - table[k][c]) * w)));
  }
  return out;
}
