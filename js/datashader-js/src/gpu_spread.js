// GPU spread, dynspread and the final present pass for datashader.js.
//
// Image pipeline (all on the device, no readback):
//   shade -> packed straight-alpha RGBA (u32, datashader's layout r | g << 8 | b << 16 | a << 24)
//         -> [spread] -> present (background compositing, premultiply, write the target texture)
// Datashader applies set_background after spread, so spread never sees the background.
//
// Spread is a gather: each output pixel composites the sources inside its stencil in the same
// order datashader's scatter kernel visits them (source pixels in row-major order), which makes
// the order-dependent 'over', 'saturate' and 'source' operators identical. Arithmetic is
// float32 against datashader's float64, truncated like combine_scaled; results can differ by
// one level in rare ties (see docs/notes/datashader-js.md).

export const SPREAD_MAX_PX = 16;
const SPREAD_WG = 256;
const SPREAD_MAX_DISPATCH_X = 65535;
const SPREAD_HOW = { over: 0, add: 1, saturate: 2, source: 3 };
export const SPREAD_ARRAY_HOW = { add: 0, max: 1, min: 2, source: 3 };

// Uniform block, 48 bytes: n, width, height, px_mode, how, shape(0 circle/1 square),
// max_px, bg flag, threshold bits, bg rgb premultiplied flag, pad.
const WGSL_SPREAD_COMMON = /* wgsl */ `
struct SpP {
  n: u32,
  width: u32,
  height: u32,
  px_fixed: u32,    // px used when dyn == 0
  how: u32,         // 0 over, 1 add, 2 saturate, 3 source
  square: u32,      // 1 for the square stencil
  max_px: u32,      // dynspread upper bound (<= ${SPREAD_MAX_PX})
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
@group(0) @binding(4) var out_tex: texture_storage_2d<FORMAT, write>;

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

fn cell_index(gid: vec3<u32>, nw: vec3<u32>) -> u32 {
  return gid.y * nw.x * ${SPREAD_WG}u + gid.x;
}
`;

// Gather spread: output (X, Y) composites the sources (y, x) with |dy|, |dx| <= px in row-major
// source order, skipping transparent sources and starting from 0 (transparent), as the scatter
// kernel does against a zero-initialised buffer.
const WGSL_SPREAD = /* wgsl */ `
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= SPP.width || gid.y >= SPP.rows) { return; }
  let row = SPP.row0 + gid.y;
  if (row >= SPP.height) { return; }
  let i = row * SPP.width + gid.x;
  if (i >= SPP.n || i >= arrayLength(&dst_px) || i >= arrayLength(&src_px)) { return; }
  var px = i32(SPP.px_fixed);
  if (SPP.dyn == 1u) { px = i32(atomicLoad(&px_buf[0])); }
  px = min(px, ${SPREAD_MAX_PX});
  let X = i32(gid.x);
  let Y = i32(row);
  let W = i32(SPP.width);
  let H = i32(SPP.height);
  var acc = 0u;
  if (px <= 0) {
    dst_px[i] = src_px[i];
    return;
  }
  // Bounded: at most (2 * ${SPREAD_MAX_PX} + 1)^2 iterations.
  for (var dy = -${SPREAD_MAX_PX}; dy <= ${SPREAD_MAX_PX}; dy = dy + 1) {
    if (dy < -px || dy > px) { continue; }
    let y = Y + dy;
    if (y < 0 || y >= H) { continue; }
    for (var dx = -${SPREAD_MAX_PX}; dx <= ${SPREAD_MAX_PX}; dx = dx + 1) {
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
}`;

// Sources must be visited in row-major order of the SOURCE pixel. The loops above walk
// dy ascending then dx ascending, i.e. y ascending then x ascending, which is that order.

// Density pass for dynspread, image form (_rgb_density(arr, px * 2)): for each candidate px,
// a non-empty pixel counts, and it has a neighbour when another non-empty pixel lies in the
// square of half-width 2 * px around it. One thread per pixel, loops bounded by 2 * max_px.
const WGSL_DENSITY = /* wgsl */ `
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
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
  let maxp = i32(min(SPP.max_px, ${SPREAD_MAX_PX}u));
  for (var px = 1; px <= ${SPREAD_MAX_PX}; px = px + 1) {
    if (px > maxp) { break; }
    atomicAdd(&px_buf[u32(1 + 2 * (px - 1))], 1u);
    let r = 2 * px;
    var neighbors = 0u;
    // Bounded by (4 * ${SPREAD_MAX_PX} + 1)^2; stops at the second hit like the reference.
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
}`;

// Selection: datashader's loop. density = has_neighbors / cnt (inf when cnt == 0); the first px
// with density > threshold stops the search and px - 1 is used; otherwise max_px.
const WGSL_SELECT = /* wgsl */ `
@compute @workgroup_size(1)
fn main() {
  var chosen = 0u;
  let maxp = min(SPP.max_px, ${SPREAD_MAX_PX}u);
  for (var px = 1u; px <= ${SPREAD_MAX_PX}u; px = px + 1u) {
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
}`;

// Present: composite over the background (tf.set_background, 'over' onto an opaque colour),
// premultiply for the swapchain when asked, and write the target texture. Row 0 of the packed
// image is y_min, drawn at the bottom of the texture.
const WGSL_PRESENT = /* wgsl */ `
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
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
}`;

// ---------------------------------------------------------------------------

function spreadHexRgb(h) {
  return [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
}

/** Pipelines and buffers for spread, dynspread and present, created lazily per GpuContext. */
export class GpuSpread {
  constructor(ctx) {
    this.ctx = ctx;
    this.bundles = new Map();
    this.layouts = new Map();
    this.paramBuf = ctx.buffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    // chosen px plus two counters for each candidate px.
    this.pxBuf = ctx.buffer({
      size: (1 + 2 * SPREAD_MAX_PX) * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.packed = [null, null];
  }

  /** A 1x1 storage texture used only to satisfy the bind group layout of non-present passes. */
  scratchTexture(format) {
    this._scratch ??= new Map();
    let t = this._scratch.get(format);
    if (!t) {
      t = this.ctx.device.createTexture({
        size: [1, 1],
        format,
        usage: GPUTextureUsage.STORAGE_BINDING,
      });
      this._scratch.set(format, t);
    }
    return t;
  }

  /** Two reusable packed-RGBA buffers (shade output and spread output) for n pixels. */
  buffers(n) {
    const size = Math.max(16, n * 4);
    if (!this.packed[0] || this.packed[0].size < size) {
      for (const b of this.packed) b?.destroy();
      const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
      this.packed = [this.ctx.buffer({ size, usage }), this.ctx.buffer({ size, usage })];
    }
    return this.packed;
  }

  layoutFor(format) {
    let l = this.layouts.get(format);
    if (!l) {
      const { device } = this.ctx;
      const C = GPUShaderStage.COMPUTE;
      const st = (binding, type) => ({ binding, visibility: C, buffer: { type } });
      const bind = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          st(1, 'storage'),
          st(2, 'storage'),
          st(3, 'storage'),
          { binding: 4, visibility: C, storageTexture: { access: 'write-only', format } },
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
      const common = WGSL_SPREAD_COMMON.replace('texture_storage_2d<FORMAT, write>', `texture_storage_2d<${format}, write>`);
      const make = (code) =>
        device.createComputePipeline({
          layout: this.layoutFor(format).pipeline,
          compute: { module: device.createShaderModule({ code: common + code }), entryPoint: 'main' },
        });
      p = {
        spread: make(WGSL_SPREAD),
        density: make(WGSL_DENSITY),
        select: make(WGSL_SELECT),
        present: make(WGSL_PRESENT),
      };
      this.bundles.set(format, p);
    }
    return p;
  }

  /**
   * Record spread (optional), dynspread selection (optional) and present for packed straight
   * alpha pixels already in `bufs[0]`.
   *
   * Spread and density passes are the longest in the pipeline (cost grows with px squared and
   * with the canvas), so they run in row bands, each submitted and awaited on its own to keep a
   * single submission well under the GPU watchdog. `submitBands` is called with a function
   * that records one band into a fresh encoder; it returns once all bands were submitted.
   * Returns {dynamic}.
   */
  async encodePost(texture, bufs, { width, height, spread, background, premultiplied, newPass, flush }) {
    const { device } = this.ctx;
    const format = typeof texture === 'function' ? this.ctx.canvasFormat : texture.format;
    const pipelines = this.pipelinesFor(format);
    const n = width * height;
    const mode = spread?.mode ?? 'none';
    const how = spread?.how ?? 'over';
    if (!(how in SPREAD_HOW)) throw new Error(`unknown spread how '${how}' (over, add, saturate, source)`);
    const px = Math.min(Math.max(spread?.px ?? 0, 0) | 0, SPREAD_MAX_PX);
    const maxPx = Math.min(Math.max(spread?.maxPx ?? 3, 0) | 0, SPREAD_MAX_PX);
    const radius = mode === 'dynspread' ? maxPx : px;

    const u = new ArrayBuffer(80);
    const u32 = new Uint32Array(u);
    const f32 = new Float32Array(u);
    const write = (row0, rows) => {
      u32.set([n, width, height, px, SPREAD_HOW[how], spread?.shape === 'square' ? 1 : 0, maxPx, mode === 'dynspread' ? 1 : 0]);
      f32[8] = spread?.threshold ?? 0.5;
      u32[9] = background ? 1 : 0;
      u32[10] = premultiplied ? 1 : 0;
      u32[11] = row0;
      f32.set(background ? [...spreadHexRgb(background), 1] : [0, 0, 0, 0], 12);
      u32[16] = rows;
      device.queue.writeBuffer(this.paramBuf, 0, u);
    };
    if (mode === 'dynspread') device.queue.writeBuffer(this.pxBuf, 0, new Uint32Array(1 + 2 * SPREAD_MAX_PX));

    // The spread and density passes never write the texture, but the shared layout needs a
    // view; a small scratch texture of the right format stands in until the present pass.
    const scratch = () => this.scratchTexture(format);
    const bindFor = (src, dst, tex = scratch()) =>
      device.createBindGroup({
        layout: this.layoutFor(format).bind,
        entries: [
          { binding: 0, resource: { buffer: this.paramBuf } },
          { binding: 1, resource: { buffer: src } },
          { binding: 2, resource: { buffer: dst } },
          { binding: 3, resource: { buffer: this.pxBuf } },
          { binding: 4, resource: tex.createView() },
        ],
      });
    const gx2 = Math.ceil(width / 16);
    const spreading = mode === 'spread' ? px > 0 : mode === 'dynspread' ? maxPx > 0 : false;
    // Rows per band: a stencil costs about (2r+1)^2 reads per pixel (density: (4r+1)^2 for each
    // candidate), so size the band to a roughly constant amount of work per submission.
    const perPixel = mode === 'dynspread' ? ((4 * radius + 1) ** 2 * radius) / 16 : (2 * radius + 1) ** 2;
    const budget = 1.5e9; // pixel-reads per band; ~tens of ms on integrated GPUs
    const bandRows = spreading ? Math.max(16, Math.min(height, Math.floor(budget / (perPixel * width)))) : height;
    const bands = (run) => {
      const out = [];
      for (let r0 = 0; r0 < height; r0 += bandRows) out.push([r0, Math.min(bandRows, height - r0)]);
      return out;
    };
    const dispatchBand = async (pipeline, src, dst) => {
      // Dispatch is submitted per band and awaited so submissions stay short and a lost
      // device surfaces as DeviceLostError here.
      for (const [r0, rows] of bands()) {
        write(r0, rows);
        const enc = newPass();
        enc.pass(pipeline, bindFor(src, dst), gx2, Math.ceil(rows / 16));
        await flush(enc);
      }
    };
    let current = bufs[0];
    if (mode === 'dynspread' && maxPx > 0) {
      await dispatchBand(pipelines.density, bufs[0], bufs[1]);
      write(0, height);
      const enc = newPass();
      enc.pass(pipelines.select, bindFor(bufs[0], bufs[1]), 1, 1);
      await flush(enc);
    }
    if (spreading) {
      await dispatchBand(pipelines.spread, bufs[0], bufs[1]);
      current = bufs[1];
    }
    // The present pass only reads `current`; binding a distinct buffer in the unused writable
    // slot avoids WebGPU's aliasing validation when current is bufs[1].
    write(0, height);
    // Acquire the swapchain texture and submit in the same task, with no await in between.
    const target = typeof texture === 'function' ? texture() : texture;
    const enc = newPass(true);
    enc.pass(
      pipelines.present,
      bindFor(current, current === bufs[0] ? bufs[1] : bufs[0], target),
      gx2,
      Math.ceil(height / 16),
    );
    await flush(enc, true);
    return { dynamic: mode === 'dynspread' && maxPx > 0 };
  }
}
