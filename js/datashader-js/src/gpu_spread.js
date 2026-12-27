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
// one level in rare ties (see docs/notes/datashader-js.md). The WGSL is
// crates/datashader-wgsl/src/spread.wgsl, imported through the generated wgsl.js.

import { SPREAD_MAX_PX, SPREAD_TEXTURE_DECL, SPREAD_WGSL } from './wgsl.js';

const MAX_DISPATCH_X = 65535;
const SPREAD_HOW = { over: 0, add: 1, saturate: 2, source: 3 };

/** 2D workgroup counts `(gx, gy)` covering `n` items of `wg` threads within WebGPU's 65535 X cap. */
export function grid1d(n, wg) {
  const groups = Math.ceil(n / wg);
  const gx = Math.min(groups, MAX_DISPATCH_X);
  return [gx, Math.ceil(groups / gx)];
}

/** Parse a `#rrggbb` string to `[r, g, b]` in 0..255. @param {string} h @returns {[number, number, number]} */
export function parseHexRgb(h) {
  return [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
}

/** Copy `bytes` from `buffer` at `offset` into a staging buffer, submit synchronously, map and return a copy. */
export async function readGpuBuffer(ctx, buffer, offset, bytes) {
  const rb = ctx.buffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  try {
    const enc = ctx.device.createCommandEncoder();
    enc.copyBufferToBuffer(buffer, offset, rb, 0, bytes);
    ctx.device.queue.submit([enc.finish()]);
    await ctx.map(rb);
    const raw = rb.getMappedRange().slice(0);
    rb.unmap();
    return raw;
  } finally {
    rb.destroy();
  }
}

/**
 * A WebGPU validation error in a pass that writes or binds the shadeToCanvas target (an
 * unusable canvas texture, for example). The device stays alive but the frame was not drawn,
 * and retrying draws nothing either: switch to a CPU backend ({@link fallbackBackend}).
 */
export class GpuValidationError extends Error {
  constructor(message) {
    super(`WebGPU validation error: ${message}`);
    this.name = 'GpuValidationError';
  }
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
      // A storage texture's format is part of its WGSL type, so it is substituted per format.
      const code = SPREAD_WGSL.replace(SPREAD_TEXTURE_DECL, `texture_storage_2d<${format}, write>`);
      const module = device.createShaderModule({ code });
      const make = (entryPoint) =>
        device.createComputePipeline({
          layout: this.layoutFor(format).pipeline,
          compute: { module, entryPoint },
        });
      p = {
        spread: make('spread'),
        density: make('density'),
        select: make('choose_px'),
        present: make('present'),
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
   * with the canvas), so they run in row bands, each recorded with `newPass()` and submitted
   * and awaited via `flush()` to keep a single submission well under the GPU watchdog.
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
      f32.set(background ? [...parseHexRgb(background).map((c) => c / 255), 1] : [0, 0, 0, 0], 12);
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
    const bands = [];
    for (let r0 = 0; r0 < height; r0 += bandRows) bands.push([r0, Math.min(bandRows, height - r0)]);
    const dispatchBand = async (pipeline, src, dst) => {
      // Dispatch is submitted per band and awaited so submissions stay short and a lost
      // device surfaces as DeviceLostError here.
      for (const [r0, rows] of bands) {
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
    const enc = newPass(true);
    const target = typeof texture === 'function' ? texture() : texture;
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
