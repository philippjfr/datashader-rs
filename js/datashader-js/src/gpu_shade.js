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
// With `percentiles`, pct_hist / pct_scan (five rounds) and pct_finish find the span on the
// device between reduce and shade, so it needs no readback either.
// The aggregate buffer is u32 (count) or f32 (NaN = empty). The layout is a flat
// height x width array so a trailing category axis can be added later. The WGSL is
// crates/datashader-wgsl/src/shade.wgsl, imported through the generated wgsl.js.

import { hueChroma } from './oklab.js';
import { GpuValidationError } from './gpu_spread.js';
import { HIST_BINS, SHADE_STATS_LEN, SHADE_WGSL, WORKGROUP as WG } from './wgsl.js';

const SHADE_MAX_DISPATCH_X = 65535;

const HOW = { linear: 0, log: 1, cbrt: 2, eq_hist: 3 };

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
    this.paramBuf = ctx.buffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.statsBuf = ctx.buffer({
      size: SHADE_STATS_LEN * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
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
      // One module for every pass; the format does not enter the shading shaders.
      this.shadeModule ??= device.createShaderModule({ code: SHADE_WGSL });
      const make = (entryPoint) =>
        device.createComputePipeline({
          layout: this.layoutFor(format).pipeline,
          compute: { module: this.shadeModule, entryPoint },
        });
      p = {
        reduce: make('reduce'),
        hist: make('histogram'),
        scan: make('scan'),
        shade: make('shade'),
        totals: make('totals'),
        catShade: make('cat_shade'),
        lightShade: make('light_shade'),
        pctHist: make('pct_hist'),
        pctScan: make('pct_scan'),
        pctFinish: make('pct_finish'),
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

  /**
   * Hue and chroma of each category's colour for predominance shading: four f32 words per
   * category (cos h, sin h, chroma, 0) in OKLab, cached by content.
   */
  hueBuffer(colors) {
    const key = `hue:${colors.map((c) => c.join(',')).join(';')}`;
    let buf = this.lutBuffers.get(key);
    if (!buf) {
      const words = new Float32Array(Math.max(4, colors.length * 4));
      colors.forEach((c, i) => {
        const [cos, sin, chroma] = hueChroma(c);
        words.set([cos, sin, chroma, 0], i * 4);
      });
      buf = this.ctx.buffer({ size: words.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      this.ctx.device.queue.writeBuffer(buf, 0, words);
      this.lutBuffers.set(key, buf);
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
   * `shading` 'predominance' or 'entropy' shades in OKLab instead (light_shade), with
   * lightness from the totals mapped onto `lightness`; entropy reads `cmap` from `tables`.
   */
  async encodeCategorical(agg, texture, { colors, how, span, background, alpha = 255, minAlpha = 40, baseline = null, timing = false, premultiplied = false, spread = null, shading = 'mix', lightness = [0.35, 0.9], cmap = 'viridis', tables = null }) {
    const { ctx } = this;
    const { device } = ctx;
    if (!(how in HOW)) throw new Error(`unknown how '${how}'`);
    if (span && how === 'eq_hist') throw new Error('span is not (yet) valid to use with eq_hist');
    const ncat = agg.ncat;
    if (!(ncat >= 1) || agg.gpu.type !== 'u32') throw new Error('categorical shading needs a count_cat aggregate');
    // The predominance and entropy summaries and colour sums hold planes of n words instead
    // of the counts.
    const planes = { predominance: 3, entropy_count: 2, color_sum: 4 }[agg.agg] ?? 0;
    const sums = agg.agg === 'color_sum';
    if (sums && shading !== 'mix') throw new Error(`a color_sum aggregate shades with 'mix', not '${shading}'`);
    if (sums && baseline !== null && baseline > 0) {
      throw new Error('a color_sum aggregate cannot be shaded with a positive colorBaseline; aggregate count_cat');
    }
    const summaryShading = agg.agg === 'predominance' ? 'predominance' : 'entropy';
    if (planes && !sums && shading !== summaryShading) {
      throw new Error(`a ${agg.agg} aggregate shades with '${summaryShading}', not '${shading}'`);
    }
    if (colors.length < ncat) {
      throw new Error(`Insufficient colors provided (${colors.length}) for the categorical fields available (${ncat})`);
    }
    const n = agg.width * agg.height;
    if (agg.gpu.buffer.size < n * (planes || ncat) * 4) throw new Error('aggregate buffer smaller than its shape');
    const totals = this.totals(n);
    const SHADING = { mix: 0, predominance: 1, entropy: 2 };
    if (!(shading in SHADING)) throw new Error(`unknown shading '${shading}'`);
    if (!(lightness[0] >= 0 && lightness[0] <= 1 && lightness[1] >= 0 && lightness[1] <= 1)) {
      throw new Error('lightness must be between 0 and 1');
    }

    const u = new ArrayBuffer(112);
    const u32 = new Uint32Array(u);
    const f32 = new Float32Array(u);
    // Layout follows SP in WGSL: 12 words, bg vec4 at 16 bytes, then alpha, baseline, flags,
    // shading, three percentile words (2D only) and the OKLab lightness range.
    u32.set([n, agg.width, agg.height, HOW[how], 1, span ? 1 : 0, 0, ncat]);
    f32[8] = span ? span[0] : 0;
    f32[9] = span ? span[1] : 0;
    u32[10] = 0x7fc00000;
    f32[11] = minAlpha;
    f32[16] = alpha;
    f32[17] = baseline ?? 0;
    u32[18] = baseline === null ? 0 : 1;
    u32[19] = sums ? 5 : SHADING[shading] + (planes ? 2 : 0);
    f32[23] = lightness[0];
    f32[24] = lightness[1];
    if (sums) {
      for (const c of colors.slice(0, ncat)) for (let j = 0; j < 3; j++) f32[25 + j] += c[j];
    }
    device.queue.writeBuffer(this.paramBuf, 0, u);
    device.queue.writeBuffer(this.statsBuf, 0, freshStats());
    if (how === 'eq_hist') device.queue.writeBuffer(this.histBuf, 0, new Uint32Array(HIST_BINS));

    const format = textureFormat(texture, ctx);
    const pipelines = this.pipelinesFor(format);
    const bufs = this.ctx.spread.buffers(n);
    const ckey =
      shading === 'predominance'
        ? this.hueBuffer(colors.slice(0, ncat))
        : shading === 'entropy'
          ? this.lut(cmap, tables)
          : this.colorKeyBuffer(colors.slice(0, ncat));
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
    const ts = this.timestamps(timing);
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
    run(shading === 'mix' ? 'catShade' : 'lightShade', Math.ceil(agg.width / 16), Math.ceil(agg.height / 16));
    device.queue.submit([enc.finish()]);
    const post = await this.encodePostPasses(texture, bufs, agg, { spread, background, premultiplied, ts });
    return { ts, ...post };
  }

  /**
   * Query set and resolve buffer, created once, plus the caller's 16-byte `read` buffer, which
   * is per frame because overlapping frames cannot map one buffer twice. Null without `read`
   * or timestamp-query.
   */
  timestamps(read) {
    const { ctx } = this;
    if (!read || !ctx.device.features.has('timestamp-query')) return null;
    if (!this._ts) {
      this._ts = {
        set: ctx.device.createQuerySet({ type: 'timestamp', count: 2 }),
        resolve: ctx.buffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
      };
    }
    return { ...this._ts, read };
  }

  lut(cmap, tables) {
    const key = typeof cmap === 'string' ? cmap : JSON.stringify(cmap);
    let buf = this.lutBuffers.get(key);
    if (!buf) {
      const table = typeof cmap === 'string' ? tables[cmap] : cmap;
      if (!table) throw new Error(`unknown cmap '${cmap}'`);
      if (table.length === 0) throw new Error('cmap must have at least one colour stop');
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
  async encode(agg, texture, { cmap, how, span, percentiles = null, background, tables, timing = false, premultiplied = false, spread = null }) {
    const { ctx } = this;
    const { device } = ctx;
    if (!(how in HOW)) throw new Error(`unknown how '${how}'`);
    if (span && how === 'eq_hist') throw new Error('span is not (yet) valid to use with eq_hist');
    const pct = percentiles ? quantileCodes(percentiles, span, how) : null;
    const isUint = agg.gpu.type === 'u32';
    const n = agg.width * agg.height;
    // The shaders index the aggregate by cell count only (a dummy buffer backs the unused
    // binding), so the buffer must cover width * height cells.
    if (agg.gpu.buffer.size < n * 4) throw new Error('aggregate buffer smaller than width * height');
    const lutBuf = this.lut(cmap, tables);

    const u = new ArrayBuffer(112);
    const u32 = new Uint32Array(u);
    const f32 = new Float32Array(u);
    u32.set([n, agg.width, agg.height, HOW[how], isUint ? 1 : 0, pct ? 2 : span ? 1 : 0, 0, 0]);
    f32[8] = span ? span[0] : 0;
    f32[9] = span ? span[1] : 0;
    u32[10] = 0x7fc00000;
    if (pct) u32.set(pct, 20);
    device.queue.writeBuffer(this.paramBuf, 0, u);
    device.queue.writeBuffer(this.statsBuf, 0, freshStats());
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
    const ts = this.timestamps(timing);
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
    if (pct) {
      // Stage 0 bins the high 16 bits of every key, stages 1 to 4 the low 16 bits of one rank.
      for (let stage = 0; stage < 5; stage++) {
        enc.clearBuffer(this.histBuf);
        run('pctHist', gx, gy);
        run('pctScan', 1);
      }
      run('pctFinish', 1);
    }
    run('shade', Math.ceil(agg.width / 16), Math.ceil(agg.height / 16));
    device.queue.submit([enc.finish()]);
    const post = await this.encodePostPasses(texture, bufs, agg, { spread, background, premultiplied, ts });
    return { ts, ...post };
  }

  /**
   * The percentile span of the last 2D shade with `percentiles`: `[lo, hi]` as f32, or null
   * when it fell back to the data's min and max. For tests.
   */
  async readPercentileSpan() {
    const { ctx } = this;
    const rb = ctx.buffer({ size: SHADE_STATS_LEN * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = ctx.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.statsBuf, 0, rb, 0, SHADE_STATS_LEN * 4);
    ctx.device.queue.submit([enc.finish()]);
    await ctx.map(rb);
    const words = new Uint32Array(rb.getMappedRange().slice(0));
    rb.unmap();
    rb.destroy();
    const f = new Float32Array(words.buffer);
    return words[18] === 1 ? [f[16], f[17]] : null;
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
    // newPass hands out a one-pass recorder; flush submits it and waits for the GPU. Every
    // pass binds the target texture, so each runs in a validation error scope: an unusable
    // canvas texture would otherwise only show up as an uncaptured error and a blank canvas.
    // The recorder is filled and submitted without an await, so no other work lands in the scope.
    const newPass = (last = false) => {
      device.pushErrorScope('validation');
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
      const scope = device.popErrorScope().catch(() => null);
      await ctx.workDone();
      const error = await scope;
      if (error) throw new GpuValidationError(error.message);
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

function freshStats() {
  const s = new Uint32Array(SHADE_STATS_LEN);
  s[0] = 0xffffffff;
  return s;
}

/**
 * Percentiles `[lo, hi]` (0 to 100) as the shader's fixed-point quantiles: [q_lo, q_hi,
 * q_full], with q = p / 100 as numpy.percentile computes it, times 2^32.
 */
export function quantileCodes(percentiles, span, how) {
  if (span) throw new Error('give span or percentiles, not both');
  if (how === 'eq_hist') throw new Error('percentiles are not valid with eq_hist');
  const [lo, hi] = percentiles;
  if (!(lo >= 0 && hi <= 100 && lo <= hi)) throw new Error('percentiles must be between 0 and 100 with lo <= hi');
  const code = (p) => Math.min(Math.round((p / 100) * 2 ** 32), 2 ** 32 - 1);
  return [code(lo), code(hi), (lo >= 100 ? 1 : 0) | (hi >= 100 ? 2 : 0)];
}

function resample(table) {
  if (table.length === 1) {
    const rgb = [0, 1, 2].map((c) => Math.round(table[0][c]));
    return Array.from({ length: 256 }, () => rgb);
  }
  const out = [];
  for (let i = 0; i < 256; i++) {
    const pos = (i / 255) * (table.length - 1);
    const k = Math.min(Math.floor(pos), table.length - 2);
    const w = pos - k;
    out.push([0, 1, 2].map((c) => Math.round(table[k][c] + (table[k + 1][c] - table[k][c]) * w)));
  }
  return out;
}
