// Live labeling on WebGPU-resident points: the category codes are the label column, and
// label.wgsl from crates/datashader-wgsl writes a label into the rows of a selection in place,
// as datashader-core's assign_label does. Only the selection's bitmask (n / 8 bytes) moves.

import { LABEL_WGSL, WORKGROUP } from './wgsl.js';

const LABEL_CHUNK = 1 << 22;
const LABEL_PARAMS_BYTES = 16;
const LABEL_PARAMS_STRIDE = 256;

class GpuLabel {
  constructor(ctx) {
    const { device } = ctx;
    this.layout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.pipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.layout] }),
      compute: { module: device.createShaderModule({ code: LABEL_WGSL }), entryPoint: 'assign_label' },
    });
  }
}

/** @param {number} label */
export function checkLabel(label) {
  if (!Number.isInteger(label) || label < -(2 ** 31) || label >= 2 ** 31) {
    throw new RangeError(`label ${label} is not an int32`);
  }
}

/**
 * Sets the category code of every row of `selection` to `label` on the GPU, without moving
 * the points. Resolves once the kernel has run.
 * @param {any} pts WebGPU Points from upload(), with categories
 * @param {import('./selection.js').Selection} selection `pts.n` rows
 * @param {number} label int32; negative leaves the rows out of count_cat
 * @returns {Promise<void>}
 */
export async function assignLabelGpu(pts, selection, label) {
  checkLabel(label);
  if (!pts.hasCats) throw new RangeError('these points were uploaded without categories');
  if (selection.length !== pts.n) {
    throw new RangeError(`a selection of ${selection.length} rows cannot label ${pts.n} points`);
  }
  const { ctx } = pts;
  ctx.assertAlive();
  const n = pts.n;
  if (n === 0) return;
  const { device } = ctx;
  if (ctx.label?.device !== device) ctx.label = Object.assign(new GpuLabel(ctx), { device });
  const kernel = ctx.label;
  const owned = [];
  try {
    const mask = ctx.buffer({ size: Math.max(16, selection.words.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    owned.push(mask);
    device.queue.writeBuffer(mask, 0, selection.words);
    const nchunks = Math.ceil(n / LABEL_CHUNK);
    const uniforms = new ArrayBuffer(nchunks * LABEL_PARAMS_STRIDE);
    for (let i = 0; i < nchunks; i++) {
      const p = new Uint32Array(uniforms, i * LABEL_PARAMS_STRIDE, 4);
      p.set([Math.min(LABEL_CHUNK, n - i * LABEL_CHUNK), i * LABEL_CHUNK, label >>> 0, 0]);
    }
    const ubuf = ctx.buffer({ size: uniforms.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    owned.push(ubuf);
    device.queue.writeBuffer(ubuf, 0, uniforms);
    const bind = device.createBindGroup({
      layout: kernel.layout,
      entries: [
        { binding: 0, resource: { buffer: ubuf, size: LABEL_PARAMS_BYTES } },
        { binding: 1, resource: { buffer: mask } },
        { binding: 2, resource: { buffer: pts.cBuf } },
      ],
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(kernel.pipeline);
    for (let i = 0; i < nchunks; i++) {
      pass.setBindGroup(0, bind, [i * LABEL_PARAMS_STRIDE]);
      // One thread per 32 rows.
      pass.dispatchWorkgroups(Math.ceil(Math.min(LABEL_CHUNK, n - i * LABEL_CHUNK) / (32 * WORKGROUP)));
    }
    pass.end();
    device.queue.submit([enc.finish()]);
    await ctx.workDone();
  } finally {
    for (const b of owned) b.destroy();
  }
}

/**
 * The first `n` category codes of WebGPU points, read back from the GPU.
 * @param {any} pts
 * @returns {Promise<Int32Array>}
 */
export async function readCategoriesGpu(pts) {
  if (!pts.hasCats) throw new RangeError('these points were uploaded without categories');
  const { ctx } = pts;
  ctx.assertAlive();
  const { device } = ctx;
  const bytes = Math.max(16, pts.n * 4);
  const staging = ctx.buffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  try {
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(pts.cBuf, 0, staging, 0, bytes);
    device.queue.submit([enc.finish()]);
    await ctx.map(staging);
    const out = new Int32Array(staging.getMappedRange(0, bytes).slice(0), 0, pts.n);
    staging.unmap();
    return out;
  } finally {
    staging.destroy();
  }
}
