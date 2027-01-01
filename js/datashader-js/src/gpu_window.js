// Time windows on WebGPU-resident points: the int64 times live on the GPU as two u32 planes
// (low and high words) next to the coordinates, and window.wgsl from crates/datashader-wgsl
// writes the rows of a window into a row mask that every aggregation kernel reads. Scrubbing
// a window moves 32 bytes of parameters to the GPU and nothing back.

import { Selection } from './selection.js';
import { splitTimes, timeKey, windowBounds } from './time.js';
import { WINDOW_AND, WINDOW_AND_NOT, WINDOW_WGSL, WORKGROUP } from './wgsl.js';

const CHUNK = 1 << 22;
const PARAMS_BYTES = 32;
const PARAMS_STRIDE = 256;
const WRITE_ROWS = 1 << 20;

class GpuWindow {
  constructor(ctx) {
    const { device } = ctx;
    const storage = (binding, type = 'read-only-storage') => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } });
    this.layout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        storage(1),
        storage(2),
        storage(3, 'storage'),
      ],
    });
    this.pipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.layout] }),
      compute: { module: device.createShaderModule({ code: WINDOW_WGSL }), entryPoint: 'select_window' },
    });
  }
}

// The time planes of `pts` for `capacity` rows, every row NaT until written.
function allocTimes(pts) {
  const { ctx } = pts;
  const bytes = Math.max(16, pts.capacity * 4);
  if (!ctx.fits(bytes)) throw new Error(`${pts.capacity} times need ${bytes} bytes per plane, over the device limits`);
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  pts.tLo = ctx.buffer({ size: bytes, usage });
  pts.tHi = ctx.buffer({ size: bytes, usage });
  // The high word of NaT; the low word is the zero the buffer starts with.
  const fill = new Uint32Array(Math.min(WRITE_ROWS, pts.capacity)).fill(0x80000000);
  for (let i = 0; i < pts.capacity; i += fill.length) {
    ctx.device.queue.writeBuffer(pts.tHi, i * 4, fill, 0, Math.min(fill.length, pts.capacity - i));
  }
}

/**
 * Writes `times` into the time planes of `pts` from row `start`, in slices so the host copies
 * stay small. The first write allocates the planes.
 * @param {any} pts WebGPU points
 * @param {number} start
 * @param {BigInt64Array} times
 */
export function writeTimesGpu(pts, start, times) {
  if (!pts.tLo) allocTimes(pts);
  const { device } = pts.ctx;
  for (let a = 0; a < times.length; a += WRITE_ROWS) {
    const b = Math.min(a + WRITE_ROWS, times.length);
    const { lo, hi } = splitTimes(times, a, b);
    device.queue.writeBuffer(pts.tLo, (start + a) * 4, lo);
    device.queue.writeBuffer(pts.tHi, (start + a) * 4, hi);
  }
}

/**
 * Encodes the window pass: the rows of `pts` inside `window` into `mask`, replacing it
 * (`combine` 0), or kept only where the mask is set (`WINDOW_AND`) or clear
 * (`WINDOW_AND_NOT`). Returns the buffers to destroy once the work is submitted.
 * @param {any} pts
 * @param {GPUCommandEncoder} enc
 * @param {import('./time.js').TimeWindow} window
 * @param {GPUBuffer} mask At least `8 * ceil(n / 64)` bytes.
 * @param {number} [combine=0]
 * @returns {GPUBuffer[]}
 */
export function encodeWindowGpu(pts, enc, window, mask, combine = 0) {
  const { ctx } = pts;
  ctx.window ??= new GpuWindow(ctx);
  const kernel = ctx.window;
  const n = pts.n;
  const bounds = windowBounds(window, pts.timeUnit);
  // An empty window gets keys no value lies between.
  const [lo, hi] = bounds ? [timeKey(bounds[0]), timeKey(bounds[1])] : [[0xffffffff, 0xffffffff], [0, 0]];
  const nchunks = Math.max(1, Math.ceil(n / CHUNK));
  const uniforms = new Uint8Array(nchunks * PARAMS_STRIDE);
  const params = new Uint32Array(PARAMS_BYTES / 4);
  for (let i = 0; i < nchunks; i++) {
    params.set([Math.min(CHUNK, n - i * CHUNK), i * CHUNK, combine, 0, lo[0], lo[1], hi[0], hi[1]]);
    uniforms.set(new Uint8Array(params.buffer), i * PARAMS_STRIDE);
  }
  const ubuf = ctx.buffer({ size: uniforms.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  ctx.device.queue.writeBuffer(ubuf, 0, uniforms);
  const bind = ctx.device.createBindGroup({
    layout: kernel.layout,
    entries: [ubuf, pts.tLo, pts.tHi, mask].map((buffer, binding) => ({
      binding,
      resource: binding === 0 ? { buffer, size: PARAMS_BYTES } : { buffer },
    })),
  });
  const pass = enc.beginComputePass();
  pass.setPipeline(kernel.pipeline);
  for (let i = 0; i < nchunks; i++) {
    const rows = Math.min(CHUNK, n - i * CHUNK);
    if (rows <= 0) continue;
    pass.setBindGroup(0, bind, [i * PARAMS_STRIDE]);
    // One thread per 32 rows.
    pass.dispatchWorkgroups(Math.ceil(rows / (32 * WORKGROUP)));
  }
  pass.end();
  return [ubuf];
}

/** The combine flag of a window applied within a selection, for `selectionMode`. */
export function windowCombine(selection, selectionMode) {
  if (!selection) return 0;
  return selectionMode === 'unselected' ? WINDOW_AND_NOT : WINDOW_AND;
}

/**
 * The rows of WebGPU points inside `window`, read back as a Selection.
 * @param {any} pts
 * @param {import('./time.js').TimeWindow} window
 * @returns {Promise<Selection>}
 */
export async function selectTimeGpu(pts, window) {
  const { ctx } = pts;
  ctx.assertAlive();
  const n = pts.n;
  if (n === 0) return new Selection(0);
  const { device } = ctx;
  const bytes = Math.max(16, 8 * Math.ceil(n / 64));
  const mask = ctx.buffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const staging = ctx.buffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  let owned = [];
  try {
    const enc = device.createCommandEncoder();
    owned = encodeWindowGpu(pts, enc, window, mask, 0);
    enc.copyBufferToBuffer(mask, 0, staging, 0, bytes);
    device.queue.submit([enc.finish()]);
    await ctx.map(staging);
    const words = new Uint32Array(staging.getMappedRange().slice(0, 8 * Math.ceil(n / 64)));
    staging.unmap();
    return Selection.fromWords(n, words);
  } finally {
    for (const b of [mask, staging, ...owned]) b.destroy();
  }
}

