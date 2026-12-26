import { HISTOGRAM_WGSL } from './wgsl.js';

// Keep the full precision of the browser column on every backend. Only the
// bin-sized output crosses the device boundary after the first upload.
export async function histogramBackend(values, options, gpu, wasm, dispatch) {
  const { backend = 'auto', categories = null, weights = null } = options;
  if (!['auto', 'cpu', 'wasm', 'webgpu'].includes(backend)) throw new Error(`unknown histogram backend '${backend}'`);
  const ncat = categories ? options.ncat : 1;
  if (!Number.isInteger(ncat) || !(ncat > 0) || [categories, weights].some(a => a && a.length !== values.length)) {
    throw new RangeError('expected positive ncat and equal histogram column lengths');
  }
  const x = values instanceof Float64Array ? values : Float64Array.from(values);
  let impl;
  if ((backend === 'webgpu' || backend === 'auto') && !weights && !(categories && ncat === 1) && x.length) {
    const ctx = await gpu();
    if (ctx && x.byteLength <= ctx.device.limits.maxStorageBufferBindingSize) {
      impl = gpuHistogram(ctx, x, categories, ncat, dispatch);
    }
  }
  if (!impl && backend !== 'cpu') {
    const mod = await wasm();
    if (mod?.Histogram) {
      const h = new mod.Histogram(x, categories, ncat, weights);
      impl = { backend: 'wasm', rebin: (n, lo, hi) => h.rebin(n, lo, hi), destroy: () => h.free() };
    }
  }
  impl ??= {
    backend: 'cpu', destroy() {},
    rebin(n, lo, hi) {
      const out = new Float64Array(n * ncat * (weights ? 2 : 1));
      const step = (hi - lo) / n;
      for (let i = 0; i < x.length; i++) {
        const v = x[i], c = categories ? categories[i] : 0;
        if (!(lo <= v && v <= hi) || c < 0 || c >= ncat || (weights && !Number.isFinite(weights[i]))) continue;
        let k = Math.min(n - 1, Math.floor((v - lo) / step));
        if (k > 0 && v < lo + k * step) k--;
        else if (k + 1 < n && v >= lo + (k + 1) * step) k++;
        out[k * ncat + c]++;
        if (weights) out[(n + k) * ncat + c] += weights[i];
      }
      return out;
    },
  };
  return {
    backend: impl.backend,
    destroy: impl.destroy,
    async rebin(/** @type {number} */ n, /** @type {number} */ lo, /** @type {number} */ hi) {
      if (!Number.isInteger(n) || n < 1 || n * ncat > 2 ** 24 || !(lo < hi && Number.isFinite(hi - lo))) {
        throw new RangeError('invalid histogram shape or range');
      }
      return impl.rebin(n, lo, hi);
    },
  };
}

function gpuHistogram(ctx, x, categories, ncat, dispatch) {
  const { device } = ctx;
  const pipeline = device.createComputePipeline({
    layout: 'auto', compute: { module: device.createShaderModule({ code: HISTOGRAM_WGSL }), entryPoint: 'rebin' },
  });
  const upload = a => {
    const buffer = ctx.buffer({ size: a.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buffer, 0, a);
    return buffer;
  };
  const xs = upload(x), codes = categories ? upload(categories) : null;
  return {
    backend: 'webgpu',
    destroy() { xs.destroy(); codes?.destroy(); },
    async rebin(n, lo, hi) {
      ctx.assertAlive();
      const step = (hi - lo) / n;
      const edges = upload(Float64Array.from({ length: n + 1 }, (_, i) => i === n ? hi : lo + i * step));
      const size = n * ncat * 4;
      const out = ctx.buffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const read = ctx.buffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      try {
        const bind = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [xs, codes ?? ctx.emptyStorage, edges, out].map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bind);
        dispatch(pass, x.length);
        pass.end();
        enc.copyBufferToBuffer(out, 0, read, 0, size);
        device.queue.submit([enc.finish()]);
        await ctx.map(read);
        return Float64Array.from(new Uint32Array(read.getMappedRange()));
      } finally {
        edges.destroy(); out.destroy(); read.destroy();
      }
    },
  };
}
