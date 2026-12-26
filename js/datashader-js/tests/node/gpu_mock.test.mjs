// Mocked WebGPU unit tests in Node for GpuPoints buffer allocation and gpuHistogram return type.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { histogramBackend } from '../../src/histogram.js';

test('GpuPoints allocates a 16-byte cBuf when no categories are uploaded', async () => {
  const prevUsage = globalThis.GPUBufferUsage;
  const prevStage = globalThis.GPUShaderStage;
  const prevNav = Object.getOwnPropertyDescriptor(globalThis, 'navigator');

  globalThis.GPUBufferUsage = {
    MAP_READ: 1,
    MAP_WRITE: 2,
    COPY_SRC: 4,
    COPY_DST: 8,
    INDEX: 16,
    VERTEX: 32,
    UNIFORM: 64,
    STORAGE: 128,
    INDIRECT: 256,
    QUERY_RESOLVE: 512,
  };
  globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

  const buffers = [];
  const writes = [];
  const noop = () => {};
  const device = new Proxy(
    {
      limits: {
        maxStorageBufferBindingSize: 2 ** 31,
        maxBufferSize: 2 ** 31,
        maxComputeWorkgroupsPerDimension: 65535,
      },
      features: new Set(),
      lost: new Promise(() => {}),
      queue: {
        writeBuffer(buffer, bufferOffset, data, dataOffset = 0, size) {
          const view = ArrayBuffer.isView(data) ? data : new Uint8Array(data);
          const bpe = /** @type {any} */ (view).BYTES_PER_ELEMENT ?? 1;
          const byteStart = view.byteOffset + dataOffset * bpe;
          const byteLen = size == null ? view.byteLength - dataOffset * bpe : size * bpe;
          writes.push({ buffer, bufferOffset, bytes: new Uint8Array(view.buffer.slice(byteStart, byteStart + byteLen)) });
        },
        submit: noop,
        onSubmittedWorkDone: async () => {},
      },
      createBuffer(desc) {
        const b = { size: desc.size, usage: desc.usage, destroy: noop };
        buffers.push(b);
        return b;
      },
      createBindGroupLayout: () => ({}),
      createPipelineLayout: () => ({}),
      createShaderModule: () => ({}),
      createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
      createBindGroup: () => ({}),
      addEventListener: noop,
    },
    {
      get(target, prop) {
        if (prop === 'then') return undefined;
        return target[prop];
      },
    },
  );
  const adapter = {
    limits: device.limits,
    features: new Set(),
    info: { vendor: 'mock', architecture: '', device: 'mock', description: 'mock' },
    requestDevice: async () => device,
  };
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: { gpu: { requestAdapter: async () => adapter, getPreferredCanvasFormat: () => 'bgra8unorm' } },
  });

  try {
    // Use a unique query string so the module gets a fresh gpuContextPromise with the mocked navigator.gpu.
    const ds = await import(`../../src/datashader.js?mock_cbuf=${Date.now()}`);
    const n = 10_000;
    const x = Float32Array.from({ length: n }, (_, i) => i);
    const y = new Float32Array(n);
    const p = await ds.upload(x, y, null, { backend: 'webgpu' });
    assert.equal(p.backend, 'webgpu');
    assert.equal(p.hasCats, false);
    assert.equal(p.xBuf.size, n * 4);
    assert.equal(p.vBuf.size, 16);
    assert.equal(p.cBuf.size, 16);
    p.destroy();

    // With categories, cBuf gets the full n * 4 bytes.
    const pc = await ds.upload(x, y, null, { backend: 'webgpu', categories: new Uint8Array(n), ncat: 2 });
    assert.equal(pc.hasCats, true);
    assert.equal(pc.cBuf.size, n * 4);
    pc.destroy();

    // Wide out-of-range category codes map to -1 rather than wrapping modulo 2^32.
    writes.length = 0;
    const pw = await ds.upload([0.5, 0.5], [0.5, 0.5], null, {
      backend: 'webgpu',
      categories: Float64Array.of(4294967296, 1),
      ncat: 2,
    });
    const uploadWrite = writes.find((w) => w.buffer === pw.cBuf);
    assert.deepEqual(Array.from(new Int32Array(uploadWrite.bytes.buffer)), [-1, 1]);
    writes.length = 0;
    pw.write(0, [0.5], [0.5], null, [-4294967295]);
    const patchWrite = writes.find((w) => w.buffer === pw.cBuf);
    assert.deepEqual(Array.from(new Int32Array(patchWrite.bytes.buffer)), [-1]);
    pw.destroy();
  } finally {
    if (prevUsage === undefined) delete globalThis.GPUBufferUsage;
    else globalThis.GPUBufferUsage = prevUsage;
    if (prevStage === undefined) delete globalThis.GPUShaderStage;
    else globalThis.GPUShaderStage = prevStage;
    if (prevNav) Object.defineProperty(globalThis, 'navigator', prevNav);
    else delete globalThis.navigator;
  }
});

test('gpuHistogram.rebin returns Float64Array like cpu and wasm', async () => {
  const prevUsage = globalThis.GPUBufferUsage;
  globalThis.GPUBufferUsage = { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, STORAGE: 128 };
  try {
    const outData = new Uint32Array([2, 3]);
    const ctx = {
      emptyStorage: {},
      device: {
        limits: { maxStorageBufferBindingSize: 2 ** 30 },
        createShaderModule: () => ({}),
        createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
        createBindGroup: () => ({}),
        createCommandEncoder: () => ({
          beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
          copyBufferToBuffer() {},
          finish: () => ({}),
        }),
        queue: { writeBuffer() {}, submit() {} },
      },
      buffer({ size }) {
        return {
          size,
          destroy() {},
          getMappedRange: () => outData.buffer.slice(0, size),
        };
      },
      assertAlive() {},
      async map() {},
    };
    const h = await histogramBackend(
      Float64Array.of(0.1, 0.2, 0.8, 0.9, 1.0),
      { backend: 'webgpu' },
      async () => ctx,
      async () => null,
      () => {},
    );
    assert.equal(h.backend, 'webgpu');
    const res = await h.rebin(2, 0, 1);
    assert.ok(res instanceof Float64Array, `expected Float64Array, got ${res.constructor.name}`);
    assert.deepEqual(Array.from(res), [2, 3]);
    h.destroy();
  } finally {
    if (prevUsage === undefined) delete globalThis.GPUBufferUsage;
    else globalThis.GPUBufferUsage = prevUsage;
  }
});
