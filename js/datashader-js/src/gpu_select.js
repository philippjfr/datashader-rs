// Spatial selection on WebGPU-resident points: the rows inside a box, circle or polygon as a
// Selection bitmask, computed by select.wgsl from crates/datashader-wgsl.
//
// Same rules as datashader-core's GridIndex: inclusive boxes and circles, even-odd polygons
// with the half-open crossing test. Query coordinates are split into a float32 and its residual
// relative to the points' origin, and the points' residuals are read when they have them, so a
// row can only disagree with core when it is within float32 rounding of the boundary.

import { Selection } from './selection.js';
import { FLAG_PRECISE, SELECT_MAX_EDGES, SELECT_MAX_STRIPS, SELECT_WGSL, WORKGROUP } from './wgsl.js';

const SELECT_CHUNK = 1 << 22;
const SELECT_PARAMS_BYTES = 64;
const SELECT_PARAMS_STRIDE = 256;

/** @param {number} v */
function splitQuery(v) {
  const hi = Math.fround(v);
  const lo = Math.fround(v - hi);
  // Infinite bounds keep a zero residual so they stay infinite in the kernel.
  return [hi, Number.isFinite(lo) ? lo : 0];
}

/**
 * Upward edges [ax, ay, bx, by] (ay <= by) of interleaved `coords` and GeoArrow-style
 * `ringOffsets`, as datashader-core's Polygon.from_interleaved builds them.
 * @param {ArrayLike<number>} coords
 * @param {ArrayLike<number> | null} ringOffsets
 * @returns {number[][]}
 */
export function polygonEdges(coords, ringOffsets = null) {
  if (coords.length % 2) throw new RangeError(`polygon coordinates have odd length ${coords.length}`);
  for (let i = 0; i < coords.length; i++) {
    if (!Number.isFinite(coords[i])) throw new RangeError('polygon vertices must be finite');
  }
  const nv = coords.length / 2;
  const rings = [];
  if (!ringOffsets || ringOffsets.length === 0) {
    rings.push([0, nv]);
  } else {
    if (ringOffsets.length < 2 || ringOffsets[ringOffsets.length - 1] > nv) {
      throw new RangeError(`ring offsets do not fit ${nv} vertices`);
    }
    for (let r = 0; r + 1 < ringOffsets.length; r++) {
      if (ringOffsets[r] > ringOffsets[r + 1]) throw new RangeError('ring offsets must not decrease');
      rings.push([ringOffsets[r], ringOffsets[r + 1]]);
    }
  }
  const edges = [];
  const edge = (a, b) => {
    const [ax, ay, bx, by] = [coords[2 * a], coords[2 * a + 1], coords[2 * b], coords[2 * b + 1]];
    edges.push(ay <= by ? [ax, ay, bx, by] : [bx, by, ax, ay]);
  };
  for (const [s, e] of rings) {
    if (e <= s) continue;
    for (let i = s; i + 1 < e; i++) edge(i, i + 1);
    edge(e - 1, s);
  }
  return edges;
}

/**
 * The buffers of select_polygon for `edges` over points stored relative to `(ox, oy)`; the
 * port of datashader_wgsl::pack_polygon, which documents the strip margins. Keep them in step.
 * @param {number[][]} edges
 * @param {number} ox
 * @param {number} oy
 */
export function packPolygon(edges, ox, oy) {
  const ne = edges.length;
  const packed = new Float32Array(Math.max(8, 8 * ne));
  edges.forEach(([ax, ay, bx, by], i) => {
    const [axh, axl] = splitQuery(ax - ox);
    const [ayh, ayl] = splitQuery(ay - oy);
    const [byh, byl] = splitQuery(by - oy);
    packed.set([axh, ayh, byh, bx - ax, axl, ayl, byl, by - ay], 8 * i);
  });
  const out = { edges: packed, strips: new Uint32Array([0, 0]), nedges: ne, nstrips: 0, sy0: 0, sscale: 0 };
  if (ne === 0) return out;
  let y0 = Infinity;
  let y1 = -Infinity;
  for (const e of edges) {
    y0 = Math.min(y0, e[1]);
    y1 = Math.max(y1, e[3]);
  }
  y0 -= oy;
  y1 -= oy;
  const span = y1 - y0;
  const minHeight = Math.max(Math.abs(y0), Math.abs(y1)) * 2 ** -12;
  let ns = Math.min(ne, SELECT_MAX_STRIPS);
  if (span > 0 && minHeight > 0) ns = Math.min(ns, Math.max(1, Math.floor(span / minHeight)));
  if (!(span > 0)) ns = 1;
  for (;;) {
    const sy0 = Math.fround(y0);
    const sscale = ns > 1 ? Math.fround(ns / span) : 0;
    const strip = (y, m) => Math.min(Math.max(Math.floor((y - oy - sy0) * sscale + m), 0), ns - 1);
    const ranges = edges.map((e) => [strip(e[1], -1 / 64), strip(e[3], 1 / 64)]);
    const total = ranges.reduce((t, [a, b]) => t + b - a + 1, 0);
    if (ns > 1 && total > 8 * ne + 1024) {
      ns = Math.ceil(ns / 2);
      continue;
    }
    const base = ns + 1;
    const strips = new Uint32Array(base + total);
    for (const [a, b] of ranges) for (let s = a; s <= b; s++) strips[s + 1]++;
    strips[0] = base;
    for (let s = 0; s < ns; s++) strips[s + 1] += strips[s];
    const fill = strips.slice(0, ns);
    ranges.forEach(([a, b], i) => {
      for (let s = a; s <= b; s++) strips[fill[s]++] = i;
    });
    return { ...out, strips, nstrips: ns, sy0, sscale };
  }
}

class GpuSelect {
  constructor(ctx) {
    const { device } = ctx;
    const storage = (binding, type = 'read-only-storage') => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer: { type },
    });
    this.layout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        storage(1),
        storage(2),
        storage(3),
        storage(4),
        storage(5),
        storage(6, 'storage'),
      ],
    });
    const module = device.createShaderModule({ code: SELECT_WGSL });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    this.pipelines = {};
    for (const kind of ['box', 'radius', 'polygon']) {
      this.pipelines[kind] = device.createComputePipeline({
        layout,
        compute: { module, entryPoint: `select_${kind}` },
      });
    }
    this.placeholder = device.createBuffer({ size: 32, usage: GPUBufferUsage.STORAGE });
  }
}

/**
 * The rows of WebGPU points inside `shape`:
 * `{box: [xMin, xMax, yMin, yMax]}`, `{radius: [cx, cy, r]}` or
 * `{polygon: coords, ringOffsets?}` with interleaved data coordinates.
 * @param {any} pts WebGPU Points from upload()
 * @param {{box?: number[], radius?: number[], polygon?: ArrayLike<number>,
 *   ringOffsets?: ArrayLike<number> | null}} shape
 * @returns {Promise<Selection>}
 */
export async function selectGpu(pts, shape) {
  const { ctx } = pts;
  ctx.assertAlive();
  const { device } = ctx;
  if (ctx.select?.device !== device) ctx.select = Object.assign(new GpuSelect(ctx), { device });
  const sel = ctx.select;
  const params = new ArrayBuffer(SELECT_PARAMS_BYTES);
  const u32 = new Uint32Array(params);
  const f32 = new Float32Array(params);
  u32[2] = pts.rBuf ? FLAG_PRECISE : 0;
  let kind;
  let packed = null;
  if (shape.box) {
    kind = 'box';
    const [x0, x1, y0, y1] = shape.box;
    const q = [splitQuery(x0 - pts.ox), splitQuery(y0 - pts.oy), splitQuery(x1 - pts.ox), splitQuery(y1 - pts.oy)];
    f32.set(q.map((v) => v[0]), 4);
    f32.set(q.map((v) => v[1]), 8);
  } else if (shape.radius) {
    kind = 'radius';
    const [cx, cy, r] = shape.radius;
    if (!(Number.isFinite(cx) && Number.isFinite(cy) && Number.isFinite(r) && r >= 0)) {
      throw new RangeError('radius needs a finite center and a finite radius >= 0');
    }
    const [xh, xl] = splitQuery(cx - pts.ox);
    const [yh, yl] = splitQuery(cy - pts.oy);
    f32.set([xh, yh, 0, r * r, xl, yl, 0, 0], 4);
  } else if (shape.polygon) {
    kind = 'polygon';
    const edges = polygonEdges(shape.polygon, shape.ringOffsets ?? null);
    if (edges.length > SELECT_MAX_EDGES) {
      throw new RangeError(`polygons of more than ${SELECT_MAX_EDGES} edges are not supported on WebGPU`);
    }
    packed = packPolygon(edges, pts.ox, pts.oy);
    u32[3] = packed.nedges;
    u32[12] = packed.nstrips;
    f32[13] = packed.sy0;
    f32[14] = packed.sscale;
  } else {
    throw new TypeError('shape needs one of box, radius or polygon');
  }

  const n = pts.n;
  const words = 2 * Math.ceil(n / 64);
  if (n === 0) return new Selection(0);
  const bytes = words * 4;
  const { maxStorageBufferBindingSize: maxBind } = device.limits;
  if (bytes > maxBind || (packed && packed.edges.byteLength > maxBind)) {
    throw new RangeError(`the selection of ${n} rows exceeds maxStorageBufferBindingSize=${maxBind}`);
  }
  const owned = [];
  const make = (desc) => {
    const b = ctx.buffer(desc);
    owned.push(b);
    return b;
  };
  try {
    const mask = make({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const staging = make({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    let edgeBuf = sel.placeholder;
    let stripBuf = sel.placeholder;
    if (packed) {
      edgeBuf = make({ size: packed.edges.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      stripBuf = make({
        size: Math.max(16, packed.strips.byteLength),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(edgeBuf, 0, packed.edges);
      device.queue.writeBuffer(stripBuf, 0, packed.strips);
    }
    const nchunks = Math.ceil(n / SELECT_CHUNK);
    const uniforms = new Uint8Array(nchunks * SELECT_PARAMS_STRIDE);
    for (let i = 0; i < nchunks; i++) {
      u32[0] = Math.min(SELECT_CHUNK, n - i * SELECT_CHUNK);
      u32[1] = i * SELECT_CHUNK;
      uniforms.set(new Uint8Array(params), i * SELECT_PARAMS_STRIDE);
    }
    const ubuf = make({ size: uniforms.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(ubuf, 0, uniforms);
    const buffers = [ubuf, pts.xBuf, pts.yBuf, pts.rBuf ?? ctx.emptyStorage, edgeBuf, stripBuf, mask];
    const bind = device.createBindGroup({
      layout: sel.layout,
      entries: buffers.map((buffer, binding) => ({
        binding,
        resource: binding === 0 ? { buffer, size: SELECT_PARAMS_BYTES } : { buffer },
      })),
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(sel.pipelines[kind]);
    for (let i = 0; i < nchunks; i++) {
      pass.setBindGroup(0, bind, [i * SELECT_PARAMS_STRIDE]);
      pass.dispatchWorkgroups(Math.ceil(Math.min(SELECT_CHUNK, n - i * SELECT_CHUNK) / WORKGROUP));
    }
    pass.end();
    enc.copyBufferToBuffer(mask, 0, staging, 0, bytes);
    device.queue.submit([enc.finish()]);
    await ctx.map(staging);
    const out = new Uint32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    return Selection.fromWords(n, out);
  } finally {
    for (const b of owned) b.destroy();
  }
}
