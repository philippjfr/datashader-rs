// Spatial selection on WebGPU-resident points: the rows inside a box, circle or polygon as a
// Selection bitmask, computed by select.wgsl from crates/datashader-wgsl.
//
// Same rules as datashader-core's GridIndex: inclusive boxes and circles, even-odd polygons
// with the half-open crossing test. Query coordinates are split into a float32 and its residual
// relative to the points' origin, and the points' residuals are read when they have them, so a
// row can only disagree with core when it is within float32 rounding of the boundary.

import { Selection } from './selection.js';
import {
  FLAG_PRECISE,
  SELECT_MAX_EDGES,
  SELECT_MAX_STRIPS,
  SELECT_WGSL,
  WHERE_FLAG_INT,
  WHERE_IN,
  WHERE_ISNAN,
  WHERE_MAX_MEMBERS,
  WHERE_NOTNAN,
  WHERE_RANGE,
  WHERE_WGSL,
  WORKGROUP,
} from './wgsl.js';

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

// ---------------------------------------------------------------------------
// Predicate selection (where.wgsl)
// ---------------------------------------------------------------------------

const WHERE_PARAMS_BYTES = 32;
const bits32 = new Float32Array(1);
const bitsU32 = new Uint32Array(bits32.buffer);
const F32_KEY_INF = 0xff800000;
const F32_KEY_NEG_INF = 0x007fffff;

/** The order-preserving key where.wgsl compares an f32 by; port of datashader_wgsl::key_f32. */
export function keyF32(v) {
  bits32[0] = v;
  const w = bitsU32[0];
  if (w === 0x80000000) return w;
  return w & 0x80000000 ? ~w >>> 0 : (w | 0x80000000) >>> 0;
}

/** @param {number} c */
export function keyI32(c) {
  return ((c | 0) ^ 0x80000000) >>> 0;
}

/**
 * Inclusive key range of the f32 values passing `lo <= v` (`<` if `loOpen`) and `v <= hi`
 * (`<` if `hiOpen`), compared exactly as float64; null when none pass. Port of
 * datashader_wgsl::f32_key_range.
 */
export function f32KeyRange(lo, loOpen, hi, hiOpen) {
  if (Number.isNaN(lo) || Number.isNaN(hi)) return null;
  let c = Math.fround(lo);
  let klo = keyF32(c);
  if (c < lo || (loOpen && c === lo)) {
    if (klo >= F32_KEY_INF) return null;
    klo += 1;
  }
  c = Math.fround(hi);
  let khi = keyF32(c);
  if (c > hi || (hiOpen && c === hi)) {
    if (khi <= F32_KEY_NEG_INF) return null;
    khi -= 1;
  }
  return klo <= khi ? [klo, khi] : null;
}

/** Key range of the i32 codes in `lo..=hi`, or null. */
export function i32KeyRange(lo, hi) {
  lo = Math.max(lo, -(2 ** 31));
  hi = Math.min(hi, 2 ** 31 - 1);
  return lo <= hi ? [keyI32(lo), keyI32(hi)] : null;
}

/**
 * The where.wgsl test of predicate `op` with `args` on an f32 column, or an i32 one with
 * `int`, as `{mode, lo, hi, members}`; null when no row can pass. Port of
 * datashader_wgpu::where_params, with the same arity checks as select().
 * @param {string} op
 * @param {ArrayLike<number>} args
 * @param {boolean} int
 */
export function whereTest(op, args, int) {
  const arity = { gt: 1, ge: 1, lt: 1, le: 1, between: 2, isnan: 0, notnan: 0 }[op];
  if (op !== 'in' && arity === undefined) {
    throw new RangeError(`unknown predicate ${JSON.stringify(op)}, expected one of gt, ge, lt, le, between, isnan, notnan, in`);
  }
  if (arity !== undefined && args.length !== arity) {
    throw new RangeError(`predicate ${JSON.stringify(op)} takes ${arity} argument(s), got ${args.length}`);
  }
  const range = (r) => (r ? { mode: WHERE_RANGE, lo: r[0], hi: r[1], members: null } : null);
  const [a, b] = [args[0], args[1]];
  if (op === 'isnan') return int ? null : { mode: WHERE_ISNAN, lo: 0, hi: 0, members: null };
  if (op === 'notnan') return int ? range(i32KeyRange(-Infinity, Infinity)) : { mode: WHERE_NOTNAN, lo: 0, hi: 0, members: null };
  if (op === 'in') {
    const keys = new Set();
    for (let k = 0; k < args.length; k++) {
      const m = args[k];
      if (!Number.isSafeInteger(m)) throw new RangeError('predicate "in" takes integers');
      if (int ? m >= -(2 ** 31) && m < 2 ** 31 : Math.fround(m) === m) keys.add(int ? keyI32(m) : keyF32(m));
    }
    if (keys.size > WHERE_MAX_MEMBERS) {
      throw new RangeError(`"in" with more than ${WHERE_MAX_MEMBERS} members is not supported on WebGPU`);
    }
    if (keys.size === 0) return null;
    const members = Uint32Array.from(keys).sort();
    return { mode: WHERE_IN, lo: 0, hi: 0, members };
  }
  if (int) {
    // Integer bounds as datashader-core's int_range: NaN thresholds pass nothing.
    if (Number.isNaN(a) || (op === 'between' && Number.isNaN(b))) return null;
    const bounds = {
      gt: [Math.floor(a) + 1, Infinity],
      ge: [Math.ceil(a), Infinity],
      lt: [-Infinity, Math.ceil(a) - 1],
      le: [-Infinity, Math.floor(a)],
      between: [Math.ceil(a), Math.floor(b)],
    }[op];
    return range(i32KeyRange(bounds[0], bounds[1]));
  }
  return range(
    {
      gt: () => f32KeyRange(a, true, Infinity, false),
      ge: () => f32KeyRange(a, false, Infinity, false),
      lt: () => f32KeyRange(-Infinity, false, a, true),
      le: () => f32KeyRange(-Infinity, false, a, false),
      between: () => f32KeyRange(a, false, b, false),
    }[op](),
  );
}

class GpuWhere {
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
        storage(3, 'storage'),
      ],
    });
    this.pipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.layout] }),
      compute: { module: device.createShaderModule({ code: WHERE_WGSL }), entryPoint: 'select_where' },
    });
  }
}

/**
 * The rows of WebGPU points whose `column` ('values' or 'categories') passes predicate `op`
 * (see select() for the operators), computed on the GPU without moving the points. Exactly
 * datashader-core's select on the float32 values or int32 codes the points hold.
 * @param {any} pts WebGPU Points from upload()
 * @param {'values' | 'categories'} column
 * @param {string} op
 * @param {ArrayLike<number>} [args]
 * @returns {Promise<Selection>}
 */
export async function selectWhereGpu(pts, column, op, args = []) {
  const int = column === 'categories';
  if (column !== 'values' && !int) throw new RangeError(`unknown column ${JSON.stringify(column)}, expected values or categories`);
  if (int ? !pts.hasCats : !pts.hasValues) throw new RangeError(`these points were uploaded without ${column}`);
  const test = whereTest(op, args, int);
  const { ctx } = pts;
  ctx.assertAlive();
  const n = pts.n;
  if (n === 0 || test === null) return new Selection(n);
  const { device } = ctx;
  if (ctx.where?.device !== device) ctx.where = Object.assign(new GpuWhere(ctx), { device });
  const kernel = ctx.where;
  const bytes = 8 * Math.ceil(n / 64);
  const { maxStorageBufferBindingSize: maxBind } = device.limits;
  if (bytes > maxBind) throw new RangeError(`the selection of ${n} rows exceeds maxStorageBufferBindingSize=${maxBind}`);
  const owned = [];
  const make = (desc) => {
    const b = ctx.buffer(desc);
    owned.push(b);
    return b;
  };
  try {
    const mask = make({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const staging = make({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const members = test.members ?? new Uint32Array(1);
    const mbuf = make({ size: Math.max(16, members.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(mbuf, 0, members);
    const params = new Uint32Array(WHERE_PARAMS_BYTES / 4);
    const nchunks = Math.ceil(n / SELECT_CHUNK);
    const uniforms = new Uint8Array(nchunks * SELECT_PARAMS_STRIDE);
    for (let i = 0; i < nchunks; i++) {
      params.set([
        Math.min(SELECT_CHUNK, n - i * SELECT_CHUNK),
        i * SELECT_CHUNK,
        test.mode,
        int ? WHERE_FLAG_INT : 0,
        test.lo,
        test.hi,
        test.members?.length ?? 0,
        0,
      ]);
      uniforms.set(new Uint8Array(params.buffer), i * SELECT_PARAMS_STRIDE);
    }
    const ubuf = make({ size: uniforms.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(ubuf, 0, uniforms);
    const buffers = [ubuf, int ? pts.cBuf : pts.vBuf, mbuf, mask];
    const bind = device.createBindGroup({
      layout: kernel.layout,
      entries: buffers.map((buffer, binding) => ({
        binding,
        resource: binding === 0 ? { buffer, size: WHERE_PARAMS_BYTES } : { buffer },
      })),
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(kernel.pipeline);
    for (let i = 0; i < nchunks; i++) {
      pass.setBindGroup(0, bind, [i * SELECT_PARAMS_STRIDE]);
      // One thread per 32 rows.
      pass.dispatchWorkgroups(Math.ceil(Math.min(SELECT_CHUNK, n - i * SELECT_CHUNK) / (32 * WORKGROUP)));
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
