// The script each worker of the 'worker' backend runs (see worker_backend.js): a
// datashader-wasm instance holding one shard of rows per resident Points, answering upload,
// write, aggregate, select and merge requests. Runs as a browser module worker or a Node
// worker_threads worker.
//
// Requests are `{id, op, ...args}`; replies are `{id, result}` or `{id, error, name}`, with
// result buffers transferred, never copied. Messages are handled in order, so a write posted
// before an aggregate is always visible to it.

const port = typeof self === 'undefined' ? (await import('node:worker_threads')).parentPort : self;

/** @type {any} */
let wasm = null;
/** @type {Map<number, {pts: any, writes: number, indexedAt: number}>} */
const shards = new Map();
/** @type {Map<number, any>} Ports to the other workers of the pool, by worker index. */
const peers = new Map();

// setX and friends pass through a float64 buffer in WASM memory; chunking keeps it small.
const CHUNK = 1 << 20;

function writeColumns(s, start, { x, y, values, cats }) {
  const p = s.pts;
  for (let a = 0; a < x.length; a += CHUNK) {
    const b = Math.min(a + CHUNK, x.length);
    p.setX(x.subarray(a, b), start + a);
    p.setY(y.subarray(a, b), start + a);
    if (values) p.setValues(values.subarray(a, b), start + a);
    if (cats) p.setCategories(cats instanceof Int32Array ? cats.subarray(a, b) : Int32Array.from(cats.subarray(a, b)), start + a);
  }
  s.writes++;
}

function shard(h) {
  const s = shards.get(h);
  if (!s) throw new Error(`no points with handle ${h} in this worker`);
  return s;
}

function indexed(s) {
  if (s.indexedAt !== s.writes) {
    s.pts.buildIndex();
    s.indexedAt = s.writes;
  }
  return s.pts;
}

/** A copy of the words of a datashader-wasm Selection, which is then freed. */
function takeWords(sel) {
  try {
    return sel.words().slice();
  } finally {
    sel.free();
  }
}

/** `words` (32-bit halves, `capacity` rows of this shard) as a datashader-wasm Selection. */
function wasmSelection(capacity, words) {
  const full = new Uint32Array(2 * Math.ceil(capacity / 64));
  full.set(words.subarray(0, Math.min(words.length, full.length)));
  return wasm.Selection.fromWords(capacity, full);
}

const ops = {
  async init({ module, wasm: source }) {
    const mod = await import(module);
    await mod.default({ module_or_path: source });
    wasm = mod;
    return { version: mod.version() };
  },

  upload({ h, capacity, hasValues, ncat, ox, oy, cols }) {
    const pts = new wasm.Points(capacity, 'float32', hasValues, ncat);
    pts.originX = ox;
    pts.originY = oy;
    const s = { pts, writes: 0, indexedAt: -1 };
    shards.set(h, s);
    try {
      writeColumns(s, 0, cols);
    } catch (e) {
      shards.delete(h);
      pts.free();
      throw e;
    }
    return Array.from(pts.bounds());
  },

  write({ h, start, cols }) {
    writeColumns(shard(h), start, cols);
    return null;
  },

  bounds({ h }) {
    return Array.from(shard(h).pts.bounds());
  },

  aggregate({ h, agg, view, words, mode, f64 }) {
    const { pts } = shard(h);
    if (!words) return f64 ? pts.aggregateF64(agg, ...view) : pts.aggregate(agg, ...view);
    const sel = wasmSelection(pts.length, words);
    try {
      if (mode === 'split') return pts.countSplit(sel, ...view);
      if (mode === 'unselected') sel.invert();
      return f64 ? pts.aggregateSelectedF64(sel, agg, ...view) : pts.aggregateSelected(sel, agg, ...view);
    } finally {
      sel.free();
    }
  },

  selectBox({ h, args }) {
    return indexed(shard(h)).selectBox(...args).slice();
  },

  selectRadius({ h, args }) {
    return indexed(shard(h)).selectRadius(...args).slice();
  },

  selectPolygon({ h, coords, ringOffsets }) {
    return indexed(shard(h)).selectPolygon(coords, ringOffsets ?? undefined).slice();
  },

  selectWhere({ h, column, predicate, args }) {
    return takeWords(shard(h).pts.select(column, predicate, args));
  },

  destroy({ h }) {
    shards.get(h)?.pts.free();
    shards.delete(h);
    return null;
  },

  // The other workers of the pool, for merging partial aggregates without going through the
  // main thread: `ports[j]` reaches worker j.
  peers({ ports }) {
    for (const [j, p] of Object.entries(ports)) {
      const deliver = (/** @type {any} */ msg) => receive(msg, Number(j));
      if (typeof p.on === 'function') p.on('message', deliver);
      else p.onmessage = (/** @type {MessageEvent} */ ev) => deliver(ev.data);
      peers.set(Number(j), p);
    }
    return null;
  },

  // One shard's part of a sharded aggregate: its partial, merged with the partials of the
  // shards below it in a binary tree (shard `rank` takes `rank + 1`, `rank + 2`, `rank + 4`,
  // ... while `rank` is a multiple of twice the step), then sent to its parent. Shard 0 returns
  // the aggregate; the others return null. A failure travels up the tree in place of a
  // partial, so every shard still hears from its children and none waits forever.
  async reduce({ req, rank, size, kind, ...args }) {
    let part = null;
    let error = null;
    try {
      part = partial(args);
    } catch (e) {
      error = e instanceof Error ? e.message : String(e);
    }
    for (let step = 1; step < size; step *= 2) {
      if (rank % (2 * step) === 0) {
        if (rank + step >= size) continue;
        const msg = await inbox(req, rank + step);
        if (msg.error) error ??= msg.error;
        else if (!error) part = combine(kind, part, msg.part);
      } else {
        const to = peers.get(rank - step);
        if (error) to.postMessage({ req, error });
        else to.postMessage({ req, part }, partBuffers(part));
        return null;
      }
    }
    if (error) throw new Error(error);
    return finish(part);
  },
};

/** Messages from peers by `${req}:${from}`, or the resolver of the reduce waiting for one. */
const pending = new Map();

function receive(msg, from) {
  const key = `${msg.req}:${from}`;
  const waiting = pending.get(key);
  if (waiting) {
    pending.delete(key);
    waiting(msg);
  } else pending.set(key, msg);
}

function inbox(req, from) {
  const key = `${req}:${from}`;
  const msg = pending.get(key);
  if (msg) {
    pending.delete(key);
    return Promise.resolve(msg);
  }
  return new Promise((resolve) => pending.set(key, resolve));
}

/**
 * A shard's partial aggregate for merging: `{v}` with the counts or the float32 min/max, `{s}`
 * with float64 sums for sum, `{s, c}` with sums and counts for mean.
 */
function partial(args) {
  const { agg } = args;
  if (agg === 'mean') return { s: ops.aggregate({ ...args, agg: 'sum', f64: true }), c: ops.aggregate({ ...args, agg: 'count' }) };
  if (agg === 'sum') return { s: ops.aggregate({ ...args, f64: true }) };
  return { v: ops.aggregate(args) };
}

/** The merged partial as the aggregate a single shard returns. */
function finish(part) {
  if (part.v) return part.v;
  const out = new Float32Array(part.s.length);
  if (part.c) for (let i = 0; i < out.length; i++) out[i] = part.c[i] ? part.s[i] / part.c[i] : NaN;
  else out.set(part.s);
  return out;
}

function partBuffers(part) {
  return Object.values(part).map((a) => a.buffer);
}

/**
 * Merges partial `b` into `a` cell by cell and returns `a`. Counts add; sums add with NaN
 * for a cell neither has; min and max keep the extreme non-NaN value. One loop per array
 * type keeps each loop monomorphic, which V8 runs several times faster.
 */
function combine(kind, a, b) {
  if (a.s) {
    addSums(a.s, b.s);
    if (a.c) addCounts(a.c, b.c);
  } else if (kind === 'min') minInto(a.v, b.v);
  else if (kind === 'max') maxInto(a.v, b.v);
  else addCounts(a.v, b.v);
  return a;
}

/** @param {Uint32Array} a @param {Uint32Array} b */
function addCounts(a, b) {
  for (let i = 0; i < a.length; i++) a[i] += b[i];
}

/** @param {Float64Array} a @param {Float64Array} b */
function addSums(a, b) {
  for (let i = 0; i < a.length; i++) {
    const v = b[i];
    if (v === v) {
      const o = a[i];
      a[i] = o === o ? o + v : v;
    }
  }
}

/** @param {Float32Array} a @param {Float32Array} b */
function minInto(a, b) {
  for (let i = 0; i < a.length; i++) {
    const v = b[i];
    const o = a[i];
    if (o !== o || v < o) a[i] = v;
  }
}

/** @param {Float32Array} a @param {Float32Array} b */
function maxInto(a, b) {
  for (let i = 0; i < a.length; i++) {
    const v = b[i];
    const o = a[i];
    if (o !== o || v > o) a[i] = v;
  }
}

function transferables(result) {
  if (ArrayBuffer.isView(result)) return [result.buffer];
  if (result && typeof result === 'object') return Object.values(result).filter((a) => ArrayBuffer.isView(a)).map((a) => a.buffer);
  return [];
}

let queue = Promise.resolve();

function handle({ id, op, ...args }) {
  // Requests run one after another, init included, so nothing races the module load.
  queue = queue.then(async () => {
    try {
      if (!ops[op]) throw new Error(`unknown worker op ${op}`);
      if (op !== 'init' && !wasm) throw new Error('datashader-wasm is not loaded in this worker');
      const result = await ops[op](args);
      port.postMessage({ id, result }, transferables(result));
    } catch (e) {
      port.postMessage({ id, error: e instanceof Error ? e.message : String(e), name: e?.name ?? 'Error' });
    }
  });
}

if (typeof self === 'undefined') port.on('message', handle);
else self.onmessage = (ev) => handle(ev.data);
