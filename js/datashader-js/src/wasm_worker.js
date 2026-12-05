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

  // Combines the partial aggregates of the shards into one (see worker_backend.js).
  merge({ agg, parts, counts }) {
    return mergeParts(agg, parts, counts);
  },
};

/**
 * Merge shard aggregates cell by cell. Counts (count, count_cat, split) add. sum parts are
 * float64 and add, with NaN for a cell no shard has. min/max keep the extreme non-NaN value.
 * mean divides the float64 sums by the merged counts. The result is a Uint32Array for counts,
 * else a Float32Array, as a single-shard aggregate would be.
 */
function mergeParts(agg, parts, counts) {
  const len = parts[0].length;
  if (parts[0] instanceof Uint32Array) {
    const out = parts[0];
    for (let p = 1; p < parts.length; p++) {
      const src = parts[p];
      for (let i = 0; i < len; i++) out[i] += src[i];
    }
    return out;
  }
  const out = new Float32Array(len);
  if (agg === 'min' || agg === 'max') {
    out.set(parts[0]);
    const max = agg === 'max';
    for (let p = 1; p < parts.length; p++) {
      const src = parts[p];
      for (let i = 0; i < len; i++) {
        const v = src[i];
        const o = out[i];
        if (o !== o || (max ? v > o : v < o)) out[i] = v;
      }
    }
    return out;
  }
  // sum and mean: float64 partial sums, NaN where a shard has no value.
  const acc = new Float64Array(len).fill(NaN);
  for (const src of parts) {
    for (let i = 0; i < len; i++) {
      const v = src[i];
      if (v === v) acc[i] = acc[i] === acc[i] ? acc[i] + v : v;
    }
  }
  if (agg === 'mean') {
    const n = new Uint32Array(len);
    for (const c of counts) for (let i = 0; i < len; i++) n[i] += c[i];
    for (let i = 0; i < len; i++) out[i] = n[i] ? acc[i] / n[i] : NaN;
  } else {
    for (let i = 0; i < len; i++) out[i] = acc[i];
  }
  return out;
}

function transferables(result) {
  if (ArrayBuffer.isView(result)) return [result.buffer];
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
