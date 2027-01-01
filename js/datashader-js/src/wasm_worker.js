// The script each worker of the 'worker' backend runs (see worker.js): a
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
/** @type {Map<number, {pts: any}>} */
const shards = new Map();
/** @type {Map<number, any>} Ports to the other workers of the pool, by worker index. */
const peers = new Map();

// Aggregate buffers that came back after use. A fresh array of a few MB costs more to touch
// the first time (page faults, several at once in a pool) than aggregating into it, and the
// buffers this worker transfers away never return to its allocator, so it reuses them.
const SPARE_BYTES = 48 * 2 ** 20;
/** @type {(Uint32Array | Float32Array | Float64Array)[]} Oldest first. */
const spare = [];
let spareBytes = 0;

/**
 * A typed array of `len` elements, reused when one came back. The contents are not cleared:
 * aggregateInto overwrites every element.
 */
function take(Ctor, len) {
  const i = spare.findIndex((a) => a instanceof Ctor && a.length === len);
  if (i < 0) return new Ctor(len);
  const [a] = spare.splice(i, 1);
  spareBytes -= a.byteLength;
  return a;
}

function give(arrays) {
  for (const a of arrays) {
    if (!ArrayBuffer.isView(a) || a.byteLength === 0 || a.byteLength > SPARE_BYTES) continue;
    spare.push(a);
    spareBytes += a.byteLength;
  }
  while (spareBytes > SPARE_BYTES) spareBytes -= spare.shift().byteLength;
}

// setX and friends pass through a float64 buffer in WASM memory; chunking keeps it small.
const CHUNK = 1 << 20;

function writeColumns(s, start, { x, y, values, cats }) {
  const p = s.pts;
  for (let a = 0; a < x.length; a += CHUNK) {
    const b = Math.min(a + CHUNK, x.length);
    p.setX(x.subarray(a, b), start + a);
    p.setY(y.subarray(a, b), start + a);
    if (values) p.setValues(values.subarray(a, b), start + a);
    if (cats) p.setCategories(cats.subarray(a, b), start + a);
  }
}

function shard(h) {
  const s = shards.get(h);
  if (!s) throw new Error(`no points with handle ${h} in this worker`);
  return s;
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

/**
 * The rows of a shard to aggregate, as a datashader-wasm Selection, or null for all: the
 * selection `words` (complemented for `mode` 'unselected') within the time window `time`,
 * `{start, end, unit}` in the column's unit or `{empty: true}` (see columnWindow in time.js).
 */
function rowsOf(pts, words, mode, time) {
  const sel = words ? wasmSelection(pts.length, words) : null;
  if (mode === 'unselected') sel?.invert();
  if (!time) return sel;
  const rows = time.empty ? new wasm.Selection(pts.length) : pts.selectTime(time.start, time.end, time.unit);
  if (sel) {
    rows.and(sel);
    sel.free();
  }
  return rows;
}

const ops = {
  async init({ module, wasm: source }) {
    const mod = await import(module);
    await mod.default({ module_or_path: source });
    wasm = mod;
    return { version: mod.version() };
  },

  downsample({ algorithm, xF32, yF32, x, y, nOut, xMin, xMax, neighbors, minmaxRatio }) {
    const name = xF32 === yF32 ? (xF32 ? 'downsampleF32' : 'downsampleF64') : xF32 ? 'downsampleX32Y64' : 'downsampleX64Y32';
    return wasm[name](algorithm, x, y, nOut, xMin, xMax, neighbors, minmaxRatio);
  },

  upload({ h, capacity, hasValues, ncat, ox, oy, coordinates, cols }) {
    const pts = new wasm.Points(capacity, coordinates === 'cartesian' ? 'float32' : 'float64', hasValues, ncat, coordinates);
    pts.originX = ox;
    pts.originY = oy;
    const s = { pts };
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

  setTimes({ h, start, times, unit }) {
    shard(h).pts.setTimes(times, unit, start);
    return null;
  },

  bounds({ h }) {
    return Array.from(shard(h).pts.bounds());
  },

  // The aggregate in a reused buffer; the caller sends it back with `recycle` once copied.
  aggregate({ h, agg, view, words, mode, time, f64, key }) {
    const { pts } = shard(h);
    const [, , , , width, height] = view;
    const split = mode === 'split';
    if (key) pts.setColorKey(key);
    const cells = width * height * (split ? 2 : agg === 'count_cat' ? pts.ncat : agg === 'color_sum' ? 4 : (SUMMARY_PLANES[agg] ?? 1));
    const Ctor = agg === 'count' || agg === 'count_cat' || agg === 'color_sum' || agg in SUMMARY_PLANES || split ? Uint32Array : f64 ? Float64Array : Float32Array;
    const sel = rowsOf(pts, words, mode, time);
    try {
      const into = (/** @type {any} */ out) =>
        sel ? pts.aggregateSelectedInto(out, sel, split ? 'count_split' : agg, ...view) : pts.aggregateInto(out, agg, ...view);
      // Over the memory limit, core raises its error before writing, so nothing is allocated
      // here. The comparison is core's: a null limit means its default, NaN means none.
      if (cells * Ctor.BYTES_PER_ELEMENT > (view[6] ?? wasm.defaultMemoryLimit())) into(new Ctor(0));
      const out = take(Ctor, cells);
      try {
        into(out);
      } catch (e) {
        give([out]);
        throw e;
      }
      return out;
    } finally {
      sel?.free();
    }
  },

  cellCounts({ h, view, col, row }) {
    return shard(h).pts.cellCounts(...view, col, row);
  },

  recycle({ arrays }) {
    give(arrays);
    return null;
  },

  selectBox({ h, args }) {
    return shard(h).pts.selectBox(...args);
  },

  selectRadius({ h, args }) {
    return shard(h).pts.selectRadius(...args);
  },

  selectRadiusMeters({ h, args }) {
    return shard(h).pts.selectRadiusMeters(...args);
  },

  selectGeometry({ h, input, rangeCoordinates }) {
    return shard(h).pts.selectGeometry(input, undefined, false, rangeCoordinates);
  },

  selectPolygon({ h, coords, ringOffsets }) {
    return shard(h).pts.selectPolygon(coords, ringOffsets);
  },

  selectWhere({ h, column, predicate, args }) {
    return takeWords(shard(h).pts.select(column, predicate, args));
  },

  selectTime({ h, time }) {
    const { pts } = shard(h);
    return takeWords(time.empty ? new wasm.Selection(pts.length) : pts.selectTime(time.start, time.end, time.unit));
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
        else {
          if (!error) part = combine(kind, part, msg.part, shard(args.h).pts.ncat);
          const back = Object.values(msg.part);
          peers.get(rank + step).postMessage({ recycle: back }, back.map((a) => a.buffer));
        }
      } else {
        const to = peers.get(rank - step);
        if (error) to.postMessage({ req, error });
        else to.postMessage({ req, part }, partBuffers(part));
        return null;
      }
    }
    if (error) {
      if (part) give(Object.values(part));
      throw new Error(error);
    }
    return finish(part, args);
  },
};

/** Messages from peers by `${req}:${from}`, or the resolver of the reduce waiting for one. */
const pending = new Map();

function receive(msg, from) {
  if (msg.recycle) {
    give(msg.recycle);
    return;
  }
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

/** Reductions of the count_cat aggregate: shards merge counts, the root takes the measure. */
const MIXING = ['entropy', 'purity'];

/**
 * Planes of the summaries of count_cat. Shards cannot merge partial summaries, so they send
 * their non-zero per-category counts (datashader-wasm's categoryCells, at most one pair per
 * row), which merge by concatenation, and the root folds them into the summary.
 */
const SUMMARY_PLANES = { predominance: 3, entropy_count: 2 };

/**
 * A shard's partial aggregate for merging: `{v}` with the counts or the float32 min/max, `{s}`
 * with float64 sums for sum, `{s, c}` with sums and counts for mean, `{k}` with the per-category
 * counts for entropy and purity.
 */
function partial(args) {
  const { agg } = args;
  if (agg in SUMMARY_PLANES) {
    const { pts } = shard(args.h);
    const view = args.view.slice(0, 6);
    const sel = rowsOf(pts, args.words, args.mode, args.time);
    try {
      return { q: sel ? pts.categoryCellsSelected(sel, ...view) : pts.categoryCells(...view) };
    } finally {
      sel?.free();
    }
  }
  if (MIXING.includes(agg) && args.mode !== 'split') return { k: ops.aggregate({ ...args, agg: 'count_cat' }) };
  if (agg === 'mean') return { s: ops.aggregate({ ...args, agg: 'sum', f64: true }), c: ops.aggregate({ ...args, agg: 'count' }) };
  if (agg === 'sum') return { s: ops.aggregate({ ...args, f64: true }) };
  return { v: ops.aggregate(args) };
}

/** The merged partial as the aggregate a single shard returns. */
function finish(part, { h, agg, view }) {
  if (part.v) return part.v;
  if (part.q) return wasm.summaryOfCells(part.q, shard(h).pts.ncat, view[4] * view[5], agg);
  if (part.k) {
    const ncat = shard(h).pts.ncat;
    const out = take(Float32Array, part.k.length / ncat);
    try {
      wasm.mixingInto(out, part.k, ncat, agg);
    } catch (e) {
      give([out]);
      throw e;
    } finally {
      give([part.k]);
    }
    return out;
  }
  const out = take(Float32Array, part.s.length);
  if (part.c) for (let i = 0; i < out.length; i++) out[i] = part.c[i] ? part.s[i] / part.c[i] : NaN;
  else out.set(part.s);
  give(Object.values(part));
  return out;
}

function partBuffers(part) {
  return Object.values(part).map((a) => a.buffer);
}

/**
 * Merges partial `b` into `a` cell by cell and returns `a`, with the core's rules: counts add;
 * sums add with IEEE arithmetic (so +inf and -inf give NaN) and skip empty cells; min and max
 * keep the extreme value and rank -0 below 0. One loop per array type keeps each loop
 * monomorphic, which V8 runs several times faster.
 */
function combine(kind, a, b, ncat) {
  if (a.q) a.q = mergeCells(a.q, b.q, ncat);
  else if (a.k) addCounts(a.k, b.k);
  else if (a.s) {
    addSums(a.s, b.s);
    if (a.c) addCounts(a.c, b.c);
  } else if (kind === 'min') minInto(a.v, b.v);
  else if (kind === 'max') maxInto(a.v, b.v);
  else addCounts(a.v, b.v);
  return a;
}

/**
 * Two packed categoryCells of `ncat` categories (the ncat + 1 starts, the cells, the counts)
 * as one, category by category (datashader-core's CategoryCells::merge).
 * @param {Uint32Array} a @param {Uint32Array} b @param {number} ncat
 */
function mergeCells(a, b, ncat) {
  const ma = a[ncat];
  const mb = b[ncat];
  const out = new Uint32Array(ncat + 1 + 2 * (ma + mb));
  const cells = ncat + 1;
  const counts = cells + ma + mb;
  let w = 0;
  for (let k = 0; k < ncat; k++) {
    out[k] = w;
    for (const [p, m] of [[a, ma], [b, mb]]) {
      const s = p[k];
      const e = p[k + 1];
      out.set(p.subarray(cells + s, cells + e), cells + w);
      out.set(p.subarray(cells + m + s, cells + m + e), counts + w);
      w += e - s;
    }
  }
  out[ncat] = w;
  return out;
}

/** @param {Uint32Array} a @param {Uint32Array} b */
function addCounts(a, b) {
  for (let i = 0; i < a.length; i++) a[i] += b[i];
}

// datashader-wasm marks an empty float64 sum cell with this NaN payload (little-endian words),
// so a cell whose sum is NaN stays distinct from one without points.
const EMPTY_LO = 0xe3b70001;
const EMPTY_HI = 0x7ff80000;

/** @param {Float64Array} a @param {Float64Array} b */
function addSums(a, b) {
  const aw = new Uint32Array(a.buffer, a.byteOffset, a.length * 2);
  const bw = new Uint32Array(b.buffer, b.byteOffset, b.length * 2);
  for (let i = 0; i < a.length; i++) {
    const v = b[i];
    if (v !== v && bw[2 * i] === EMPTY_LO && bw[2 * i + 1] === EMPTY_HI) continue;
    const o = a[i];
    a[i] = o !== o && aw[2 * i] === EMPTY_LO && aw[2 * i + 1] === EMPTY_HI ? v : o + v;
  }
}

/** @param {Float32Array} a @param {Float32Array} b */
function minInto(a, b) {
  for (let i = 0; i < a.length; i++) {
    const v = b[i];
    const o = a[i];
    if (o !== o || v < o || (v === 0 && o === 0 && 1 / v < 0)) a[i] = v;
  }
}

/** @param {Float32Array} a @param {Float32Array} b */
function maxInto(a, b) {
  for (let i = 0; i < a.length; i++) {
    const v = b[i];
    const o = a[i];
    if (o !== o || v > o || (v === 0 && o === 0 && 1 / v > 0)) a[i] = v;
  }
}

function transferables(result) {
  return ArrayBuffer.isView(result) ? [result.buffer] : [];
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
