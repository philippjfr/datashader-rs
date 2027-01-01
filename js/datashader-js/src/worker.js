// datashader-js/worker: the 'worker' backend, datashader-wasm in Web Workers, so uploads,
// aggregation, the spatial index and selections run off the main thread and only finished
// aggregates and bitmasks come back (transferred, not copied). Importing this module registers
// backend 'worker', which 'auto' tries after WebGPU and before the JS CPU loop. The workers
// start on first use, not at import.
//
// Rows are split into contiguous shards, one per worker, each held by its own single-threaded
// datashader-wasm instance. Every worker aggregates its shard and the partial grids are merged
// pairwise in the workers. This uses every core without SharedArrayBuffer or WASM threads, so
// it works on pages that are not cross-origin isolated. Shard starts are multiples of 64 rows,
// so a shard's selection words are a contiguous slice of the whole bitmask.
//
// Datasets smaller than two shards of MIN_SHARD_ROWS stay in one worker and give exactly the
// 'wasm' backend's aggregates. With several shards, count, count_cat, min, max and split are
// still exact; sum and mean add float64 partial sums pairwise, which can differ from a single
// pass in the last float32 bit.

import { axisScale } from './aggregate_wire.js';
import { DEFAULT_MEMORY_LIMIT, Points, Selection, registerBackend } from './datashader.js';
import { prepareTypedArrays } from './downsample.js';
import { checkWhereColumn, clearTail } from './selection.js';
import { columnWindow } from './time.js';

/** Rows per shard below which a dataset is not split further. */
export const MIN_SHARD_ROWS = 1 << 18;

/**
 * @typedef {object} WorkerBackendOptions
 * @property {number} [workers] Workers in the pool. Defaults to `navigator.hardwareConcurrency`
 *   capped at 8; 1 gives a single background worker.
 * @property {string | URL} [module] URL of the datashader-wasm module (its JS glue), imported
 *   by each worker. Workers do not see the page's import map, so the default resolves the
 *   bare `@holoviz/datashader-wasm` specifier here with `import.meta.resolve`.
 * @property {string | URL | WebAssembly.Module | BufferSource} [wasm] The .wasm: a URL, bytes
 *   or a compiled module. Defaults to `datashader_wasm_bg.wasm` next to `module`. It is
 *   compiled once on this thread and the module is shared with every worker.
 * @property {string | URL} [workerUrl] URL of wasm_worker.js; defaults to the file next to this one.
 * @property {number} [minShardRows] Rows per shard below which a dataset is not split
 *   further (default {@link MIN_SHARD_ROWS}).
 * @property {boolean} [auto=true] Let 'auto' pick this backend after WebGPU.
 */

/**
 * @typedef {object} WorkerInfo
 * @property {number} workers Workers in the pool.
 * @property {'single' | 'sharded'} mode
 * @property {boolean} simd Whether the .wasm uses SIMD instructions (always false: a SIMD
 *   build measured no faster, aggregation being bound by scattered memory writes).
 * @property {boolean} threads Whether WASM threads are used (always false; see the module
 *   comment).
 * @property {boolean | null} cross_origin_isolated
 * @property {string} capability A one-line summary, e.g. `worker: datashader-wasm <version>, 8
 *   workers, sharded`.
 */

class WorkerError extends Error {}

/** One worker and its pending requests. */
class Channel {
  /** @param {any} worker A Web Worker or Node worker_threads Worker. */
  constructor(worker) {
    this.worker = worker;
    this.next = 0;
    /** @type {Map<number, {resolve: (v: any) => void, reject: (e: Error) => void}>} */
    this.pending = new Map();
    /** @type {Error | null} */
    this.dead = null;
    /** @type {(() => void) | null} Called once when the worker dies. */
    this.onDead = null;
    const onMessage = (/** @type {any} */ msg) => {
      const p = this.pending.get(msg.id);
      if (!p) return;
      this.pending.delete(msg.id);
      if (this.pending.size === 0) this.worker.unref?.();
      if ('error' in msg) {
        const Ctor = msg.name === 'RangeError' ? RangeError : msg.name === 'TypeError' ? TypeError : WorkerError;
        p.reject(new Ctor(msg.error));
      } else p.resolve(msg.result);
    };
    const onError = (/** @type {any} */ e) => {
      if (this.dead) return;
      this.fail(new Error(`datashader worker failed: ${e?.message ?? e}`));
      this.onDead?.();
    };
    if (typeof worker.on === 'function') {
      worker.on('message', onMessage);
      worker.on('error', onError);
      worker.on('exit', (/** @type {number} */ code) => onError(`exited with code ${code}`));
      worker.unref?.();
    } else {
      worker.onmessage = (/** @type {MessageEvent} */ ev) => onMessage(ev.data);
      worker.onerror = (/** @type {ErrorEvent} */ ev) => {
        ev.preventDefault?.();
        onError(ev);
      };
    }
  }

  /**
   * @param {string} op
   * @param {object} args
   * @param {Transferable[]} [transfer]
   * @returns {Promise<any>}
   */
  call(op, args, transfer = []) {
    if (this.dead) return Promise.reject(this.dead);
    const id = this.next++;
    return new Promise((resolve, reject) => {
      // A Node worker only keeps the process alive while a request is pending.
      if (this.pending.size === 0) this.worker.ref?.();
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ id, op, ...args }, transfer);
    });
  }

  /** @param {Error} error */
  fail(error) {
    this.dead ??= error;
    for (const p of this.pending.values()) p.reject(this.dead);
    this.pending.clear();
  }

  terminate() {
    this.fail(new Error('the worker pool was terminated'));
    this.worker.terminate();
  }
}

let nextHandle = 1;

/**
 * Points held by the worker pool: row shards in datashader-wasm memory inside the workers.
 * Call `destroy()` to free them.
 */
export class WorkerPoints extends Points {
  /**
   * @param {Pool} pool
   * @param {{x: any, y: any, values: any, ox: number, oy: number, cats: any, ncat: number,
   *   capacity: number, coordinates?: import('./datashader.js').Coordinates}} columns
   */
  constructor(pool, { x, y, values, ox, oy, cats, ncat, capacity, coordinates = 'cartesian' }) {
    super({ backend: 'worker', n: x.length, ox, oy, hasValues: values !== null, hasCats: cats !== null, ncat });
    this.capacity = Math.max(this.n, capacity);
    this.pool = pool;
    this.coordinates = coordinates;
    this.handle = nextHandle++;
    /** @type {{ch: Channel, start: number, capacity: number}[]} */
    this.shards = pool.split(this.capacity);
    /** @type {WorkerInfo} What the points run on. */
    this.info = pool.info(this.shards.length);
    /** @type {Promise<any>} Writes posted so far; a failed one rejects later requests. */
    this._writes = Promise.resolve();
    /** @type {Promise<any>} */
    this.ready = Promise.all(
      this.shards.map((s) => {
        const cols = slice({ x, y, values, cats }, s.start, Math.min(s.start + s.capacity, this.n));
        const args = { h: this.handle, capacity: s.capacity, hasValues: this.hasValues, ncat: this.hasCats ? ncat : 0, ox, oy, coordinates, cols };
        return s.ch.call('upload', args, buffers(cols));
      }),
    );
  }

  get writable() {
    return true;
  }

  get selectable() {
    return true;
  }

  get timed() {
    return true;
  }

  _writeTimes(start, times, unit) {
    this.live();
    for (const s of this.shards) {
      const a = Math.max(start, s.start);
      const b = Math.min(start + times.length, s.start + s.capacity);
      if (a >= b) continue;
      const part = times.slice(a - start, b - start);
      const p = s.ch.call('setTimes', { h: this.handle, start: a - s.start, times: part, unit }, [part.buffer]);
      this._writes = Promise.all([this._writes, p]);
      this._writes.catch(() => {});
    }
  }

  /**
   * A time window as the workers take it: bounds in the column's unit, or `{empty: true}`.
   * @private
   */
  _time(window) {
    const w = columnWindow(window, this.timeUnit);
    return w ? { start: w.start, end: w.end, unit: this.timeUnit } : { empty: true };
  }

  /**
   * Like {@link Points#write}, posted to the workers holding the rows; the columns are copied
   * first, so the caller may reuse them. Requests made afterwards see the rows. A write that
   * fails in a worker makes the next request on these points reject with its error.
   * @param {number} start
   * @param {import('./datashader.js').NumericArray} x
   * @param {import('./datashader.js').NumericArray} y
   * @param {import('./datashader.js').NumericArray | null} [values]
   * @param {import('./datashader.js').CategoryCodes | null} [categories]
   * @param {BigInt64Array | ArrayLike<number | Date | null> | null} [times]
   */
  write(start, x, y, values = null, categories = null, times = null) {
    this._checkWrite(start, x, y, values, categories);
    this.live();
    const k = x.length;
    const cols = { x, y, values: this.hasValues ? values : null, cats: this.hasCats ? categories : null };
    for (const s of this.shards) {
      const a = Math.max(start, s.start);
      const b = Math.min(start + k, s.start + s.capacity);
      if (a >= b) continue;
      const part = slice(cols, a - start, b - start);
      const p = s.ch.call('write', { h: this.handle, start: a - s.start, cols: part }, buffers(part));
      this._writes = Promise.all([this._writes, p]);
      this._writes.catch(() => {});
    }
    this.n = Math.max(this.n, start + k);
    this._writeRowTimes(start, k, times);
  }

  /** @private */
  live() {
    if (!this.pool) throw new Error('worker points were destroyed');
    return this.pool;
  }

  /**
   * Waits for the upload and rejects with a failed write, if any.
   * @private
   */
  async _settled() {
    this.live();
    await this.ready;
    await this._writes;
  }

  /** The data bounds `[xMin, xMax, yMin, yMax]` of the stored rows, in absolute units. */
  async bounds() {
    await this._settled();
    const parts = await Promise.all(this.shards.map((s) => s.ch.call('bounds', { h: this.handle })));
    const b = [Infinity, -Infinity, Infinity, -Infinity];
    for (const [x0, x1, y0, y1] of parts) {
      b[0] = Math.min(b[0], x0);
      b[1] = Math.max(b[1], x1);
      b[2] = Math.min(b[2], y0);
      b[3] = Math.max(b[3], y1);
    }
    return b;
  }

  /**
   * @param {number} width
   * @param {number} height
   * @param {[number, number]} xRange
   * @param {[number, number]} yRange
   * @param {string} agg
   * @param {import('./datashader.js').AggregateOptions} [opts]
   */
  async aggregate(
    width,
    height,
    xRange,
    yRange,
    agg,
    { memoryLimit = DEFAULT_MEMORY_LIMIT, selection = null, selectionMode = 'selected', colors = null, timeWindow = null } = {},
  ) {
    axisScale(xRange[0], xRange[1], width, 'x');
    axisScale(yRange[0], yRange[1], height, 'y');
    await this._settled();
    const view = [xRange[0], xRange[1], yRange[0], yRange[1], width, height, memoryLimit];
    const mode = selection ? selectionMode : null;
    // A split aggregate counts selected and unselected rows whatever the reduction, as on 'wasm'.
    if (mode === 'split') agg = 'count';
    const h = this.handle;
    const key = agg === 'color_sum' ? Uint8Array.from(colors.flat()) : null;
    const time = timeWindow ? this._time(timeWindow) : null;
    const request = (/** @type {{ch: Channel, start: number, capacity: number}} */ s, op, extra = {}) => {
      const words = selection ? shardWords(selection, s) : null;
      return s.ch.call(op, { ...extra, h, agg, view, words, mode, time, key }, words ? [words.buffer] : []);
    };
    if (this.shards.length === 1) return { data: keep(this.shards[0].ch, await request(this.shards[0], 'aggregate')), backend: 'worker' };
    // The shards merge their partial grids among themselves, pairwise in a binary tree over
    // the ports between workers, so only the finished aggregate comes back to this thread.
    const req = this.pool.nextRequest++;
    const size = this.shards.length;
    const results = await Promise.all(
      this.shards.map((s, rank) => request(s, 'reduce', { req, rank, size, kind: agg })),
    );
    return { data: keep(this.shards[0].ch, results[0]), backend: 'worker' };
  }

  async cellCounts(width, height, xRange, yRange, col, row) {
    this._checkCell(width, height, col, row);
    axisScale(xRange[0], xRange[1], width, 'x');
    axisScale(yRange[0], yRange[1], height, 'y');
    await this._settled();
    const view = [xRange[0], xRange[1], yRange[0], yRange[1], width, height];
    const parts = await Promise.all(this.shards.map((s) => s.ch.call('cellCounts', { h: this.handle, view, col, row })));
    const out = new Uint32Array(this.ncat);
    for (const p of parts) for (let k = 0; k < out.length; k++) out[k] += p[k];
    return out;
  }

  /**
   * One selection request per shard, assembled into a Selection over the first `n` rows.
   * @param {(s: {ch: Channel, start: number, capacity: number}) => Promise<Uint32Array>} request
   * @private
   */
  async _select(request) {
    await this._settled();
    const parts = await Promise.all(this.shards.map(request));
    const n = this.n;
    const out = new Selection(n);
    this.shards.forEach((s, i) => {
      const at = s.start / 32;
      if (at >= out.words.length) return;
      const words = parts[i];
      out.words.set(words.subarray(0, Math.min(words.length, out.words.length - at)), at);
    });
    // Rows past n hold NaN coordinates and -1 codes, which some predicates still pass.
    clearTail(out.words, n);
    return out;
  }

  async selectBox(xMin, xMax, yMin, yMax) {
    return this._select((s) => s.ch.call('selectBox', { h: this.handle, args: [xMin, xMax, yMin, yMax] }));
  }

  async selectRadius(cx, cy, r) {
    return this._select((s) => s.ch.call('selectRadius', { h: this.handle, args: [cx, cy, r] }));
  }

  async selectRadiusMeters(lon, lat, meters, coordinates = undefined) {
    const args = [lon, lat, meters, coordinates];
    return this._select((s) => s.ch.call('selectRadiusMeters', { h: this.handle, args }));
  }

  async selectGeometry(input, rangeCoordinates = 'cartesian') {
    return this._select((s) => s.ch.call('selectGeometry', { h: this.handle, input, rangeCoordinates }));
  }

  async selectPolygon(coords, ringOffsets = null) {
    const c = Float64Array.from(coords);
    const r = ringOffsets == null ? null : Uint32Array.from(ringOffsets);
    return this._select((s) => s.ch.call('selectPolygon', { h: this.handle, coords: c, ringOffsets: r }));
  }

  async selectWhere(column, op, args = []) {
    checkWhereColumn(column);
    const a = Array.from(args);
    return this._select((s) => s.ch.call('selectWhere', { h: this.handle, column, predicate: op, args: a }));
  }

  async selectTime(window) {
    this._checkTimes();
    const time = this._time(window);
    return this._select((s) => s.ch.call('selectTime', { h: this.handle, time }));
  }

  destroy() {
    if (!this.pool) return;
    for (const s of this.shards) s.ch.call('destroy', { h: this.handle }).catch(() => {});
    this.pool = null;
  }
}

/**
 * A copy of an aggregate from a worker, whose buffer goes back to that worker for its next
 * aggregate. Copying here is cheaper than the worker touching a fresh buffer every time: this
 * thread's allocator gets the memory of dropped aggregates back, the worker's never does.
 * @template {Uint32Array | Float32Array} T
 * @param {Channel} ch
 * @param {T} data
 * @returns {T}
 */
function keep(ch, data) {
  const copy = /** @type {T} */ (data.slice());
  ch.call('recycle', { arrays: [data] }, [data.buffer]).catch(() => {});
  return copy;
}

/**
 * The words of `selection` for the rows of shard `s`, as a fresh array to transfer.
 * @param {Selection} selection
 * @param {{start: number, capacity: number}} s
 */
function shardWords(selection, s) {
  const a = s.start / 32;
  return selection.words.slice(a, Math.min(a + 2 * Math.ceil(s.capacity / 64), selection.words.length));
}

/**
 * Copies of rows `[a, b)` of each column. Copies (not views) so their buffers can be
 * transferred without detaching the caller's arrays.
 */
function slice({ x, y, values, cats }, a, b) {
  const part = (/** @type {any} */ c) => {
    if (c == null) return null;
    if (ArrayBuffer.isView(c)) return /** @type {any} */ (c).slice(a, b);
    return Float64Array.from(Array.prototype.slice.call(c, a, b));
  };
  const catsPart = cats == null ? null : Points._sliceCategoryCodes(cats, a, b);
  return { x: part(x), y: part(y), values: part(values), cats: catsPart };
}

function buffers(cols) {
  return Object.values(cols)
    .filter((c) => c)
    .map((c) => c.buffer);
}

/** A pool of workers, each with datashader-wasm loaded. */
class Pool {
  /**
   * @param {Channel[]} channels
   * @param {string} version datashader-wasm version.
   */
  constructor(channels, version, minShardRows = MIN_SHARD_ROWS) {
    this.channels = channels;
    this.minShardRows = minShardRows;
    // Shards wait on each other while merging, so one dead worker stalls the rest: stop them.
    for (const ch of channels) ch.onDead = () => this.terminate();
    /** Identifies a sharded aggregate to the workers merging it. */
    this.nextRequest = 0;
    this.version = version;
    this.merges = 0;
  }

  /**
   * Shards for `capacity` rows: up to one per worker, at least `minShardRows` each (one
   * shard below that), starting at multiples of 64 rows.
   * @param {number} capacity
   */
  split(capacity) {
    const k = Math.max(1, Math.min(this.channels.length, Math.floor(capacity / this.minShardRows)));
    const size = Math.ceil(capacity / k / 64) * 64;
    const out = [];
    for (let i = 0; i < k; i++) {
      const start = i * size;
      if (start >= capacity && i > 0) break;
      out.push({ ch: this.channels[i], start, capacity: Math.max(0, Math.min(size, capacity - start)) });
    }
    return out;
  }

  /** True when a worker has crashed, so the pool has to be replaced. */
  get broken() {
    return this.channels.some((ch) => ch.dead);
  }

  /**
   * Run 1D downsampling in a worker thread without detaching the caller's buffers.
   * @param {string} algorithm
   * @param {ArrayLike<number> | null | undefined} x
   * @param {ArrayLike<number>} y
   * @param {number} nOut
   * @param {{xRange?: [number, number] | null, neighbors?: boolean, minmaxRatio?: number}} opts
   * @returns {Promise<Uint32Array>}
   */
  downsample(algorithm, x, y, nOut, { xRange = null, neighbors = true, minmaxRatio = 4 } = {}) {
    const ch = this.channels[this.nextRequest++ % this.channels.length];
    const { xF32, yF32, x: xt, y: yt } = prepareTypedArrays(x, y);
    const xCopy = xt ? xt.slice() : null;
    const yCopy = yt.slice();
    const transfer = xCopy ? [xCopy.buffer, yCopy.buffer] : [yCopy.buffer];
    const xMin = xRange ? xRange[0] : undefined;
    const xMax = xRange ? xRange[1] : undefined;
    return ch.call('downsample', { algorithm, xF32, yF32, x: xCopy, y: yCopy, nOut, xMin, xMax, neighbors, minmaxRatio }, transfer);
  }

  /**
   * @param {number} [shards] Shards of a dataset, for its mode; defaults to the pool's.
   * @returns {WorkerInfo}
   */
  info(shards = this.channels.length) {
    const workers = this.channels.length;
    const coi = /** @type {any} */ (globalThis).crossOriginIsolated;
    const mode = shards > 1 ? 'sharded' : 'single';
    return {
      workers,
      mode,
      simd: false,
      threads: false,
      cross_origin_isolated: typeof coi === 'boolean' ? coi : null,
      capability: `worker: datashader-wasm ${this.version}, ${workers} worker${workers === 1 ? '' : 's'}, ${mode}`,
    };
  }

  terminate() {
    for (const ch of this.channels) ch.terminate();
  }
}

function defaultWorkers() {
  const cores = /** @type {any} */ (globalThis).navigator?.hardwareConcurrency;
  return Math.max(1, Math.min(Number.isFinite(cores) ? cores : 4, 8));
}

async function compileWasm(source, moduleUrl) {
  if (source instanceof WebAssembly.Module) return source;
  if (ArrayBuffer.isView(source) || source instanceof ArrayBuffer) return WebAssembly.compile(source);
  const url = new URL(source ?? 'datashader_wasm_bg.wasm', moduleUrl);
  if (url.protocol === 'file:') {
    const { readFile } = await import(/* @vite-ignore */ 'node:fs/promises');
    return WebAssembly.compile(await readFile(url));
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`failed to fetch ${url}: ${res.status} ${res.statusText}`);
  // WebAssembly.compileStreaming requires an exact lowercase 'application/wasm' Content-Type
  // (it rejects mixed-case headers like 'Application/Wasm' and parameterized ones like
  // 'application/wasm; charset=utf-8'); compile the same response's bytes otherwise.
  const ct = res.headers?.get?.('content-type') ?? '';
  if (WebAssembly.compileStreaming && ct === 'application/wasm') {
    return WebAssembly.compileStreaming(res);
  }
  return WebAssembly.compile(await res.arrayBuffer());
}

async function spawn(workerUrl) {
  if (typeof globalThis.Worker === 'function') return new globalThis.Worker(workerUrl, { type: 'module' });
  const { Worker } = await import(/* @vite-ignore */ 'node:worker_threads');
  return new Worker(workerUrl);
}

/**
 * Give every pair of workers a MessageChannel, so shards merge without this thread.
 * @param {Channel[]} channels
 */
async function connect(channels) {
  const MC = globalThis.MessageChannel ?? (await import(/* @vite-ignore */ 'node:worker_threads')).MessageChannel;
  /** @type {Record<number, any>[]} */
  const ports = channels.map(() => ({}));
  for (let i = 0; i < channels.length; i++) {
    for (let j = i + 1; j < channels.length; j++) {
      const { port1, port2 } = new MC();
      ports[i][j] = port1;
      ports[j][i] = port2;
    }
  }
  await Promise.all(channels.map((ch, i) => ch.call('peers', { ports: ports[i] }, Object.values(ports[i]))));
}

/**
 * Start a pool and load datashader-wasm in every worker.
 * @param {WorkerBackendOptions} [options]
 * @returns {Promise<Pool>}
 */
async function startPool({ workers = defaultWorkers(), module, wasm, workerUrl, minShardRows = MIN_SHARD_ROWS } = {}) {
  if (!(Number.isInteger(workers) && workers >= 1)) throw new Error(`workers must be a positive integer, got ${workers}`);
  if (!(Number.isInteger(minShardRows) && minShardRows >= 64)) throw new Error(`minShardRows must be an integer of at least 64, got ${minShardRows}`);
  if (module == null && typeof import.meta.resolve !== 'function') {
    throw new Error("cannot resolve '@holoviz/datashader-wasm' here: pass registerWorkerBackend({module: <URL of datashader_wasm.js>})");
  }
  const moduleUrl = new URL(String(module ?? import.meta.resolve('@holoviz/datashader-wasm')), import.meta.url).href;
  const compiled = await compileWasm(wasm, moduleUrl);
  const url = new URL(String(workerUrl ?? new URL('./wasm_worker.js', import.meta.url)), import.meta.url);
  const channels = [];
  try {
    for (let i = 0; i < workers; i++) channels.push(new Channel(await spawn(url)));
    const loaded = await Promise.all(channels.map((ch) => ch.call('init', { module: moduleUrl, wasm: compiled })));
    await connect(channels);
    return new Pool(channels, loaded[0].version, minShardRows);
  } catch (e) {
    for (const ch of channels) ch.terminate();
    throw e;
  }
}

/** @type {{options: WorkerBackendOptions, pool: Promise<Pool> | null}} */
const state = { options: {}, pool: null };

/**
 * Register the 'worker' backend. The pool starts on first use; each upload is split over it.
 * Registering again terminates a running pool, which then starts with the new options.
 * @param {WorkerBackendOptions} [options]
 */
export function registerWorkerBackend({ auto = true, ...options } = {}) {
  terminateWorkers();
  state.options = options;
  registerBackend(
    'worker',
    async ({ explicit }) => {
      let cur = (state.pool ??= startPool(state.options));
      try {
        let p = await cur;
        if (p.broken) {
          // A crashed worker (out of memory, say) takes its shards with it; start afresh.
          if (state.pool === cur) {
            p.terminate();
            state.pool = startPool(state.options);
          }
          cur = (state.pool ??= startPool(state.options));
          p = await cur;
        }
        const uploadColumns = (x, y, values, ox, oy, cats, ncat, capacity, coordinates = undefined) => {
          const pts = new WorkerPoints(p, { x, y, values, ox, oy, cats, ncat, capacity, coordinates });
          // Upload errors surface on the first request; keep them from being unhandled.
          pts.ready.catch(() => {});
          return pts;
        };
        return {
          uploadColumns,
          uploadGeo: uploadColumns,
          downsample: (algorithm, x, y, nOut, opts) => p.downsample(algorithm, x, y, nOut, opts),
        };
      } catch (e) {
        // A failed start stays failed; 'auto' moves on to the next backend.
        if (explicit) throw new Error(`backend 'worker' failed to load: ${e instanceof Error ? e.message : e}`);
        console.warn('the datashader worker pool failed to start, using the next backend:', e);
        return null;
      }
    },
    { auto },
  );
}

/**
 * What the 'worker' backend runs on: pool size, mode and a capability string. Null until the
 * backend is first used, or when its pool failed to start.
 * @returns {Promise<WorkerInfo | null>}
 */
export async function workerInfo() {
  try {
    return state.pool ? (await state.pool).info() : null;
  } catch {
    return null;
  }
}

/**
 * Terminate the pool's workers. Points uploaded to it stop working; the next use of the
 * backend starts a new pool.
 */
export async function terminateWorkers() {
  const p = state.pool;
  state.pool = null;
  await p?.then((x) => x.terminate()).catch(() => {});
}

registerWorkerBackend();
