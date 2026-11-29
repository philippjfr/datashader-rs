// datashader-js/wasm: the datashader-wasm CPU backend.
//
// Importing this module registers backend 'wasm', which 'auto' tries after WebGPU and before
// the JS CPU loop. The WASM module is fetched and instantiated on first use, not at import.

import { DEFAULT_MEMORY_LIMIT, Points, registerBackend } from './datashader.js';

/**
 * Points resident in WASM memory: the same float32 offset columns and float64 origin as the
 * other backends, aggregated by datashader-core. Call `destroy()` to free the memory.
 */
export class WasmPoints extends Points {
  /**
   * @param {any} wasm The loaded datashader-wasm module.
   * @param {Float32Array} x
   * @param {Float32Array} y
   * @param {Float32Array | null} values
   * @param {number} ox
   * @param {number} oy
   * @param {ArrayLike<number> | null} cats
   * @param {number} ncat
   */
  constructor(wasm, x, y, values, ox, oy, cats = null, ncat = 0) {
    super({ backend: 'wasm', n: x.length, ox, oy, hasValues: values !== null, hasCats: cats !== null, ncat });
    const pts = new wasm.Points(x.length, 'float32', values !== null, cats ? ncat : 0);
    pts.originX = ox;
    pts.originY = oy;
    // The columns are already offsets, so they go straight into the views. Each view is taken
    // right before its write: an allocation in between could detach it.
    pts.x().set(x);
    pts.y().set(y);
    if (values) pts.values().set(values);
    // Int32 storage: negative codes and Uint32 codes of 2^31 and above are both skipped.
    if (cats) pts.categories().set(cats);
    /** @type {any} */
    this.wasm = pts;
  }

  /** @returns {Float32Array} Live view of the stored x offsets (used for the default data range). */
  get x() {
    return this.live().x();
  }

  /** @returns {Float32Array} */
  get y() {
    return this.live().y();
  }

  /** @private */
  live() {
    if (!this.wasm) throw new Error('wasm points were destroyed');
    return this.wasm;
  }

  /**
   * @param {number} width
   * @param {number} height
   * @param {[number, number]} xRange
   * @param {[number, number]} yRange
   * @param {string} agg One of {@link REDUCTIONS}.
   * @param {{memoryLimit?: number}} [opts]
   */
  aggregate(width, height, xRange, yRange, agg, { memoryLimit = DEFAULT_MEMORY_LIMIT } = {}) {
    const pts = this.live();
    checkRange(xRange, width, 'x');
    checkRange(yRange, height, 'y');
    // count_cat is checked against memoryLimit by Canvas.points; the cap here also covers the
    // float64 working grid of the other reductions, so a huge canvas fails with a message
    // instead of exhausting WASM memory.
    const data = pts.aggregate(agg, xRange[0], xRange[1], yRange[0], yRange[1], width, height, memoryLimit);
    return { data, backend: 'wasm' };
  }

  destroy() {
    this.wasm?.free();
    this.wasm = null;
  }
}

// Same check and message as the other backends.
function checkRange([lo, hi], n, name) {
  const scale = n / (hi - lo);
  if (!(Number.isFinite(lo) && Number.isFinite(hi) && Number.isFinite(scale) && scale > 0)) {
    throw new Error(`invalid ${name} range (${lo}, ${hi}): must be finite with lo < hi`);
  }
}

/**
 * @typedef {object} WasmBackendOptions
 * @property {() => Promise<any>} [module] Loads the datashader-wasm module namespace; defaults to
 *   `import('datashader-wasm')`. Pass `() => import('datashader-wasm/inline')` for the build
 *   with the .wasm embedded (no separate fetch; works in Node).
 * @property {any} [wasm] Where the .wasm comes from, passed to the module's `init` as
 *   `module_or_path`: a URL, Response, bytes or WebAssembly.Module. Defaults to the file next
 *   to the module (or the embedded bytes of the inline build).
 * @property {boolean} [auto=true] Let 'auto' pick this backend after WebGPU.
 */

/**
 * (Re-)register the 'wasm' backend with options. Importing this module already registers it
 * with the defaults; call this to load the .wasm from somewhere else. Nothing is loaded until
 * the backend is first used.
 * @param {WasmBackendOptions} [options]
 */
export function registerWasmBackend({ module = () => import('datashader-wasm'), wasm, auto = true } = {}) {
  /** @type {Promise<any> | null} */
  let loading = null;
  registerBackend(
    'wasm',
    async ({ explicit }) => {
      loading ??= (async () => {
        const mod = await module();
        await mod.default(wasm === undefined ? undefined : { module_or_path: wasm });
        return {
          upload: (/** @type {any[]} */ ...args) => new WasmPoints(mod, ...args),
        };
      })();
      try {
        return await loading;
      } catch (e) {
        // A failed load stays failed (no refetch per upload); 'auto' moves on to the CPU.
        if (explicit) throw new Error(`backend 'wasm' failed to load: ${e instanceof Error ? e.message : e}`);
        console.warn('datashader-wasm failed to load, using the next backend:', e);
        return null;
      }
    },
    { auto },
  );
}

registerWasmBackend();
