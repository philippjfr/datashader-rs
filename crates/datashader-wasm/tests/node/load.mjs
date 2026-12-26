// Loads the built package (pkg/) in Node, and datashader.js for comparisons when present.
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';

const pkg = process.env.DATASHADER_WASM_PKG
  ? pathToFileURL(process.env.DATASHADER_WASM_PKG.replace(/\/?$/, '/'))
  : new URL('../../pkg/', import.meta.url);
export const ds = await import(new URL('datashader_wasm.js', pkg));
/** The instance's exports, for tests that check its memory. */
export const wasm = ds.initSync({ module: readFileSync(new URL('datashader_wasm_bg.wasm', pkg)) });

const root = fileURLToPath(new URL('../../../../', import.meta.url));
const jsPath = process.env.DATASHADER_JS ?? `${root}js/datashader-js/src/datashader.js`;
/** datashader.js (its CPU backend runs in Node), or null if it is not in the checkout. */
export const dsjs = existsSync(jsPath) ? await import(pathToFileURL(jsPath)) : null;

/**
 * Uploads like datashader.js: float32 offsets from the finite minimum, or float64 as is.
 */
export function upload(x, y, { values = null, categories = null, ncat = 0, dtype = 'float32' } = {}) {
  const pts = new ds.Points(x.length, dtype, values !== null, ncat);
  if (dtype === 'float32') {
    pts.originX = finiteMin(x);
    pts.originY = finiteMin(y);
  }
  pts.setX(x);
  pts.setY(y);
  if (values) pts.setValues(values);
  if (categories) pts.setCategories(categories);
  return pts;
}

export function finiteMin(a) {
  let lo = Infinity;
  for (let i = 0; i < a.length; i++) if (a[i] < lo) lo = a[i];
  return Number.isFinite(lo) ? lo : 0;
}

export function lcg(seed = 12345) {
  let s = seed;
  return () => ((s = (s * 1103515245 + 12345) >>> 0) / 2 ** 32);
}

export function gauss(rnd) {
  return () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
}

export function median(reps, fn, { warmup = false } = {}) {
  if (warmup) fn();
  const t = [];
  for (let r = 0; r < reps; r++) {
    const t0 = performance.now();
    fn();
    t.push(performance.now() - t0);
  }
  return t.sort((a, b) => a - b)[reps >> 1];
}

export async function medianAsync(reps, fn, { warmup = false } = {}) {
  if (warmup) await fn();
  const t = [];
  for (let r = 0; r < reps; r++) {
    const t0 = performance.now();
    await fn();
    t.push(performance.now() - t0);
  }
  return t.sort((a, b) => a - b)[reps >> 1];
}
