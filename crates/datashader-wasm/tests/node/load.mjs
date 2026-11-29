// Loads the built package (pkg/) in Node, and datashader.js for comparisons when present.
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';

const pkg = process.env.DATASHADER_WASM_PKG
  ? pathToFileURL(process.env.DATASHADER_WASM_PKG.replace(/\/?$/, '/'))
  : new URL('../../pkg/', import.meta.url);
export const ds = await import(new URL('datashader_wasm.js', pkg));
ds.initSync({ module: readFileSync(new URL('datashader_wasm_bg.wasm', pkg)) });

const root = fileURLToPath(new URL('../../../../', import.meta.url));
const candidates = [
  process.env.DATASHADER_JS,
  `${root}js/datashader-js/datashader.js`,
  `${root}js/datashader-js/src/datashader.js`,
  `${root}js/datashader-import/datashader.js`,
].filter(Boolean);
const jsPath = candidates.find((p) => existsSync(p));
/** datashader.js (its CPU backend runs in Node), or null if it is not in the checkout. */
export const dsjs = jsPath ? await import(pathToFileURL(jsPath)) : null;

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
