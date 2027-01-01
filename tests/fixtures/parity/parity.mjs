// Loads the shared parity fixtures and compares aggregates with them, in Node and in the
// browser. `read(path)` returns the bytes of a file relative to this directory as an
// ArrayBuffer (readFileSync in Node, fetch in a page).

async function sha256(buf) {
  const d = new Uint8Array(await crypto.subtle.digest('SHA-256', buf));
  return Array.from(d, (b) => b.toString(16).padStart(2, '0')).join('');
}

const TYPES = { float64: Float64Array, int32: Int32Array, uint32: Uint32Array, int64: BigInt64Array };

async function load(read, entry) {
  const buf = await read(entry.file);
  const sum = await sha256(buf);
  if (sum !== entry.sha256) throw new Error(`${entry.file}: sha256 ${sum} != ${entry.sha256}`);
  return new TYPES[entry.dtype](buf);
}

/**
 * The manifest and every dataset: `{manifest, cases, datasets: {name: {x, y, values,
 * categories, ncat, origin}}, expected(case, view)}`. Every file is checked against its sha256.
 * `file` 'geo/manifest.json' loads the longitude and latitude cases instead: `x` and `y` are
 * degrees, each case gives its ranges in `range_coordinates` and has a `float64` view only.
 * 'time/manifest.json' loads the time-window cases: each dataset adds `times` (a BigInt64Array
 * of counts of `timeUnit`) and each case a `window` (see {@link windowOf}) and a `float64`
 * view only.
 */
export async function loadSuite(read, file = 'manifest.json') {
  const manifest = JSON.parse(new TextDecoder().decode(await read(file)));
  const datasets = {};
  for (const [name, d] of Object.entries(manifest.datasets)) {
    const col = (c) => (d.columns[c] ? load(read, d.columns[c]) : null);
    datasets[name] = {
      x: await col('x'),
      y: await col('y'),
      values: await col('v'),
      categories: await col('c'),
      ncat: d.ncat,
      origin: d.origin,
      times: await col('t'),
      timeUnit: d.time_unit ?? null,
    };
  }
  return {
    manifest,
    cases: manifest.cases,
    datasets,
    expected: (c, view) => load(read, c.expected[view]),
  };
}

/**
 * The half-open window `[start, end)` of a time case: bigint bounds (null for an open side)
 * counted in `unit`.
 * @returns {{start: bigint | null, end: bigint | null, unit: string}}
 */
export function windowOf(c) {
  const b = (v) => (v === null ? null : BigInt(v));
  return { start: b(c.window.start), end: b(c.window.end), unit: c.window.unit };
}

const ULP32 = 2 ** -23;
/** Reductions of the count_cat aggregate, compared within a tolerance. */
export const MIXING = ['entropy', 'purity'];

/**
 * Compares `got` (a typed array) with the expected aggregate of `view`, or returns an error
 * message. Counts, sum, min and max must be exact (the fixtures' values make them exact in
 * float32 in any order); a float32 mean may differ from the rounded float64 mean by one ulp,
 * since it can be computed as a float32 division. Min and max also hold the sign of zero.
 * entropy and purity may differ by 2e-6 in float32 and 1e-12 in float64.
 */
export function compare(c, view, got, want) {
  const id = `${c.id}:${view}`;
  const isCount = c.agg === 'count' || c.agg === 'count_cat';
  if (isCount && !(got instanceof Uint32Array)) return `${id}: ${got.constructor.name}, want Uint32Array`;
  if (!isCount && !(got instanceof Float32Array || got instanceof Float64Array)) {
    return `${id}: ${got.constructor.name}, want a float array`;
  }
  if (got.length !== want.length) return `${id}: length ${got.length} != ${want.length}`;
  const f32 = got instanceof Float32Array;
  const signed = c.agg === 'min' || c.agg === 'max';
  let bad = 0;
  let first = null;
  for (let i = 0; i < want.length; i++) {
    const a = got[i];
    const b = f32 ? Math.fround(want[i]) : want[i];
    let ok = (signed ? Object.is(a, b) : a === b) || (Number.isNaN(a) && Number.isNaN(b));
    if (!ok && f32 && c.agg === 'mean') ok = Math.abs(a - b) <= ULP32 * Math.abs(b);
    // entropy and purity take logarithms and divisions that round differently per backend;
    // WebGPU computes them in float32.
    if (!ok && MIXING.includes(c.agg)) ok = Math.abs(a - b) <= (f32 ? 2e-6 : 1e-12);
    if (!ok) {
      bad++;
      first ??= `[${i}] ${Object.is(a, -0) ? '-0' : a} != ${Object.is(b, -0) ? '-0' : b}`;
    }
  }
  return bad ? `${id}: ${bad} of ${want.length} cells differ, first ${first}` : null;
}
