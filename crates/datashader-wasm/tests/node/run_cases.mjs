// Runs aggregation cases written by test_parity.py: `node run_cases.mjs DIR`.
//
// DIR/spec.json lists datasets (raw little-endian float64 x, y and optional values, int32 codes) and
// cases. Each result is written to DIR/<case>.wasm.bin (and <case>.js.bin from the
// datashader.js CPU backend when available); DIR/results.json records the array types.
import { readFileSync, writeFileSync } from 'node:fs';
import { dsjs, upload } from './load.mjs';

const dir = process.argv[2];
const spec = JSON.parse(readFileSync(`${dir}/spec.json`, 'utf8'));

function read(name, Type) {
  // Copied, since a Buffer's offset into its ArrayBuffer need not be aligned.
  return new Type(new Uint8Array(readFileSync(`${dir}/${name}`)).buffer);
}

function write(name, arr) {
  writeFileSync(`${dir}/${name}`, new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength));
}

const data = {};
for (const [name, d] of Object.entries(spec.datasets)) {
  data[name] = {
    x: read(`${name}_x.bin`, Float64Array),
    y: read(`${name}_y.bin`, Float64Array),
    values: d.has_values ? read(`${name}_v.bin`, Float64Array) : null,
    categories: d.ncat ? read(`${name}_c.bin`, Int32Array) : null,
    ncat: d.ncat,
  };
}

const results = {};
const resident = {};
for (const c of spec.cases) {
  const d = data[c.dataset];
  const key = `${c.dataset}/${c.dtype}`;
  resident[key] ??= upload(d.x, d.y, { values: d.values, categories: d.categories, ncat: d.ncat, dtype: c.dtype });
  const pts = resident[key];
  const [x0, x1] = c.x_range;
  const [y0, y1] = c.y_range;
  const fn = c.f64 ? 'aggregateF64' : 'aggregate';
  const out = pts[fn](c.agg, x0, x1, y0, y1, c.width, c.height);
  write(`${c.id}.wasm.bin`, out);
  const r = { wasm: out.constructor.name };
  if (dsjs && c.dtype === 'float32' && !c.f64) {
    const jsPts = await dsjs.upload(d.x, d.y, d.values, {
      backend: 'cpu',
      categories: d.categories,
      ncat: d.ncat,
    });
    const canvas = new dsjs.Canvas({ width: c.width, height: c.height, xRange: c.x_range, yRange: c.y_range, backend: 'cpu' });
    const agg = await canvas.points(jsPts, null, { agg: c.agg });
    write(`${c.id}.js.bin`, agg.data);
    r.js = agg.data.constructor.name;
  }
  results[c.id] = r;
}
for (const pts of Object.values(resident)) pts.free();
writeFileSync(`${dir}/results.json`, JSON.stringify({ results, datashader_js: dsjs !== null }));
