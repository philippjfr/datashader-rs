// Runs shading and spreading cases written by test_shade_parity.py: `node shade_cases.mjs DIR`.
//
// DIR/spec.json lists aggregates (raw little-endian arrays) and calls into the package; each
// result is written to DIR/<case>.bin and its spread radius, if any, to DIR/results.json.
import { readFileSync, writeFileSync } from 'node:fs';
import { ds } from './load.mjs';

const dir = process.argv[2];
const spec = JSON.parse(readFileSync(`${dir}/spec.json`, 'utf8'));
const TYPES = { uint32: Uint32Array, float32: Float32Array, float64: Float64Array };

function read(name, Type) {
  return new Type(new Uint8Array(readFileSync(`${dir}/${name}`)).buffer);
}

const aggs = {};
for (const [name, a] of Object.entries(spec.aggs)) aggs[name] = { ...a, data: read(`${name}.bin`, TYPES[a.dtype]) };

const results = {};
for (const c of spec.cases) {
  const a = aggs[c.agg];
  const cmap = c.cmap ? new Uint8Array(c.cmap.flat()) : null;
  const o = c.opts ?? {};
  let out;
  let px = null;
  try {
    switch (c.fn) {
      case 'shade':
        out = ds.shade(a.data, a.width, a.height, cmap, o.how, o.alpha, o.minAlpha, o.span?.[0], o.span?.[1], o.rescale, o.single);
        break;
      case 'shadeCategorical':
        out = ds.shadeCategorical(a.data, a.width, a.height, a.ncat, cmap, o.how, o.alpha, o.minAlpha, o.baseline, o.span?.[0], o.span?.[1], o.rescale);
        break;
      case 'shadeLightness':
        out = ds.shadeLightness(a.data, a.width, a.height, a.ncat, cmap, o.shading, o.how, o.alpha, o.lightness?.[0], o.lightness?.[1]);
        break;
      case 'setBackground':
        out = ds.setBackground(a.data, o.color);
        break;
      case 'spreadImage':
        out = ds.spreadImage(a.data, a.width, a.height, o.px, o.shape, o.how);
        break;
      case 'spreadAggregate':
        out = ds.spreadAggregate(a.data, a.width, a.height, o.px, o.shape, o.how, a.ncat);
        break;
      case 'dynspreadImage':
        ({ data: out, px } = ds.dynspreadImage(a.data, a.width, a.height, o.threshold, o.maxPx, o.shape, o.how));
        break;
      case 'dynspreadAggregate':
        ({ data: out, px } = ds.dynspreadAggregate(a.data, a.width, a.height, o.threshold, o.maxPx, o.shape, o.how, a.ncat));
        break;
      default:
        throw new Error(`unknown fn ${c.fn}`);
    }
  } catch (e) {
    results[c.id] = { error: e.message };
    continue;
  }
  writeFileSync(`${dir}/${c.id}.bin`, new Uint8Array(out.buffer, out.byteOffset, out.byteLength));
  results[c.id] = { type: out.constructor.name, px };
}
writeFileSync(`${dir}/results.json`, JSON.stringify(results));
