// Selections, datashader-wasm vs datashader.js's pure JS Selection, in Node:
// `node tests/node/bench_selection.mjs [maxPoints]`. Check free memory (8 GB) first for
// more than 1e6 points.
import { ds, dsjs, lcg, median } from './load.mjs';

const maxN = Number(process.argv[2] ?? 5e6);
if (maxN > 5e6) throw new Error('at most 5e6 points');
const sizes = [1e6, 5e6].filter((n) => n <= maxN);
const REPS = 11;
const rnd = lcg(99);

for (const n of sizes) {
  const values = new Float32Array(n).map(() => (rnd() < 0.05 ? NaN : rnd() * 10));
  const codes = new Int32Array(n).map(() => Math.floor(rnd() * 40));
  const lasso = Array.from({ length: n }, () => rnd() < 0.3);
  const other = Array.from({ length: n }, () => rnd() < 0.5);
  const clustered = new Array(n).fill(false);
  for (let s = 0; s < n; ) {
    const e = Math.min(n, s + 1 + Math.floor(rnd() * (n / 50)));
    if (rnd() < 0.4) clustered.fill(true, s, e);
    s = e;
  }

  const pts = new ds.Points(n, 'float32', true, 40);
  pts.setValues(values);
  pts.setCategories(codes);
  const rows = [];
  const impls = {
    wasm: {
      fromBools: (b) => ds.Selection.fromIndices(n, b.flatMap((x, i) => (x ? [i] : []))),
      gt: () => pts.select('values', 'gt', [7]),
      between: () => pts.select('values', 'between', [2, 4]),
      cats: () => pts.select('categories', 'in', [1, 5, 17, 33]),
      decode: (b) => ds.Selection.decode(b, n),
    },
  };
  if (dsjs) {
    impls.js = {
      fromBools: (b) => dsjs.Selection.fromBools(b),
      gt: () => dsjs.select(values, 'gt', [7]),
      between: () => dsjs.select(values, 'between', [2, 4]),
      cats: () => dsjs.select(codes, 'in', [1, 5, 17, 33]),
      decode: (b) => dsjs.Selection.decode(b, n),
    };
  }
  for (const [name, impl] of Object.entries(impls)) {
    const a = impl.fromBools(lasso);
    const b = impl.fromBools(other);
    const c = impl.fromBools(clustered);
    const row = (op, ms) => rows.push({ n, impl: name, op, ms: +ms.toFixed(3) });
    row('and', median(REPS, () => a.and(b)));
    row('or', median(REPS, () => a.or(b)));
    row('invert', median(REPS, () => a.invert()));
    row('count', median(REPS, () => a.count()));
    row('toIndices', median(REPS, () => a.toIndices()));
    row('select gt', median(REPS, () => impl.gt()));
    row('select between', median(REPS, () => impl.between()));
    row('select in (4 codes)', median(REPS, () => impl.cats()));
    for (const [mask, s] of [['lasso 30%', a], ['clustered', c]]) {
      const enc = s.encode();
      row(`encode ${mask} (${enc.length} B)`, median(REPS, () => s.encode()));
      row(`decode ${mask}`, median(REPS, () => impl.decode(enc)));
    }
  }
  pts.free();
  console.table(rows);
}
