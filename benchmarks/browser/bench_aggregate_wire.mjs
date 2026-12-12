// Decode time of encoded aggregates in Node (DecompressionStream, unshuffle, delta), e.g. the
// samples written by benchmarks/cpu/bench_server.py --out DIR:
//   node benchmarks/browser/bench_aggregate_wire.mjs DIR
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

import { decodeAggregate } from '../../js/datashader-js/src/aggregate_wire.js';

const dir = process.argv[2];
const repeat = Number(process.argv[3] ?? 5);
console.log('file,bytes,decode_ms');
for (const name of readdirSync(dir).filter((f) => f.endsWith('.dsag')).sort()) {
  const bytes = readFileSync(join(dir, name));
  let best = Infinity;
  for (let i = 0; i < repeat; i++) {
    const t = performance.now();
    await decodeAggregate(bytes);
    best = Math.min(best, performance.now() - t);
  }
  console.log(`${name},${bytes.length},${best.toFixed(2)}`);
}
