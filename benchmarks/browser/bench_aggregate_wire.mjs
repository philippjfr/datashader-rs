// Decode time of encoded aggregates in Node (DecompressionStream for deflate, datashader-wasm
// for zstd, plus unshuffle and delta), e.g. the samples written by
// benchmarks/cpu/bench_server.py --out DIR:
//   node benchmarks/browser/bench_aggregate_wire.mjs DIR
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

import { decodeAggregate, readAggregateHeader, wasmModule } from '../../js/datashader-js/src/datashader.js';
import '../../js/datashader-js/src/wasm_inline.js';

const dir = process.argv[2];
const repeat = Number(process.argv[3] ?? 5);
// Instantiate WASM once up front so one-time compilation is not charged to the first zstd frame.
await wasmModule();
console.log('file,codec,bytes,decode_ms');
for (const name of readdirSync(dir).filter((f) => f.endsWith('.dsag')).sort()) {
  const bytes = readFileSync(join(dir, name));
  const { codec } = readAggregateHeader(bytes);
  // Warm up once before timing.
  await decodeAggregate(bytes);
  let best = Infinity;
  for (let i = 0; i < repeat; i++) {
    const t = performance.now();
    await decodeAggregate(bytes);
    best = Math.min(best, performance.now() - t);
  }
  console.log(`${name},${codec},${bytes.length},${best.toFixed(2)}`);
}
