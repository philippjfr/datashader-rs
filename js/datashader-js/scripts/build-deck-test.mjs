// Bundles the deck.gl devDependencies into tests/.deck/ for the browser tests: one ES module per
// package (@deck.gl/core, @deck.gl/layers, @deck.gl/json) with shared chunks, so all three use
// one copy of luma.gl, as with the import map a page would use for deck.gl from a CDN.
import { build } from 'esbuild';

const out = new URL('../tests/.deck/', import.meta.url).pathname;
await build({
  entryPoints: { core: '@deck.gl/core', layers: '@deck.gl/layers', json: '@deck.gl/json' },
  bundle: true,
  splitting: true,
  format: 'esm',
  platform: 'browser',
  target: 'es2022',
  outdir: out,
  absWorkingDir: new URL('..', import.meta.url).pathname,
  logLevel: 'warning',
});
