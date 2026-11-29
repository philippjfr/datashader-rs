// Bundles src/ into self-contained ES modules: dist/datashader.mjs (WebGPU + JS CPU) and
// dist/datashader-wasm.mjs (also the WASM backend, with the .wasm embedded), each with a
// minified copy.
import { readFileSync, statSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { build } from 'esbuild';

const pkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url)));
const banner = `/*! ${pkg.name} ${pkg.version} | ${pkg.license} | ${pkg.repository.url.replace(/^git\+|\.git$/g, '')} */`;
const src = (name) => new URL(`../src/${name}`, import.meta.url).pathname;

const common = {
  bundle: true,
  format: 'esm',
  platform: 'browser',
  // ES2022 keeps the source syntax (class fields, ??=) as written.
  target: 'es2022',
  banner: { js: banner },
  legalComments: 'none',
  logLevel: 'warning',
};

const entries = [
  { entry: 'datashader.js', name: 'datashader' },
  // The inline build of datashader-wasm carries the .wasm as base64, so the bundle needs no
  // second file. Without code splitting esbuild keeps the dynamic import lazy: the WASM glue
  // and bytes are only evaluated when the backend is first used.
  { entry: 'bundle_wasm.js', name: 'datashader-wasm', extra: { alias: { 'datashader-wasm': 'datashader-wasm/inline' } } },
];

for (const { entry, name, extra = {} } of entries) {
  const outputs = [
    { outfile: `dist/${name}.mjs` },
    // The map points at src/, which ships in the package, so it needs no embedded sources.
    { outfile: `dist/${name}.min.mjs`, minify: true, sourcemap: true, sourcesContent: false },
  ];
  for (const out of outputs) {
    const outfile = new URL(`../${out.outfile}`, import.meta.url).pathname;
    await build({ ...common, ...extra, ...out, entryPoints: [src(entry)], outfile });
    const kb = (b) => (b / 1024).toFixed(1);
    console.log(`${out.outfile}: ${kb(statSync(outfile).size)} kB (${kb(gzipSync(readFileSync(outfile)).length)} kB gzipped)`);
  }
}
