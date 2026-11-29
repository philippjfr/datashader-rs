// Bundles src/ into self-contained ES modules: dist/datashader.mjs and dist/datashader.min.mjs.
import { readFileSync, statSync } from 'node:fs';
import { build } from 'esbuild';

const pkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url)));
const banner = `/*! ${pkg.name} ${pkg.version} | ${pkg.license} | ${pkg.repository.url.replace(/^git\+|\.git$/g, '')} */`;

const common = {
  entryPoints: [new URL('../src/datashader.js', import.meta.url).pathname],
  bundle: true,
  format: 'esm',
  platform: 'browser',
  // ES2022 keeps the source syntax (class fields, ??=) as written.
  target: 'es2022',
  banner: { js: banner },
  legalComments: 'none',
  logLevel: 'warning',
};

const outputs = [
  { outfile: 'dist/datashader.mjs' },
  // The map points at src/, which ships in the package, so it needs no embedded sources.
  { outfile: 'dist/datashader.min.mjs', minify: true, sourcemap: true, sourcesContent: false },
];

for (const extra of outputs) {
  const outfile = new URL(`../${extra.outfile}`, import.meta.url).pathname;
  await build({ ...common, ...extra, outfile });
  console.log(`${extra.outfile}: ${(statSync(outfile).size / 1024).toFixed(1)} kB`);
}
