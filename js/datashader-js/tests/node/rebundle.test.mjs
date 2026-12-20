// A consumer's bundler (esbuild here, as `bokeh build` and others resolve the same way) can
// inline the package from its "exports" map, with no sibling files left to fetch at runtime.
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const pkgDir = fileURLToPath(new URL('../..', import.meta.url));

for (const specifier of ['@holoviz/datashader-js', '@holoviz/datashader-js/bundle']) {
  const target = specifier === '@holoviz/datashader-js' ? 'src/datashader.js' : 'dist/datashader.mjs';
  test(`rebundle ${specifier}`, { skip: !existsSync(join(pkgDir, target)) && 'not built' }, async () => {
    const out = await build({
      stdin: {
        contents: `export { Canvas, shade, upload, registerBackend } from '${specifier}';`,
        resolveDir: pkgDir,
        loader: 'js',
      },
      bundle: true,
      format: 'esm',
      write: false,
      logLevel: 'silent',
    });
    const code = out.outputFiles[0].text;
    assert.ok(!/\bimport\s*\(|import\.meta|^import /m.test(code));
    const dir = mkdtempSync(join(tmpdir(), 'ds-rebundle-'));
    try {
      const file = join(dir, 'bundle.mjs');
      writeFileSync(file, code);
      const m = await import(file);
      const agg = await new m.Canvas({ width: 2, height: 1, xRange: [0, 1], yRange: [0, 1], backend: 'cpu' })
        .points(new Float64Array([0.1, 0.9, 0.95]), new Float64Array([0.5, 0.5, 0.5]));
      assert.deepEqual(Array.from(agg.data), [1, 2]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
}

// Some linkers only read export map entries that are plain strings.
test('exports map entries are strings', () => {
  const pkg = JSON.parse(readFileSync(join(pkgDir, 'package.json'), 'utf8'));
  for (const [key, value] of Object.entries(pkg.exports)) assert.equal(typeof value, 'string', key);
});

// datashader-js/wasm-inline must not reach the URL-based glue of datashader-wasm, not even
// through a dynamic import (`bokeh build` links those statically).
const inlineBuilt = existsSync(join(pkgDir, '../../crates/datashader-wasm/pkg/datashader_wasm_inline.js'));
test('rebundle datashader-js/wasm-inline', { skip: !inlineBuilt && 'datashader-wasm not built' }, async () => {
  const out = await build({
    stdin: {
      contents: `export * from '@holoviz/datashader-js'; export * from '@holoviz/datashader-js/wasm-inline';`,
      resolveDir: pkgDir,
      loader: 'js',
    },
    bundle: true,
    format: 'esm',
    write: false,
    logLevel: 'silent',
    metafile: true,
  });
  const inputs = Object.keys(out.metafile.inputs);
  assert.ok(inputs.some((f) => f.endsWith('datashader_wasm_inline.js')), inputs.join('\n'));
  assert.ok(!inputs.some((f) => f.endsWith('datashader_wasm.js') || f.endsWith('src/wasm.js')), inputs.join('\n'));
  const code = out.outputFiles[0].text;
  assert.ok(!/import\.meta/.test(code));
  const dir = mkdtempSync(join(tmpdir(), 'ds-rebundle-'));
  try {
    const file = join(dir, 'bundle.mjs');
    writeFileSync(file, code);
    const m = await import(file);
    assert.ok(m.backends().includes('wasm'));
    const agg = await new m.Canvas({ width: 2, height: 1, xRange: [0, 1], yRange: [0, 1], backend: 'wasm' })
      .points(new Float64Array([0.1, 0.9, 0.95]), new Float64Array([0.5, 0.5, 0.5]));
    assert.deepEqual(Array.from(agg.data), [1, 2]);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
