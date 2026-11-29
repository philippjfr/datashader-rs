// Run after `wasm-pack build --target web`: adds the inline entry point and completes
// pkg/package.json with the fields wasm-pack does not write.
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const pkg = fileURLToPath(new URL('../pkg/', import.meta.url));
const glue = readFileSync(pkg + 'datashader_wasm.js', 'utf8');
const wasm = readFileSync(pkg + 'datashader_wasm_bg.wasm');

// The inline entry is the same glue with the .wasm embedded as base64, for bundlers and
// single-file pages that cannot resolve `new URL(..., import.meta.url)` to an asset.
const urlExpr = "new URL('datashader_wasm_bg.wasm', import.meta.url)";
if (glue.split(urlExpr).length !== 2) throw new Error('unexpected wasm-bindgen glue: no single wasm URL');
const decoder = `
function __inline_wasm_bytes() {
    const s = atob(${JSON.stringify(wasm.toString('base64'))});
    const bytes = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
    return bytes;
}
`;
writeFileSync(pkg + 'datashader_wasm_inline.js', glue.replace(urlExpr, '__inline_wasm_bytes()') + decoder);
writeFileSync(pkg + 'datashader_wasm_inline.d.ts', "export * from './datashader_wasm.js';\nexport { default } from './datashader_wasm.js';\n");

const path = pkg + 'package.json';
const meta = JSON.parse(readFileSync(path, 'utf8'));
meta.repository = { ...meta.repository, url: 'git+https://github.com/philippjfr/datashader-web.git', directory: 'crates/datashader-wasm' };
meta.files = [
  'datashader_wasm_bg.wasm',
  'datashader_wasm_bg.wasm.d.ts',
  'datashader_wasm.js',
  'datashader_wasm.d.ts',
  'datashader_wasm_inline.js',
  'datashader_wasm_inline.d.ts',
  'README.md',
  'LICENSE',
];
meta.module = 'datashader_wasm.js';
meta.exports = {
  '.': { types: './datashader_wasm.d.ts', default: './datashader_wasm.js' },
  './inline': { types: './datashader_wasm_inline.d.ts', default: './datashader_wasm_inline.js' },
  './datashader_wasm_bg.wasm': './datashader_wasm_bg.wasm',
  './package.json': './package.json',
};
meta.sideEffects = false;
meta.bugs = { url: 'https://github.com/philippjfr/datashader-web/issues' };
meta.keywords = [...new Set([...(meta.keywords ?? []), 'webassembly', 'datashader-js'])];
writeFileSync(path, JSON.stringify(meta, null, 2) + '\n');
console.log(`pkg ready: ${wasm.length} bytes of wasm`);
