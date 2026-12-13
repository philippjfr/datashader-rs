// Run after `wasm-pack build --target web --no-pack`: adds the inline entry point to pkg/.
// The npm manifest is package.json next to Cargo.toml, so wasm-pack does not write one.
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const pkg = fileURLToPath(new URL('../pkg/', import.meta.url));
let glue = readFileSync(pkg + 'datashader_wasm.js', 'utf8');
const wasm = readFileSync(pkg + 'datashader_wasm_bg.wasm');

// Expose the compiled WebAssembly.Module so Web Workers (such as datashader-js's decode worker)
// can instantiate it via structured clone without re-fetching or duplicating the JS glue.
if (!glue.includes('let wasmModule,')) throw new Error('unexpected wasm-bindgen glue: missing wasmModule');
glue += '\nexport function compiledModule() { return wasmModule; }\n';
writeFileSync(pkg + 'datashader_wasm.js', glue);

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
// `[Symbol.dispose]` needs lib esnext.disposable, which would break type checks of consumers
// on ES2022 libs; the method still exists at runtime.
const dts = pkg + 'datashader_wasm.d.ts';
writeFileSync(
    dts,
    readFileSync(dts, 'utf8').replace(/^\s*\[Symbol\.dispose\]\(\): void;\n/gm, '') +
        '\nexport function compiledModule(): WebAssembly.Module | undefined;\n',
);
writeFileSync(pkg + 'datashader_wasm_inline.d.ts', "export * from './datashader_wasm.js';\nexport { default } from './datashader_wasm.js';\n");
console.log(`pkg ready: ${wasm.length} bytes of wasm`);
