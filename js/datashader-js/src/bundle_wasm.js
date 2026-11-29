// Entry of dist/datashader-wasm.mjs: datashader.js with the WASM backend registered from the
// inline build of datashader-wasm, so the bundle needs no second file.
export * from './datashader.js';
export * from './wasm_inline.js';
