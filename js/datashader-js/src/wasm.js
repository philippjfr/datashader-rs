// datashader-js/wasm: the datashader-wasm CPU backend.
//
// Importing this module registers backend 'wasm', which 'auto' tries after WebGPU and before
// the JS CPU loop. The WASM module is fetched and instantiated on first use, not at import.

import { WasmPoints, registerWasm } from './wasm_backend.js';

export { WasmPoints };
export { TrackPoints, uploadTracks } from './tracks.js';

/**
 * (Re-)register the 'wasm' backend with options. Importing this module already registers it
 * with the defaults; call this to load the .wasm from somewhere else. Nothing is loaded until
 * the backend is first used.
 * @param {import('./wasm_backend.js').WasmBackendOptions} [options]
 */
export function registerWasmBackend({ module = () => import('@holoviz/datashader-wasm'), ...options } = {}) {
  registerWasm({ module, ...options });
}

registerWasmBackend();
