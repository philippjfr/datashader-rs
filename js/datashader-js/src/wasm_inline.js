// datashader-js/wasm-inline: the datashader-wasm CPU backend with the .wasm embedded.
//
// Importing this module registers backend 'wasm' like datashader-js/wasm, but from the inline
// build of datashader-wasm, so nothing locates the .wasm relative to the module's URL. That
// suits bundlers that cannot turn such a URL into an asset or that link dynamic imports
// statically (`bokeh build`), single-file pages and Node. The module is still only
// instantiated on first use.

import { WasmPoints, registerWasm } from './wasm_backend.js';

export { WasmPoints };
export { TrackPoints, uploadTracks } from './tracks.js';

/**
 * (Re-)register the 'wasm' backend with options. Importing this module already registers it
 * with the embedded .wasm.
 * @param {import('./wasm_backend.js').WasmBackendOptions} [options]
 */
export function registerWasmBackend({ module = () => import('@holoviz/datashader-wasm/inline'), ...options } = {}) {
  registerWasm({ module, ...options });
}

registerWasmBackend();
