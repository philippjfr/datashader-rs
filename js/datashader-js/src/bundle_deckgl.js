// Entry of dist/datashader-deckgl.mjs: datashader.js and createDatashaderLayer in one file, so a
// page uses one copy of datashader-js for the layer and everything else. It imports no deck.gl:
// the page builds the layer from its own, `createDatashaderLayer({...deckCore, ...deckLayers})`.
export * from './datashader.js';
export * from './deckgl_layer.js';
