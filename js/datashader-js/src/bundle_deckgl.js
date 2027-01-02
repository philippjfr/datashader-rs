// Entry of dist/datashader-deckgl.mjs: datashader.js, createDatashaderLayer and createZonalLayer
// in one file, so a page uses one copy of datashader-js for the layers and everything else. It
// imports no deck.gl: the page builds the layers from its own,
// `createDatashaderLayer({...deckCore, ...deckLayers})`.
export * from './datashader.js';
export * from './deckgl_layer.js';
