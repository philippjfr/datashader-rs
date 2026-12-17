// Entry of dist/datashader-deckgl.mjs: datashader.js and DatashaderLayer in one file, so a page
// uses one copy of datashader-js for the layer and everything else. deck.gl stays external.
export * from './datashader.js';
export * from './deckgl.js';
