// @holoviz/datashader-js/deckgl: DatashaderLayer, a deck.gl 9 layer that datashades large point sets,
// built on the deck.gl this module imports ('@deck.gl/core' and '@deck.gl/layers', peer
// dependencies). Hosts with their own copy of deck.gl use createDatashaderLayer instead, from
// here, from @holoviz/datashader-js/deckgl-layer (which imports no deck.gl) or from the bundles.

import { CompositeLayer } from '@deck.gl/core';
import { BitmapLayer, PathLayer, SolidPolygonLayer } from '@deck.gl/layers';
import { createDatashaderLayer } from './deckgl_layer.js';

export * from './deckgl_layer.js';

/** @typedef {import('./deckgl_layer.js').DatashaderLayerInstance} DatashaderLayer */

/** @type {import('./deckgl_layer.js').DatashaderLayerClass} */
export const DatashaderLayer = createDatashaderLayer({ CompositeLayer, BitmapLayer, PathLayer, SolidPolygonLayer });
