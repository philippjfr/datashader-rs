// Node unit tests for DatashaderLayer and FrameEngine helpers (hexColor, _loadData validation,
// and selection error routing to onError).
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { createDatashaderLayer } from '../../src/deckgl_layer.js';
import { hexColor } from '../../src/frame_engine.js';

function makeStubLayerClass() {
  class CompositeLayer {
    constructor(props = {}) {
      this.props = props;
      this.state = {};
      this.context = {};
    }
    setState(patch) {
      Object.assign(this.state, patch);
    }
    getCurrentLayer() {
      return this;
    }
  }
  const deck = new Proxy(
    { CompositeLayer },
    {
      get(target, prop) {
        if (prop in target) return target[prop];
        return class {};
      },
    },
  );
  return createDatashaderLayer(deck);
}

test('_loadData validates before recording state.columns', () => {
  const Layer = makeStubLayerClass();
  const layer = Object.create(Layer.prototype);
  const setDataCalls = [];
  layer.state = {
    columns: null,
    engine: {
      setData(d) {
        setDataCalls.push(d?.x?.length ?? null);
      },
    },
  };
  layer._clearFrame = () => {};
  layer.props = { x: 'x', y: 'y', coordinates: 'cartesian', data: { x: new Float64Array(5), y: new Float64Array(5) } };
  layer._loadData();
  assert.deepEqual(setDataCalls, [5]);

  const bx = new Float64Array(10);
  const by = new Float64Array(9);
  layer.props = { ...layer.props, data: { x: bx, y: by } };
  assert.throws(() => layer._loadData(), /x has 10 rows and y 9/);
  // Re-running with a new data wrapper around the same mismatched arrays must still throw.
  layer.props = { ...layer.props, data: { x: bx, y: by } };
  assert.throws(() => layer._loadData(), /x has 10 rows and y 9/);
  assert.deepEqual(setDataCalls, [5]);

  // Same for invalid coordinates.
  layer.props = { ...layer.props, coordinates: 'bogus', data: { x: new Float64Array(3), y: new Float64Array(3) } };
  assert.throws(() => layer._loadData(), /unknown coordinates/);
  layer.props = { ...layer.props, data: { x: layer.props.data.x, y: layer.props.data.y } };
  assert.throws(() => layer._loadData(), /unknown coordinates/);
});

test('selection errors from gestures, selectionGeometry prop and Escape reach onError', async () => {
  const Layer = makeStubLayerClass();
  const errors = [];
  const layer = new Layer({
    x: 'x',
    y: 'y',
    coordinates: 'cartesian',
    aggregateSource: { request: async () => new Uint8Array(0) },
    selectionMode: 'replace',
    onError: (e) => errors.push(e),
  });
  layer.initializeState();
  layer.state.engine.setSource(layer.props.aggregateSource);
  layer.context = {
    viewport: {
      width: 100,
      height: 100,
      isGeospatial: false,
      getBounds: () => [0, 0, 10, 10],
      unproject: ([x, y]) => [x, y],
    },
  };

  // Track unhandled rejections so we fail if any selection promise escapes uncaught.
  const unhandled = [];
  const onUnhandled = (e) => unhandled.push(e);
  process.on('unhandledRejection', onUnhandled);
  try {
    // 1. _gestureEnded with an aggregateSource that has no select()
    layer._gestureEnded([[0, 0], [10, 10]], 'box', 'replace');
    await new Promise((r) => setTimeout(r, 20));
    assert.equal(errors.length, 1);
    assert.match(String(errors[0]), /no select/);

    // 2. selectionGeometry prop with unknown geometry type
    const oldProps = { ...layer.props };
    layer.props = { ...layer.props, selectionGeometry: { type: 'circle' } };
    layer.updateState({ props: layer.props, oldProps, changeFlags: { somethingChanged: true } });
    await new Promise((r) => setTimeout(r, 20));
    assert.equal(errors.length, 2);
    assert.match(String(errors[1]), /unknown geometry type/);

    // 3. selectionGeometry = null (clearSelection) when source.select rejects
    const oldProps2 = { ...layer.props };
    layer.props = {
      ...layer.props,
      aggregateSource: {
        request: async () => new Uint8Array(0),
        select: async () => {
          throw new Error('server clear failed');
        },
      },
      selectionGeometry: null,
    };
    layer.updateState({ props: layer.props, oldProps: oldProps2, changeFlags: { somethingChanged: true } });
    await new Promise((r) => setTimeout(r, 20));
    assert.equal(errors.length, 3);
    assert.match(String(errors[2]), /server clear failed/);

    // 4. Escape key (SelectionGestures.onKey)
    const listeners = new Map();
    const prevWindow = globalThis.window;
    globalThis.window = {
      addEventListener: (k, fn) => listeners.set(k, fn),
      removeEventListener: (k) => listeners.delete(k),
    };
    try {
      layer.props = { ...layer.props, selectionTool: 'box' };
      layer._updateGestures();
      listeners.get('keydown')({ key: 'Escape', target: null });
      await new Promise((r) => setTimeout(r, 20));
      assert.equal(errors.length, 4);
      assert.match(String(errors[3]), /server clear failed/);
      layer.state.gestures?.detach();
    } finally {
      if (prevWindow === undefined) delete globalThis.window;
      else globalThis.window = prevWindow;
    }

    assert.equal(unhandled.length, 0, `unexpected unhandled rejections: ${unhandled}`);
  } finally {
    process.off('unhandledRejection', onUnhandled);
    layer.state.engine.destroy();
  }
});

test('hexColor maps transparent and zero-alpha colours to null', () => {
  assert.equal(hexColor('transparent'), null);
  assert.equal(hexColor('TRANSPARENT'), null);
  assert.equal(hexColor('#00000000'), null);
  assert.equal(hexColor('#ff000000'), null);
  assert.equal(hexColor('#f000'), null);
  assert.equal(hexColor([0, 0, 0, 0]), null);
  assert.equal(hexColor([255, 0, 0, 0]), null);
  assert.equal(hexColor('#ff0000ff'), '#ff0000');
  assert.equal(hexColor([255, 0, 0, 255]), '#ff0000');

  // Simulate the browser Canvas2D parser returning rgba(0, 0, 0, 0).
  const prevOC = globalThis.OffscreenCanvas;
  globalThis.OffscreenCanvas = class {
    getContext() {
      let style = '#000000';
      return {
        get fillStyle() {
          return style;
        },
        set fillStyle(v) {
          style = v === 'rgba(0, 0, 0, 0)' ? 'rgba(0, 0, 0, 0)' : v === 'red' ? '#ff0000' : style;
        },
      };
    }
  };
  try {
    assert.equal(hexColor('rgba(0, 0, 0, 0)'), null);
    assert.equal(hexColor('red'), '#ff0000');
  } finally {
    if (prevOC === undefined) delete globalThis.OffscreenCanvas;
    else globalThis.OffscreenCanvas = prevOC;
  }
});
