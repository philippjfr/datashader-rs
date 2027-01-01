// Node unit tests for DatashaderLayer and FrameEngine helpers (hexColor, _loadData validation,
// and selection error routing to onError).
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { test } from 'node:test';

import { createDatashaderLayer } from '../../src/deckgl_layer.js';
import { FrameEngine, hexColor, selectRows } from '../../src/frame_engine.js';

const WASM_BUILT = existsSync(new URL('../../../../crates/datashader-wasm/pkg/datashader_wasm_bg.wasm', import.meta.url));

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

  // Same for mismatched optional values or category column lengths.
  const vx = new Float64Array(2);
  const vy = new Float64Array(2);
  const shortValues = new Float32Array(1);
  layer.props = { x: 'x', y: 'y', values: 'v', coordinates: 'cartesian', data: { x: vx, y: vy, v: shortValues } };
  assert.throws(() => layer._loadData(), /values has 1 rows and x 2/);
  layer.props = { ...layer.props, data: { x: vx, y: vy, v: shortValues } };
  assert.throws(() => layer._loadData(), /values has 1 rows and x 2/);

  const shortCats = new Int32Array(1);
  layer.props = { x: 'x', y: 'y', category: 'c', coordinates: 'cartesian', data: { x: vx, y: vy, c: shortCats } };
  assert.throws(() => layer._loadData(), /category has 1 rows and x 2/);
  layer.props = { ...layer.props, data: { x: vx, y: vy, c: shortCats } };
  assert.throws(() => layer._loadData(), /category has 1 rows and x 2/);

  // Same for category counts exceeding MAX_CATEGORIES (derived or explicit names).
  const validCols = layer.state.columns;
  const wideDerived = Int32Array.of(0, 256);
  layer.props = { x: 'x', y: 'y', category: 'c', categories: null, coordinates: 'cartesian', data: { x: vx, y: vy, c: wideDerived } };
  assert.throws(() => layer._loadData(), /ncat.*257/);
  assert.equal(layer.state.columns, validCols);
  layer.props = { ...layer.props, data: { x: vx, y: vy, c: wideDerived } };
  assert.throws(() => layer._loadData(), /ncat.*257/);
  assert.equal(layer.state.columns, validCols);

  const tooManyNames = Array.from({ length: 257 }, (_, i) => `c${i}`);
  const okCodes = Int32Array.of(0, 1);
  layer.props = { x: 'x', y: 'y', category: 'c', categories: tooManyNames, coordinates: 'cartesian', data: { x: vx, y: vy, c: okCodes } };
  assert.throws(() => layer._loadData(), /ncat.*257/);
  assert.equal(layer.state.columns, validCols);
  layer.props = { ...layer.props, data: { x: vx, y: vy, c: okCodes } };
  assert.throws(() => layer._loadData(), /ncat.*257/);
  assert.equal(layer.state.columns, validCols);
  assert.deepEqual(setDataCalls, [5]);
});

test('_loadData normalizes wide out-of-range category codes to -1 before deriving ncat or aggregating', async () => {
  const Layer = makeStubLayerClass();
  const view = { width: 1, height: 1, xRange: [0, 1], yRange: [0, 1] };
  const x = Float64Array.of(0.5, 0.5);
  const y = Float64Array.of(0.5, 0.5);
  const cases = [
    ['Float64Array 2^32', Float64Array.of(4294967296, 1)],
    ['Float64Array -(2^32)+1', Float64Array.of(-4294967295, 1)],
    ['BigInt64Array 2^32', BigInt64Array.of(4294967296n, 1n)],
    ['BigInt64Array -(2^32)+1', BigInt64Array.of(-4294967295n, 1n)],
    ['Uint32Array 2^31', Uint32Array.of(0x80000000, 1)],
    ['plain array non-int', [1.5, 1]],
    ['plain array NaN', [NaN, 1]],
    ['plain array null', [null, 1]],
  ];

  await withImageData(async () => {
    for (const categories of [['a', 'b'], null]) {
      for (const [label, col] of cases) {
        const layer = new Layer({
          x: 'x',
          y: 'y',
          category: 'c',
          categories,
          coordinates: 'cartesian',
          agg: 'count_cat',
          backend: 'cpu',
          data: { x, y, c: col },
        });
        layer.initializeState();
        layer._clearFrame = () => {};
        layer._present = (source) => source;
        layer._release = () => {};
        try {
          layer._loadData();
          assert.equal(layer.state.engine.data.ncat, 2, `${label} (categories=${categories})`);
          assert.deepEqual(Array.from(layer.state.engine.data.categories), [-1, 1], `${label} (categories=${categories})`);
          await waitFrame(layer.state.engine, () => {
            layer.state.engine.setOptions({ backend: 'cpu', agg: 'count_cat', categories, color_baseline: 1 });
            layer.state.engine.setView(view);
          });
          assert.deepEqual(
            Array.from(layer.state.engine.aggregate.data),
            [0, 1],
            `${label} (categories=${categories})`,
          );
        } finally {
          layer.state.engine.destroy();
        }
      }
    }

    // Narrow integer fast path preserves the typed array reference, and string labels map by sorted names.
    const narrow = Uint8Array.of(0, 1);
    const layer = new Layer({
      x: 'x',
      y: 'y',
      category: 'c',
      categories: null,
      coordinates: 'cartesian',
      data: { x, y, c: narrow },
    });
    layer.initializeState();
    layer._clearFrame = () => {};
    try {
      layer._loadData();
      assert.equal(layer.state.engine.data.categories, narrow);
      assert.equal(layer.state.engine.data.ncat, 2);

      layer.props = { ...layer.props, data: { x, y, c: ['b', 'a'] } };
      layer._loadData();
      assert.deepEqual(layer.state.engine.data.names, ['a', 'b']);
      assert.deepEqual(Array.from(layer.state.engine.data.categories), [1, 0]);
      assert.equal(layer.state.engine.data.ncat, 2);
    } finally {
      layer.state.engine.destroy();
    }
  });
});

test('coordinates warn once per layer on an incompatible viewport', (t) => {
  const Layer = makeStubLayerClass();
  const warn = t.mock.method(console, 'warn', () => {});
  for (const coordinates of ['cartesian', 'lnglat', 'mercator']) {
    const layer = new Layer({ coordinates });
    layer.initializeState();
    const viewport = { isGeospatial: coordinates !== 'cartesian', width: 0, height: 0 };
    layer.context = { viewport };
    const update = () => layer.updateState({ props: layer.props, oldProps: layer.props, changeFlags: {} });
    warn.mock.resetCalls();
    update();
    assert.equal(warn.mock.callCount(), 0);
    viewport.isGeospatial = !viewport.isGeospatial;
    update();
    update();
    assert.equal(warn.mock.callCount(), 1);
    assert.match(warn.mock.calls[0].arguments[0], new RegExp(coordinates));
    layer.state.engine.destroy();
  }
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

    // 2. selectionGeometry prop on an aggregateSource that has no select()
    const oldProps0 = { ...layer.props };
    layer.props = { ...layer.props, selectionGeometry: { type: 'box', x_range: [0, 1], y_range: [0, 1] } };
    layer.updateState({ props: layer.props, oldProps: oldProps0, changeFlags: { somethingChanged: true } });
    await new Promise((r) => setTimeout(r, 20));
    assert.equal(errors.length, 2);
    assert.match(String(errors[1]), /no select/);

    // 3. selectionGeometry prop with unknown geometry type
    const oldProps = { ...layer.props };
    layer.props = { ...layer.props, selectionGeometry: { type: 'circle' } };
    layer.updateState({ props: layer.props, oldProps, changeFlags: { somethingChanged: true } });
    await new Promise((r) => setTimeout(r, 20));
    assert.equal(errors.length, 3);
    assert.match(String(errors[2]), /unknown geometry type/);

    // 4. selectionGeometry = null (clearSelection) when source.select rejects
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
    assert.equal(errors.length, 4);
    assert.match(String(errors[3]), /server clear failed/);

    // 5. Escape key (SelectionGestures.onKey)
    const listeners = new Map();
    const prevWindow = globalThis.window;
    globalThis.window = {
      addEventListener: (k, fn) => listeners.set(k, fn),
      removeEventListener: (k) => listeners.delete(k),
    };
    try {
      const canvas = new EventTarget();
      layer.context.deck = { getCanvas: () => canvas };
      layer.props = { ...layer.props, selectionTool: 'box' };
      layer._updateGestures();
      canvas.dispatchEvent(Object.assign(new Event('keydown'), { key: 'Escape' }));
      await new Promise((r) => setTimeout(r, 20));
      assert.equal(errors.length, 5);
      assert.match(String(errors[4]), /server clear failed/);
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

function withImageData(fn) {
  const prev = globalThis.ImageData;
  globalThis.ImageData ??= class {
    constructor(data, width, height) {
      Object.assign(this, { data, width, height });
    }
  };
  return Promise.resolve()
    .then(fn)
    .finally(() => {
      if (prev === undefined) delete globalThis.ImageData;
      else globalThis.ImageData = prev;
    });
}

async function waitFrame(engine, trigger, timeoutMs = 5000) {
  let last = null;
  let err = null;
  const origFrame = engine.host.onFrame;
  const origError = engine.host.onError;
  engine.host.onFrame = (frame) => {
    last = frame;
  };
  engine.host.onError = (e) => {
    err = e;
  };
  try {
    await trigger();
    const deadline = Date.now() + timeoutMs;
    while (!engine.idle || (last == null && err == null)) {
      if (Date.now() >= deadline) {
        throw new Error(
          `waitFrame timed out after ${timeoutMs} ms (idle=${engine.idle}, hasFrame=${last != null}, hasError=${err != null}, frames=${engine.stats.frames})`,
        );
      }
      await new Promise((r) => setTimeout(r, 5));
    }
    if (err != null) throw err;
    return last;
  } finally {
    engine.host.onFrame = origFrame;
    engine.host.onError = origError;
  }
}

test('transparent backgrounds render transparent while zero-alpha foreground colours preserve RGB', async () => {
  assert.equal(hexColor('#ff000000'), '#ff0000');
  assert.equal(hexColor('#f000'), '#ff0000');
  assert.equal(hexColor([255, 0, 0, 0]), '#ff0000');
  assert.equal(hexColor('#ff0000ff'), '#ff0000');
  assert.equal(hexColor([255, 0, 0, 255]), '#ff0000');

  const view = { width: 2, height: 2, xRange: [0, 2], yRange: [0, 2] };
  const data = {
    x: new Float64Array([0.25, 1.75]),
    y: new Float64Array([0.25, 1.75]),
    values: null,
    categories: new Int32Array([0, 1]),
    ncat: 2,
    names: ['a', 'b'],
  };

  await withImageData(async () => {
    const errors = [];
    const engine = new FrameEngine({
      present: (source) => source,
      release: () => {},
      onFrame: () => {},
      onError: (e) => errors.push(e),
    });
    try {
      engine.setData(data);

      // Transparent background inputs all normalize to null in shadeOptions().
      for (const bg of ['transparent', 'TRANSPARENT', '#00000000', '#ff000000', '#f000', [0, 0, 0, 0], [255, 0, 0, 0]]) {
        engine.setOptions({ backend: 'cpu', agg: 'count', background: bg });
        assert.equal(engine.shadeOptions().background, null, String(bg));
      }

      // Simulate the browser Canvas2D parser for rgba(..., 0) and named colours.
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
        engine.setOptions({ backend: 'cpu', agg: 'count', background: 'rgba(0, 0, 0, 0)' });
        assert.equal(engine.shadeOptions().background, null);
        engine.setOptions({ backend: 'cpu', agg: 'count', background: 'red' });
        assert.equal(engine.shadeOptions().background, '#ff0000');
      } finally {
        if (prevOC === undefined) delete globalThis.OffscreenCanvas;
        else globalThis.OffscreenCanvas = prevOC;
      }

      // Rendered frame with transparent background leaves empty pixel (0, 0) at alpha = 0.
      const bgFrame = await waitFrame(engine, () => {
        engine.setOptions({ backend: 'cpu', agg: 'count', background: 'transparent' });
        engine.setView(view);
      });
      assert.equal(bgFrame.layers.length, 1);
      // Points are at (0.25, 0.25) [bottom-left] and (1.75, 1.75) [top-right]; top-left pixel (0, 0) is empty.
      assert.equal(bgFrame.layers[0].image.data[3], 0);
      assert.ok(bgFrame.layers[0].image.data[7] > 0);

      // Zero-alpha foreground colours render frames and serialize valid RGB server requests.
      const catFrame = await waitFrame(engine, () => {
        engine.setOptions({
          backend: 'cpu',
          agg: 'count_cat',
          background: 'transparent',
          categories: ['a', 'b'],
          color_key: ['#ff000000', '#00ff00'],
          server_color_sum_categories: 1,
        });
      });
      assert.equal(catFrame.layers.length, 1);
      assert.equal(catFrame.layers[0].image.data[3], 0);
      // Bottom-left pixel (row 1, col 0 -> offset 8) has category 0 (#ff0000).
      assert.equal(catFrame.layers[0].image.data[8], 255);
      assert.equal(catFrame.layers[0].image.data[9], 0);

      const reqs = engine.serverRequests(view);
      assert.deepEqual(reqs[0].color_key, [[255, 0, 0], [0, 255, 0]]);

      // Zero-alpha cmap stop still renders.
      const cmapFrame = await waitFrame(engine, () => {
        engine.setOptions({ backend: 'cpu', agg: 'count', background: 'transparent', cmap: ['#ff000000', '#00ff00'] });
      });
      assert.equal(cmapFrame.layers.length, 1);
      assert.equal(cmapFrame.layers[0].image.data[3], 0);

      // Selection server requests with zero-alpha selection overrides send valid RGB triples.
      engine.selection = { sel: null, count: 1, id: 7 };
      engine.setOptions({
        backend: 'cpu',
        agg: 'count_cat',
        background: 'transparent',
        categories: ['a', 'b'],
        color_key: ['#ff000000', '#00ff00'],
        server_color_sum_categories: 1,
        show_selection: true,
        selection_color: [255, 0, 0, 0],
        nonselection_color: '#00ff0000',
      });
      const selReqs = engine.serverRequests(view);
      assert.equal(selReqs.length, 2);
      assert.deepEqual(selReqs[0].color_key, [[255, 0, 0], [255, 0, 0]]);
      assert.deepEqual(selReqs[1].color_key, [[0, 255, 0], [0, 255, 0]]);

      assert.deepEqual(errors, []);
    } finally {
      engine.destroy();
    }
  });
});

test('WASM selection frames with transparent background and zero-alpha selection colours render cleanly', { skip: !WASM_BUILT && 'datashader-wasm is not built' }, async () => {
  await import('../../src/wasm_inline.js');
  await withImageData(async () => {
    const errors = [];
    const engine = new FrameEngine({
      present: (source) => source,
      release: () => {},
      onFrame: () => {},
      onError: (e) => errors.push(e),
    });
    try {
      engine.setData({
        x: new Float64Array([0.25, 1.75]),
        y: new Float64Array([0.25, 1.75]),
        values: null,
        categories: new Int32Array([0, 1]),
        ncat: 2,
        names: ['a', 'b'],
      });
      engine.setOptions({
        backend: 'wasm',
        agg: 'count_cat',
        background: 'transparent',
        categories: ['a', 'b'],
        color_key: ['#ff000000', '#00ff00'],
        show_selection: true,
        selection_color: [255, 0, 0, 0],
        nonselection_color: '#00ff0000',
      });
      await waitFrame(engine, () => {
        engine.setView({ width: 2, height: 2, xRange: [0, 2], yRange: [0, 2] });
      });
      const frame = await waitFrame(engine, () => engine.select({ type: 'box', x_range: [0, 1], y_range: [0, 1] }));
      // Only unselected + selected image layers; no opaque background layer.
      assert.equal(frame.layers.length, 2);
      assert.ok(frame.layers.every((l) => l.image != null && l.color == null));
      assert.deepEqual(errors, []);
    } finally {
      engine.destroy();
    }
  });
});

test('selectRows rejects GeoJSON rings the WASM reader rejects', () => {
  const x = [0.5], y = [0.5];
  const square = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]];
  assert.equal(selectRows(x, y, { type: 'Polygon', coordinates: [square] }).count(), 1);
  const rings = [
    [[0, 0], [1, 1]],
    [[0, 0], [1, 0], [NaN, 1]],
    [[null, false], [1, 0], [1, 1], [0, 1]],
    [[0, 0], [true, 0], [1, 1], [0, 1]],
    [[0, 0], ['1', 0], [1, 1], [0, 1]],
    [[0, 0], [1, 0], [1], [0, 1]],
    [[0, 0], [1, 0], 'ab', [0, 1]],
    'abc',
  ];
  for (const coordinates of ['', {}, ['abc'], [[[0, 0], [1, 0], [1, 1]], 'x']]) {
    assert.throws(() => selectRows(x, y, { type: 'Polygon', coordinates }), /finite coordinates/);
    assert.throws(() => selectRows(x, y, { type: 'MultiPolygon', coordinates }), /finite coordinates/);
  }
  for (const ring of rings) {
    assert.throws(() => selectRows(x, y, { type: 'Polygon', coordinates: [ring] }), /finite coordinates/);
    assert.throws(() => selectRows(x, y, { type: 'MultiPolygon', coordinates: [[square], [ring]] }), /finite coordinates/);
  }
  assert.equal(selectRows(x, y, { type: 'polygon', polygon: [[0, 0], [1, 1]] }).count(), 0);
});

test('a time window re-aggregates the resident points and goes into server requests', { skip: !WASM_BUILT && 'datashader-wasm is not built' }, async () => {
  await import('../../src/wasm_inline.js');
  await withImageData(async () => {
    const errors = [];
    const engine = new FrameEngine({ present: (source) => source, release: () => {}, onFrame: () => {}, onError: (e) => errors.push(e) });
    try {
      const n = 100;
      engine.setData({
        x: Float64Array.from({ length: n }, (_, i) => (i % 10) + 0.5),
        y: Float64Array.from({ length: n }, (_, i) => Math.floor(i / 10) + 0.5),
        values: null,
        categories: null,
        ncat: 0,
        names: null,
        times: Array.from({ length: n }, (_, i) => Date.UTC(2024, 0, 1) + i * 3_600_000),
        timeUnit: 'ms',
      });
      engine.setOptions({ backend: 'wasm' });
      const total = () => engine.aggregate.data.reduce((s, v) => s + v, 0);
      await waitFrame(engine, () => engine.setView({ width: 10, height: 10, xRange: [0, 10], yRange: [0, 10] }));
      assert.equal(total(), n);
      const day = [new Date(Date.UTC(2024, 0, 2)), new Date(Date.UTC(2024, 0, 3))];
      await waitFrame(engine, () => engine.setTimeWindow(day));
      assert.equal(total(), 24);
      const uploads = engine.stats.uploads;
      await waitFrame(engine, () => engine.setTimeWindow({ start: BigInt(Date.UTC(2024, 0, 4)), end: null }));
      assert.equal(total(), n - 72);
      assert.equal(engine.stats.uploads, uploads);
      // The same window again does not draw again.
      const frames = engine.stats.frames;
      engine.setTimeWindow({ start: Date.UTC(2024, 0, 4), end: null, unit: 'ms' });
      await new Promise((r) => setTimeout(r, 20));
      assert.equal(engine.stats.frames, frames);
      await waitFrame(engine, () => engine.setTimeWindow(null));
      assert.equal(total(), n);
      // Server requests carry the window in its unit.
      engine.setTimeWindow(day);
      const [req] = engine.serverRequests({ width: 10, height: 10, xRange: [0, 10], yRange: [0, 10] });
      assert.deepEqual(req.time_window, [Date.UTC(2024, 0, 2), Date.UTC(2024, 0, 3)]);
      assert.equal(req.time_unit, 'ms');
      // Nanosecond bounds past 2^53 go as decimal strings, which JSON numbers would round.
      const ns = 1714521600000000123n;
      engine.setTimeWindow({ start: ns, end: ns + 1n, unit: 'ns' });
      const [nsReq] = engine.serverRequests({ width: 10, height: 10, xRange: [0, 10], yRange: [0, 10] });
      assert.deepEqual(JSON.parse(JSON.stringify(nsReq.time_window)), [String(ns), String(ns + 1n)]);
      assert.equal(nsReq.time_unit, 'ns');
      engine.setTimeWindow({ start: -(2n ** 53n), end: 2n ** 53n - 1n, unit: 'ns' });
      const [edgeReq] = engine.serverRequests({ width: 10, height: 10, xRange: [0, 10], yRange: [0, 10] });
      assert.deepEqual(edgeReq.time_window, [String(-(2n ** 53n)), 2 ** 53 - 1]);
      assert.throws(() => engine.setTimeWindow([1]), /\[start, end\]/);
      assert.deepEqual(errors, []);
    } finally {
      engine.destroy();
    }
  });
});
