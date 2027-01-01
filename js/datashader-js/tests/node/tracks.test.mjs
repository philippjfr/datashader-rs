// Tracks through datashader-js: uploadTracks and Canvas.points against
// tests/fixtures/parity/tracks.json (datashader and shapely oracles), and the FrameEngine's
// whole-track selection.
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { test } from 'node:test';

import './helpers.mjs';

const WASM_BUILT = existsSync(new URL('../../../../crates/datashader-wasm/pkg/datashader_wasm_bg.wasm', import.meta.url));
const skip = !WASM_BUILT && 'datashader-wasm is not built';

const cases = JSON.parse(readFileSync(new URL('../../../../tests/fixtures/parity/tracks.json', import.meta.url), 'utf8'));
const num = (a) => Float64Array.from(a, (v) => (v === null ? NaN : v));

async function load() {
  return { ...(await import('../../src/datashader.js')), ...(await import('../../src/wasm_inline.js')) };
}

async function build(ds, c, density = 'segments') {
  const times = c.t === null ? null : c.t.every((v) => Number.isInteger(v)) ? BigInt64Array.from(c.t, BigInt) : num(c.t);
  return ds.uploadTracks(num(c.x), num(c.y), c.id, {
    time: times,
    maxGap: c.max_gap,
    maxJump: c.max_jump,
    coordinates: c.coordinates,
    values: num(c.v),
    categories: Int32Array.from(c.c),
    ncat: c.ncat,
    density,
  });
}

function sameCells(got, want, what, f32) {
  assert.equal(got.length, want.length, what);
  for (let i = 0; i < want.length; i++) {
    let w = want[i] === null ? NaN : Number(want[i]);
    if (f32) w = Math.fround(w);
    const g = Number(got[i]);
    assert.ok(Object.is(g, w) || g === w, `${what} cell ${i}: ${g} != ${w}`);
  }
}

for (const c of cases) {
  test(`uploadTracks ${c.name} matches datashader and shapely`, { skip }, async () => {
    const ds = await load();
    const tracks = await build(ds, c);
    const byTracks = await build(ds, c, 'tracks');
    try {
      assert.equal(tracks.n, c.x.length);
      assert.equal(tracks.trackCount, c.ids.length);
      assert.equal(tracks.numParts, c.parts.flat().length);
      const cvs = new ds.Canvas({ width: c.width, height: c.height, xRange: c.x_range, yRange: c.y_range, backend: 'wasm' });
      for (const [agg, want] of Object.entries(c.expected)) {
        if (agg === 'any') continue;
        const pts = agg === 'count_tracks' ? byTracks : tracks;
        const out = await cvs.points(pts, null, { agg: agg === 'count_tracks' ? 'count' : agg });
        sameCells(out.data, want, `${c.name} ${agg}`, !['count', 'count_cat', 'count_tracks'].includes(agg));
      }
      const trackOf = new Map(c.ids.map((id, t) => [String(id), t]));
      for (const r of c.selections) {
        let sel;
        if (r.type === 'box') sel = await tracks.selectBox(r.x_range[0], r.x_range[1], r.y_range[0], r.y_range[1]);
        else if (r.type === 'polygon') sel = await tracks.selectPolygon(r.polygon.flat());
        else if (r.type === 'circle') sel = await tracks.selectRadius(r.x, r.y, r.r);
        else sel = ds.Selection.fromIndices(c.x.length, Uint32Array.from(r.rows));
        assert.deepEqual(tracks.selectedIds(sel).map(String).sort(), r.ids.map(String).sort(), `${c.name} ${r.type}`);
        if (r.type === 'rows') continue;
        const want = r.ids.flatMap((id) => c.rows[/** @type {number} */ (trackOf.get(String(id)))]).sort((a, b) => a - b);
        assert.deepEqual(Array.from(sel.toIndices()), want, `${c.name} ${r.type} rows`);
        assert.deepEqual(Array.from(tracks.selectIds(r.ids).toIndices()), want);
        // The highlight is the aggregate of the selected tracks alone; the rest is the others.
        const selected = await cvs.points(tracks, null, { agg: 'count', selection: sel });
        const unselected = await cvs.points(tracks, null, { agg: 'count', selection: sel, selectionMode: 'unselected' });
        const all = await cvs.points(tracks, null, { agg: 'count' });
        for (let i = 0; i < all.data.length; i++) assert.equal(selected.data[i] + unselected.data[i], all.data[i]);
      }
    } finally {
      tracks.destroy();
      byTracks.destroy();
    }
  });
}

test('uploadTracks summary, nearest and labels', { skip }, async () => {
  const ds = await load();
  const time = [10, 20, 30, 5, 6];
  const tracks = await ds.uploadTracks([0, 3, 3, 10, 10], [0, 0, 4, 0, 5], ['a', 'a', 'a', 'b', 'b'], { time });
  try {
    assert.deepEqual(tracks.nearest(1, 0.5, 1), { track: 0, id: 'a', points: 3, parts: 1, first: 0, last: 2, length: 7, start: 10, end: 30 });
    assert.equal(tracks.nearest(6, 10, 1), null);
    assert.deepEqual(tracks.selectedIds(await tracks.selectBox(9, 11, 1, 2)), ['b']);
    assert.deepEqual(Array.from(tracks.selectIds(['b']).toIndices()), [3, 4]);
    await assert.rejects(ds.uploadTracks([0], [0], [1, 2]), /same length/);
  } finally {
    tracks.destroy();
  }
});

test('uploadTracks keeps missing ids and times missing and selects BigInt ids', { skip }, async () => {
  const ds = await load();
  const big = 2n ** 60n + 1n;
  // A null id after numbers is a missing id, not track 0; a null time is NaN, not 0.
  const tracks = await ds.uploadTracks([0, 1, 2, 3, 4], [0, 0, 0, 1, 1], [1, null, 1, 0, 0], { time: [10, 15, 20, null, 1] });
  const wide = await ds.uploadTracks([0, 1, 2, 3], [0, 0, 1, 1], [1, 1, big, big]);
  try {
    assert.equal(tracks.trackCount, 2);
    assert.deepEqual(Array.from(tracks.selectIds([0]).toIndices()), [3, 4]);
    assert.deepEqual(Array.from(tracks.selectIds([1]).toIndices()), [0, 2]);
    assert.equal(tracks.nearest(4, 1, 0.5)?.start, 1);
    assert.equal(wide.trackCount, 2);
    for (const ids of [[1, big], [big, 1], [1n, big]]) {
      const sel = wide.selectIds(ids);
      assert.deepEqual(Array.from(sel.toIndices()), [0, 1, 2, 3]);
      assert.deepEqual(wide.selectedIds(sel), [1, big]);
    }
    assert.deepEqual(Array.from(wide.selectIds([big]).toIndices()), [2, 3]);
  } finally {
    tracks.destroy();
    wide.destroy();
  }
});

test('FrameEngine selects and draws whole tracks', { skip }, async () => {
  const ds = await load();
  const { FrameEngine } = await import('../../src/frame_engine.js');
  const frames = [];
  const errors = [];
  const engine = new FrameEngine({
    present: (source) => source,
    release: () => {},
    onFrame: (f) => frames.push(f),
    onError: (e) => errors.push(e),
  });
  const idle = async () => {
    const deadline = Date.now() + 5000;
    while (!engine.idle && Date.now() < deadline) await new Promise((r) => setTimeout(r, 5));
  };
  try {
    // Track 7 runs along y = 1, track 8 along y = 3; the box touches only track 7's middle segment.
    engine.setData({
      x: new Float64Array([0, 4, 8, 0, 8]),
      y: new Float64Array([1, 1, 1, 3, 3]),
      values: null, categories: null, ncat: 0, names: null, coordinates: 'cartesian',
      track: [7, 7, 7, 8, 8],
      times: null,
    });
    engine.setOptions({ backend: 'wasm', agg: 'count' });
    engine.setView({ width: 8, height: 4, xRange: [0, 8], yRange: [0, 4] });
    await idle();
    assert.ok(frames.length > 0);
    const result = await engine.select({ type: 'box', x_range: [5, 6], y_range: [0.5, 1.5] });
    assert.deepEqual(Array.from(result.sel.toIndices()), [0, 1, 2]);
    assert.deepEqual(engine.points.selectedIds(result.sel), [7]);
    await idle();
    assert.equal(frames.at(-1).layers.length, 2);
    const inverted = await engine.invertSelection();
    assert.deepEqual(Array.from(inverted.sel.toIndices()), [3, 4]);
    // GeoJSON Polygon and MultiPolygon, as DatashaderLayer.select takes them.
    const lower = [[3, 0.5], [5, 0.5], [5, 1.5], [3, 1.5], [3, 0.5]];
    const top = [[3, 2.5], [5, 2.5], [5, 3.5], [3, 3.5], [3, 2.5]];
    const polygon = await engine.select({ type: 'Polygon', coordinates: [lower] });
    assert.deepEqual(Array.from(polygon.sel.toIndices()), [0, 1, 2]);
    const multi = await engine.select({ type: 'MultiPolygon', coordinates: [[lower], [top]] });
    assert.deepEqual(Array.from(multi.sel.toIndices()), [0, 1, 2, 3, 4]);
    const upper = await engine.select({ type: 'Polygon', coordinates: [[[3.5, 2.5], [4.5, 2.5], [4.5, 3.5], [3.5, 2.5]]] });
    assert.deepEqual(Array.from(upper.sel.toIndices()), [3, 4]);
    assert.deepEqual(errors, []);
    assert.ok(ds.TrackPoints != null);
    // DatashaderLayer's onSelect report lists the selected track ids.
    const { createDatashaderLayer } = await import('../../src/deckgl_layer.js');
    class CompositeLayer {}
    const Layer = createDatashaderLayer(/** @type {any} */ (new Proxy({ CompositeLayer }, { get: (t, p) => (p in t ? t[p] : class {}) })));
    const layer = Object.create(Layer.prototype);
    layer.state = { engine };
    layer.getCurrentLayer = () => layer;
    layer.props = {};
    const report = layer._report(await engine.select({ type: 'box', x_range: [1, 2], y_range: [2.5, 3.5] }), null, 'replace');
    assert.deepEqual(report.trackIds(), [8]);
  } finally {
    engine.destroy();
  }
});

test('FrameEngine redraws when track_density changes', { skip }, async () => {
  const { FrameEngine } = await import('../../src/frame_engine.js');
  const frames = [];
  const errors = [];
  const engine = new FrameEngine({
    present: (source) => source,
    release: () => {},
    onFrame: (f) => frames.push(f),
    onError: (e) => errors.push(e),
  });
  const idle = async () => {
    const deadline = Date.now() + 5000;
    while (!engine.idle && Date.now() < deadline) await new Promise((r) => setTimeout(r, 5));
  };
  const peak = () => Math.max(...Array.from(/** @type {any} */ (engine.aggregate).data, Number));
  try {
    // One track zigzagging over y = 1 five times: five segments but one track per pixel.
    engine.setData({
      x: new Float64Array([0.5, 7.5, 0.5, 7.5, 0.5, 7.5]),
      y: new Float64Array([1.5, 1.5, 1.5, 1.5, 1.5, 1.5]),
      values: null, categories: null, ncat: 0, names: null, coordinates: 'cartesian',
      track: [1, 1, 1, 1, 1, 1],
      times: null,
    });
    engine.setOptions({ backend: 'wasm', agg: 'count', track_density: 'segments' });
    engine.setView({ width: 8, height: 4, xRange: [0, 8], yRange: [0, 4] });
    await idle();
    const before = frames.length;
    assert.ok(before > 0);
    assert.equal(peak(), 5);
    engine.setOptions({ backend: 'wasm', agg: 'count', track_density: 'tracks' });
    await idle();
    assert.ok(frames.length > before);
    assert.equal(peak(), 1);
    engine.setOptions({ backend: 'wasm', agg: 'count', track_density: 'segments' });
    await idle();
    assert.equal(peak(), 5);
    assert.deepEqual(errors, []);
  } finally {
    engine.destroy();
  }
});

test('DatashaderLayer passes track, time, maxGap and maxJump to the engine', async () => {
  const { createDatashaderLayer } = await import('../../src/deckgl_layer.js');
  class CompositeLayer {}
  const deck = new Proxy({ CompositeLayer }, { get: (t, p) => (p in t ? t[p] : class {}) });
  const Layer = createDatashaderLayer(/** @type {any} */ (deck));
  const layer = Object.create(Layer.prototype);
  const calls = [];
  layer.state = { columns: null, engine: { setData: (d) => calls.push(d) } };
  layer._clearFrame = () => {};
  const x = new Float64Array(3), y = new Float64Array(3), ship = ['a', 'a', 'b'], t = [1, 2, 3];
  const base = { x: 'x', y: 'y', coordinates: 'lnglat', track: 'ship', time: 't', maxGap: 60, maxJump: 5000 };
  layer.props = { ...base, data: { x, y, ship, t } };
  layer._loadData();
  assert.equal(calls.length, 1);
  assert.equal(calls[0].track, ship);
  assert.equal(calls[0].times, t);
  assert.equal(calls[0].maxGap, 60);
  assert.equal(calls[0].maxJump, 5000);
  layer.props = { ...base, maxGap: 120, data: { x, y, ship, t } };
  layer._loadData();
  assert.equal(calls.length, 2);
  layer.props = { ...base, data: { x, y, t } };
  assert.throws(() => layer._loadData(), /no track column 'ship'/);
  // Without a track, time is the timeWindow column.
  layer.props = { ...base, track: null, data: { x, y, t } };
  layer._loadData();
  assert.equal(calls.at(-1).track, null);
  assert.equal(calls.at(-1).times, t);
  layer.props = { ...base, data: { x, y, ship: ['a'], t } };
  assert.throws(() => layer._loadData(), /track has 1 rows/);
});
