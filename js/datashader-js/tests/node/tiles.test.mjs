// tiles.js against datashader_rs.tiles (tests/fixtures/tiles/grid.json, bit for bit), tile
// stitching against a viewport aggregate, seams and the tile cache.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import './helpers.mjs';
import * as ds from '../../src/datashader.js';
import { TileCache, TileEngine, cellSize, edge, mapGrid, normalization, snapToLevel, tileGrid, tileId, tileOfId, tilesCovering, visibleTiles } from '../../src/tiles.js';

const fixture = JSON.parse(readFileSync(new URL('../../../../tests/fixtures/tiles/grid.json', import.meta.url), 'utf8'));

test('map grids match datashader-core bit for bit', () => {
  for (const v of fixture.views) {
    const g = mapGrid(v.x_range, v.y_range, v.width, v.height);
    assert.equal(g.level, v.level, `zoom ${v.zoom} dpr ${v.dpr}`);
    assert.deepEqual([g.xRange, g.yRange, g.width, g.height], [v.grid.x_range, v.grid.y_range, v.grid.width, v.grid.height]);
    // Snapping is idempotent, and every cell edge is a tile pixel edge of the level.
    const again = snapToLevel(g.xRange, g.yRange, g.level);
    assert.deepEqual([again.xRange, again.yRange], [g.xRange, g.yRange]);
    for (const e of [...g.xRange, ...g.yRange]) {
      const q = (e + ds.HALF_WORLD) / cellSize(g.level);
      assert.ok(Math.abs(q - Math.round(q)) < 1e-6, `edge ${e} off the grid at level ${g.level}`);
    }
    // One cell is one device pixel at integer zoom and a power-of-two ratio; otherwise within
    // a factor of sqrt(2) of one.
    const res = (v.x_range[1] - v.x_range[0]) / v.width;
    const ratio = cellSize(g.level) / res;
    if (v.zoom === Math.round(v.zoom) && v.dpr !== 1.5) assert.ok(Math.abs(ratio - 1) < 1e-9, `ratio ${ratio}`);
    else if (v.level > 0 && v.level < 30) assert.ok(ratio > 0.7 && ratio < 1.42, `ratio ${ratio}`);
  }
});

test('tile grids and ids match datashader-core', () => {
  for (const t of fixture.tiles) {
    const g = tileGrid(t.z, t.x, t.y, t.tile_size, t.margin);
    assert.deepEqual([g.level, g.xRange, g.yRange, g.width, g.height], [t.level, t.x_range, t.y_range, t.width, t.height]);
    assert.equal(String(tileId(t.z, t.x, t.y)), t.id);
    assert.deepEqual(tileOfId(BigInt(t.id)), [t.z, t.x, t.y]);
    const b = tileGrid(t.z, t.x, t.y);
    const cover = tilesCovering(b.xRange, b.yRange, t.z);
    assert.deepEqual([cover.x, cover.y], t.covering);
  }
  // Edges of a coarser level are edges of every finer one.
  for (let level = 0; level < 30; level++) assert.equal(edge(level, 12345), edge(level + 1, 24690));
  // A sliver narrower than the edge tolerance on a tile's west and south edges.
  const t = tileGrid(18, 123456, 98765), sliver = 1e-7 * cellSize(18);
  const cover = tilesCovering([t.xRange[0], t.xRange[0] + sliver], [t.yRange[0], t.yRange[0] + sliver], 18);
  assert.deepEqual([cover.x, cover.y], [[123456, 123456], [98765, 98765]]);
});

test('normalizations match datashader-core', () => {
  const { x, y, values, harbour, cases } = fixture.normalization;
  const v = Float64Array.from(values, (a) => (a == null ? NaN : a));
  const hv = Float64Array.from(harbour.values);
  for (const c of cases) {
    const [px, py, pv] = c.points === 'harbour' ? [harbour.x, harbour.y, hv] : [x, y, v];
    const got = normalization(px, py, c.reduction === 'count' ? null : pv, c.reduction, c.level);
    const want = c.result;
    assert.equal(got.level, want.level);
    assert.equal(got.cells, want.cells, `${c.reduction} at ${c.level}`);
    assert.deepEqual(got.span, want.span);
    assert.equal(got.eq.step, want.eq.step);
    assert.deepEqual(Array.from(got.eq.x), want.eq.x);
    assert.deepEqual(Array.from(got.eq.y), want.eq.y);
  }
});

function points(n, seed) {
  let s = seed;
  const r = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
  const lng = new Float64Array(n), lat = new Float64Array(n), val = new Float64Array(n), cat = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    // A cluster straddling the seams of tiles 8/131/84..85 and 8/132/84..85, and a sparse field.
    const k = r();
    lng[i] = k < 0.8 ? 4.2 + (r() + r() + r() - 1.5) * 0.9 : 3 + r() * 3;
    lat[i] = k < 0.8 ? 52.0 + (r() + r() + r() - 1.5) * 0.6 : 51 + r() * 2;
    val[i] = r() * 10;
    cat[i] = Math.floor(r() * 3);
  }
  return { ...ds.projectLngLat(lng, lat), val, cat };
}

// Tiles of one zoom over the block of the view's cells, stitched into one image or aggregate.
function stitch(tiles, size, w, h, pick) {
  const out = new (pick(tiles[0].value).constructor)(w * h * (tiles[0].ncat || 1));
  const k = tiles[0].ncat || 1;
  for (const t of tiles) {
    const src = pick(t.value);
    for (let r = 0; r < size; r++) {
      const row = t.row0 + r;
      out.set(src.subarray(r * size * k, (r + 1) * size * k), (row * w + t.col0) * k);
    }
  }
  return out;
}

test('tiles stitch into the aligned viewport aggregate, and shade without seams', async () => {
  const { x, y, val, cat } = points(60_000, 9);
  const z = 8;
  const cover = tilesCovering([x.reduce((a, b) => Math.min(a, b)), x.reduce((a, b) => Math.max(a, b))], [y.reduce((a, b) => Math.min(a, b)), y.reduce((a, b) => Math.max(a, b))], z);
  const first = tileGrid(z, cover.x[0], cover.y[1]), last = tileGrid(z, cover.x[1], cover.y[0]);
  const view = snapToLevel([first.xRange[0], last.xRange[1]], [first.yRange[0], last.yRange[1]], z);
  assert.equal(view.width, (cover.x[1] - cover.x[0] + 1) * 256);
  const pts = await ds.upload(x, y, val, { backend: 'cpu', coordinates: 'mercator', categories: cat, ncat: 3 });
  for (const agg of ['count', 'sum', 'mean', 'max', 'count_cat']) {
    const opts = { agg, ...(agg === 'count_cat' ? {} : { values: null }) };
    const whole = await new ds.Canvas({ width: view.width, height: view.height, xRange: view.xRange, yRange: view.yRange, backend: 'cpu' }).points(pts, null, opts);
    const parts = [];
    for (let tx = cover.x[0]; tx <= cover.x[1]; tx++) {
      for (let ty = cover.y[0]; ty <= cover.y[1]; ty++) {
        const g = tileGrid(z, tx, ty);
        const a = await new ds.Canvas({ width: 256, height: 256, xRange: g.xRange, yRange: g.yRange, backend: 'cpu' }).points(pts, null, opts);
        parts.push({ value: a, ncat: a.ncat, col0: g.cols[0] - view.cols[0], row0: g.rows[0] - view.rows[0] });
      }
    }
    const stitched = stitch(parts, 256, view.width, view.height, (a) => a.data);
    assert.deepEqual(Buffer.from(stitched.buffer), Buffer.from(whole.data.buffer), `${agg}: stitched tiles differ from the view`);

    // Shaded with the shared normalization, the stitched tiles equal the shaded view.
    const red = agg === 'count_cat' ? 'count' : agg;
    const norm = normalization(x, y, val, red, z);
    for (const how of ['eq_hist', 'log', 'linear']) {
      const shadeOpts = { how, cmap: 'fire', normalization: norm, colorBaseline: 0 };
      const full = ds.shade(whole, shadeOpts);
      const imgs = parts.map((p) => ({ ...p, value: ds.shade(p.value, shadeOpts), ncat: 0 }));
      // ImageData puts the north row first; flip the tile's rows into the view's.
      for (const p of imgs) p.row0 = view.height - 256 - p.row0;
      const shaded = stitch(imgs.map((p) => ({ ...p, ncat: 4, value: { data: p.value.data } })), 256, view.width, view.height, (v) => v.data);
      assert.deepEqual(Buffer.from(shaded), Buffer.from(full.data), `${agg} ${how}: shaded tiles differ from the shaded view`);
    }
  }
});

test('tile engine caches by tile, key and style, and crops the spread margin', async () => {
  const { x, y, val } = points(20_000, 3);
  const pts = await ds.upload(x, y, val, { backend: 'cpu', coordinates: 'mercator' });
  const renders = [];
  let ready = () => {};
  const engine = new TileEngine({
    render: async ({ z, x: tx, y: ty, grid, margin }) => {
      renders.push(`${z}/${tx}/${ty}+${margin}`);
      return new ds.Canvas({ width: grid.width, height: grid.height, xRange: grid.xRange, yRange: grid.yRange, backend: 'cpu' }).points(pts);
    },
    normalize: async (level) => normalization(x, y, null, 'count', level),
    shade: ds.shade,
    onTile: () => ready(),
  });
  const settle = async () => {
    while (!engine.idle) await new Promise((r) => { ready = r; setTimeout(r, 20); });
  };
  engine.setKey('data1|count');
  engine.setStyle({ how: 'eq_hist', cmap: 'fire' });
  const view = tileGrid(8, 131, 85);
  const tiles = visibleTiles([view.xRange[0] - 1, view.xRange[1] + 1], view.yRange, 8);
  assert.equal(tiles.length, 3);
  assert.equal(engine.request(tiles).size, 0);
  await settle();
  assert.equal(engine.request(tiles).size, 3);
  assert.equal(renders.length, 3);
  // A style change reshades the cached aggregates; a new key renders again.
  engine.setStyle({ how: 'log', cmap: 'fire' });
  engine.request(tiles);
  await settle();
  assert.equal(renders.length, 3);
  assert.equal(engine.stats.shades, 6);
  engine.setKey('data1|count|window2');
  engine.request(tiles);
  await settle();
  assert.equal(renders.length, 6);
  assert.equal(engine.stats.normalizations, 2);
  // Back to the first key and style: all cached.
  engine.setKey('data1|count');
  engine.setStyle({ how: 'eq_hist', cmap: 'fire' });
  assert.equal(engine.request(tiles).size, 3);
  // Spread renders with a margin, cropped to 256.
  engine.setStyle({ how: 'eq_hist', cmap: 'fire', spread: { mode: 'spread', px: 2 } });
  engine.request([tiles[0]]);
  await settle();
  assert.equal(renders.at(-1).endsWith('+2'), true);
  const img = engine.image(tiles[0]);
  assert.equal(img.width, 256);
  engine.invalidate();
  assert.equal(engine.request(tiles).size, 0);
  engine.destroy();
});

test('a style change while tiles render shares their aggregates and settles every load', async () => {
  const { x, y, val } = points(20_000, 5);
  const pts = await ds.upload(x, y, val, { backend: 'cpu', coordinates: 'mercator' });
  const open = [];
  const engine = new TileEngine({
    render: ({ grid }) => new Promise((resolve) => open.push(() => resolve(
      new ds.Canvas({ width: grid.width, height: grid.height, xRange: grid.xRange, yRange: grid.yRange, backend: 'cpu' }).points(pts)))),
    normalize: async (level) => normalization(x, y, null, 'count', level),
    shade: ds.shade,
  });
  engine.setKey('data|count');
  engine.setStyle({ how: 'eq_hist', cmap: 'fire' });
  const view = tileGrid(8, 131, 85);
  const tiles = visibleTiles([view.xRange[0] - 1, view.xRange[1] + 1], view.yRange, 8);
  engine.request(tiles);
  assert.equal(open.length, 3);
  engine.setStyle({ how: 'eq_hist', cmap: 'viridis' });
  engine.request(tiles);
  assert.equal(open.length, 3);
  assert.equal(engine.stats.renders, 3);
  open.splice(0).forEach((f) => f());
  for (let i = 0; i < 200 && !engine.idle; i++) await new Promise((r) => setTimeout(r, 5));
  assert.equal(engine.idle, true);
  assert.equal(engine.inflight.size, 0);
  assert.equal(engine.rendering.size, 0);
  assert.equal(engine.request(tiles).size, 3);
  engine.setStyle({ how: 'eq_hist', cmap: 'fire' });
  assert.equal(engine.request(tiles).size, 3);
  engine.destroy();
});

test('TileCache evicts the least recently used under its byte budget', () => {
  const evicted = [];
  const c = new TileCache({ maxBytes: 30, onEvict: (v) => evicted.push(v) });
  c.set('a', 'A', 10);
  c.set('b', 'B', 10);
  c.set('c', 'C', 10);
  c.get('a');
  c.set('d', 'D', 10);
  assert.deepEqual(evicted, ['B']);
  assert.equal(c.bytes, 30);
  assert.equal(c.get('b'), undefined);
  assert.deepEqual(c.stats, { hits: 1, misses: 1, evictions: 1 });
});
