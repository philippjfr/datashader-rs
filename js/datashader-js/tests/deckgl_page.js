// Helpers for the DatashaderLayer browser tests (test_deckgl.py): a Deck on #map, waits for
// frames, pixel reads, a fake aggregate source and the wire encoding it answers with.
import * as deckCore from '@deck.gl/core';
import * as deckLayers from '@deck.gl/layers';

const { Deck, MapView, OrthographicView } = deckCore;
const params = new URLSearchParams(location.search);
export const ds = await import(params.get('ds') ?? '/src/datashader.js');
export const layerModule = await import(params.get('deckgl') ?? '/src/deckgl.js');
// The bundles import no deck.gl and export only the factory.
export const DatashaderLayer = layerModule.DatashaderLayer ?? layerModule.createDatashaderLayer({ ...deckCore, ...deckLayers });

export async function fetchArray(url, Type = Float64Array) {
  return new Type(await (await fetch(url)).arrayBuffer());
}

/** A Deck of `width` x `height` CSS pixels on #map with one layer. */
export function createDeck({ viewState, layers, width = 800, height = 600, ortho = false, getTooltip = null }) {
  const parent = document.getElementById('map');
  parent.style.width = `${width}px`;
  parent.style.height = `${height}px`;
  return new Promise((resolve, reject) => {
    const dk = new Deck({
      parent,
      width,
      height,
      views: ortho ? new OrthographicView({ id: 'ortho', controller: true }) : new MapView({ id: 'map', controller: true, repeat: false }),
      initialViewState: viewState,
      layers,
      getTooltip,
      useDevicePixels: 1,
      deviceProps: { webgl: { preserveDrawingBuffer: true } },
      onLoad: () => resolve(dk),
      onError: (e) => {
        console.error(e);
        reject(e);
      },
    });
    window.dk = dk;
  });
}

export function layerOf(dk, id = 'ds') {
  return dk.layerManager.getLayers().find((l) => l.id === id) ?? null;
}

const frame = () => new Promise((r) => requestAnimationFrame(() => r()));

/** Waits until the layer has drawn at least `n` frames and nothing is in flight, then two more animation frames. */
export async function settle(dk, { n = 1, timeout = 30000 } = {}) {
  const t0 = performance.now();
  let stable = 0;
  let last = -1;
  while (performance.now() - t0 < timeout) {
    await frame();
    const layer = layerOf(dk);
    const stats = layer?.getStats();
    if (stats && stats.frames >= n && stats.idle && !dk.needsRedraw({ clearRedrawFlags: false })) {
      stable = stats.frames === last ? stable + 1 : 0;
      last = stats.frames;
      if (stable >= 3) {
        await frame();
        await frame();
        return stats;
      }
    } else {
      stable = 0;
    }
  }
  throw new Error(`no frame within ${timeout} ms: ${JSON.stringify(layerOf(dk)?.getStats())}`);
}

/** Tile mode: waits until every visible tile is drawn and nothing is in flight. */
export async function settleTiles(dk, { timeout = 30000 } = {}) {
  const t0 = performance.now();
  let stable = 0;
  while (performance.now() - t0 < timeout) {
    await frame();
    const stats = layerOf(dk)?.getStats();
    const t = stats?.tiles;
    const tiles = layerOf(dk)?.state.tiles;
    const drawn = tiles != null && tiles.list.every((tile) => tiles.engine.cached(tile));
    if (t != null && stats.idle && drawn && !dk.needsRedraw({ clearRedrawFlags: false })) {
      if (++stable >= 3) {
        await frame();
        return stats;
      }
    } else {
      stable = 0;
    }
  }
  throw new Error(`tiles not drawn within ${timeout} ms: ${JSON.stringify(layerOf(dk)?.getStats())}`);
}

/** The visible tiles and the RGBA texels of each one's texture, top row first. */
export function tileImages(dk) {
  const { engine, list } = layerOf(dk).state.tiles;
  return list.map((t) => {
    const texture = engine.image(t);
    const data = dk.device.readPixelsToArrayWebGL(texture);
    return { ...t, width: texture.width, height: texture.height, data: Array.from(data) };
  });
}

/** The deck.gl canvas as straight-alpha RGBA, top row first. */
export function readCanvas(dk) {
  dk.redraw('test');
  const src = dk.getCanvas();
  const c = document.createElement('canvas');
  c.width = src.width;
  c.height = src.height;
  const ctx = c.getContext('2d');
  ctx.drawImage(src, 0, 0);
  return ctx.getImageData(0, 0, c.width, c.height);
}

/** The RGBA texels of a texture of the layer's current frame, top row first. */
export function readFrameImage(dk) {
  const layer = layerOf(dk);
  const layers = layer.state.frame.layers.filter((l) => l.image != null);
  const texture = layers.at(-1).image;
  const data = dk.device.readPixelsToArrayWebGL(texture);
  return { width: texture.width, height: texture.height, data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.byteLength) };
}

/** The view the layer's frame covers and its shape. */
export function frameInfo(dk) {
  const f = layerOf(dk).state.frame;
  return { xRange: f.xRange, yRange: f.yRange, width: f.width, height: f.height, backend: f.backend, layers: f.layers.map((l) => (l.image ? { alpha: l.alpha, width: l.image.width, height: l.image.height } : { color: l.color })) };
}

// The aggregate wire format, uncompressed (codec 0, no filters): what a server sends.
const REDUCTION = { count: 0, sum: 1, min: 2, max: 3, mean: 4, count_cat: 5 };
function encodeWire(agg, id) {
  const data = agg.data;
  const dtype = data instanceof Uint32Array ? 0 : 1;
  const raw = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  const buf = new ArrayBuffer(96 + raw.byteLength);
  const dv = new DataView(buf);
  [0x44, 0x53, 0x41, 0x47].forEach((b, i) => dv.setUint8(i, b));
  dv.setUint16(4, 1, true);
  dv.setUint16(6, 96, true);
  dv.setUint8(8, REDUCTION[agg.agg]);
  dv.setUint8(9, dtype);
  dv.setUint8(10, 0);
  dv.setUint8(11, 0);
  dv.setUint32(12, agg.width, true);
  dv.setUint32(16, agg.height, true);
  dv.setUint32(20, agg.ncat ?? 0, true);
  dv.setBigUint64(24, BigInt(id), true);
  dv.setFloat64(32, agg.xRange[0], true);
  dv.setFloat64(40, agg.xRange[1], true);
  dv.setFloat64(48, agg.yRange[0], true);
  dv.setFloat64(56, agg.yRange[1], true);
  let lo = Infinity, hi = -Infinity;
  const k = Math.max(agg.ncat ?? 0, 1);
  for (let i = 0; i < data.length; i += k) {
    let v = 0;
    for (let c = 0; c < k; c++) v += data[i + c];
    if (dtype === 0 ? v > 0 : !Number.isNaN(v)) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
  }
  dv.setFloat64(64, lo === Infinity ? NaN : lo, true);
  dv.setFloat64(72, hi === -Infinity ? NaN : hi, true);
  dv.setBigUint64(80, BigInt(raw.byteLength), true);
  dv.setBigUint64(88, BigInt(raw.byteLength), true);
  new Uint8Array(buf, 96).set(raw);
  return buf;
}

/**
 * An aggregate source answering from points held here (CPU), as a server would: requests in
 * Web Mercator metres, selections combined by mode on the server side.
 */
export function fakeSource({ x, y, categories = null, ncat = 0, delay = 0 }) {
  const log = { requests: [], selects: [] };
  let current = null;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const source = {
    log,
    async request(req) {
      log.requests.push(req);
      if (delay) await sleep(typeof delay === 'function' ? delay(req) : delay);
      if (req.tile != null) {
        const g = ds.tileGrid(...req.tile, req.tile_size, req.tile_margin);
        req = { ...req, x_range: g.xRange, y_range: g.yRange, width: g.width, height: g.height };
      }
      let rows = null;
      if (req.selection != null && current != null) {
        const mask = req.selection === 'selected' ? current : current.clone().invert();
        rows = mask.toIndices();
      }
      const take = (col) => (rows == null || col == null ? col : Float64Array.from(rows, (i) => col[i]));
      const takeCats = (col) => (rows == null || col == null ? col : Int32Array.from(rows, (i) => col[i]));
      const cvs = new ds.Canvas({ width: req.width, height: req.height, xRange: req.x_range, yRange: req.y_range, backend: 'cpu' });
      const agg = await cvs.points(take(x), take(y), { agg: req.agg, categories: takeCats(categories), ncat, coordinates: 'mercator' });
      return encodeWire(agg, req.id);
    },
    async normalization(req) {
      log.normalizations = [...(log.normalizations ?? []), req];
      return ds.tileNormalization(x, y, null, 'count', req.level);
    },
    async select(req) {
      log.selects.push(req);
      const { selectRows, combineSelections } = layerModule;
      if (req.geometry == null) {
        current = req.mode === 'invert' ? (current ? current.clone().invert() : ds.Selection.full(x.length)) : null;
      } else {
        current = combineSelections(current, selectRows(x, y, req.geometry), req.mode);
      }
      return current == null ? { count: 0 } : { count: current.count(), selection: current.encode() };
    },
  };
  return source;
}

export { MapView, Deck };
