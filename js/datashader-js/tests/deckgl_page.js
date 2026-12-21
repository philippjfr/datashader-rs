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
export function createDeck({ viewState, layers, width = 800, height = 600, controller = true, ortho = false, getTooltip = null }) {
  const parent = document.getElementById('map');
  parent.style.width = `${width}px`;
  parent.style.height = `${height}px`;
  return new Promise((resolve, reject) => {
    const dk = new Deck({
      parent,
      width,
      height,
      views: ortho ? new OrthographicView({ id: 'ortho', controller }) : new MapView({ id: 'map', controller, repeat: false }),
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
export async function settle(dk, { n = 1, id = 'ds', timeout = 30000 } = {}) {
  const t0 = performance.now();
  let stable = 0;
  let last = -1;
  while (performance.now() - t0 < timeout) {
    await frame();
    const layer = layerOf(dk, id);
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
  throw new Error(`no frame within ${timeout} ms: ${JSON.stringify(layerOf(dk, id)?.getStats())}`);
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
export function readFrameImage(dk, index = -1, id = 'ds') {
  const layer = layerOf(dk, id);
  const layers = layer.state.frame.layers.filter((l) => l.image != null);
  const texture = layers.at(index).image;
  const data = dk.device.readPixelsToArrayWebGL(texture);
  return { width: texture.width, height: texture.height, data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.byteLength) };
}

/** The view the layer's frame covers and its shape. */
export function frameInfo(dk, id = 'ds') {
  const f = layerOf(dk, id).state.frame;
  return { xRange: f.xRange, yRange: f.yRange, width: f.width, height: f.height, backend: f.backend, layers: f.layers.map((l) => (l.image ? { alpha: l.alpha, width: l.image.width, height: l.image.height } : { color: l.color })) };
}

/** Compare two RGBA arrays: the share of pixels whose channels differ by more than `tol`. */
export function mismatch(a, b, tol = 2) {
  if (a.length !== b.length) return { share: 1, max: 255, note: `lengths ${a.length} and ${b.length}` };
  let bad = 0, max = 0;
  for (let i = 0; i < a.length; i += 4) {
    let d = 0;
    for (let c = 0; c < 4; c++) d = Math.max(d, Math.abs(a[i + c] - b[i + c]));
    max = Math.max(max, d);
    if (d > tol) bad++;
  }
  return { share: bad / (a.length / 4), max };
}

// The aggregate wire format, uncompressed (codec 0, no filters): what a server sends.
const REDUCTION = { count: 0, sum: 1, min: 2, max: 3, mean: 4, count_cat: 5 };
export function encodeWire(agg, id) {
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
export function fakeSource({ x, y, values = null, categories = null, ncat = 0, delay = 0, order = null }) {
  const log = { requests: [], selects: [] };
  let current = null;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const source = {
    log,
    async request(req) {
      log.requests.push(req);
      if (delay) await sleep(typeof delay === 'function' ? delay(req) : delay);
      let rows = null;
      if (req.selection != null && current != null) {
        const mask = req.selection === 'selected' ? current : current.clone().invert();
        rows = mask.toIndices();
      }
      const take = (col) => (rows == null || col == null ? col : Float64Array.from(rows, (i) => col[i]));
      const takeCats = (col) => (rows == null || col == null ? col : Int32Array.from(rows, (i) => col[i]));
      const cvs = new ds.Canvas({ width: req.width, height: req.height, xRange: req.x_range, yRange: req.y_range, backend: 'cpu' });
      const agg = await cvs.points(take(x), take(y), { agg: req.agg, values: take(values), categories: takeCats(categories), ncat });
      return encodeWire(agg, req.id);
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
    get current() {
      return current;
    },
  };
  return source;
}

export { MapView, OrthographicView, Deck };
