// Cluster labels: anchors from a count_cat aggregate and greedy placement of label boxes, by
// datashader-core's cluster_labels through the datashader-wasm module. Needs datashader-js/wasm
// or datashader-js/wasm-inline imported; the aggregate itself may come from any backend.

import { wasmModule } from './datashader.js';

/** Values per anchor, previous anchor, box and placed label in datashader-wasm's arrays. */
const ANCHOR_STRIDE = 7;
const BOX_STRIDE = 5;
const PLACED_STRIDE = 4;

/**
 * @typedef {object} LabelOptions
 * @property {number} [smooth=1] Box blur radius in grid cells, applied twice per axis.
 * @property {number} [threshold=0.15] Share of a category's density peak a cell needs to be
 *   part of one of its components.
 * @property {number} [minShare=0.1] Share of a category's visible rows a component needs to
 *   get a label.
 * @property {number} [minCount=10] Rows a component needs to get a label.
 * @property {number} [minPurity=0.2] Share of all rows in a component's cells that must be of
 *   its category.
 * @property {number} [fineCoverage=0.2] Share of the grid a coarse group must cover before its
 *   fine categories are labelled instead (with `fine`).
 */

/** @type {Required<LabelOptions>} */
export const LABEL_DEFAULTS = Object.freeze({ smooth: 1, threshold: 0.15, minShare: 0.1, minCount: 10, minPurity: 0.2, fineCoverage: 0.2 });

/**
 * @typedef {object} LabelAnchor
 * @property {number} level 0 for a category of the aggregate, 1 for one of `fine`.
 * @property {number} category
 * @property {number} x Data coordinates of the anchor: the density peak of the component.
 * @property {number} y
 * @property {number} count Rows in the component.
 * @property {number} cells Grid cells the component covers.
 * @property {number} previous Index into `previous` of the anchor whose position was kept, or -1.
 */

async function module() {
  const mod = await wasmModule();
  if (!mod) throw new Error('cluster labels need the datashader-wasm module: import datashader-js/wasm or datashader-js/wasm-inline');
  return mod;
}

/**
 * Where to put the labels of a `count_cat` aggregate's categories: one anchor at the density
 * peak of each dense region that holds enough of its category's rows, most rows first. The
 * aggregate is best coarse (a few screen pixels per cell). With `fine` (a count_cat aggregate
 * of a finer category column over the same ranges and size) and `parents` (the coarse category
 * of each fine one, from {@link labelParents}), a coarse group covering `fineCoverage` of the
 * view is labelled by its fine categories. `previous` (the last frame's anchors) keeps labels
 * where they were while that is still on their cluster.
 * @param {import('./datashader.js').Aggregate} agg
 * @param {LabelOptions & {fine?: import('./datashader.js').Aggregate | null, parents?: Int32Array | null,
 *   previous?: ArrayLike<{level: number, category: number, x: number, y: number}>}} [options]
 * @returns {Promise<LabelAnchor[]>}
 */
export async function labelAnchors(agg, { fine = null, parents = null, previous = [], ...options } = {}) {
  if (agg.agg !== 'count_cat') throw new Error(`labels need a count_cat aggregate, not '${agg.agg}'`);
  if (fine && (fine.agg !== 'count_cat' || fine.width !== agg.width || fine.height !== agg.height)) {
    throw new Error('the fine aggregate must be a count_cat aggregate of the same size');
  }
  if ((fine === null) !== (parents === null)) throw new Error('fine and parents go together');
  const o = { ...LABEL_DEFAULTS, ...options };
  const mod = await module();
  const counts = await agg.read();
  const fineCounts = fine ? await fine.read() : undefined;
  const { width: w, height: h } = agg;
  const [x0, x1] = agg.xRange;
  const [y0, y1] = agg.yRange;
  const sx = w / (x1 - x0);
  const sy = h / (y1 - y0);
  const prev = new Float64Array(previous.length * 4);
  for (let i = 0; i < previous.length; i++) {
    const p = previous[i];
    prev.set([p.level, p.category, (p.x - x0) * sx, (p.y - y0) * sy], i * 4);
  }
  const out = mod.labelAnchors(
    counts,
    w,
    h,
    agg.ncat,
    fineCounts,
    fine ? fine.ncat : undefined,
    parents ?? undefined,
    o.smooth,
    o.threshold,
    o.minShare,
    o.minCount,
    o.minPurity,
    o.fineCoverage,
    prev,
  );
  /** @type {LabelAnchor[]} */
  const anchors = [];
  for (let i = 0; i < out.length; i += ANCHOR_STRIDE) {
    const kept = out[i + 6];
    anchors.push({
      level: out[i],
      category: out[i + 1],
      // A kept anchor returns exactly where it was, not through a round trip of the scaling.
      x: kept >= 0 ? previous[kept].x : x0 + out[i + 2] / sx,
      y: kept >= 0 ? previous[kept].y : y0 + out[i + 3] / sy,
      count: out[i + 4],
      cells: out[i + 5],
      previous: kept,
    });
  }
  return anchors;
}

/**
 * The coarse category of each fine category (the coarse code most of its rows have, -1 for a
 * fine category without rows), for {@link labelAnchors}' `parents`.
 * @param {ArrayLike<number>} coarse Coarse codes per row.
 * @param {ArrayLike<number>} fine Fine codes per row.
 * @param {number} ncoarse
 * @param {number} nfine
 * @returns {Promise<Int32Array>}
 */
export async function labelParents(coarse, fine, ncoarse, nfine) {
  const mod = await module();
  const i32 = (/** @type {ArrayLike<number>} */ a) => {
    if (a instanceof Int32Array) return a;
    if (
      a instanceof Int8Array ||
      a instanceof Uint8Array ||
      a instanceof Uint8ClampedArray ||
      a instanceof Int16Array ||
      a instanceof Uint16Array
    ) {
      return Int32Array.from(a);
    }
    const out = new Int32Array(a.length);
    for (let i = 0; i < a.length; i++) {
      const v = a[i];
      if (typeof v === 'number') {
        const c = v | 0;
        out[i] = c === v ? c : -1;
      } else if (typeof v === 'bigint') {
        out[i] = v >= -0x80000000n && v <= 0x7fffffffn ? Number(v) : -1;
      } else {
        out[i] = -1;
      }
    }
    return out;
  };
  return mod.labelParents(i32(coarse), i32(fine), ncoarse, nfine);
}

/**
 * @typedef {object} LabelBox
 * @property {number} x Anchor in screen pixels (y down).
 * @property {number} y
 * @property {number} width Text box size in pixels.
 * @property {number} height
 * @property {number | null} [previousOffset] The offset this label had in the last frame.
 */

/**
 * @typedef {object} PlacedLabel
 * @property {number} index Index into the boxes.
 * @property {number} offset 0 centred on the anchor, 1 to 8 above, below, right, left, above
 *   right, above left, below right, below left.
 * @property {number} x Centre of the box.
 * @property {number} y
 */

/**
 * Greedy, overlap-free placement of label boxes given in priority order: each tries its
 * previous offset, the anchor, then eight offsets around it, and is dropped when none fits in
 * the view without overlapping a label placed before it.
 * @param {LabelBox[]} boxes
 * @param {{width: number, height: number, gap?: number, maxLabels?: number, offsets?: boolean}} options
 * @returns {Promise<PlacedLabel[]>}
 */
export async function placeLabels(boxes, { width, height, gap = 3, maxLabels = 200, offsets = true }) {
  const mod = await module();
  const flat = new Float64Array(boxes.length * BOX_STRIDE);
  boxes.forEach((b, i) => flat.set([b.x, b.y, b.width, b.height, b.previousOffset ?? -1], i * BOX_STRIDE));
  const out = mod.placeLabels(flat, width, height, gap, maxLabels, offsets);
  /** @type {PlacedLabel[]} */
  const placed = [];
  for (let i = 0; i < out.length; i += PLACED_STRIDE) {
    placed.push({ index: out[i], offset: out[i + 1], x: out[i + 2], y: out[i + 3] });
  }
  return placed;
}
