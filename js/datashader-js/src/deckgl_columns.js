// Columns of a deck.gl layer's data, shared by DatashaderLayer and ZonalLayer.

import { Points } from './datashader.js';

const NARROW_INT_ARRAYS = [Int8Array, Uint8Array, Uint8ClampedArray, Int16Array, Uint16Array, Int32Array];

// A column of `data`: a plain object of columns, or deck.gl's binary form `{length, attributes:
// {name: {value}}}` (what panel-deckgl sends), with columns as typed arrays, arrays or `{value}`.
export function column(data, name) {
  if (data == null || name == null) return null;
  const src = data.attributes ?? data;
  const col = src[name];
  if (col == null) return null;
  if (ArrayBuffer.isView(col) || Array.isArray(col)) return col;
  return col.value ?? null;
}

// x and y from an interleaved `getPosition` attribute of `size` values per row.
export function positions(data) {
  const attr = data?.attributes?.getPosition ?? data?.getPosition;
  const value = attr?.value ?? (ArrayBuffer.isView(attr) ? attr : null);
  if (value == null) return null;
  const size = attr.size ?? 2;
  const stride = attr.stride ? attr.stride / value.BYTES_PER_ELEMENT : size;
  const offset = attr.offset ? attr.offset / value.BYTES_PER_ELEMENT : 0;
  const n = data.length ?? Math.floor((value.length - offset) / stride);
  const x = new Float64Array(n), y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    x[i] = value[offset + i * stride];
    y[i] = value[offset + i * stride + 1];
  }
  return { x, y };
}

// Integer category codes and their names: narrow integer arrays as they are, labels through
// `names` (sorted labels without them), other numbers converted losslessly to int32; unknown
// or out-of-range values get -1 before deriving ncat.
export function categoryCodes(col, names) {
  if (col.length > 0 && typeof col[0] === 'string') {
    const labels = names ?? [...new Set(Array.from(col))].sort();
    const index = new Map(labels.map((name, i) => [name, i]));
    return { codes: Int32Array.from(col, (v) => index.get(v) ?? -1), ncat: Math.max(labels.length, 1), names: labels };
  }
  let codes;
  if (NARROW_INT_ARRAYS.some((T) => col instanceof T)) {
    codes = col;
  } else {
    codes = new Int32Array(col.length);
    Points._writeCategoryCodes(col, codes);
  }
  let ncat = names?.length;
  if (ncat == null) {
    let hi = -1;
    for (let i = 0; i < codes.length; i++) hi = Math.max(hi, codes[i]);
    ncat = hi + 1;
  }
  return { codes, ncat: Math.max(ncat, 1), names };
}
