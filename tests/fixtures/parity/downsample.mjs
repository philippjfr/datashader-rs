// Shared 1D downsampling series generators and golden outputs (from HoloViews' numpy `_lttb`
// and `tsdownsample`) for both datashader-wasm and datashader-js Node tests.

export function baseSeries() {
  const n = 500;
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  let acc = 0;
  for (let i = 0; i < n; i++) {
    acc += 0.5 + ((i * 7919) % 100) * 0.01;
    x[i] = acc;
    y[i] = Math.sin(i * 0.037) + 0.5 * Math.cos(i * 0.213) + ((i * 37) % 97) * 0.01;
  }
  return { x, y };
}

export function skewedSeries() {
  const n = 300;
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    x[i] = i < 200 ? i * 0.05 : 10.0 + (i - 199) * 1.9;
    y[i] = Math.sin(i * 0.13) + 0.4 * Math.cos(i * 0.47);
  }
  return { x, y };
}

export const GOLDEN = [
  ['lttb', 20, [0, 26, 42, 60, 105, 115, 139, 178, 194, 233, 252, 278, 312, 351, 385, 396, 416, 459, 485, 499]],
  ['minmax', 20, [16, 31, 55, 97, 134, 149, 160, 199, 207, 247, 262, 278, 312, 348, 385, 396, 414, 430, 459, 498]],
  ['m4', 24, [0, 31, 74, 82, 83, 89, 134, 166, 167, 168, 207, 249, 250, 262, 312, 332, 333, 336, 385, 416, 417, 419, 459, 499]],
  ['minmax-lttb', 20, [0, 16, 31, 55, 105, 115, 139, 178, 207, 223, 262, 278, 325, 336, 359, 411, 430, 459, 469, 499]],
];

export const SKEWED_GOLDEN = [
  ['lttb', 16, [0, 13, 34, 54, 85, 106, 127, 148, 160, 181, 201, 233, 254, 274, 294, 299]],
  ['minmax', 16, [13, 181, 213, 220, 227, 233, 234, 242, 247, 254, 260, 272, 275, 281, 286, 295]],
  ['m4', 20, [0, 13, 181, 214, 215, 215, 233, 235, 236, 236, 254, 256, 257, 257, 275, 277, 278, 278, 295, 299]],
  ['minmax-lttb', 16, [0, 181, 201, 214, 220, 227, 233, 240, 252, 255, 262, 275, 281, 288, 294, 299]],
];

// tsdownsample 0.1.5.1 MinMaxLTTB (minmaxRatio 4) on epoch-scale x and offset y, where an
// expanded triangle area cancels and picks other rows.
export const OFFSET_GOLDEN = [
  [13, (i) => 1e5 + Math.sin(i), 4, [0, 5, 8, 12]],
  [
    400,
    (i) => 1e5 + Math.sin(0.37 * i) + 0.5 * Math.sin(0.051 * i),
    20,
    [0, 4, 38, 47, 72, 98, 123, 131, 157, 183, 208, 233, 242, 267, 293, 318, 329, 369, 378, 399],
  ],
];
