// Unit tests of extension/points_alpha.ts, run by test_points.py with Node's own test runner
// (Node strips the TypeScript types).
import assert from "node:assert/strict"
import {test} from "node:test"
import {
  ALPHA_FLOOR, OVERLAP_OPACITY, density_alpha, overlap, quantise_alpha,
} from "../../extension/points_alpha.ts"

test("markers that do not overlap keep the glyph's alpha", () => {
  assert.equal(density_alpha(0), 1)
  assert.equal(density_alpha(1), 1)
  assert.equal(density_alpha(NaN), 1)
})

test("cells of k markers reach the target opacity as k - 1 markers drawn over each other", () => {
  for (const k of [2, 3, 5, 10]) {
    const a = density_alpha(k)
    assert.ok(Math.abs(1 - (1 - a)**(k - 1) - OVERLAP_OPACITY) < 1e-12, `${k}: ${a}`)
  }
  // A few pairs sharing a cell barely fade the markers.
  assert.ok(density_alpha(2) >= 0.9)
})

test("heavy overlap approaches the floor", () => {
  assert.equal(density_alpha(1e6), ALPHA_FLOOR)
  assert.equal(density_alpha(1e3, 0.05), 0.05)
  assert.ok(density_alpha(13) - ALPHA_FLOOR < 0.05)
})

test("the alpha falls monotonically with the overlap", () => {
  let last = Infinity
  for (let k = 0; k <= 200; k += 0.5) {
    const a = density_alpha(k)
    assert.ok(a <= last, `${k}: ${a} > ${last}`)
    assert.ok(a >= ALPHA_FLOOR && a <= 1)
    const q = quantise_alpha(a)
    assert.ok(q >= ALPHA_FLOOR && q <= 1)
    last = a
  }
})

test("quantised alphas are steps apart and keep 1 and the floor", () => {
  assert.equal(quantise_alpha(1), 1)
  assert.equal(quantise_alpha(ALPHA_FLOOR), ALPHA_FLOOR)
  assert.equal(quantise_alpha(0.01), ALPHA_FLOOR)
  assert.equal(quantise_alpha(0.5), quantise_alpha(0.51))
  let last = 1
  for (let a = 1; a >= ALPHA_FLOOR; a -= 0.001) {
    const q = quantise_alpha(a)
    assert.ok(q <= last + 1e-12)
    last = q
  }
})

const grid = {width: 100, height: 100, marker: 10, xr: [0, 1], yr: [0, 1]}

test("overlap is a high percentile of the counts of the non-empty cells, of the rows in view", () => {
  // 99 cells with one row each and one with 50: the 99th percentile is 1, the maximum 50.
  const x = [], y = []
  for (let i = 0; i < 99; i++) {
    x.push((i % 10 + 0.5)/10)
    y.push((Math.floor(i/10) + 0.5)/10)
  }
  for (let i = 0; i < 50; i++) {
    x.push(0.95)
    y.push(0.95)
  }
  // Out of the view: not counted.
  x.push(2, NaN)
  y.push(0.5, 0.5)
  const rows = Int32Array.from(x.keys())
  assert.deepEqual(overlap(x, y, rows, grid), {k: 1, in_view: 149})
  assert.equal(overlap(x, y, rows, grid, null, 1).k, 50)
  // Only the rows at the positions of a subset.
  assert.deepEqual(overlap(x, y, rows, grid, [99, 100, 101, 0]), {k: 3, in_view: 4})
  // A position past the rows (a never drawn sentinel row) is skipped.
  assert.deepEqual(overlap(x, y, rows, grid, [rows.length]), {k: 0, in_view: 0})
})

test("overlap grows as the markers get larger and as the view zooms out", () => {
  const n = 2000
  const x = new Float64Array(n), y = new Float64Array(n)
  let seed = 1
  const rand = () => (seed = (seed*16807) % 2147483647)/2147483647
  for (let i = 0; i < n; i++) {
    x[i] = rand()
    y[i] = rand()
  }
  const rows = Int32Array.from(x.keys())
  const at = (marker, xr, yr) => overlap(x, y, rows, {width: 400, height: 400, marker, xr, yr}).k
  assert.ok(at(20, [0, 1], [0, 1]) > at(4, [0, 1], [0, 1]))
  assert.ok(at(8, [0, 1], [0, 1]) > at(8, [0.25, 0.75], [0.25, 0.75]))
  // Reversed ranges bin the same.
  assert.equal(at(8, [1, 0], [0, 1]), at(8, [0, 1], [0, 1]))
})

test("log axes bin in log space", () => {
  const x = [1, 10, 100, 1000], y = [1, 1, 1, 1]
  const rows = Int32Array.from(x.keys())
  const g = {width: 30, height: 10, marker: 10, xr: [1, 1000], yr: [0, 2]}
  assert.equal(overlap(x, y, rows, g, null, 1).k, 3)
  assert.equal(overlap(x, y, rows, {...g, log_x: true}, null, 1).k, 2)
  assert.equal(overlap(x, y, rows, {...g, width: 40, log_x: true}, null, 1).k, 1)
})
