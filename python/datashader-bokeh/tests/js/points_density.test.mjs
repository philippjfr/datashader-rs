// Unit tests of extension/points_density.ts, run by test_points.py with Node's own test runner
// (Node strips the TypeScript types).
import assert from "node:assert/strict"
import {test} from "node:test"
import {
  ALPHA_FLOOR, COLOR_LEVELS, OVERLAP_OPACITY, bin_rows, colormap_lut, density_alpha, density_levels, overlap,
  quantise_alpha,
} from "../../extension/points_density.ts"
import {CMAPS, normalize} from "../../../../js/datashader-js/src/datashader.js"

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

// A view of 10x10 cells one marker wide, 20x20 of the binning grid: rows at cell centres.
const at_cell = (i, k) => [(i + 0.25)/20, (k + 0.25)/20]

test("the binning grid is cells half a marker wide, and every row has its cell", () => {
  const pts = [at_cell(0, 0), at_cell(19, 19), at_cell(5, 7), [1.5, 0.5], [NaN, 0.5]]
  const x = pts.map((p) => p[0]), y = pts.map((p) => p[1])
  const b = bin_rows(x, y, Int32Array.from(x.keys()), grid)
  assert.equal(b.nx, 20)
  assert.equal(b.ny, 20)
  assert.equal(b.in_view, 3)
  // A row out of view gets the nearest cell but is not counted; a NaN has none.
  assert.deepEqual(Array.from(b.cell), [0, 399, 7*20 + 5, 10*20 + 19, -1])
  assert.equal(b.cells[10*20 + 19], 0)
})

const eq_hist = (agg) => normalize(agg, "eq_hist")
const linear = (agg) => normalize(agg, "linear")
// One image pixel per CSS pixel: 100x100.
const pgrid = {...grid, pixels: [100, 100]}
const binned = (pts, g = pgrid) =>
  bin_rows(pts.map((p) => p[0]), pts.map((p) => p[1]), Int32Array.from(pts.keys()), g)
const top = COLOR_LEVELS - 1

test("the rows are counted per pixel of the image", () => {
  const b = binned([[0.005, 0.005], [0.995, 0.995], [2, 0.5]])
  assert.equal(b.px, 100)
  assert.deepEqual(Array.from(b.pixel), [0, 99*100 + 99, -1])
  assert.equal(bin_rows([0.5], [0.5], [0], grid).pixel, null)
})

test("an isolated marker takes the colour of a single-count pixel and a stack that of its pixel", () => {
  const pts = [at_cell(2, 2), at_cell(15, 15)]
  for (let i = 0; i < 30; i++) pts.push(at_cell(10, 10))
  // Rows close together but in pixels of their own are single counts, as in the image.
  pts.push([0.6, 0.3], [0.61, 0.3], [0.6, 0.31])
  // Three on one pixel.
  for (let i = 0; i < 3; i++) pts.push(at_cell(5, 15))
  for (const norm of [eq_hist, linear]) {
    const levels = density_levels(binned(pts), norm)
    assert.equal(levels[0], 0)
    assert.equal(levels[1], 0)
    assert.equal(levels[2], top)
    assert.deepEqual(Array.from(levels.subarray(32, 35)), [0, 0, 0])
    const three = levels[35]
    assert.ok(three > 0 && three < top, `${three}`)
  }
})

test("the levels follow the image's normalisation", () => {
  // Pixels of 1, 2 and 100 rows, far apart: eq_hist spaces them evenly, linear by count.
  const pts = [at_cell(2, 2)]
  for (let i = 0; i < 2; i++) pts.push(at_cell(10, 2))
  for (let i = 0; i < 100; i++) pts.push(at_cell(17, 17))
  const b = binned(pts)
  const near = (got, want) => got.every((g, i) => Math.abs(g - want[i]) <= 1) || assert.fail(`${got} != ${want}`)
  near([0, 1, 3].map((j) => density_levels(b, eq_hist)[j]), [0, top/2, top])
  near([0, 1, 3].map((j) => density_levels(b, linear)[j]), [0, top/99, top])
  // One level only: the first, the colour of sparse rows (shade would take the last).
  assert.deepEqual(Array.from(density_levels(binned([[0.1, 0.1], [0.9, 0.9]]), eq_hist)), [0, 0])
})

test("a marker takes the mean pixel count of the rows around it, between the image's counts", () => {
  // Pixels of 1 and 3 rows next to each other: 10 / 4 = 2.5 rows per row, between the levels of
  // 1 and 3. A pixel of 3 rows elsewhere has the top level.
  const pts = [[0.505, 0.505], [0.515, 0.505], [0.515, 0.505], [0.515, 0.505], [0.1, 0.1]]
  for (let i = 0; i < 3; i++) pts.push([0.9, 0.9])
  const levels = density_levels(binned(pts), linear)
  assert.equal(levels[4], 0)
  assert.equal(levels[5], top)
  assert.ok(Math.abs(levels[0] - 0.75*top) <= 1, `${levels[0]}`)
  assert.equal(levels[1], levels[0])
})

test("rows out of view take the level around the nearest cell in view", () => {
  const pts = []
  for (let i = 0; i < 20; i++) pts.push(at_cell(19, 10))
  pts.push(at_cell(2, 2), [1.01, (10 + 0.25)/20], [-0.5, -0.5])
  const levels = density_levels(binned(pts), eq_hist)
  assert.equal(levels[0], top)
  assert.equal(levels[20], 0)
  assert.equal(levels[21], levels[0])
  assert.equal(levels[22], 0)
})

test("without the image's pixels there are no levels", () => {
  const levels = density_levels(bin_rows([0.5, 0.5], [0.5, 0.5], [0, 1], grid), eq_hist)
  assert.deepEqual(Array.from(levels), [0, 0])
})

test("the colour table interpolates the colormap as shade does", () => {
  const lut = colormap_lut([[0, 0, 0], [255, 128, 2]], 3)
  assert.deepEqual(Array.from(lut), [0x000000ff, 0x804001ff, 0xff8002ff])
  const viridis = colormap_lut(CMAPS.viridis)
  const rgb = (c) => [c >>> 24, (c >>> 16) & 0xff, (c >>> 8) & 0xff]
  assert.deepEqual(rgb(viridis[0]), CMAPS.viridis[0])
  assert.deepEqual(rgb(viridis[COLOR_LEVELS - 1]), CMAPS.viridis.at(-1))
})
