import assert from "node:assert/strict"
import {test} from "node:test"

import {Aggregate} from "../../../../js/datashader-js/src/datashader.js"
import {simplify_polygon, tap_bin} from "../../extension/selection_geometry.ts"

const identity = (v) => v

test("tap bounds include the upper edge and require a cell in the displayed aggregate", () => {
  const agg = new Aggregate({xRange: [-1, 3], yRange: [-2, 1], width: 2, height: 3})
  assert.deepEqual(tap_bin(agg, -1, -2), {x0: -1, x1: 1, y0: -2, y1: -1})
  assert.deepEqual(tap_bin(agg, 3, 1), {x0: 1, x1: 3, y0: 0, y1: 1})
  assert.equal(tap_bin(agg, 4, 1), null)
  assert.equal(tap_bin(null, 0, 0), null)
  agg.xRange = [3, -1]
  assert.equal(tap_bin(agg, 0, 0), null)
})

test("simplification measures distance in CSS pixels but keeps original coordinates", () => {
  const poly = {type: "poly", x: Float64Array.of(0, 5, 10, 10, 0, 0), y: [0, 0.9, 0, 10, 10, 0]}
  assert.deepEqual(simplify_polygon(poly, identity, identity), {type: "poly", x: [0, 10, 10, 0], y: [0, 0, 10, 10]})
  assert.deepEqual(simplify_polygon(poly, identity, (y) => 50 - 2*y).y, [0, 0.9, 0, 10, 10])
})

test("a collapsed lasso has no polygon", () => {
  for (const x of [[], [0, 1], [1, 1, 1], [0, 1, 2, 0]]) {
    assert.equal(simplify_polygon({type: "poly", x, y: x}, identity, identity), null)
  }
})

test("a long zigzag has a bounded wire size", () => {
  const x = Array.from({length: 5000}, (_, i) => i)
  const poly = simplify_polygon({type: "poly", x, y: x.map((i) => i%2*20)}, identity, identity)
  assert.ok(poly.x.length >= 3 && poly.x.length <= 1024)
  assert.equal(poly.x.length, poly.y.length)
})
