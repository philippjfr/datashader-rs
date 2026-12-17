import assert from "node:assert/strict"
import {test} from "node:test"

import {simplify_polygon} from "../../extension/selection_geometry.ts"

const identity = (v) => v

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
