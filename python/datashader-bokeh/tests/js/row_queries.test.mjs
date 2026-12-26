import assert from "node:assert/strict"
import {test} from "node:test"

import {LocalIndex} from "../../extension/row_queries.ts"

test("concurrent queries awaiting an invalidated build do not double-free wasm Points", async () => {
  let coords = [new Float64Array([0, 5, 10]), new Float64Array([0, 5, 10])]
  const idx = new LocalIndex(() => coords)

  // Start two queries before the first async wasm load finishes, then invalidate while building.
  const q1 = idx.nearest(5, 5, 1, 2)
  const q2 = idx.select({type: "rect", x0: 0, x1: 10, y0: 0, y1: 10})
  idx.invalidate()
  coords = [new Float64Array([1, 5, 9]), new Float64Array([1, 5, 9])]

  const [nearest, sel] = await Promise.all([q1, q2])
  assert.deepEqual(nearest, [1])
  assert.equal(sel.count(), 3)
  idx.invalidate()
})
