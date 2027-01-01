import assert from "node:assert/strict"
import {test} from "node:test"

import {wasmModule} from "../../../../js/datashader-js/src/datashader.js"
import {LocalIndex} from "../../extension/row_queries.ts"

test("LocalIndex shares a failed backend instantiation and retries on the next query", async (t) => {
  const idx = new LocalIndex(() => [[0, 5], [0, 5]])
  t.mock.method(console, "warn", () => {})
  const original = WebAssembly.instantiate
  let calls = 0
  t.mock.method(WebAssembly, "instantiate", async (...args) => {
    if (++calls === 1) throw new Error("transient failure")
    return original.apply(WebAssembly, args)
  })
  const [mod] = await Promise.all([
    wasmModule(),
    assert.rejects(idx.nearest(5, 5, 1, 2), /datashader-wasm/),
  ])
  assert.equal(mod, null)
  assert.equal(calls, 1)
  assert.deepEqual(await idx.nearest(5, 5, 1, 2), [1])
  assert.equal(calls, 2)
  assert.ok(await wasmModule())
  assert.equal(calls, 2)
  idx.invalidate()
})

test("concurrent queries awaiting an invalidated cold build rebuild with new coordinates", async () => {
  let coords = [new Float64Array([0, 5, 10]), new Float64Array([0, 5, 10])]
  const idx = new LocalIndex(() => coords)

  // Start two queries before the first async wasm load finishes, then invalidate and replace
  // coordinates so the expected results change.
  const q1 = idx.nearest(100, 100, 1, 2)
  const q2 = idx.select({type: "rect", x0: 95, x1: 105, y0: 95, y1: 105})
  idx.invalidate()
  coords = [new Float64Array([99, 100, 200]), new Float64Array([99, 100, 200])]

  const [nearest, sel] = await Promise.all([q1, q2])
  assert.deepEqual(nearest, [1])
  assert.equal(sel.count(), 2)
  idx.invalidate()
})

test("invalidation right after starting warm queries does not use freed wasm Points", async () => {
  let coords = [new Float64Array([0, 5, 10]), new Float64Array([0, 5, 10])]
  const idx = new LocalIndex(() => coords)

  // Warm the cached index first.
  assert.deepEqual(await idx.nearest(5, 5, 1, 2), [1])

  // Start concurrent queries on the warm index and immediately invalidate with different coords.
  const q1 = idx.nearest(5, 5, 1, 2)
  const q2 = idx.select({type: "rect", x0: 0, x1: 10, y0: 0, y1: 10})
  idx.invalidate()
  coords = [new Float64Array([100, 200, 300]), new Float64Array([100, 200, 300])]

  const [nearest, sel] = await Promise.all([q1, q2])
  assert.deepEqual(nearest, [1])
  assert.equal(sel.count(), 3)

  // Subsequent queries see the replacement coordinates.
  assert.deepEqual(await idx.nearest(5, 5, 1, 2), [])
  assert.deepEqual(await idx.nearest(200, 200, 1, 2), [1])
  idx.invalidate()
})

test("invalidation after build finishes but before waiter continuations run retries with new coordinates", async () => {
  let coords = [new Float64Array([0, 5, 10]), new Float64Array([0, 5, 10])]
  const idx = new LocalIndex(() => coords)

  // Both queries share one build. On the next microtask, after start_build() resolves with the
  // old points and frees nothing yet, invalidate() frees those points before either waiter's
  // continuation runs.
  const q1 = idx.nearest(60, 60, 1, 2)
  const q2 = idx.select({type: "rect", x0: 45, x1: 65, y0: 45, y1: 65})
  Promise.resolve().then(() => {
    idx.invalidate()
    coords = [new Float64Array([50, 60, 70]), new Float64Array([50, 60, 70])]
  })

  const [nearest, sel] = await Promise.all([q1, q2])
  assert.deepEqual(nearest, [1])
  assert.equal(sel.count(), 2)
  idx.invalidate()
})
