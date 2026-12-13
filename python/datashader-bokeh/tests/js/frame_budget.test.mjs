// Unit tests of extension/frame_budget.ts, run by test_frame_budget.py with Node's own test
// runner (Node strips the TypeScript types).
import assert from "node:assert/strict"
import {test} from "node:test"

import {
  FrameBudget, GROW_BAND, Hysteresis, LinkRate, MIN_CAP_PIXELS, MIN_RATE_BYTES, RATE_SAMPLES, RATIO_SAMPLES,
  SHRINK_BAND, WireRatio, min_cap, transfer_cap,
} from "../../extension/frame_budget.ts"

const MB = 2**20
// 20 Mbit/s in bytes per ms.
const SLOW = 20e6/8/1000

test("a frame is timed from the server's answer, not from the request", () => {
  const link = new LinkRate()
  // Sent at 0, answered after 400 ms of aggregation, 1 MB arrived 400 ms later.
  assert.equal(link.sample(MB, 0, 400, 800), 400)
  assert.equal(link.rate, MB/400)
})

test("a frame queued behind another starts when that one arrived", () => {
  const link = new LinkRate()
  link.sample(2*MB, 0, 10, 1000)
  // Sent at 100 and answered 10 ms later, but the link was busy with the first until 1000.
  assert.equal(link.sample(MB, 100, 10, 1500), 500)
  // Rows (a ViewportHybrid box) are only noted, and the next frame queues behind them too.
  link.note(1800)
  assert.equal(link.sample(MB, 1600, 10, 2000), 200)
})

test("small messages do not measure the link", () => {
  const link = new LinkRate()
  link.sample(MIN_RATE_BYTES - 1, 0, 0, 1)
  assert.equal(link.rate, null)
  link.sample(MIN_RATE_BYTES, 20, 0, 30)
  assert.equal(link.rate, MIN_RATE_BYTES/10)
})

test("the rate is the fastest of the latest samples", () => {
  const link = new LinkRate()
  // Every error makes a transfer longer, so one slow sample (a busy main thread) is ignored...
  link.sample(MB, 0, 0, 100)
  link.sample(MB, 1000, 0, 1500)
  assert.equal(link.rate, MB/100)
  // ...until RATE_SAMPLES slower ones have replaced it: the link did get slower.
  for (let i = 0; i < RATE_SAMPLES; i++) {
    const t = 2000 + 1000*i
    link.sample(MB, t, 0, t + 400)
  }
  assert.equal(link.rate, MB/400)
})

test("a message arriving with the one before it is not an unbounded rate", () => {
  const link = new LinkRate()
  link.sample(MB, 0, 0, 100)
  assert.ok(link.sample(MB, 0, 0, 100) >= 1)
  assert.ok(Number.isFinite(link.rate))
})

test("the wire ratio is the median of an aggregation's frames per stage and starts from the last one's", () => {
  const wire = new WireRatio()
  assert.equal(wire.ratio("rest"), 1)
  wire.use("mean")
  for (const bytes of [10, 50, 20, 30, 40]) {
    wire.add("mean", "rest", bytes, 10, 1)
  }
  assert.equal(wire.ratio("rest"), 3)
  // A stage without frames of its own takes the other's.
  assert.equal(wire.ratio("move"), 3)
  wire.add("mean", "move", 60, 10, 1)
  assert.equal(wire.ratio("move"), 6)
  assert.equal(wire.ratio("rest"), 3)
  // Frames of an aggregation that is no longer current are ignored.
  wire.add("count", "rest", 1000, 10, 1)
  assert.equal(wire.ratio("rest"), 3)
  // Only the latest RATIO_SAMPLES count.
  for (let i = 0; i < RATIO_SAMPLES; i++) {
    wire.add("mean", "rest", 1, 10, 1)
  }
  assert.equal(wire.ratio("rest"), 0.1)
  // A new aggregation drops the samples and starts from the last resting share.
  wire.use("count_cat")
  assert.equal(wire.ratio("move"), 0.1)
  wire.add("count_cat", "move", 5, 10, 2)
  assert.equal(wire.ratio("move"), 0.25)
  assert.equal(wire.ratio("rest"), 0.25)
})

test("the cap is rate times target over wire bytes per pixel, with a floor", () => {
  assert.equal(transfer_cap(null, 150, 1), null)
  assert.equal(transfer_cap(SLOW, null, 1), null)
  assert.equal(transfer_cap(SLOW, 0, 1), null)
  // 20 Mbit/s for 150 ms is 375 kB: 375,000 pixels at 1 byte each, 93,750 at 4.
  assert.equal(transfer_cap(SLOW, 150, 1), 375_000)
  assert.equal(transfer_cap(SLOW, 150, 4), 93_750)
  assert.equal(transfer_cap(1, 1, 1), MIN_CAP_PIXELS)
  assert.equal(min_cap(null, null), null)
  assert.equal(min_cap(5, null), 5)
  assert.equal(min_cap(null, 5), 5)
  assert.equal(min_cap(3, 5), 3)
})

test("hysteresis keeps a cap until a new one leaves the band", () => {
  const h = new Hysteresis()
  assert.equal(h.next(1000), 1000)
  assert.equal(h.next(1000/SHRINK_BAND + 1), 1000)
  assert.equal(h.next(1000*GROW_BAND - 1), 1000)
  assert.equal(h.next(1000/SHRINK_BAND - 1), Math.floor(1000/SHRINK_BAND - 1))
  const now = h.next(5000)
  assert.equal(now, 5000)
  assert.equal(h.next(null), null)
  assert.equal(h.next(4000), 4000)
})

test("the budget caps frames on a slow link and not on a fast one", () => {
  // A 1600x1200 mean frame (4 bytes per pixel decoded) that compresses to 60%.
  const pixels = 1600*1200
  const slow = new FrameBudget()
  assert.equal(slow.cap("move", "mean", 4, 150), null)
  slow.wire.add("mean", "rest", 0.6*4*pixels, pixels, 4)
  slow.link.sample(0.6*4*pixels, 0, 50, 50 + 0.6*4*pixels/SLOW)
  const move = slow.cap("move", "mean", 4, 150)
  const rest = slow.cap("rest", "mean", 4, 1000)
  assert.equal(move, Math.floor(SLOW*150/2.4))
  assert.equal(rest, Math.floor(SLOW*1000/2.4))
  assert.ok(move < pixels && rest < pixels)
  // Localhost: 4.6 MB in 3 ms.
  const fast = new FrameBudget()
  fast.cap("move", "mean", 4, 150)
  fast.wire.add("mean", "rest", 0.6*4*pixels, pixels, 4)
  fast.link.sample(0.6*4*pixels, 0, 50, 53)
  assert.ok(fast.cap("move", "mean", 4, 150) > 10*pixels)
})

test("the budget starts again when the aggregation changes", () => {
  const budget = new FrameBudget()
  budget.cap("move", "mean", 4, 150)
  budget.wire.add("mean", "rest", MB, MB, 4)
  budget.link.sample(MB, 0, 0, 400)
  const mean = budget.cap("move", "mean", 4, 150)
  // Within the band, so the cap stays although the estimate moved.
  budget.link.sample(1.1*MB, 1000, 0, 1400)
  assert.equal(budget.cap("move", "mean", 4, 150), mean)
  // count_cat of 5 categories (20 bytes per pixel decoded): the mean frames' share stands in.
  const cat = budget.cap("move", "count_cat", 20, 150)
  assert.equal(cat, Math.floor(budget.link.rate*150/(0.25*20)))
  budget.wire.add("count_cat", "move", 0.05*20*MB, MB, 20)
  assert.equal(budget.cap("move", "count_cat", 20, 150), Math.floor(budget.link.rate*150/(0.05*20)))
})
