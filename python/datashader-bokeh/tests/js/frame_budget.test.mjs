// Unit tests of extension/frame_budget.ts, run by test_frame_budget.py with Node's own test
// runner (Node strips the TypeScript types).
import assert from "node:assert/strict"
import {test} from "node:test"
import {bar_layout, bin_count, bin_plan, stale_response, y_extent} from "../../extension/histogram.ts"

test("histogram bins use CSS pixels, with explicit bins taking precedence", () => {
  assert.equal(bin_count(801, 4, null), 200)
  assert.equal(bin_count(1, 4, null), 1)
  assert.equal(bin_count(801, 4, 17), 17)
})

test("drop old replies, but keep same-id updates and unsolicited pushes", () => {
  assert.equal(stale_response(4, 5, 0, false), true)
  assert.equal(stale_response(5, 5, 6, false), true)
  assert.equal(stale_response(5, 5, 6, true), false)
  assert.equal(stale_response(5, 5, 5, false), false)
})

test("weighted heights and visible density", () => {
  const bars = {xr: [0, 4], bins: 2, ncat: 1, data: [2, 1, 6, -1]}
  assert.deepEqual([...bar_layout(bars, true, false, false).heights], [3, -1])
  assert.deepEqual([...bar_layout({...bars, data: [3, 1]}, false, true, false).heights], [0.375, 0.125])
})

import {
  FrameBudget, GROW_BAND, Hysteresis, LinkRate, MIN_CAP_PIXELS, MIN_RATE_BYTES, MIN_SAMPLE_MS, RATE_SAMPLES,
  RATIO_SAMPLES, SAMPLE_AGE_MS, SHRINK_BAND, WireRatio, min_cap, transfer_cap,
} from "../../extension/frame_budget.ts"

const MB = 2**20
// 20 Mbit/s in bytes per ms.
const SLOW = 20e6/8/1000

test("a frame is timed from the arrival of its answer time, so the round trip cancels out", () => {
  const link = new LinkRate()
  // Sent at 0 over a link with a 200 ms round trip, answered after 400 ms of aggregation: the
  // answer time arrives at 600, 1 MB at 1000.
  assert.equal(link.sample(MB, 0, 400, 1000, 600), 400)
  assert.equal(link.rate, MB/400)
  assert.equal(link.rtt, 200)
})

test("a frame that came with its answer time in one message is timed from the server's answer plus the round trip", () => {
  const link = new LinkRate()
  // No round trip measured yet: the transfer would include it, so the frame is no sample.
  assert.equal(link.sample(MB, 0, 400, 1000), 600)
  assert.equal(link.rate, null)
  // A small frame measures the round trip (100 ms), which later frames' times leave out.
  link.sample(1000, 2000, 10, 2110)
  assert.equal(link.rtt, 100)
  assert.equal(link.sample(MB, 3000, 400, 3900), 400)
  assert.equal(link.rate, MB/400)
  // As does a separate answer time.
  link.sample(MB, 5000, 0, 5500, 5050)
  assert.equal(link.rtt, 50)
})

test("a fast link with a long round trip is measured at its speed", () => {
  // 1 Gbit/s (125,000 bytes per ms), 250 ms round trip, 4 MB frames: 34 ms on the link each.
  const rate = 1e9/8/1000
  const link = new LinkRate()
  for (let i = 0; i < 3; i++) {
    const sent = 1000*i
    link.sample(4*MB, sent, 50, sent + 50 + 250 + 4*MB/rate, sent + 50 + 250)
  }
  assert.ok(Math.abs(link.rate/rate - 1) < 1e-9)
})

test("an answer time stamped late is bounded by the round trip", () => {
  const link = new LinkRate()
  // 20 Mbit/s, 100 ms round trip, 150 ms frames.
  const bytes = 150*SLOW
  link.sample(bytes, 0, 50, 300, 150)
  assert.equal(link.rtt, 100)
  // The next answer time arrives at 1150, but the main thread is busy until 1250 and stamps it
  // then: the frame is still timed from 1150.
  assert.equal(link.sample(bytes, 1000, 50, 1300, 1250), 150)
  assert.equal(link.rate, SLOW)
})

test("a frame handled right after its late-stamped answer time is no sample", () => {
  const link = new LinkRate()
  // A fast link 100 ms away: a 4 MB frame crosses in a few ms.
  link.sample(4*MB, 0, 50, 152, 150)
  assert.equal(link.rate, null)
  assert.equal(link.rtt, 100)
  // The main thread is busy drawing until 1250: the answer time (in at 1150) and the frame (in at
  // 1152) are handled back to back. Bounded to 1150, the busy time would read as transfer.
  link.sample(4*MB, 1000, 50, 1253, 1250)
  assert.equal(link.rate, null)
})

test("a request the server read late is timed from its answer plus the round trip, so its rate reads low", () => {
  const link = new LinkRate()
  // 20 Mbit/s, 10 ms round trip, 50 ms server time, 150 ms frames.
  const bytes = 150*SLOW
  link.sample(bytes, 0, 50, 210, 60)
  assert.equal(link.rtt, 10)
  // Sent at 950, but the server only reads it at 995, 50 ms late, once the previous frame (in
  // the browser at 1000) is written: the answer time arrives at 1050 and the frame at 1200. The
  // start is bounded to 950 + 50 + 10 = 1010, which the previous frame's arrival does not move,
  // so the transfer reads 190 ms rather than 150.
  link.note(1000)
  assert.equal(link.sample(bytes, 950, 50, 1200, 1050), 190)
  // The first sample still holds the windowed maximum at the true rate.
  assert.equal(link.rate, SLOW)
})

test("a frame queued behind another starts when that one arrived", () => {
  const link = new LinkRate()
  link.sample(2*MB, 0, 10, 1000, 10)
  // Sent at 100 and answered 10 ms later, but the link was busy with the first until 1000.
  assert.equal(link.sample(MB, 100, 10, 1500, 1000), 500)
  // Rows (a ViewportHybrid box) are only noted, and the next frame queues behind them too.
  link.note(1800)
  assert.equal(link.sample(MB, 1600, 10, 2000, 1610), 200)
})

test("small messages do not measure the link", () => {
  const link = new LinkRate()
  link.sample(MIN_RATE_BYTES - 1, 0, 0, 100, 0)
  assert.equal(link.rate, null)
  link.sample(MIN_RATE_BYTES, 200, 0, 300, 200)
  assert.equal(link.rate, MIN_RATE_BYTES/100)
})

test("the rate is the fastest of the latest samples", () => {
  const link = new LinkRate()
  // A slow sample (the browser reading the socket late) is ignored...
  link.sample(MB, 0, 0, 100, 0)
  link.sample(MB, 1000, 0, 1500, 1000)
  assert.equal(link.rate, MB/100)
  // ...until RATE_SAMPLES slower ones have replaced it: the link did get slower.
  for (let i = 0; i < RATE_SAMPLES; i++) {
    const t = 2000 + 1000*i
    link.sample(MB, t, 0, t + 400, t)
  }
  assert.equal(link.rate, MB/400)
})

test("messages handled back to back after a busy main thread are no sample", () => {
  const link = new LinkRate()
  link.sample(MB, 0, 10, 1000, 10)
  // The main thread was busy: the next answer time and its 4 MB frame had both arrived by the
  // time they were handled, 3 ms apart.
  assert.equal(link.sample(4*MB, 100, 10, 1003, 1001), 3)
  assert.equal(link.rate, MB/990)
  // Or, timed from the server's answer, before the previous frame arrived.
  link.sample(4*MB, 900, 10, 1004)
  assert.equal(link.rate, MB/990)
  // A frame that does take MIN_SAMPLE_MS is one.
  link.sample(MB, 2000, 0, 2000 + MIN_SAMPLE_MS, 2000)
  assert.equal(link.rate, MB/MIN_SAMPLE_MS)
})

test("old samples are dropped once newer messages arrive, apart from the newest", () => {
  const link = new LinkRate()
  link.sample(MB, 0, 0, 100, 0)
  link.sample(MB, 1000, 0, 2000, 1000)
  // Only small frames since: the fast sample ages out, the newest stays.
  link.sample(1000, 1000 + SAMPLE_AGE_MS, 0, 1010 + SAMPLE_AGE_MS)
  assert.equal(link.rate, MB/1000)
  link.note(100*SAMPLE_AGE_MS)
  assert.equal(link.rate, MB/1000)
  assert.equal(link.rtt, 10)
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
  slow.link.sample(0.6*4*pixels, 0, 50, 50 + 0.6*4*pixels/SLOW, 50)
  const move = slow.cap("move", "mean", 4, 150)
  const rest = slow.cap("rest", "mean", 4, 1000)
  assert.equal(move, Math.floor(SLOW*150/2.4))
  assert.equal(rest, Math.floor(SLOW*1000/2.4))
  assert.ok(move < pixels && rest < pixels)
  // Localhost: 4.6 MB in 3 ms is too fast to time, so there is no cap.
  const fast = new FrameBudget()
  fast.cap("move", "mean", 4, 150)
  fast.wire.add("mean", "rest", 0.6*4*pixels, pixels, 4)
  fast.link.sample(0.6*4*pixels, 0, 50, 53, 50)
  assert.equal(fast.cap("move", "mean", 4, 150), null)
  // 1 Gbit/s, 34 ms on the link: far above the frame.
  fast.link.sample(0.6*4*pixels, 100, 50, 184, 150)
  assert.ok(fast.cap("move", "mean", 4, 150) > 4*pixels)
})

test("the budget starts again when the aggregation changes", () => {
  const budget = new FrameBudget()
  budget.cap("move", "mean", 4, 150)
  budget.wire.add("mean", "rest", MB, MB, 4)
  budget.link.sample(MB, 0, 0, 400, 0)
  const mean = budget.cap("move", "mean", 4, 150)
  // Within the band, so the cap stays although the estimate moved.
  budget.link.sample(1.1*MB, 1000, 0, 1400, 1000)
  assert.equal(budget.cap("move", "mean", 4, 150), mean)
  // count_cat of 5 categories (20 bytes per pixel decoded): the mean frames' share stands in.
  const cat = budget.cap("move", "count_cat", 20, 150)
  assert.equal(cat, Math.floor(budget.link.rate*150/(0.25*20)))
  budget.wire.add("count_cat", "move", 0.05*20*MB, MB, 20)
  assert.equal(budget.cap("move", "count_cat", 20, 150), Math.floor(budget.link.rate*150/(0.05*20)))
})

test("integer columns bin on whole-number widths and half-integer edges", () => {
  assert.deepEqual(bin_plan([-0.5, 99.5], 450, 4, null, true), {range: [-0.5, 99.5], bins: 100})
  assert.deepEqual(bin_plan([0, 99], 800, 4, null, true), {range: [-0.5, 99.5], bins: 100})
  assert.deepEqual(bin_plan([0, 1000], 400, 4, null, true), {range: [-0.5, 1009.5], bins: 101})
  assert.deepEqual(bin_plan([9.2, 40.9], 400, 4, null, true), {range: [8.5, 41.5], bins: 33})
  assert.deepEqual(bin_plan([0, 99], 800, 4, null, false), {range: [0, 99], bins: 200})
  assert.deepEqual(bin_plan([0, 99], 800, 4, 7, true), {range: [0, 99], bins: 7})
})

test("y extent folds in other layers and honours fixed limits", () => {
  const bars = {start: 0, end: 10.5}
  assert.deepEqual(y_extent(bars, [], false, null), [0, 10.5])
  assert.deepEqual(y_extent(bars, [{y0: -3, y1: 100}], false, null), [-3, 105])
  assert.deepEqual(y_extent({start: 0.5, end: 10}, [{y0: -3, y1: 100}], true, null), [0.5, 105])
  assert.deepEqual(y_extent(bars, [{y0: 0, y1: 100}], false, [null, 50]), [0, 50])
  assert.deepEqual(y_extent(bars, [{y0: NaN, y1: NaN}], false, [1, null]), [1, 10.5])
})
