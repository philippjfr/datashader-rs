// Server mode: how many pixels a frame may have so that it crosses the link in about a target
// time. A large frame on a slow link holds the session's websocket for as long as it takes to
// arrive, and everything the browser sends meanwhile (the next request, widget changes) waits
// behind it, so on slow links frames are asked for at a lower resolution.
//
// Kept free of BokehJS and datashader-js imports so that Node can run it in the unit tests.

// Messages smaller than this arrive too fast for their time to measure the link.
export const MIN_RATE_BYTES = 64*1024
// The throughput is the fastest of the latest samples.
export const RATE_SAMPLES = 3
// The wire bytes per pixel are the median of the latest exact frames of one aggregation.
export const RATIO_SAMPLES = 5
// A transfer is taken to last at least this long, so a message that arrives together with the
// one before it does not make an unbounded rate.
export const MIN_TRANSFER_MS = 1
// No cap goes below this many pixels (128 x 128), however slow the link.
export const MIN_CAP_PIXELS = 128*128
// A moving frame is only cut down for the link when that takes away a third of its pixels or
// more; a frame up to this many times over the moving target is asked for as it is.
export const MIN_CAP_GAIN = 1.5
// A cap in use is replaced once the newly computed one is this many times smaller or larger, so
// the resolution does not change with every small change of the estimates.
export const SHRINK_BAND = 1.25
export const GROW_BAND = 1.5

// The throughput of the link from the server, in bytes per millisecond.
//
// A message's time on the link starts when the server set it, `server_ms` after the request was
// sent (the server reports its answer time with every frame), or when the message before it
// arrived, if that was later: the link carries one message at a time, so a frame queued behind
// another only starts arriving once that one has. It ends when the message has arrived.
//
// Every error in that time makes it longer, not shorter (the request's own trip to the server,
// a request that waited behind an earlier frame before the server read it, a main thread busy
// when the message arrived), so each sample underestimates the rate and the fastest of the latest
// samples is the estimate, as a windowed maximum, the way BBR estimates bottleneck bandwidth.
export class LinkRate {
  private readonly samples: number[] = []
  private last_arrival = -Infinity

  // A server message that cannot be timed (rows, a frame without an answer time): only its
  // arrival is noted, since the next message queued behind it.
  note(arrived: number): void {
    this.last_arrival = Math.max(this.last_arrival, arrived)
  }

  // A frame of `bytes` for a request sent at `sent`, answered by the server `server_ms` later,
  // arrived at `arrived` (all on the performance.now() clock). Returns the transfer ms taken.
  sample(bytes: number, sent: number, server_ms: number, arrived: number): number {
    const start = Math.max(sent + Math.max(server_ms, 0), this.last_arrival)
    const ms = Math.max(arrived - start, MIN_TRANSFER_MS)
    this.note(arrived)
    if (bytes >= MIN_RATE_BYTES) {
      this.samples.push(bytes/ms)
      if (this.samples.length > RATE_SAMPLES) {
        this.samples.shift()
      }
    }
    return ms
  }

  // Bytes per millisecond, or null before a large enough message arrived.
  get rate(): number | null {
    return this.samples.length == 0 ? null : Math.max(...this.samples)
  }
}

export type Stage = "move" | "rest"

// The wire bytes of an aggregation's frames, as a share of their decoded bytes (what
// frame_bytes_per_pixel gives), which depends on the reduction, the categories, colour sums or
// counts, the codec and the data. Kept per stage: a coarser frame holds more points per pixel and
// compresses less well, so the moving frames' share would undersize the resting ones. A stage
// without samples takes the other's. The samples are dropped when the aggregation changes; until
// a new one arrives the last aggregation's share stands in, or 1 (no compression) before any.
export class WireRatio {
  private key: string | null = null
  private samples: Record<Stage, number[]> = {move: [], rest: []}
  private prior: number | null = null

  // Switches to the aggregation `key`, dropping the samples of another.
  use(key: string): void {
    if (key != this.key) {
      this.prior = this.median("rest") ?? this.median("move") ?? this.prior
      this.samples = {move: [], rest: []}
      this.key = key
    }
  }

  // An exact frame of aggregation `key` asked for at `stage`: `wire_bytes` on the wire for
  // `pixels` pixels of `decoded_bpp` bytes each. Frames of another aggregation are ignored.
  add(key: string, stage: Stage, wire_bytes: number, pixels: number, decoded_bpp: number): void {
    if (key != this.key || !(pixels > 0) || !(decoded_bpp > 0) || !(wire_bytes > 0)) {
      return
    }
    const samples = this.samples[stage]
    samples.push(wire_bytes/(pixels*decoded_bpp))
    if (samples.length > RATIO_SAMPLES) {
      samples.shift()
    }
  }

  ratio(stage: Stage): number {
    return this.median(stage) ?? this.median(stage == "move" ? "rest" : "move") ?? this.prior ?? 1
  }

  private median(stage: Stage): number | null {
    const n = this.samples[stage].length
    if (n == 0) {
      return null
    }
    const s = [...this.samples[stage]].sort((a, b) => a - b)
    return n % 2 == 1 ? s[(n - 1)/2] : (s[n/2 - 1] + s[n/2])/2
  }
}

// The pixels a frame of `bytes_per_pixel` wire bytes may have to cross a link of `rate` bytes
// per ms in `target_ms`; null without a rate or a target.
export function transfer_cap(rate: number | null, target_ms: number | null, bytes_per_pixel: number): number | null {
  if (rate == null || target_ms == null || !(target_ms > 0) || !(bytes_per_pixel > 0)) {
    return null
  }
  return Math.max(MIN_CAP_PIXELS, Math.floor(rate*target_ms/bytes_per_pixel))
}

// Keeps a cap until a new value leaves the band around it.
export class Hysteresis {
  private value: number | null = null

  next(cap: number | null): number | null {
    if (cap == null || this.value == null || cap < this.value/SHRINK_BAND || cap > this.value*GROW_BAND) {
      this.value = cap
    }
    return this.value
  }

  reset(): void {
    this.value = null
  }
}

// The link's throughput and the current aggregation's wire bytes, turned into a pixel cap per
// stage: frames asked for while the view moves, and the full-resolution frame once it rests.
export class FrameBudget {
  readonly link = new LinkRate()
  readonly wire = new WireRatio()
  private readonly caps: Record<Stage, Hysteresis> = {move: new Hysteresis(), rest: new Hysteresis()}
  private key: string | null = null

  // The most pixels a frame of aggregation `key`, `decoded_bpp` bytes per pixel once decoded,
  // may have to arrive in `target_ms` at `stage` (null: no cap).
  cap(stage: Stage, key: string, decoded_bpp: number, target_ms: number | null): number | null {
    if (key != this.key) {
      this.key = key
      this.wire.use(key)
      this.caps.move.reset()
      this.caps.rest.reset()
    }
    return this.caps[stage].next(transfer_cap(this.link.rate, target_ms, this.wire.ratio(stage)*decoded_bpp))
  }
}

// The smaller of two pixel caps, null meaning none.
export function min_cap(a: number | null, b: number | null): number | null {
  return a == null ? b : b == null ? a : Math.min(a, b)
}
