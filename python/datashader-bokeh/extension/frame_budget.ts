// Server mode: how many pixels a frame may have so that it crosses the link in about a target
// time. A large frame on a slow link holds the session's websocket for as long as it takes to
// arrive, and everything the browser sends meanwhile (the next request, widget changes) waits
// behind it, so on slow links frames are asked for at a lower resolution.
//
// Kept free of BokehJS and datashader-js imports so that Node can run it in the unit tests.

// Messages smaller than this arrive too fast for their time to measure the link.
export const MIN_RATE_BYTES = 64*1024
// A transfer timed shorter than this is no sample. A frame that crosses the link this fast is far
// under any target, and a short time is more often a timing error than a fast link: a message
// handled late on a busy main thread, with the next one already arrived and handled right after.
export const MIN_SAMPLE_MS = 20
// The throughput is the fastest of the latest samples.
export const RATE_SAMPLES = 3
// The round trip is the shortest of the latest measurements.
export const RTT_SAMPLES = 8
// Samples older than this (by the arrival of the latest message) are dropped, apart from the
// newest one, so an estimate from minutes ago on a different link does not stand for long.
export const SAMPLE_AGE_MS = 30_000
// The wire bytes per pixel are the median of the latest exact frames of one aggregation.
export const RATIO_SAMPLES = 5
// No cap goes below this many pixels (128 x 128), however slow the link.
export const MIN_CAP_PIXELS = 128*128
// A moving frame is only cut down for the link when that takes away a third of its pixels or
// more; a frame up to this many times over the moving target is asked for as it is.
export const MIN_CAP_GAIN = 1.5
// A cap in use is replaced once the newly computed one is this many times smaller or larger, so
// the resolution does not change with every small change of the estimates.
export const SHRINK_BAND = 1.25
export const GROW_BAND = 1.5

type Sample = {t: number, value: number}

function keep(samples: Sample[], max: number, now: number): void {
  while (samples.length > max || (samples.length > 1 && samples[0].t < now - SAMPLE_AGE_MS)) {
    samples.shift()
  }
}

// The throughput of the link from the server, in bytes per millisecond.
//
// The server sets aggregate_timing, a small message, just before each frame. Where that arrives
// as a message of its own, its arrival is when the frame started to arrive, and the frame's time
// on the link runs from there to the frame's arrival: both carry the same propagation delay, so
// the round trip cancels out; a stamp later than the request's answer plus the round trip is
// taken late and bounded by that. Where it comes in the same message as the frame (a server that
// combines a callback's changes into one message), the frame started to arrive one round trip
// after the server answered, `sent + server_ms + rtt`, with the round trip measured from
// separate timing messages or from small frames, and without one there is no sample. Either way
// a frame queued behind another only starts arriving once that one has arrived, since the link
// carries one message at a time.
//
// The fastest of the latest samples is the estimate, a windowed maximum, the way BBR estimates
// bottleneck bandwidth: what lengthens a measured transfer (the browser reading the socket
// late, the server writing slowly) is more common than what shortens it. A short one comes from
// a stamp taken late, a busy main thread handling the message before a frame late and the frame
// right after it, and MIN_SAMPLE_MS keeps those out.
export class LinkRate {
  private readonly samples: Sample[] = []
  private readonly rtts: Sample[] = []
  private last_arrival = -Infinity

  // A server message that cannot be timed (rows, a frame without an answer time): only its
  // arrival is noted, since the next message queued behind it.
  note(arrived: number): void {
    this.last_arrival = Math.max(this.last_arrival, arrived)
    keep(this.samples, RATE_SAMPLES, this.last_arrival)
    keep(this.rtts, RTT_SAMPLES, this.last_arrival)
  }

  // A frame of `bytes` for a request sent at `sent`, answered by the server `server_ms` later,
  // arrived at `arrived`, its answer time having arrived at `timing_arrived` in a message of its
  // own, or null if in the frame's (all on the performance.now() clock). Returns the transfer ms
  // taken.
  sample(bytes: number, sent: number, server_ms: number, arrived: number, timing_arrived: number | null = null): number {
    server_ms = Math.max(server_ms, 0)
    const answered = sent + server_ms
    let start: number
    let back_to_back = false
    if (timing_arrived != null) {
      this.add_rtt(timing_arrived - answered, timing_arrived)
      // A stamp taken late (the main thread busy when the message came) would shorten the
      // transfer, so it is bounded by when the message can have arrived at the latest. Unless a
      // negative sample left `rtt` unset, the shortest round trip is at most this one, so the
      // stamp only bounds the start in turn (`answered + (this.rtt ?? 0)`): a request the server
      // read late (waiting for the lock or behind another message's reply) is timed from too
      // early, its transfer lengthened by up to the server time and its rate read low. That only
      // tightens the cap, and the windowed maximum drops it unless every sample is affected.
      start = Math.min(timing_arrived, answered + (this.rtt ?? 0))
      // Handled right after its answer time, the frame had arrived while the main thread was
      // busy and both stamps are late, so the bound would count the busy time as transfer.
      back_to_back = arrived - timing_arrived < MIN_SAMPLE_MS
    } else {
      if (bytes < MIN_RATE_BYTES) {
        this.add_rtt(arrived - answered, arrived)
      }
      start = answered + (this.rtt ?? 0)
    }
    const ms = arrived - Math.max(start, this.last_arrival)
    // Without a round trip a frame that came with its answer time cannot be told from a slow
    // one, so it is no sample: no cap rather than a cap from the round trip.
    const timed = timing_arrived != null || this.rtt != null
    if (timed && !back_to_back && bytes >= MIN_RATE_BYTES && ms >= MIN_SAMPLE_MS) {
      this.samples.push({t: arrived, value: bytes/ms})
    }
    this.note(arrived)
    return ms
  }

  // Bytes per millisecond, or null before a large enough message arrived.
  get rate(): number | null {
    return this.samples.length == 0 ? null : Math.max(...this.samples.map((s) => s.value))
  }

  // The round trip from the browser to the server and back in ms, or null before one was measured.
  get rtt(): number | null {
    return this.rtts.length == 0 ? null : Math.min(...this.rtts.map((s) => s.value))
  }

  private add_rtt(ms: number, t: number): void {
    if (ms >= 0) {
      this.rtts.push({t, value: ms})
    }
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
