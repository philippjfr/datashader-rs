import * as ds from "datashader-js"
import type {Aggregate, Reduction} from "datashader-js"

// Aggregate wire format v1 of datashader_rs (see datashader_bokeh/wire.py for the layout): a
// 96-byte little-endian header, then the payload, filtered by a wrapping u32 delta and a byte
// shuffle and optionally deflated.
export const WIRE_VERSION = 1
const MAGIC = [0x44, 0x53, 0x41, 0x47]
const HEADER_BYTES = 96
const NO_ID = 2n**64n - 1n
const REDUCTIONS: Reduction[] = ["count", "sum", "min", "max", "mean", "count_cat"]
const DTYPE_SIZE = [4, 4, 8]
const DELTA = 1
const SHUFFLE = 2

export type WireHeader = {
  header_bytes: number
  agg: Reduction
  dtype: number
  codec: number
  filters: number
  width: number
  height: number
  ncat: number
  id: number | null
  x_range: [number, number]
  y_range: [number, number]
  raw_bytes: number
  payload_bytes: number
}

export type Decoded = {header: WireHeader, aggregate: Aggregate}

export function read_header(buf: ArrayBuffer): WireHeader {
  const bytes = new Uint8Array(buf)
  if (bytes.length < HEADER_BYTES || MAGIC.some((m, i) => bytes[i] != m)) {
    throw new Error("not a datashader aggregate (bad magic or too short)")
  }
  const dv = new DataView(buf)
  const version = dv.getUint16(4, true)
  if (version != WIRE_VERSION) {
    throw new Error(`aggregate wire format version ${version} is not supported (expected ${WIRE_VERSION})`)
  }
  const id = dv.getBigUint64(24, true)
  const f64 = (o: number) => dv.getFloat64(o, true)
  return {
    header_bytes: dv.getUint16(6, true),
    agg: REDUCTIONS[dv.getUint8(8)],
    dtype: dv.getUint8(9),
    codec: dv.getUint8(10),
    filters: dv.getUint8(11),
    width: dv.getUint32(12, true),
    height: dv.getUint32(16, true),
    ncat: dv.getUint32(20, true),
    id: id == NO_ID ? null : Number(id),
    x_range: [f64(32), f64(40)],
    y_range: [f64(48), f64(56)],
    raw_bytes: Number(dv.getBigUint64(80, true)),
    payload_bytes: Number(dv.getBigUint64(88, true)),
  }
}

function check(h: WireHeader, total: number, limit: number): void {
  const {agg, dtype, width, height, ncat} = h
  if (agg == undefined) {
    throw new Error("unknown reduction")
  }
  const counts = agg == "count" || agg == "count_cat"
  if (counts ? dtype != 0 : dtype != 1 && dtype != 2) {
    throw new Error(`invalid dtype ${dtype} for agg '${agg}'`)
  }
  if (h.codec > 1 || (h.filters & ~(DELTA | SHUFFLE)) != 0 || ((h.filters & DELTA) != 0 && !counts)) {
    throw new Error(`unsupported codec ${h.codec} or filters ${h.filters}`)
  }
  const int = (v: number) => Number.isInteger(v) && v > 0
  if (!int(width) || !int(height)) {
    throw new Error(`invalid aggregate size ${width}x${height}`)
  }
  if (agg == "count_cat" ? !(ncat >= 1 && ncat <= ds.MAX_CATEGORIES) : ncat != 0) {
    throw new Error(`invalid ncat ${ncat} for agg '${agg}'`)
  }
  const finite = (r: number[]) => r.every(Number.isFinite) && r[0] < r[1]
  if (!finite(h.x_range) || !finite(h.y_range)) {
    throw new Error("aggregate ranges must be finite with lo < hi")
  }
  const raw = width*height*Math.max(ncat, 1)*DTYPE_SIZE[dtype]
  if (raw > limit) {
    throw new Error(`aggregate of ${raw} bytes exceeds the limit of ${limit} bytes`)
  }
  if (h.raw_bytes != raw) {
    throw new Error(`aggregate payload is ${h.raw_bytes} bytes, expected ${raw}`)
  }
  if (h.header_bytes < HEADER_BYTES || h.header_bytes + h.payload_bytes > total) {
    throw new Error("truncated aggregate")
  }
}

async function inflate(data: Uint8Array, nbytes: number): Promise<Uint8Array> {
  const stream = new Blob([data as Uint8Array<ArrayBuffer>]).stream().pipeThrough(new DecompressionStream("deflate"))
  const reader = stream.getReader()
  const out = new Uint8Array(nbytes)
  let n = 0
  for (;;) {
    const {done, value} = await reader.read()
    if (done) {
      break
    }
    if (n + value.length > nbytes) {
      await reader.cancel()
      throw new Error("inflated aggregate is larger than its header says")
    }
    out.set(value, n)
    n += value.length
  }
  if (n != nbytes) {
    throw new Error(`inflated aggregate is ${n} bytes, expected ${nbytes}`)
  }
  return out
}

function unshuffle(src: Uint8Array, size: number): Uint8Array {
  const n = src.length/size
  const out = new Uint8Array(src.length)
  for (let b = 0; b < size; b++) {
    const plane = b*n
    for (let i = 0; i < n; i++) {
      out[i*size + b] = src[plane + i]
    }
  }
  return out
}

/** Decodes an encoded aggregate into a CPU Aggregate that shade() and hover read like a local one. */
export async function decode_aggregate(buf: ArrayBuffer, limit: number = ds.DEFAULT_MEMORY_LIMIT): Promise<Decoded> {
  const header = read_header(buf)
  check(header, buf.byteLength, limit)
  const body = new Uint8Array(buf, header.header_bytes, header.payload_bytes)
  let raw: Uint8Array
  if (header.codec == 1) {
    raw = await inflate(body, header.raw_bytes)
  } else if (body.length == header.raw_bytes) {
    // A copy: the payload offset of the received buffer need not be aligned for typed arrays.
    raw = body.slice()
  } else {
    throw new Error(`aggregate payload is ${body.length} bytes, expected ${header.raw_bytes}`)
  }
  const size = DTYPE_SIZE[header.dtype]
  if ((header.filters & SHUFFLE) != 0) {
    raw = unshuffle(raw, size)
  }
  let data: Uint32Array | Float32Array
  if (header.dtype == 0) {
    data = new Uint32Array(raw.buffer, raw.byteOffset, raw.length/4)
    if ((header.filters & DELTA) != 0) {
      const stride = Math.max(header.ncat, 1)
      for (let i = stride; i < data.length; i++) {
        data[i] = (data[i] + data[i - stride]) >>> 0
      }
    }
  } else if (header.dtype == 1) {
    data = new Float32Array(raw.buffer, raw.byteOffset, raw.length/4)
  } else {
    // Shading works on float32, as client-side aggregates are.
    data = Float32Array.from(new Float64Array(raw.buffer, raw.byteOffset, raw.length/8))
  }
  const aggregate = new ds.Aggregate({
    data,
    width: header.width,
    height: header.height,
    agg: header.agg,
    xRange: header.x_range,
    yRange: header.y_range,
    backend: "server",
    ncat: header.ncat,
  })
  return {header, aggregate}
}
