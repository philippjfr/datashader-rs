import * as ds from "@holoviz/datashader-js"
import type {Aggregate, Normalization} from "@holoviz/datashader-js"
import type {Context2d} from "@bokehjs/core/util/canvas"

export type Tile = {z: number, x: number, y: number}
export type TileJob = Tile & {grid: ds.MapGrid, margin: number, key: string}

// Reductions whose tiles can share one normalization per zoom (see docs/notes/basemap-alignment.md).
export const TILE_AGGS = new Set(["count", "sum", "mean", "min", "max", "count_cat"])
const MAX_TILES = 192
// A tile not drawn yet shows its nearest cached ancestor, at most this many zooms up.
const PLACEHOLDER_ZOOMS = 6

type Screen = (v: number) => number

/** The tiles of the view at the grid level of its resolution, cached by DatashaderRenderer's
 * aggregation key and shading, and drawn onto Bokeh's canvas. */
export class TileLayer {
  readonly engine: ds.TileEngine
  z = 0
  list: Tile[] = []

  constructor(readonly size: 256 | 512, render: (job: TileJob) => Promise<Aggregate>,
      normalize: (level: number, key: string) => Promise<Normalization>, repaint: () => void) {
    this.engine = new ds.TileEngine({
      tileSize: size,
      render,
      normalize,
      shade: ds.shade,
      present: (img: ImageData) => createImageBitmap(img),
      release: (bitmap: ImageBitmap) => bitmap.close(),
      onTile: repaint,
      onError: (error: unknown) => {
        console.error("DatashaderRenderer: tile failed:", error)
        repaint()
      },
    })
  }

  // `res` is the view's metres per device pixel.
  update(key: string, style: ds.ShadeOptions, xr: [number, number], yr: [number, number], res: number): void {
    const {engine} = this
    engine.setKey(key)
    engine.setStyle(style)
    this.z = ds.tileZoom(res, this.size)
    this.list = ds.visibleTiles(xr, yr, this.z, MAX_TILES)
    engine.request(this.list)
  }

  get complete(): boolean {
    return this.engine.idle && this.list.every((t) => this.engine.cached(t) || this.engine.failed(t))
  }

  // sx and sy map metres to device pixels.
  draw(ctx: Context2d, sx: Screen, sy: Screen): number {
    const {engine} = this
    const blit = (t: Tile, bitmap: ImageBitmap) => {
      const [[x0, x1], [y0, y1]] = ds.tileBounds(t.z, t.x, t.y)
      const l = Math.round(sx(x0)), r = Math.round(sx(x1)), top = Math.round(sy(y1)), b = Math.round(sy(y0))
      ctx.drawImage(bitmap, Math.min(l, r), Math.min(top, b), Math.abs(r - l), Math.abs(b - top))
    }
    const under = new Map<string, Tile>()
    const over: Tile[] = []
    for (const t of this.list) {
      if (engine.image(t) !== undefined) {
        over.push(t)
        continue
      }
      for (let dz = 1; dz <= PLACEHOLDER_ZOOMS && t.z - dz >= 0; dz++) {
        const p = {z: t.z - dz, x: Math.floor(t.x / 2**dz), y: Math.floor(t.y / 2**dz)}
        const k = `${p.z}/${p.x}/${p.y}`
        if (under.has(k)) {
          break
        }
        if (engine.cached(p)) {
          under.set(k, p)
          break
        }
      }
    }
    for (const p of [...under.values()].sort((a, b) => a.z - b.z)) {
      blit(p, engine.image(p) as ImageBitmap)
    }
    for (const t of over) {
      blit(t, engine.image(t) as ImageBitmap)
    }
    return over.length
  }

  destroy(): void {
    this.engine.destroy()
  }
}

// What DatashaderRenderer asks the server for in tile mode: the tiles of one aggregation spec,
// and the normalization of a grid level. The server answers a request's tiles in one
// `tile_response`: the request id (u64, little-endian), then each tile's aggregate wire frame
// with the tile id (datashader-js `tileId`) as its id.
export type TileRequest = {
  id: number
  tile_size: number
  tile_margin: number
  tiles: [number, number, number][]
  normalization: number | null
  [key: string]: unknown
}

type Pending<T> = {resolve: (v: T) => void, reject: (e: unknown) => void}

export class TileRequests {
  private next_id = 0
  private queued = new Map<string, {key: string, spec: Record<string, unknown>, margin: number, tiles: Map<string, Tile>, levels: Set<number>}>()
  // Waiters by pending key. A tile or level already asked for is not asked again: its later
  // callers wait for the same answer.
  private readonly tiles = new Map<string, Pending<ArrayBuffer>[]>()
  private readonly norms = new Map<string, Pending<Normalization>[]>()
  // What each sent request waits for: the tiles' pending keys and the normalization's, if any.
  // The server may answer a coarser level than asked (a dataset spanning the globe is counted
  // at level 18 at most), so the answer settles the pending key recorded here, not its level.
  private readonly open = new Map<number, {tiles: Map<string, string>, norm: string | null}>()
  private timer: ReturnType<typeof setTimeout> | null = null
  sent = 0

  constructor(private readonly send: (request: TileRequest) => void, private readonly size: number) {}

  tile(job: TileJob, spec: Record<string, unknown>): Promise<ArrayBuffer> {
    const id = ds.tileId(job.z, job.x, job.y).toString()
    const k = `${job.key}|${job.margin}|${id}`
    if (!this.tiles.has(k)) {
      this.group(job.key, spec, job.margin).tiles.set(id, job)
    }
    return this.wait(this.tiles, k)
  }

  normalization(level: number, key: string, spec: Record<string, unknown>): Promise<Normalization> {
    const k = `${key}|${level}`
    if (!this.norms.has(k)) {
      this.group(key, spec, 0).levels.add(level)
    }
    return this.wait(this.norms, k)
  }

  private wait<T>(map: Map<string, Pending<T>[]>, k: string): Promise<T> {
    return new Promise((resolve, reject) => {
      const waiters = map.get(k)
      if (waiters == null) {
        map.set(k, [{resolve, reject}])
      } else {
        waiters.push({resolve, reject})
      }
    })
  }

  // Batches are per aggregation key and margin: a spread change while tiles are in flight asks
  // for the same tiles with a wider margin, and the two must not share a pending promise.
  private group(key: string, spec: Record<string, unknown>, margin: number) {
    const k = `${key}|${margin}`
    let q = this.queued.get(k)
    if (q == null) {
      q = {key, spec, margin, tiles: new Map(), levels: new Set()}
      this.queued.set(k, q)
    }
    if (this.timer == null) {
      this.timer = setTimeout(() => this.flush(), 0)
    }
    return q
  }

  private flush(): void {
    this.timer = null
    const queued = this.queued
    this.queued = new Map()
    for (const q of queued.values()) {
      // One request per normalization level, the tiles with the first.
      const levels: (number | null)[] = q.levels.size > 0 ? [...q.levels] : [null]
      levels.forEach((level, i) => {
        const tiles = i == 0 ? [...q.tiles.values()] : []
        const id = this.next_id++
        this.open.set(id, {
          tiles: new Map(tiles.map((t) => {
            const tid = ds.tileId(t.z, t.x, t.y).toString()
            return [tid, `${q.key}|${q.margin}|${tid}`]
          })),
          norm: level == null ? null : `${q.key}|${level}`,
        })
        this.sent++
        this.send({...q.spec, id, tile_size: this.size, tile_margin: q.margin,
          tiles: tiles.map((t) => [t.z, t.x, t.y]), normalization: level})
      })
    }
  }

  on_response(buf: ArrayBuffer): void {
    if (buf.byteLength < 8) {
      return
    }
    const rid = Number(new DataView(buf).getBigUint64(0, true))
    const open = this.open.get(rid)
    if (open == null) {
      return
    }
    let at = 8
    while (at + 96 <= buf.byteLength) {
      const dv = new DataView(buf, at)
      const header = dv.getUint16(6, true)
      const length = header + Number(dv.getBigUint64(88, true))
      if (header < 96 || at + length > buf.byteLength) {
        break
      }
      const k = open.tiles.get(dv.getBigUint64(24, true).toString())
      if (k != null) {
        this.settle(this.tiles, k, (p) => p.resolve(buf.slice(at, at + length)))
      }
      at += length
    }
    this.close(rid)
  }

  on_normalization(answer: {id: number, level?: number, error?: string} & Record<string, unknown>): void {
    const open = this.open.get(answer.id)
    if (open == null) {
      return
    }
    if (answer.error != null) {
      const error = new Error(`the server could not answer tile request ${answer.id}: ${answer.error}`)
      for (const k of open.tiles.values()) {
        this.settle(this.tiles, k, (p) => p.reject(error))
      }
      if (open.norm != null) {
        this.settle(this.norms, open.norm, (p) => p.reject(error))
      }
      this.open.delete(answer.id)
      return
    }
    if (open.norm != null && answer.level != null) {
      this.settle(this.norms, open.norm, (p) => p.resolve(answer as unknown as Normalization))
    }
    this.close(answer.id)
  }

  // A request is closed once its tiles and its normalization have arrived.
  private close(rid: number): void {
    const open = this.open.get(rid)
    if (open == null) {
      return
    }
    if ([...open.tiles.values()].every((k) => !this.tiles.has(k)) && (open.norm == null || !this.norms.has(open.norm))) {
      this.open.delete(rid)
    }
  }

  private settle<T>(map: Map<string, Pending<T>[]>, k: string, f: (p: Pending<T>) => void): void {
    const waiters = map.get(k)
    if (waiters != null) {
      map.delete(k)
      waiters.forEach(f)
    }
  }

  // Pending promises of a dropped layer reject, so the engine that awaits them settles.
  destroy(): void {
    if (this.timer != null) {
      clearTimeout(this.timer)
    }
    const error = new Error("tile requests cancelled")
    for (const p of [...this.tiles.values(), ...this.norms.values()].flat()) {
      p.reject(error)
    }
    this.tiles.clear()
    this.norms.clear()
    this.open.clear()
  }
}

// Bokeh delivers dicts of an Any property as Maps; the normalization answer is read as objects.
export function to_plain(o: unknown): unknown {
  if (o instanceof Map) {
    return Object.fromEntries([...o.entries()].map(([k, v]) => [k, to_plain(v)]))
  }
  if (Array.isArray(o)) {
    return o.map(to_plain)
  }
  return o
}
