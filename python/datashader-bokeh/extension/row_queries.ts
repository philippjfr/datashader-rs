// Selections and nearest-row lookups for a DatashaderRenderer, the same in either aggregation
// mode: with the points resident (client mode) they run here on datashader-core's GridIndex
// through datashader-wasm, otherwise the geometry or cursor goes to the server, which answers
// from the same core index (datashader_rs.AggregationService). Either way the result is a
// selection bitmask in the shared wire format, or row numbers.

import {Selection, wasmModule} from "@holoviz/datashader-js"
import "@holoviz/datashader-js/wasm-inline"
import type {Dict} from "@bokehjs/core/types"

export type Polygon = {type: "Polygon", coordinates: number[][][]} | {type: "MultiPolygon", coordinates: number[][][][]}
export type Circle = {type: "Circle", coordinates: [number, number], radius: number, units?: "data" | "meters", projection?: "lnglat" | "mercator"}

// A Bokeh select tool's geometry or a programmatic selection in data coordinates.
export type Geometry = Polygon | Circle |
  {type: "rect", x0: number, x1: number, y0: number, y1: number} |
  {type: "poly", x: ArrayLike<number>, y: ArrayLike<number>}

// How a select tool combines its geometry with the current selection (Bokeh's SelectionMode).
export type SelectMode = "replace" | "append" | "intersect" | "subtract" | "xor"
export type SelectionRequest = {id: number, geometry: Geometry, mode: SelectMode}
export type HoverRequest = {id: number, x: number, y: number, max_dist: number, k: number, tap?: boolean}
export type HoverRows = {rows: number[], data: Dict<unknown[]>}
// The time window [start, end) in milliseconds since the epoch, either side open.
export type TimeWindow = [number | null, number | null]
// The per-category counts of pixel (col, row) of a frame with these ranges and size, counting
// only the rows in the frame's time window.
export type CellRequest = {id: number, cell: {x_range: [number, number], y_range: [number, number], width: number,
  height: number, col: number, row: number}, time_window?: TimeWindow}

type WasmPoints = {
  free(): void
  setX(src: ArrayLike<number>): void
  setY(src: ArrayLike<number>): void
  selectBox(xMin: number, xMax: number, yMin: number, yMax: number): Uint32Array
  selectRadius(x: number, y: number, radius: number): Uint32Array
  selectRadiusMeters(lon: number, lat: number, meters: number, coordinates?: string): Uint32Array
  selectGeometry(shape: Polygon, out?: Uint32Array, strict?: boolean): Uint32Array
  selectPolygon(coords: ArrayLike<number>, offsets?: number[], out?: Uint32Array, strict?: boolean): Uint32Array
  nearest(x: number, y: number, k: number, maxDist?: number): Uint32Array
}
type WasmModule = {Points: new (length: number, dtype: string) => WasmPoints}

export const MAX_HOVER_ROWS = 16
export const DEFAULT_ROW_RADIUS = 5

// Every DatashaderRenderer of the plot while a Datashader select tool's base tool runs; their
// views skip the base tool's SelectionGeometry event, which the tool forwards with its mode.
export const tool_selecting: {renderers: Set<unknown> | null} = {renderers: null}

// `current` combined with `next` as a Bokeh select tool's mode combines selections. `next` may
// be modified.
export function combine(current: Selection | null, next: Selection, mode: SelectMode): Selection {
  if (mode == "replace" || (current != null && current.length != next.length)) {
    return next
  }
  if (current == null) {
    // Nothing selected yet: intersecting or subtracting leaves nothing.
    return mode == "intersect" || mode == "subtract" ? new Selection(next.length) : next
  }
  const out = current.clone()
  switch (mode) {
    case "append": return out.or(next)
    case "intersect": return out.and(next)
    case "subtract": return out.andNot(next)
    case "xor": return out.xor(next)
  }
}

// The index over the resident rows: float64 copies of the source's coordinates without an
// origin shift, so a query sees exactly the numbers the server's index sees.
export class LocalIndex {
  private readonly columns: () => [ArrayLike<number>, ArrayLike<number>]
  private points: WasmPoints | null = null
  private building: Promise<WasmPoints | null> | null = null

  constructor(columns: () => [ArrayLike<number>, ArrayLike<number>]) {
    this.columns = columns
  }

  get length(): number {
    return this.columns()[0].length
  }

  invalidate(): void {
    this.building = null
    this.points?.free()
    this.points = null
  }

  private start_build(): Promise<WasmPoints | null> {
    if (this.building != null) {
      return this.building
    }
    let promise: Promise<WasmPoints | null> | null = null
    promise = (async () => {
      let pts: WasmPoints | null = null
      try {
        const mod: WasmModule | null = await wasmModule()
        if (mod == null) {
          throw new Error("Row queries require datashader-wasm (module not registered or failed to load; see console)")
        }
        if (this.building !== promise) {
          return null
        }
        const [x, y] = this.columns()
        pts = new mod.Points(x.length, "float64")
        pts.setX(x)
        pts.setY(y)
        if (this.building !== promise) {
          pts.free()
          return null
        }
        this.points = pts
        return pts
      } catch (error) {
        pts?.free()
        if (this.building === promise) {
          this.building = null
        }
        throw error
      }
    })()
    this.building = promise
    return promise
  }

  private async with_points<T>(op: (pts: WasmPoints) => T): Promise<T> {
    while (true) {
      const pts = this.points ?? await this.start_build()
      if (pts == null || this.points !== pts) {
        // Invalidated while building or before this continuation ran: build again.
        continue
      }
      return op(pts)
    }
  }

  async select(geometry: Geometry, strict = false): Promise<Selection> {
    return this.with_points((pts) => {
      let words: Uint32Array
      if (geometry.type == "rect") {
        const {x0, x1, y0, y1} = geometry
        words = pts.selectBox(Math.min(x0, x1), Math.max(x0, x1), Math.min(y0, y1), Math.max(y0, y1))
      } else if (geometry.type == "Circle") {
        const coords = geometry.coordinates
        const finite = (v: unknown): v is number => typeof v == "number" && Number.isFinite(v)
        if (!Array.isArray(coords) || coords.length != 2 || !finite(coords[0]) || !finite(coords[1]) ||
            !finite(geometry.radius) || geometry.radius < 0) {
          throw new Error("circle needs a finite center and a finite radius >= 0")
        }
        const [cx, cy] = coords
        if (geometry.units == "meters") {
          words = pts.selectRadiusMeters(cx, cy, geometry.radius, geometry.projection ?? "lnglat")
        } else if (geometry.units == null || geometry.units == "data") {
          words = pts.selectRadius(cx, cy, geometry.radius)
        } else {
          throw new Error(`unknown radius units '${geometry.units}'`)
        }
      } else if (geometry.type == "poly") {
        const {x, y} = geometry
        const coords = new Float64Array(2*x.length)
        for (let i = 0; i < x.length; i++) {
          coords[2*i] = x[i]
          coords[2*i + 1] = y[i]
        }
        words = pts.selectPolygon(coords)
      } else {
        words = pts.selectGeometry(geometry, undefined, strict)
      }
      return Selection.fromWords(this.length, words)
    })
  }

  async nearest(x: number, y: number, k: number, max_dist: number): Promise<number[]> {
    return this.with_points((pts) => Array.from(pts.nearest(x, y, k, max_dist)))
  }
}

// Pending server queries: each request gets an id, and an answer older than the last one
// answered is dropped.
export class ServerQueries<T> {
  private next_id = 0
  private answered = -1
  private readonly waiting = new Map<number, (value: T | null) => void>()

  // With `timeout_ms`, resolves with null if no answer arrives in time.
  request(send: (id: number) => void, timeout_ms?: number): Promise<T | null> {
    const id = this.next_id++
    return new Promise((resolve) => {
      this.waiting.set(id, resolve)
      if (timeout_ms != null) {
        setTimeout(() => {
          if (this.waiting.delete(id)) {
            resolve(null)
          }
        }, timeout_ms)
      }
      send(id)
    })
  }

  // An id for a query answered here rather than by the server; server answers to older
  // requests are dropped from now on.
  reserve(): number {
    const id = this.next_id++
    this.answered = id
    this.cancel()
    return id
  }

  get last_id(): number {
    return this.next_id - 1
  }

  // Resolves the request `id` with `value`, and every older one still waiting with null.
  answer(id: number, value: T): boolean {
    if (id < this.answered || !this.waiting.has(id)) {
      return false
    }
    this.answered = id
    for (const [k, resolve] of this.waiting) {
      if (k <= id) {
        this.waiting.delete(k)
        resolve(k == id ? value : null)
      }
    }
    return true
  }

  cancel(): void {
    for (const resolve of this.waiting.values()) {
      resolve(null)
    }
    this.waiting.clear()
  }
}

// Bokeh sends a select tool's geometry with typed arrays or plain lists; the request needs
// plain numbers to serialize as JSON.
export function plain_geometry(geometry: Geometry): Geometry {
  if (geometry.type == "rect") {
    const {x0, x1, y0, y1} = geometry
    return {type: "rect", x0, x1, y0, y1}
  }
  if (geometry.type == "poly") {
    return {type: "poly", x: Array.from(geometry.x), y: Array.from(geometry.y)}
  }
  return geometry
}
