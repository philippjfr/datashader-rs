import type {Aggregate} from "@holoviz/datashader-js"
import type {Geometry, SelectMode} from "./row_queries"

type Box = {x0: number, x1: number, y0: number, y1: number}
type Polygon = Extract<Geometry, {type: "poly"}>
type Project = (v: number) => number

export type SelectionReport = {
  id: number
  mode: SelectMode
  geometry: Geometry |
    {type: "tap", x: number, y: number, bin: Box | null, row: number | null, keys: Record<string, unknown>} |
    {type: "legend", column: string, category: string}
}

export function ordered_box({x0, x1, y0, y1}: Box): Box | null {
  if (![x0, x1, y0, y1].every(Number.isFinite)) {
    return null
  }
  return {x0: Math.min(x0, x1), x1: Math.max(x0, x1), y0: Math.min(y0, y1), y1: Math.max(y0, y1)}
}

// Douglas-Peucker on the closed ring in CSS pixels. Split breadth first so that even a
// pathological path hitting the vertex budget keeps detail around the whole ring.
export function simplify_polygon(poly: Polygon, screen_x: Project, screen_y: Project): Polygon | null {
  const {x, y} = poly
  const n = x.length
  if (n < 3 || y.length != n) {
    return null
  }
  const sx = Array.from(x, screen_x), sy = Array.from(y, screen_y)
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(x[i]) || !Number.isFinite(y[i]) || !Number.isFinite(sx[i]) || !Number.isFinite(sy[i])) {
      return null
    }
  }
  sx.push(sx[0])
  sy.push(sy[0])
  const keep = [0]
  const edges = [[0, n]]
  for (let e = 0; e < edges.length && keep.length < 1024; e++) {
    const [a, b] = edges[e]
    const dx = sx[b] - sx[a], dy = sy[b] - sy[a]
    const length2 = dx*dx + dy*dy
    let max_dist2 = 1, split = -1
    for (let i = a + 1; i < b; i++) {
      const u = sx[i] - sx[a], v = sy[i] - sy[a]
      const t = length2 == 0 ? 0 : Math.max(0, Math.min(1, (u*dx + v*dy)/length2))
      const dist2 = (u - t*dx)**2 + (v - t*dy)**2
      if (dist2 > max_dist2) {
        max_dist2 = dist2
        split = i
      }
    }
    if (split != -1) {
      keep.push(split)
      edges.push([a, split], [split, b])
    }
  }
  if (keep.length < 3) {
    return null
  }
  keep.sort((a, b) => a - b)
  return {type: "poly", x: keep.map((i) => x[i]), y: keep.map((i) => y[i])}
}

// Use the displayed aggregate's resolution, which can differ from both CSS and device pixels.
export function tap_bin(aggregate: Aggregate | null, x: number, y: number): Box | null {
  if (aggregate == null) {
    return null
  }
  const cell = aggregate.cellAt(x, y)
  if (cell == null) {
    return null
  }
  const {col, row} = cell
  const {xRange: [l, r], yRange: [b, t], width, height} = aggregate
  const dx = (r - l)/width, dy = (t - b)/height
  return ordered_box({x0: l + col*dx, x1: l + (col + 1)*dx, y0: b + row*dy, y1: b + (row + 1)*dy})
}
