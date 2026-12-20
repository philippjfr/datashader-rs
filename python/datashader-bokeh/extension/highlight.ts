import {Aggregate, Selection, select} from "@holoviz/datashader-js"
import type {DatashaderRenderer} from "./datashader_renderer"
import type {LocalIndex} from "./row_queries"

type Range = {field: string, op: "range", values: [number | null, number | null], closed?: "both" | "left" | "right" | "neither"}
type Members = {field: string, op: "in", values: (string | number)[]}
type Polygon = {type: "Polygon", coordinates: number[][][]} | {type: "MultiPolygon", coordinates: number[][][][]}
type Point = [number, number]
type Shape = Polygon | {type: "Box", coordinates: [Point, Point]} | {type: "Circle", coordinates: Point, radius: number}
export type Predicate = Range | Members | {field: string, y: string, op: "within", values: [Shape]}

// A predicate on the displayed categories can be evaluated on bins, even when
// several other brushes have restricted the rows contributing to those bins.
export function split_predicates(model: DatashaderRenderer): {rows: Predicate[], legend: Members[]} {
  const rows: Predicate[] = [], legend: Members[] = []
  for (const p of model.highlight_predicates ?? []) {
    if (model.agg == "count_cat" && p.field == model.category && p.op == "in") {
      legend.push(p)
    } else {
      rows.push(p)
    }
  }
  return {rows, legend}
}

export async function legend_layer(source: Aggregate, names: string[] | null, legend: Members[]): Promise<Aggregate> {
  const {ncat, width, height, xRange, yRange} = source
  const members = legend.map((p) => new Set(p.values))
  const alpha = Array.from({length: ncat}, (_, i) => Number(members.every((s) => s.has(names?.[i] ?? i))))
  // Only the full-strength layer is masked. All categories contribute to the
  // dimmed mix underneath, and hover still sees the original counts.
  const counts = await source.read()
  const data = new Uint32Array(counts.length)
  for (let i = 0; i < counts.length; i++) {
    data[i] = counts[i]*alpha[i % ncat]
  }
  return new Aggregate({data, width, height, ncat, xRange, yRange, agg: "count_cat", backend: "cpu"})
}

export async function matching_rows(model: DatashaderRenderer, index: LocalIndex, predicates: Predicate[]): Promise<Selection> {
  let result: Selection | null = null
  const intersect = (mask: Selection) => { result = result == null ? mask : result.and(mask) }
  for (const p of predicates) {
    if (p.op == "within") {
      const [shape] = p.values
      if (p.field != model.x || p.y != model.y) {
        throw new Error("within needs the indexed coordinates")
      }
      if (shape.type == "Box") {
        const [[x0, y0], [x1, y1]] = shape.coordinates
        intersect(await index.select({type: "rect", x0, x1, y0, y1}))
      } else if (shape.type == "Circle") {
        intersect(await index.radius(...shape.coordinates, shape.radius))
      } else if (shape.type == "Polygon" || shape.type == "MultiPolygon") {
        intersect(await index.within(shape.type == "Polygon" ? shape.coordinates : shape.coordinates.flat()))
      } else {
        throw new Error("Unsupported within shape")
      }
      continue
    }
    const column = model.source.get_column(p.field)
    if (column == null) {
      throw new Error(`No resident column '${p.field}' for highlight`)
    }
    if (p.op == "in") {
      const members = new Set(p.values)
      const mask = new Selection(column.length)
      for (let i = 0; i < column.length; i++) {
        const v = column[i] as number | string
        const name = p.field == model.category && typeof v == "number" ? model.categories?.[v] ?? v : v
        if (members.has(name)) {
          mask.set(i)
        }
      }
      intersect(mask)
    } else if (p.op == "range") {
      const [lo, hi] = p.values, closed = p.closed ?? "both"
      const values = column as ArrayLike<number>
      if (lo != null && hi != null && closed == "both") {
        intersect(select(values, "between", [lo, hi]))
      } else {
        if (lo != null) {
          intersect(select(values, closed == "both" || closed == "left" ? "ge" : "gt", [lo]))
        }
        if (hi != null) {
          intersect(select(values, closed == "both" || closed == "right" ? "le" : "lt", [hi]))
        }
      }
    } else {
      throw new Error("Unsupported highlight predicate")
    }
  }
  return result ?? Selection.full(index.length)
}
