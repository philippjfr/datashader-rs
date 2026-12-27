// Same debounce interval as DatashaderRenderer's server path (points, histograms and curves).
export const REQUEST_DEBOUNCE_MS = 50
// Hard cap matching datashader_bokeh.renderer.MAX_REQUEST_PX.
export const MAX_REQUEST_PX = 16384

export function bin_count(width: number, bin_px: number, bins: number | null): number {
  return Math.min(MAX_REQUEST_PX, Math.max(1, bins ?? Math.floor(width/bin_px)))
}

export function stale_response(id: number, received: number, minimum: number, push: boolean): boolean {
  return id < received || (!push && id < minimum)
}

// Bin-major counts followed by optional bin-major weight sums. Keep the raw
// counts for hover even when the displayed heights are means or densities.
export type Bars = {
  xr: [number, number], bins: number, ncat: number, data: ArrayLike<number>, names?: string[] | null
}

export function bar_layout(bars: Bars, mean: boolean, normalize: boolean, log: boolean) {
  const {bins, ncat, data, xr} = bars
  const cells = bins*ncat
  const heights = new Float64Array(cells)
  let mass = 0
  for (let k = 0; k < cells; k++) {
    const value = data.length == cells ? data[k] : data[cells+k]
    heights[k] = data[k] == 0 ? 0 : mean ? value/data[k] : value
    mass += heights[k]
  }
  const scale = normalize && mass != 0 ? bins/(mass*(xr[1] - xr[0])) : 1
  let max = 0, min = 0, smallest = Infinity
  for (let i = 0; i < cells; i += ncat) {
    let pos = 0, neg = 0
    for (let j = i; j < i+ncat; j++) {
      const h = heights[j] *= scale
      if (h > 0) {
        pos += h
        smallest = Math.min(smallest, pos)
      } else {
        neg += h
      }
    }
    max = Math.max(max, pos)
    min = Math.min(min, neg)
  }
  const start = log ? (max > 0 ? smallest/2 : 0.1) : min*1.05
  const end = max > 0 ? max*1.05 : start < 0 ? 0 : 1
  return {heights, start, end}
}

export type BinPlan = {range: [number, number], bins: number}

// Integer columns get whole-number bin widths on half-integer edges, so every bin holds the
// same number of integer values and none is empty between them. An explicit bin count wins.
export function bin_plan(xr: [number, number], width: number, bin_px: number, bins: number | null, integer: boolean): BinPlan {
  const target = bin_count(width, bin_px, bins)
  if (!integer || bins != null || !(xr[1] > xr[0])) return {range: xr, bins: target}
  const step = Math.max(1, Math.ceil((xr[1]-xr[0])/target))
  const lo = Math.floor(xr[0]-0.5)+0.5
  const n = Math.max(1, Math.ceil((xr[1]-lo)/step))
  if (n > MAX_REQUEST_PX) return {range: xr, bins: target}
  return {range: [lo, lo+n*step], bins: n}
}

// Union of the bars' y extent with the extents other layers draw, then the fixed limits.
// Other histograms' extents are padded already; a shared range must not pad them again.
export function y_extent(
  bars: {start: number, end: number}, others: {y0: number, y1: number, padded?: boolean}[], log: boolean,
  limits: [number | null, number | null] | null,
): [number, number] {
  let {start, end} = bars
  for (const {y0, y1, padded} of others) {
    if (!isFinite(y0) || !isFinite(y1)) continue
    if (!log || y0 > 0) start = Math.min(start, y0)
    end = Math.max(end, y1 > 0 && !padded ? y1*1.05 : y1)
  }
  return [limits?.[0] ?? start, limits?.[1] ?? end]
}
