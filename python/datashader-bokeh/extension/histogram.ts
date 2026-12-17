export function bin_count(width: number, bin_px: number, bins: number | null): number {
  return Math.min(16384, Math.max(1, bins ?? Math.floor(width/bin_px)))
}

export function stale_response(id: number, received: number, minimum: number, push: boolean): boolean {
  return id < received || (!push && id < minimum)
}

// Bin-major counts followed by optional bin-major weight sums. Keep the raw
// counts for hover even when the displayed heights are means or densities.
export type Bars = {
  xr: [number, number], bins: number, ncat: number, data: ArrayLike<number>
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
