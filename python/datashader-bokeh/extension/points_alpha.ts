// Zoom-to-points: an opacity for the markers that keeps the density the image showed before
// the switch. The rows in view are binned on a screen grid of cells about one marker wide; a
// high percentile of the counts of the non-empty cells is how many markers overlap in the dense
// parts of the view, and the alpha is about the one at which that many overlapping markers reach
// OVERLAP_OPACITY. Dense areas then read dark and sparse ones light, as on the image.
//
// Kept free of BokehJS and datashader-js imports so that Node can run it in the unit tests.

// The share of non-empty cells whose count is at most the overlap. Below 1, so that a few
// cells on exactly coincident rows do not fade the whole view.
export const OVERLAP_PERCENTILE = 0.99
// Opacity of OVERLAP markers drawn over each other.
export const OVERLAP_OPACITY = 0.9
// The lowest alpha (times the glyph's own), so that an isolated marker stays visible.
export const ALPHA_FLOOR = 0.15
// Alphas are rounded to steps of this ratio, so a small change of the view does not repaint.
export const ALPHA_STEP = 1.15
// At most this many cells; a larger grid uses wider cells.
export const MAX_CELLS = 1 << 22

// The alpha for cells of `k` markers: 1 when they do not overlap (k <= 1), falling towards
// `floor` as k grows. Markers in one cell overlap only in part, so a cell of k counts as k - 1
// markers drawn over each other, which then reach OVERLAP_OPACITY. That also keeps a sparse view
// in which a few pairs of markers share a cell (and decide the percentile) near 1.
export function density_alpha(k: number, floor: number = ALPHA_FLOOR): number {
  if (!(k > 1)) {
    return 1
  }
  const alpha = 1 - (1 - OVERLAP_OPACITY)**(1/(k - 1))
  return Math.min(1, Math.max(floor, alpha))
}

// `alpha` rounded to a power of ALPHA_STEP, and no lower than `floor`.
export function quantise_alpha(alpha: number, floor: number = ALPHA_FLOOR): number {
  if (!(alpha < 1)) {
    return 1
  }
  const step = Math.log(ALPHA_STEP)
  const q = Math.exp(Math.round(Math.log(alpha)/step)*step)
  return Math.min(1, Math.max(floor, q))
}

export type OverlapGrid = {
  // Screen size of the view in CSS pixels and the markers' diameter in CSS pixels.
  width: number
  height: number
  marker: number
  // The view's ranges, in data coordinates (in either order), and whether each axis is logarithmic.
  xr: [number, number]
  yr: [number, number]
  log_x?: boolean
  log_y?: boolean
}

// How many markers overlap in the dense parts of the view: the OVERLAP_PERCENTILE of the counts
// of the non-empty cells, binning the rows `rows` of the columns `x` and `y` that are in view
// (only those at the positions `subset` of `rows`, when given), and how many of them were in view.
export function overlap(x: ArrayLike<number>, y: ArrayLike<number>, rows: ArrayLike<number>,
                        grid: OverlapGrid, subset: ArrayLike<number> | null = null,
                        percentile: number = OVERLAP_PERCENTILE): {k: number, in_view: number} {
  const tx = grid.log_x ? Math.log : (v: number) => v
  const ty = grid.log_y ? Math.log : (v: number) => v
  const ax = tx(grid.xr[0]), bx = tx(grid.xr[1])
  const ay = ty(grid.yr[0]), by = ty(grid.yr[1])
  const x0 = Math.min(ax, bx), x1 = Math.max(ax, bx)
  const y0 = Math.min(ay, by), y1 = Math.max(ay, by)
  const marker = Math.max(1, grid.marker)
  let nx = Math.max(1, Math.ceil(grid.width/marker))
  let ny = Math.max(1, Math.ceil(grid.height/marker))
  if (nx*ny > MAX_CELLS) {
    const shrink = Math.sqrt(MAX_CELLS/(nx*ny))
    nx = Math.max(1, Math.floor(nx*shrink))
    ny = Math.max(1, Math.floor(ny*shrink))
  }
  if (!(x1 > x0) || !(y1 > y0)) {
    return {k: 0, in_view: 0}
  }
  const sx = nx/(x1 - x0), sy = ny/(y1 - y0)
  const cells = new Uint32Array(nx*ny)
  const n = subset != null ? subset.length : rows.length
  let in_view = 0
  for (let j = 0; j < n; j++) {
    const pos = subset != null ? subset[j] : j
    if (pos >= rows.length) {
      continue
    }
    const row = rows[pos]
    const u = tx(x[row]), v = ty(y[row])
    // NaN fails both comparisons.
    if (!(u >= x0 && u <= x1 && v >= y0 && v <= y1)) {
      continue
    }
    const i = Math.min(nx - 1, Math.floor((u - x0)*sx))
    const k = Math.min(ny - 1, Math.floor((v - y0)*sy))
    cells[k*nx + i]++
    in_view++
  }
  if (in_view == 0) {
    return {k: 0, in_view}
  }
  // The percentile from a histogram of the counts: no sort.
  let max = 0, filled = 0
  for (let c = 0; c < cells.length; c++) {
    const count = cells[c]
    if (count > 0) {
      filled++
      if (count > max) {
        max = count
      }
    }
  }
  const hist = new Uint32Array(max + 1)
  for (let c = 0; c < cells.length; c++) {
    hist[cells[c]]++
  }
  const rank = Math.ceil(percentile*filled)
  let seen = 0
  for (let count = 1; count <= max; count++) {
    seen += hist[count]
    if (seen >= rank) {
      return {k: count, in_view}
    }
  }
  return {k: max, in_view}
}
