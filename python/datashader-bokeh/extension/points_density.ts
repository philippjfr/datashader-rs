// Zoom-to-points: an opacity, and for a count aggregate a colour per marker, that keep the
// density the image showed before the switch. The rows in view are binned on a screen grid of
// cells half a marker wide.
//
// Alpha: a high percentile of the counts of the non-empty cells one marker wide (2x2 cells of
// the grid) is how many markers overlap in the dense parts of the view, and the alpha is about
// the one at which that many overlapping markers reach OVERLAP_OPACITY. Dense areas then read
// dark and sparse ones light, as on the image.
//
// Colour: the rows in view are also counted per pixel of the image the view would have, and
// normalised as the image's pixels are (`how`). Each marker takes the colormap's colour for the
// pixel count the rows around it (in the 3x3 cells around its own, about one and a half markers
// wide) have on average, each row weighted alike: the colour the image showed there. An isolated
// marker gets the colour of a single-count pixel, a dense cluster that of the dense pixels.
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
// At most this many cells of the binning grid, and pixels of the image's; a larger grid uses
// wider cells.
export const MAX_CELLS = 1 << 22
// The colours are those of this many evenly spaced levels of the colormap.
export const COLOR_LEVELS = 256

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
  // The image's size in device pixels, to count the rows per pixel for the colours.
  pixels?: [number, number]
}

// The rows in view binned on a grid of nx by ny cells (an even number of each, cells half a
// marker wide unless that makes more than MAX_CELLS).
export type Binned = {
  nx: number
  ny: number
  cells: Uint32Array
  // For each binned position, its cell, or the nearest cell for a row outside the view;
  // -1 for a position past the rows or with a NaN coordinate.
  cell: Int32Array
  in_view: number
  // With grid.pixels: the image's pixel of each position in view (-1 otherwise), on a grid of
  // px by py.
  pixel: Int32Array | null
  px: number
  py: number
}

// Bins the rows `rows` of the columns `x` and `y` (only those at the positions `subset` of
// `rows`, when given) that are in view.
export function bin_rows(x: ArrayLike<number>, y: ArrayLike<number>, rows: ArrayLike<number>,
                         grid: OverlapGrid, subset: ArrayLike<number> | null = null): Binned {
  const tx = grid.log_x ? Math.log : (v: number) => v
  const ty = grid.log_y ? Math.log : (v: number) => v
  const ax = tx(grid.xr[0]), bx = tx(grid.xr[1])
  const ay = ty(grid.yr[0]), by = ty(grid.yr[1])
  const x0 = Math.min(ax, bx), x1 = Math.max(ax, bx)
  const y0 = Math.min(ay, by), y1 = Math.max(ay, by)
  const marker = Math.max(1, grid.marker)
  // Cells one marker wide, split in 2x2.
  let mx = Math.max(1, Math.ceil(grid.width/marker))
  let my = Math.max(1, Math.ceil(grid.height/marker))
  if (4*mx*my > MAX_CELLS) {
    const shrink = Math.sqrt(MAX_CELLS/(4*mx*my))
    mx = Math.max(1, Math.floor(mx*shrink))
    my = Math.max(1, Math.floor(my*shrink))
  }
  const nx = 2*mx, ny = 2*my
  const n = subset != null ? subset.length : rows.length
  const cell = new Int32Array(n).fill(-1)
  let px = 0, py = 0
  if (grid.pixels != null) {
    px = Math.max(1, Math.round(grid.pixels[0]))
    py = Math.max(1, Math.round(grid.pixels[1]))
    if (px*py > MAX_CELLS) {
      const shrink = Math.sqrt(MAX_CELLS/(px*py))
      px = Math.max(1, Math.floor(px*shrink))
      py = Math.max(1, Math.floor(py*shrink))
    }
  }
  const pixel = grid.pixels != null ? new Int32Array(n).fill(-1) : null
  if (!(x1 > x0) || !(y1 > y0)) {
    return {nx, ny, cells: new Uint32Array(nx*ny), cell, in_view: 0, pixel, px, py}
  }
  const sx = nx/(x1 - x0), sy = ny/(y1 - y0)
  const spx = px/(x1 - x0), spy = py/(y1 - y0)
  const cells = new Uint32Array(nx*ny)
  let in_view = 0
  for (let j = 0; j < n; j++) {
    const pos = subset != null ? subset[j] : j
    if (pos >= rows.length) {
      continue
    }
    const row = rows[pos]
    const u = tx(x[row]), v = ty(y[row])
    // NaN fails both comparisons.
    if (!(u == u && v == v)) {
      continue
    }
    const i = Math.min(nx - 1, Math.max(0, Math.floor((u - x0)*sx)))
    const k = Math.min(ny - 1, Math.max(0, Math.floor((v - y0)*sy)))
    cell[j] = k*nx + i
    if (u >= x0 && u <= x1 && v >= y0 && v <= y1) {
      cells[k*nx + i]++
      in_view++
      if (pixel != null) {
        pixel[j] = Math.min(py - 1, Math.floor((v - y0)*spy))*px + Math.min(px - 1, Math.floor((u - x0)*spx))
      }
    }
  }
  return {nx, ny, cells, cell, in_view, pixel, px, py}
}

// How many markers overlap in the dense parts of the binned view: the `percentile` of the
// counts of the non-empty cells one marker wide.
export function overlap_of(b: Binned, percentile: number = OVERLAP_PERCENTILE): number {
  if (b.in_view == 0) {
    return 0
  }
  const {nx, ny, cells} = b
  const mx = nx >> 1, my = ny >> 1
  const coarse = new Uint32Array(mx*my)
  for (let k = 0; k < ny; k++) {
    for (let i = 0; i < nx; i++) {
      coarse[(k >> 1)*mx + (i >> 1)] += cells[k*nx + i]
    }
  }
  // The percentile from a histogram of the counts: no sort.
  let max = 0, filled = 0
  for (let c = 0; c < coarse.length; c++) {
    const count = coarse[c]
    if (count > 0) {
      filled++
      if (count > max) {
        max = count
      }
    }
  }
  const hist = new Uint32Array(max + 1)
  for (let c = 0; c < coarse.length; c++) {
    hist[coarse[c]]++
  }
  const rank = Math.ceil(percentile*filled)
  let seen = 0
  for (let count = 1; count <= max; count++) {
    seen += hist[count]
    if (seen >= rank) {
      return count
    }
  }
  return max
}

// The overlap of the rows in view (see bin_rows and overlap_of) and how many were in view.
export function overlap(x: ArrayLike<number>, y: ArrayLike<number>, rows: ArrayLike<number>,
                        grid: OverlapGrid, subset: ArrayLike<number> | null = null,
                        percentile: number = OVERLAP_PERCENTILE): {k: number, in_view: number} {
  const b = bin_rows(x, y, rows, grid, subset)
  return {k: overlap_of(b, percentile), in_view: b.in_view}
}

// Counts per pixel, zeroed again after each use, kept between calls: a view's image has up to
// millions of pixels and only the rows in view are counted.
let pixel_counts: Uint32Array | null = null

// The sums of `values` over the 3x3 cells around each cell of a grid of nx by ny (fewer at
// the edges), in two passes.
function box3(values: ArrayLike<number>, nx: number, ny: number): Float64Array {
  const rows = new Float64Array(nx*ny)
  for (let k = 0; k < ny; k++) {
    const o = k*nx
    for (let i = 0; i < nx; i++) {
      rows[o + i] = values[o + i] + (i > 0 ? values[o + i - 1] : 0) + (i < nx - 1 ? values[o + i + 1] : 0)
    }
  }
  const out = new Float64Array(nx*ny)
  for (let k = 0; k < ny; k++) {
    const o = k*nx
    for (let i = 0; i < nx; i++) {
      out[o + i] = rows[o + i] + (k > 0 ? rows[o - nx + i] : 0) + (k < ny - 1 ? rows[o + nx + i] : 0)
    }
  }
  return out
}

// Datashader's normalisation (datashader-js `normalize` with the image's `how`) of an array of
// counts in which 0 is empty.
export type Normalize = (agg: {data: Uint32Array}) => {values: ArrayLike<number>, lo: number, hi: number}

// The colormap level (0 to `levels` - 1) of each binned position (binned with grid.pixels):
// the image's pixel counts are normalised with `normalize`, and placed in the span as `shade`
// does. Unlike `shade`, which draws a flat aggregate in the last colour, a span of one value
// takes level 0: in a view whose pixels all hold one row the markers keep the colour of sparse
// rows instead of flipping to the colormap's other end (white for fire). A position takes the level of the mean pixel
// count of the rows in view around it, the pixel count of each row (sum of n^2 / sum of n over
// those pixels), interpolated between the counts the image has. That is 1 for rows that do not
// share a pixel, and the count of a stack of rows on one point. A position with no row in view
// around it (outside the view) takes level 0.
export function density_levels(b: Binned, normalize: Normalize, levels: number = COLOR_LEVELS): Uint16Array {
  const {nx, ny, cells, cell, pixel} = b
  const out = new Uint16Array(cell.length)
  if (b.in_view == 0 || pixel == null) {
    return out
  }
  const npx = b.px*b.py
  if (pixel_counts == null || pixel_counts.length < npx) {
    pixel_counts = new Uint32Array(npx)
  }
  const pc = pixel_counts
  for (let j = 0; j < pixel.length; j++) {
    if (pixel[j] >= 0) {
      pc[pixel[j]]++
    }
  }
  // The counts of the non-empty pixels, each once, and per cell the sum of their squares
  // (each pixel in the cell of its first row).
  const counts = new Uint32Array(b.in_view)
  const squares = new Float64Array(cells.length)
  let filled = 0, max = 0
  for (let j = 0; j < pixel.length; j++) {
    const p = pixel[j]
    if (p >= 0 && pc[p] > 0) {
      const n = pc[p]
      pc[p] = 0
      counts[filled++] = n
      squares[cell[j]] += n*n
      if (n > max) {
        max = n
      }
    }
  }
  const nonempty = counts.subarray(0, filled)
  const {values, lo, hi} = normalize({data: nonempty})
  // The place in the span of each pixel count, interpolated between those the image has.
  const range = hi - lo
  const t = new Float64Array(max + 1).fill(NaN)
  let min = max
  for (let m = 0; m < filled; m++) {
    const v = values[m], n = nonempty[m]
    t[n] = range > 0 ? Math.min(Math.max((v - lo)/range, 0), 1) : 0
    if (n < min) {
      min = n
    }
  }
  for (let n = min + 1, last = min; n <= max; n++) {
    if (t[n] == t[n]) {
      for (let g = last + 1; g < n; g++) {
        t[g] = t[last] + (t[n] - t[last])*(g - last)/(n - last)
      }
      last = n
    }
  }
  // The level around each cell, found once for all the rows in it.
  const level = new Int32Array(cells.length).fill(-1)
  const rows_around = box3(cells, nx, ny), squares_around = box3(squares, nx, ny)
  for (let j = 0; j < cell.length; j++) {
    const c = cell[j]
    if (c < 0) {
      continue
    }
    if (level[c] < 0) {
      const n = rows_around[c]
      if (n == 0) {
        level[c] = 0
      } else {
        const mean = Math.min(max, Math.max(min, squares_around[c]/n))
        const f = Math.floor(mean), w = mean - f
        const at = w > 0 ? t[f] + (t[f + 1] - t[f])*w : t[f]
        level[c] = at == at ? Math.round(at*(levels - 1)) : 0
      }
    }
    out[j] = level[c]
  }
  return out
}

// `levels` colours evenly spaced over the colormap `stops`, interpolated as datashader-js's
// shade does, packed as Bokeh's colours are (0xRRGGBBAA), opaque.
export function colormap_lut(stops: ArrayLike<ArrayLike<number>>, levels: number = COLOR_LEVELS): Uint32Array {
  const lut = new Uint32Array(levels)
  const last = stops.length - 1
  for (let l = 0; l < levels; l++) {
    const pos = last > 0 ? l/(levels - 1)*last : 0
    const k = Math.min(Math.floor(pos), Math.max(0, last - 1))
    const w = pos - k
    const a = stops[k], b = stops[Math.min(k + 1, last)]
    const ch = (c: number) => Math.round(a[c] + (b[c] - a[c])*w) & 0xff
    lut[l] = ((ch(0) << 24) | (ch(1) << 16) | (ch(2) << 8) | 0xff) >>> 0
  }
  return lut
}
