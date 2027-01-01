//! The Web Mercator pixel grid of slippy-map tiles, and the colour normalization tiles share.
//!
//! A web map at tile zoom `z` draws the Web Mercator square as `2^z` by `2^z` tiles of 256
//! pixels. The pixel edges of that grid are the *cell edges* of grid level `z`: the square is
//! `2^(z + 8)` cells across, and edge `i` is at `-HALF_WORLD + i * cell_size(z)` metres on
//! either axis (counted from the south on y, as aggregates are). `cell_size` is an exact
//! power-of-two fraction of the square, so edge `2i` of level `z + 1` is bit for bit edge `i`
//! of level `z`, and every function here computes an edge with that one expression.
//!
//! [`map_grid`] snaps a view outward to the cells of the level closest to its resolution, so
//! each aggregate cell is one pixel of a map tile; [`tile_bounds`] gives a tile's ranges on the
//! same edges. [`normalization`] computes, for one level, the span and `eq_hist` table of every
//! non-empty cell of the whole dataset, which every tile of that level is shaded with so that
//! adjacent tiles agree at their seams. See `docs/notes/basemap-alignment.md`.
use crate::projection::HALF_WORLD;
use crate::selection::Selection;
use crate::shade::EQ_HIST_BINS;
use crate::{Error, Float, Reduction};

/// Width of the Web Mercator square in metres.
pub const WORLD: f64 = 2.0 * HALF_WORLD;
/// Deepest grid level (cells of about 0.15 mm).
pub const MAX_LEVEL: u32 = 30;
/// Deepest tile zoom whose tile indices and levels fit the tile ids of [`tile_id`].
pub const MAX_TILE_ZOOM: u32 = 24;
/// A pair of ranges in metres, `((x0, x1), (y0, y1))`.
pub type Ranges = ((f64, f64), (f64, f64));

/// Distance to a cell edge, in cells, within which a range end counts as on the edge.
pub const EDGE_TOLERANCE: f64 = 1e-6;
/// Most cells the extent of a dataset may cover at the level a [`normalization`] is counted
/// at (2^53, where integer cell keys stop being exact in a float64 key).
pub const MAX_EXTENT_CELLS: f64 = 9_007_199_254_740_992.0;

/// Side of one cell of grid level `level` in metres: the square divided by `2^(level + 8)`.
/// Exact, since it only scales [`WORLD`] by a power of two.
#[inline]
pub fn cell_size(level: u32) -> f64 {
    WORLD / (1u64 << (level + 8)) as f64
}

/// Position in metres of cell edge `i` of `level`, counted from the south-west corner of the
/// square.
#[inline]
pub fn edge(level: u32, i: i64) -> f64 {
    -HALF_WORLD + i as f64 * cell_size(level)
}

/// The grid level whose cells are closest to `metres_per_pixel` on a log scale:
/// `floor(log2(WORLD / (256 * metres_per_pixel)) + 0.5)`, clamped to `0..=MAX_LEVEL`. This is
/// the rounding deck.gl and MapLibre apply to pick the tile zoom of a fractional zoom.
pub fn grid_level(metres_per_pixel: f64) -> Result<u32, Error> {
    if !(metres_per_pixel.is_finite() && metres_per_pixel > 0.0) {
        return Err(Error::Invalid(format!(
            "metres per pixel must be finite and positive, got {metres_per_pixel}"
        )));
    }
    let level = ((WORLD / (256.0 * metres_per_pixel)).log2() + 0.5).floor();
    Ok(level.clamp(0.0, MAX_LEVEL as f64) as u32)
}

fn snap_down(v: f64, level: u32) -> i64 {
    let q = (v + HALF_WORLD) / cell_size(level);
    let r = q.round();
    if (q - r).abs() <= EDGE_TOLERANCE {
        r as i64
    } else {
        q.floor() as i64
    }
}

fn snap_up(v: f64, level: u32) -> i64 {
    let q = (v + HALF_WORLD) / cell_size(level);
    let r = q.round();
    if (q - r).abs() <= EDGE_TOLERANCE {
        r as i64
    } else {
        q.ceil() as i64
    }
}

/// A block of cells of one grid level: columns `cols.0..cols.1` and rows `rows.0..rows.1`
/// (rows counted from the south).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MapGrid {
    pub level: u32,
    pub cols: (i64, i64),
    pub rows: (i64, i64),
}

impl MapGrid {
    pub fn x_range(&self) -> (f64, f64) {
        (edge(self.level, self.cols.0), edge(self.level, self.cols.1))
    }

    pub fn y_range(&self) -> (f64, f64) {
        (edge(self.level, self.rows.0), edge(self.level, self.rows.1))
    }

    pub fn width(&self) -> usize {
        (self.cols.1 - self.cols.0) as usize
    }

    pub fn height(&self) -> usize {
        (self.rows.1 - self.rows.0) as usize
    }
}

/// The cells of `level` covering `x_range` and `y_range` (metres), snapped outward to cell
/// edges; an end within [`EDGE_TOLERANCE`] cells of an edge stays on it, so snapping is
/// idempotent.
pub fn snap(x_range: (f64, f64), y_range: (f64, f64), level: u32) -> Result<MapGrid, Error> {
    if level > MAX_LEVEL {
        return Err(Error::Invalid(format!(
            "level must be at most {MAX_LEVEL}, got {level}"
        )));
    }
    let ok = |(a, b): (f64, f64)| a.is_finite() && b.is_finite() && a < b;
    if !(ok(x_range) && ok(y_range)) {
        return Err(Error::Invalid(format!(
            "ranges must be finite and increasing, got {x_range:?} and {y_range:?}"
        )));
    }
    let cols = (snap_down(x_range.0, level), snap_up(x_range.1, level));
    let rows = (snap_down(y_range.0, level), snap_up(y_range.1, level));
    Ok(MapGrid {
        level,
        cols: (cols.0, cols.1.max(cols.0 + 1)),
        rows: (rows.0, rows.1.max(rows.0 + 1)),
    })
}

/// The map's pixel grid for a view of `x_range` and `y_range` (metres) drawn `width` by
/// `height` device pixels: the level closest to the view's resolution (the coarser of its two
/// axes, as Bokeh picks its tile level), snapped outward with [`snap`].
pub fn map_grid(
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
) -> Result<MapGrid, Error> {
    if width == 0 || height == 0 {
        return Err(Error::Invalid("width and height must be positive".into()));
    }
    let res = ((x_range.1 - x_range.0) / width as f64).max((y_range.1 - y_range.0) / height as f64);
    snap(x_range, y_range, grid_level(res)?)
}

fn check_tile(z: u32, x: u32, y: u32) -> Result<(), Error> {
    if z > MAX_TILE_ZOOM {
        return Err(Error::Invalid(format!(
            "tile zoom must be at most {MAX_TILE_ZOOM}, got {z}"
        )));
    }
    let n = 1u64 << z;
    if x as u64 >= n || y as u64 >= n {
        return Err(Error::Invalid(format!(
            "tile {z}/{x}/{y} is outside the {n} x {n} tiles of zoom {z}"
        )));
    }
    Ok(())
}

/// Ranges in metres of XYZ tile `z/x/y` (rows counted from the north, as in tile URLs).
pub fn tile_bounds(z: u32, x: u32, y: u32) -> Result<Ranges, Error> {
    check_tile(z, x, y)?;
    let south = ((1i64 << z) - 1 - y as i64) * 256;
    let west = x as i64 * 256;
    Ok((
        (edge(z, west), edge(z, west + 256)),
        (edge(z, south), edge(z, south + 256)),
    ))
}

/// The grid level of the pixels of a `tile_size`-pixel tile at zoom `z`: `z` for 256, `z + 1`
/// for 512.
pub fn tile_level(z: u32, tile_size: u32) -> Result<u32, Error> {
    let extra = match tile_size {
        256 => 0,
        512 => 1,
        _ => {
            return Err(Error::Invalid(format!(
                "tile_size must be 256 or 512, got {tile_size}"
            )))
        }
    };
    Ok(z + extra)
}

/// The cells of a `tile_size`-pixel tile `z/x/y` at its [`tile_level`], widened by `margin`
/// cells on every side (the halo a spread needs to draw across the tile's edges).
pub fn tile_grid(z: u32, x: u32, y: u32, tile_size: u32, margin: u32) -> Result<MapGrid, Error> {
    check_tile(z, x, y)?;
    let level = tile_level(z, tile_size)?;
    let size = tile_size as i64;
    let (m, south) = (margin as i64, (1i64 << z) - 1 - y as i64);
    Ok(MapGrid {
        level,
        cols: (x as i64 * size - m, (x as i64 + 1) * size + m),
        rows: (south * size - m, (south + 1) * size + m),
    })
}

/// Inclusive ranges of tile columns and rows (rows from the north) at zoom `z` that meet a view
/// of `x_range` and `y_range`; `None` when the view misses the square.
pub fn tiles_covering(
    x_range: (f64, f64),
    y_range: (f64, f64),
    z: u32,
) -> Option<((u32, u32), (u32, u32))> {
    let z = z.min(MAX_TILE_ZOOM);
    let n = 1i64 << z;
    // Tile edges are the edges of every 256th cell at level z. At least one cell, as in
    // `snap`: a sliver on a tile edge snaps to an empty range.
    let (x0, y0) = (snap_down(x_range.0, z), snap_down(y_range.0, z));
    let (c0, c1) = (x0 >> 8, (snap_up(x_range.1, z).max(x0 + 1) - 1) >> 8);
    let (s0, s1) = (y0 >> 8, (snap_up(y_range.1, z).max(y0 + 1) - 1) >> 8);
    if !(x_range.0 < x_range.1 && y_range.0 < y_range.1) || c1 < 0 || s1 < 0 || c0 >= n || s0 >= n {
        return None;
    }
    let clamp = |v: i64| v.clamp(0, n - 1);
    let (c0, c1, s0, s1) = (clamp(c0), clamp(c1), clamp(s0), clamp(s1));
    Some((
        (c0 as u32, c1 as u32),
        ((n - 1 - s1) as u32, (n - 1 - s0) as u32),
    ))
}

/// The tile as one `u64`: `z << 58 | x << 29 | y`, echoed as the id of a tile's wire frame.
pub fn tile_id(z: u32, x: u32, y: u32) -> Result<u64, Error> {
    check_tile(z, x, y)?;
    Ok((z as u64) << 58 | (x as u64) << 29 | y as u64)
}

/// The tile of a [`tile_id`].
pub fn tile_of_id(id: u64) -> Result<(u32, u32, u32), Error> {
    let (z, x, y) = (
        (id >> 58) as u32,
        ((id >> 29) & 0x1fff_ffff) as u32,
        (id & 0x1fff_ffff) as u32,
    );
    check_tile(z, x, y)?;
    Ok((z, x, y))
}

/// How a shade maps cell values for `eq_hist`: the cumulative share of the non-empty cells at
/// or below a value. `step`: `y[i]` for the largest `x[i] <= v` (the exact path for integer
/// data spanning fewer than [`EQ_HIST_BINS`] values); otherwise linear interpolation between
/// histogram bin centres `x`, as `np.interp` (clamped at both ends).
#[derive(Clone, Debug, PartialEq)]
pub struct EqTable {
    pub step: bool,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
}

impl EqTable {
    /// The cumulative share of `v`.
    pub fn apply(&self, v: f64) -> f64 {
        let (x, y) = (&self.x, &self.y);
        let n = x.len();
        if v.is_nan() {
            return f64::NAN;
        }
        if v <= x[0] {
            return y[0];
        }
        if v >= x[n - 1] {
            return y[n - 1];
        }
        // x[a] < v < x[n - 1]: the last index with x <= v.
        let a = x.partition_point(|&e| e <= v) - 1;
        if self.step {
            y[a]
        } else {
            y[a] + (y[a + 1] - y[a]) * (v - x[a]) / (x[a + 1] - x[a])
        }
    }
}

/// The colour normalization of one grid level: over every non-empty cell of the dataset at
/// `level` (the level the caller asked for, or a coarser one; see [`normalization`]), the span
/// of the values and the `eq_hist` table. Tiles shade with `span` for `linear`, `log` and
/// `cbrt`, and map values through `eq` for `eq_hist` with the colormap spanning
/// `eq.y[0]..=1`.
#[derive(Clone, Debug, PartialEq)]
pub struct Normalization {
    pub level: u32,
    pub cells: u64,
    pub span: Option<(f64, f64)>,
    pub eq: Option<EqTable>,
}

impl Normalization {
    /// The normalization of these non-empty cell values; `integer` for counts.
    pub fn from_values(level: u32, values: &[f64], integer: bool) -> Self {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in values {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        if values.is_empty() {
            return Self {
                level,
                cells: 0,
                span: None,
                eq: None,
            };
        }
        let total = values.len() as f64;
        let eq = if integer && hi - lo < EQ_HIST_BINS as f64 {
            let mut hist = vec![0u64; (hi - lo) as usize + 1];
            for &v in values {
                hist[(v - lo) as usize] += 1;
            }
            let (mut x, mut y, mut run) = (Vec::new(), Vec::new(), 0u64);
            for (k, &h) in hist.iter().enumerate() {
                if h > 0 {
                    run += h;
                    x.push(lo + k as f64);
                    y.push(run as f64 / total);
                }
            }
            EqTable { step: true, x, y }
        } else if hi == lo {
            EqTable {
                step: true,
                x: vec![lo],
                y: vec![1.0],
            }
        } else {
            let width = (hi - lo) / EQ_HIST_BINS as f64;
            let mut hist = vec![0u64; EQ_HIST_BINS];
            for &v in values {
                hist[(((v - lo) / width).floor() as usize).min(EQ_HIST_BINS - 1)] += 1;
            }
            let (mut x, mut y, mut run) = (Vec::new(), Vec::new(), 0u64);
            for (k, &h) in hist.iter().enumerate() {
                if h > 0 {
                    run += h;
                    x.push(lo + (k as f64 + 0.5) * width);
                    y.push(run as f64 / total);
                }
            }
            EqTable { step: false, x, y }
        };
        Self {
            level,
            cells: values.len() as u64,
            span: Some((lo, hi)),
            eq: Some(eq),
        }
    }
}

// The cell of (x, y) at `level`, or None outside the square.
#[inline]
fn cell_of(x: f64, y: f64, inv: f64, cells: i64) -> Option<(i64, i64)> {
    if !(x.is_finite() && y.is_finite()) {
        return None;
    }
    let c = ((x + HALF_WORLD) * inv).floor();
    let r = ((y + HALF_WORLD) * inv).floor();
    if c < 0.0 || r < 0.0 || c >= cells as f64 || r >= cells as f64 {
        return None;
    }
    Some((c as i64, r as i64))
}

/// The level a [`normalization`] asked for at `level` is counted at: the deepest at or above
/// it where the cells spanned by the points' extent (`cols` and `rows`, inclusive, at
/// `level`) number at most [`MAX_EXTENT_CELLS`].
pub fn stats_level(level: u32, cols: (i64, i64), rows: (i64, i64)) -> u32 {
    let mut l = level;
    let (mut c, mut r) = (cols, rows);
    while l > 0 && ((c.1 - c.0 + 1) as f64) * ((r.1 - r.0 + 1) as f64) > MAX_EXTENT_CELLS {
        l -= 1;
        c = (c.0 >> 1, c.1 >> 1);
        r = (r.0 >> 1, r.1 >> 1);
    }
    l
}

/// The [`Normalization`] of `reduction` over the points at grid `level`: every point (in Web
/// Mercator metres, those of `mask` only when given) is binned into the cells of the whole
/// square at that level, and the values of the non-empty cells make the span and `eq_hist`
/// table, exactly as one image of the whole dataset at that level would have them. Only the
/// non-empty cells are kept (sorted keys within the extent, not a grid), so the cost is one
/// sort of the points whatever the level. When the points' extent covers more than [`MAX_EXTENT_CELLS`] cells
/// (a dataset spanning the globe past level 18), the deepest level within that is used.
///
/// `count` counts the points (a values column is ignored); `sum`, `mean`, `min` and `max`
/// skip NaN values and leave a cell without any empty, as the aggregates do. Sums add in row
/// order within each cell.
pub fn normalization<T: Float>(
    x: &[T],
    y: &[T],
    values: Option<&[T]>,
    reduction: Reduction,
    level: u32,
    mask: Option<&Selection>,
    parallel: bool,
) -> Result<Normalization, Error> {
    crate::check_len("y", y.len(), x.len())?;
    if let Some(v) = values {
        crate::check_len("values", v.len(), x.len())?;
    }
    if let Some(m) = mask {
        crate::check_len("mask", m.len(), x.len())?;
    }
    if level > MAX_LEVEL {
        return Err(Error::Invalid(format!(
            "level must be at most {MAX_LEVEL}, got {level}"
        )));
    }
    let values = match (reduction, values) {
        (Reduction::Count, _) => None,
        (_, Some(v)) => Some(v),
        (r, None) => return Err(Error::Invalid(format!("{r} needs a values column"))),
    };
    let keep = |i: usize| mask.is_none_or(|m| m.get(i));
    let cells = 1i64 << (level + 8);
    let inv = 1.0 / cell_size(level);
    // The extent at `level`, to pick the level actually counted.
    let (mut c0, mut c1, mut r0, mut r1) = (i64::MAX, i64::MIN, i64::MAX, i64::MIN);
    for i in 0..x.len() {
        if !keep(i) {
            continue;
        }
        if let Some((c, r)) = cell_of(x[i].to_f64(), y[i].to_f64(), inv, cells) {
            c0 = c0.min(c);
            c1 = c1.max(c);
            r0 = r0.min(r);
            r1 = r1.max(r);
        }
    }
    if c0 > c1 {
        return Ok(Normalization {
            level,
            cells: 0,
            span: None,
            eq: None,
        });
    }
    let stats = stats_level(level, (c0, c1), (r0, r1));
    // Cell edges nest exactly across levels, so the extent at `stats` is the shifted one.
    let shift = level - stats;
    let (c0, c1, r0) = (c0 >> shift, c1 >> shift, r0 >> shift);
    let level = stats;
    let cells = 1i64 << (level + 8);
    let inv = 1.0 / cell_size(level);
    // Keys within the extent, which holds at most 2^53 cells; packing the absolute row and
    // column into 32 bits each would collide past level 24.
    let w = (c1 - c0 + 1) as u64;
    let key = |i: usize| -> Option<u64> {
        if !keep(i) {
            return None;
        }
        cell_of(x[i].to_f64(), y[i].to_f64(), inv, cells)
            .map(|(c, r)| (r - r0) as u64 * w + (c - c0) as u64)
    };
    let cell_values: Vec<f64> = match values {
        None => {
            let mut keys: Vec<u64> = (0..x.len()).filter_map(key).collect();
            sort_keys(&mut keys, parallel);
            let mut out = Vec::new();
            let mut i = 0;
            while i < keys.len() {
                let j = i + keys[i..].partition_point(|&k| k == keys[i]);
                out.push((j - i) as f64);
                i = j;
            }
            out
        }
        Some(v) => {
            let mut pairs: Vec<(u64, f64)> = (0..x.len())
                .filter_map(|i| key(i).map(|k| (k, v[i].to_f64())))
                .collect();
            sort_pairs(&mut pairs, parallel);
            let mut out = Vec::new();
            let mut i = 0;
            while i < pairs.len() {
                let k = pairs[i].0;
                let j = i + pairs[i..].partition_point(|p| p.0 == k);
                let (mut n, mut acc) = (0u64, f64::NAN);
                for &(_, val) in &pairs[i..j] {
                    if val.is_nan() {
                        continue;
                    }
                    acc = match (n, reduction) {
                        (0, _) => val,
                        (_, Reduction::Sum | Reduction::Mean) => acc + val,
                        (_, Reduction::Min) => acc.min(val),
                        (_, Reduction::Max) => acc.max(val),
                        (_, Reduction::Count) => unreachable!(),
                    };
                    n += 1;
                }
                if n > 0 {
                    out.push(if reduction == Reduction::Mean {
                        acc / n as f64
                    } else {
                        acc
                    });
                }
                i = j;
            }
            out
        }
    };
    Ok(Normalization::from_values(
        level,
        &cell_values,
        reduction == Reduction::Count,
    ))
}

fn sort_keys(keys: &mut [u64], parallel: bool) {
    #[cfg(feature = "parallel")]
    if parallel {
        use rayon::slice::ParallelSliceMut;
        keys.par_sort_unstable();
        return;
    }
    let _ = parallel;
    keys.sort_unstable();
}

// Stable, so values add in row order within a cell.
fn sort_pairs(pairs: &mut [(u64, f64)], parallel: bool) {
    #[cfg(feature = "parallel")]
    if parallel {
        use rayon::slice::ParallelSliceMut;
        pairs.par_sort_by_key(|p| p.0);
        return;
    }
    let _ = parallel;
    pairs.sort_by_key(|p| p.0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{aggregate, Canvas, Options};

    #[test]
    fn normalization_keeps_cells_apart_at_deep_levels() {
        for level in [25, 30] {
            let size = cell_size(level);
            for (x0, y0) in [(10.0, 10.0), (-1.0e6, 2.0e6), (1.5e7, -1.5e7)] {
                let x = [x0, x0, x0 + size, x0 + size];
                let y = [y0, y0 - size, y0, y0];
                let n = normalization(&x, &y, None, Reduction::Count, level, None, false).unwrap();
                assert_eq!(n.level, level);
                assert_eq!(n.cells, 3, "level {level} at ({x0}, {y0})");
                assert_eq!(n.span, Some((1.0, 2.0)));
            }
        }
    }

    #[test]
    fn edges_nest_across_levels() {
        for level in 0..MAX_LEVEL {
            for i in [-3i64, 0, 1, 77, 1 << 20, (1 << (level + 8)) - 1] {
                assert_eq!(edge(level, i).to_bits(), edge(level + 1, 2 * i).to_bits());
            }
        }
        assert_eq!(edge(0, 0), -HALF_WORLD);
        assert_eq!(edge(0, 256), HALF_WORLD);
    }

    #[test]
    fn tiles_and_grid() {
        let ((x0, x1), (y0, y1)) = tile_bounds(0, 0, 0).unwrap();
        assert_eq!(
            (x0, x1, y0, y1),
            (-HALF_WORLD, HALF_WORLD, -HALF_WORLD, HALF_WORLD)
        );
        // Tile 1/0/0 is the north-west quarter.
        let ((x0, x1), (y0, y1)) = tile_bounds(1, 0, 0).unwrap();
        assert_eq!((x0, x1, y0, y1), (-HALF_WORLD, 0.0, 0.0, HALF_WORLD));
        assert!(tile_bounds(2, 4, 0).is_err());
        assert_eq!(tile_level(3, 512).unwrap(), 4);
        let t = tile_grid(5, 7, 9, 512, 2).unwrap();
        let ((bx0, bx1), (by0, by1)) = tile_bounds(5, 7, 9).unwrap();
        assert_eq!((t.level, t.width(), t.height()), (6, 516, 516));
        assert_eq!((edge(6, t.cols.0 + 2), edge(6, t.cols.1 - 2)), (bx0, bx1));
        assert_eq!((edge(6, t.rows.0 + 2), edge(6, t.rows.1 - 2)), (by0, by1));
        // A tile snaps onto itself, at its own level and at a coarser one.
        let (xr, yr) = tile_bounds(18, 123_456, 98_765).unwrap();
        let g = snap(xr, yr, 18).unwrap();
        assert_eq!(
            (g.x_range(), g.y_range(), g.width(), g.height()),
            (xr, yr, 256, 256)
        );
        assert_eq!(map_grid(xr, yr, 256, 256).unwrap(), g);
        let g2 = map_grid(xr, yr, 512, 512).unwrap();
        assert_eq!((g2.level, g2.x_range(), g2.y_range()), (19, xr, yr));
        assert_eq!(snap(g2.x_range(), g2.y_range(), 19).unwrap(), g2);
        assert_eq!(
            tiles_covering(xr, yr, 18),
            Some(((123_456, 123_456), (98_765, 98_765)))
        );
        // A sliver narrower than the edge tolerance on a tile's west and south edges.
        let sliver = 1e-7 * cell_size(18);
        assert_eq!(
            tiles_covering((xr.0, xr.0 + sliver), (yr.0, yr.0 + sliver), 18),
            Some(((123_456, 123_456), (98_765, 98_765)))
        );
        let id = tile_id(18, 123_456, 98_765).unwrap();
        assert_eq!(tile_of_id(id).unwrap(), (18, 123_456, 98_765));
    }

    #[test]
    fn fractional_zoom_rounds_like_deckgl() {
        let res = |zoom: f64| WORLD / (256.0 * 2f64.powf(zoom));
        assert_eq!(grid_level(res(10.0)).unwrap(), 10);
        assert_eq!(grid_level(res(10.49)).unwrap(), 10);
        assert_eq!(grid_level(res(10.5)).unwrap(), 11);
        assert_eq!(grid_level(res(19.7)).unwrap(), 20);
        // A view at zoom 10.3, 900 px across, snaps to level 10 cells.
        let w = 900.0 * res(10.3);
        let g = map_grid((1000.0, 1000.0 + w), (-5000.0, -5000.0 + w * 0.6), 900, 540).unwrap();
        assert_eq!(g.level, 10);
        let (x0, x1) = g.x_range();
        assert!(x0 <= 1000.0 && x1 >= 1000.0 + w);
        let q = (x0 + HALF_WORLD) / cell_size(10);
        assert_eq!(q, q.round());
    }

    #[test]
    fn normalization_matches_a_whole_world_image() {
        let mut rnd = crate::test_rng::Xorshift(11);
        let n = 20_000;
        let (x, y, v): (Vec<f64>, Vec<f64>, Vec<f64>) = (0..n)
            .map(|_| {
                (
                    1.0e6 + 4.0e5 * rnd.normal(),
                    5.0e6 + 3.0e5 * rnd.normal(),
                    rnd.range(-1.0, 4.0),
                )
            })
            .fold((vec![], vec![], vec![]), |mut a, (p, q, r)| {
                a.0.push(p);
                a.1.push(q);
                a.2.push(r);
                a
            });
        let level = 4;
        let side = 1usize << (level + 8);
        let canvas = Canvas::new(
            (-HALF_WORLD, HALF_WORLD),
            (-HALF_WORLD, HALF_WORLD),
            side,
            side,
        )
        .unwrap();
        let opts = Options::default();
        let counts = aggregate(Reduction::Count, &x, &y, None, &canvas, &opts).unwrap();
        let mut want: Vec<f64> = counts
            .data
            .as_u32()
            .unwrap()
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| c as f64)
            .collect();
        let got = normalization(&x, &y, None, Reduction::Count, level, None, false).unwrap();
        want.sort_by(f64::total_cmp);
        assert_eq!(got.cells as usize, want.len());
        assert_eq!(got.span, Some((want[0], *want.last().unwrap())));
        let eq = got.eq.unwrap();
        assert!(eq.step);
        let below = |t: f64| want.iter().filter(|&&w| w <= t).count() as f64 / want.len() as f64;
        for &w in want.iter().step_by(37) {
            assert_eq!(eq.apply(w), below(w));
        }
        let par = normalization(&x, &y, Some(&v), Reduction::Mean, level, None, true).unwrap();
        let means = aggregate(Reduction::Mean, &x, &y, Some(&v), &canvas, &opts).unwrap();
        let mean_cells: Vec<f64> = means
            .data
            .as_f64()
            .unwrap()
            .iter()
            .copied()
            .filter(|m| !m.is_nan())
            .collect();
        let lo = mean_cells.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = mean_cells.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let (a, b) = par.span.unwrap();
        assert!((a - lo).abs() < 1e-12 && (b - hi).abs() < 1e-12);
        assert_eq!(par.cells as usize, mean_cells.len());
        assert!(!par.eq.unwrap().step);
        // A mask keeps only its rows.
        let mut mask = Selection::new(n);
        for i in (0..n).step_by(2) {
            mask.set(i, true);
        }
        let half =
            normalization(&x, &y, None, Reduction::Count, level, Some(&mask), false).unwrap();
        assert!(half.cells < got.cells);
    }

    #[test]
    fn extent_caps_the_level() {
        let x = [-HALF_WORLD + 1.0, HALF_WORLD - 1.0];
        let y = [-HALF_WORLD + 1.0, HALF_WORLD - 1.0];
        let n = normalization(&x, &y, None, Reduction::Count, 24, None, false).unwrap();
        assert_eq!(n.level, 18);
        let local = normalization(
            &[10.0, 11.0],
            &[10.0, 11.0],
            None,
            Reduction::Count,
            24,
            None,
            false,
        )
        .unwrap();
        assert_eq!(local.level, 24);
        let empty = normalization::<f64>(&[], &[], None, Reduction::Count, 3, None, false).unwrap();
        assert_eq!((empty.cells, empty.span), (0, None));
    }
}
