//! Quantized coordinates: 16 bits per axis over the data extent, 4 bytes per point.
//!
//! [`quantize`] maps each coordinate to a code `q` in `0..=65534` with
//! `v ≈ origin + q * step`, where `origin` is the finite minimum and `step` the smallest `f32`
//! with 8 significant bits and `65534 * step >= extent` (at most 0.8% coarser than
//! `extent / 65534`). The dequantized offset of a code is `f32(q) * step`, which is exact
//! (16 + 8 bits), so this crate, the WGSL kernels and datashader.js compute the same bits
//! whatever a compiler fuses. A point is then binned with the browser rule ([`Axis::browser`]) on that
//! offset, so a quantized aggregate is exactly the float32 aggregate of the dequantized
//! coordinates ([`Quantized::dequantize`]). Against the original coordinates a point moves by
//! at most about `step / 2`, so with `s` steps per pixel at most a `1 / s` share of the points
//! on each axis lies close enough to a bin edge to change bins.
//!
//! Deep zooms refine: the code space is split into 256 x 256 tiles by the high byte of each
//! code, and when a view has fewer than a given number of steps per pixel
//! ([`Quantized::needs_refinement`]) the hosts fetch the full-precision coordinates of the
//! rows in its [`visible_tiles`](Quantized::visible_tiles) and bin those rows like a
//! full-precision upload. Every point whose original or dequantized coordinate lies in the
//! view is in a visible tile, so a refined view bins exactly like the full-precision data.
//!
//! Each point is one `u32`, `qx | qy << 16`; [`MISSING`] on either axis marks a NaN or
//! infinite coordinate, which the kernels drop as they drop NaN.

use crate::{Axis, Canvas, CategoricalGrid, Error, Float, Grid, Options, Reduction};

/// Code of a missing (NaN or infinite) coordinate.
pub const MISSING: u16 = 0xFFFF;
/// Largest code of a finite coordinate.
pub const MAX_CODE: u16 = 0xFFFE;
/// Codes per tile edge are `1 << TILE_SHIFT`.
pub const TILE_SHIFT: u32 = 8;
/// Tiles along each axis.
pub const TILES_PER_AXIS: u32 = 1 << (16 - TILE_SHIFT);
/// Total number of tiles; tile ids are `ty * TILES_PER_AXIS + tx`.
pub const TILES: u32 = TILES_PER_AXIS * TILES_PER_AXIS;
/// Default for [`Quantized::needs_refinement`]: refine below 8 quantization steps per pixel,
/// where at most about 1 in 16 points per axis can land one bin away.
pub const DEFAULT_MIN_STEPS: f64 = 8.0;

/// Quantized point coordinates; see the [module docs](self).
#[derive(Clone, Debug, PartialEq)]
pub struct Quantized {
    origin: (f64, f64),
    step: (f32, f32),
    xy: Vec<u32>,
}

/// Low mantissa bits cleared in a step, leaving 8 significant bits: `q * step` then needs at
/// most 16 + 8 bits and is exact in `f32`.
const STEP_LOW_BITS: u32 = 16;

/// Smallest `f32` with 8 significant bits and `MAX_CODE * step >= extent`, so every code fits
/// and every dequantized offset is exact.
fn step_for(extent: f64) -> f32 {
    if extent.is_nan() || extent <= 0.0 {
        return 1.0;
    }
    let want = extent / MAX_CODE as f64;
    let low = (1u32 << STEP_LOW_BITS) - 1;
    let mut b = (want as f32).to_bits();
    if b & low != 0 {
        b = (b | low) + 1;
    }
    while (f32::from_bits(b) as f64) * (MAX_CODE as f64) < extent {
        b += low + 1;
    }
    f32::from_bits(b)
}

fn finite_range<T: Float>(v: &[T]) -> Option<(f64, f64)> {
    v.iter().fold(None, |acc, &v| {
        let v = v.to_f64();
        if !v.is_finite() {
            return acc;
        }
        Some(match acc {
            None => (v, v),
            Some((lo, hi)) => (lo.min(v), hi.max(v)),
        })
    })
}

/// The code of `v` nearest to its dequantized value.
#[inline]
fn code(v: f64, origin: f64, step: f32) -> u16 {
    if !v.is_finite() {
        return MISSING;
    }
    let q = ((v - origin) / step as f64).round();
    q.clamp(0.0, MAX_CODE as f64) as u16
}

/// Dequantized `f32` offset from the origin of code `q`, or NaN for [`MISSING`].
#[inline(always)]
pub fn offset(q: u16, step: f32) -> f32 {
    if q == MISSING {
        f32::NAN
    } else {
        q as f32 * step
    }
}

/// Quantizes `x` and `y` over their finite extent. Fails if the slices differ in length.
pub fn quantize<T: Float>(x: &[T], y: &[T]) -> Result<Quantized, Error> {
    crate::check_len("y", y.len(), x.len())?;
    let (xr, yr) = (finite_range(x), finite_range(y));
    let origin = (xr.map_or(0.0, |r| r.0), yr.map_or(0.0, |r| r.0));
    let step = (
        step_for(xr.map_or(0.0, |r| r.1 - r.0)),
        step_for(yr.map_or(0.0, |r| r.1 - r.0)),
    );
    if !(step.0.is_finite() && step.1.is_finite()) {
        return Err(Error::Invalid(format!(
            "the extent of the coordinates is too large to quantize (step {step:?})"
        )));
    }
    let xy = x
        .iter()
        .zip(y)
        .map(|(&a, &b)| {
            let qx = code(a.to_f64(), origin.0, step.0);
            let qy = code(b.to_f64(), origin.1, step.1);
            if qx == MISSING || qy == MISSING {
                u32::MAX
            } else {
                qx as u32 | (qy as u32) << 16
            }
        })
        .collect();
    Ok(Quantized { origin, step, xy })
}

/// One occupied slippy-map tile. Rows index the original columns, including
/// values, categories and full-precision coordinates for refinement.
#[derive(Debug)]
pub struct MercatorTile {
    pub column: u32,
    pub row: u32,
    pub rows: Vec<usize>,
    pub points: Quantized,
}

/// Quantize Web Mercator metres independently in each tile at `zoom`.
/// Tile rows count from the north, codes from the south. Missing points and
/// coordinates outside the Web Mercator square are omitted.
pub fn quantize_mercator(x: &[f64], y: &[f64], zoom: u32) -> Result<Vec<MercatorTile>, Error> {
    use crate::projection::HALF_WORLD;
    use std::collections::BTreeMap;

    crate::check_len("y", y.len(), x.len())?;
    if zoom > 30 {
        return Err(Error::Invalid("zoom must be in 0..=30".into()));
    }
    let n = 1u32 << zoom;
    let size = 2.0 * HALF_WORLD / n as f64;
    let step = step_for(size);
    let index = |v: f64| (((v + HALF_WORLD) / size) as u32).min(n - 1);
    let mut tiles = BTreeMap::new();
    for (i, (&a, &b)) in x.iter().zip(y).enumerate() {
        if !(a.abs() <= HALF_WORLD && b.abs() <= HALF_WORLD) {
            continue;
        }
        let (column, row) = (index(a), index(-b));
        let tile = tiles.entry((row, column)).or_insert_with(|| MercatorTile {
            column,
            row,
            rows: Vec::new(),
            points: Quantized {
                origin: (
                    column as f64 * size - HALF_WORLD,
                    HALF_WORLD - (row + 1) as f64 * size,
                ),
                step: (step, step),
                xy: Vec::new(),
            },
        });
        let (ox, oy) = tile.points.origin;
        tile.rows.push(i);
        tile.points
            .xy
            .push(code(a, ox, step) as u32 | (code(b, oy, step) as u32) << 16);
    }
    Ok(tiles.into_values().collect())
}

#[test]
fn mercator_tiles_are_independent() {
    let (x, y) = crate::Projection::WebMercator
        .project(&[-120., 120., -120.000001, f64::NAN], &[45.; 4], false)
        .unwrap();
    let tiles = quantize_mercator(&x, &y, 18).unwrap();
    assert_eq!(tiles.len(), 2);
    assert_eq!(tiles[0].rows, [0, 2]);
    assert_eq!(tiles[1].rows, [1]);
    for tile in tiles {
        let q = tile.points;
        assert!(q.step().0 < 0.003);
        let (dx, dy) = q.dequantize();
        for (i, source) in tile.rows.into_iter().enumerate() {
            assert!((x[source] - q.origin().0 - dx[i] as f64).abs() <= q.step().0 as f64 / 2.);
            assert!((y[source] - q.origin().1 - dy[i] as f64).abs() <= q.step().1 as f64 / 2.);
        }
    }
}

impl Quantized {
    /// Quantized points from their parts, e.g. as received from a server. Fails if the origin
    /// is not finite or a step is not finite and positive.
    pub fn from_parts(origin: (f64, f64), step: (f32, f32), xy: Vec<u32>) -> Result<Self, Error> {
        let ok_step = |s: f32| s.is_finite() && s > 0.0;
        if !(origin.0.is_finite() && origin.1.is_finite() && ok_step(step.0) && ok_step(step.1)) {
            return Err(Error::Invalid(format!(
                "quantization origin {origin:?} and step {step:?} must be finite, step positive"
            )));
        }
        Ok(Self { origin, step, xy })
    }

    pub fn len(&self) -> usize {
        self.xy.len()
    }

    pub fn is_empty(&self) -> bool {
        self.xy.is_empty()
    }

    /// The `f64` coordinate of code 0 on each axis.
    pub fn origin(&self) -> (f64, f64) {
        self.origin
    }

    /// Data units per code on each axis.
    pub fn step(&self) -> (f32, f32) {
        self.step
    }

    /// One `qx | qy << 16` word per point.
    pub fn codes(&self) -> &[u32] {
        &self.xy
    }

    /// Codes of point `i`, `(qx, qy)`.
    #[inline(always)]
    pub fn code(&self, i: usize) -> (u16, u16) {
        let w = self.xy[i];
        (w as u16, (w >> 16) as u16)
    }

    /// The `f32` offsets from [`origin`](Self::origin) that the kernels bin, NaN for missing
    /// points.
    pub fn dequantize(&self) -> (Vec<f32>, Vec<f32>) {
        (0..self.len())
            .map(|i| {
                let (qx, qy) = self.code(i);
                if qx == MISSING || qy == MISSING {
                    (f32::NAN, f32::NAN)
                } else {
                    (offset(qx, self.step.0), offset(qy, self.step.1))
                }
            })
            .unzip()
    }

    /// The canvas that bins the dequantized offsets: [`Canvas::browser`] at the origin.
    pub fn canvas(
        &self,
        x_range: (f64, f64),
        y_range: (f64, f64),
        width: usize,
        height: usize,
    ) -> Result<Canvas, Error> {
        Canvas::browser(x_range, y_range, width, height, self.origin)
    }

    /// Quantization steps per pixel of `canvas` on each axis.
    pub fn steps_per_pixel(&self, canvas: &Canvas) -> (f64, f64) {
        let per = |a: &Axis, s: f32| 1.0 / (a.scale() * s as f64);
        (per(canvas.x(), self.step.0), per(canvas.y(), self.step.1))
    }

    /// Whether `canvas` has fewer than `min_steps` steps per pixel on either axis, so its
    /// visible tiles should be refined.
    pub fn needs_refinement(&self, canvas: &Canvas, min_steps: f64) -> bool {
        let (sx, sy) = self.steps_per_pixel(canvas);
        sx < min_steps || sy < min_steps
    }

    /// Inclusive range of tile columns (or rows) on one axis that can hold a point whose
    /// original or dequantized coordinate lies in `[lo, hi]`; `None` if no code can.
    fn tile_span(lo: f64, hi: f64, origin: f64, step: f32) -> Option<(u32, u32)> {
        // A code is within about step / 2 of both values, so one code of slack on each side
        // covers the original coordinates; one more covers the f32 rounding of the offsets.
        let a = ((lo - origin) / step as f64).floor() - 2.0;
        let b = ((hi - origin) / step as f64).ceil() + 2.0;
        if b < 0.0 || a > MAX_CODE as f64 || a.is_nan() || b.is_nan() {
            return None;
        }
        let a = a.max(0.0) as u32;
        let b = b.min(MAX_CODE as f64) as u32;
        Some((a >> TILE_SHIFT, b >> TILE_SHIFT))
    }

    /// Ids of the tiles that can hold a point binned on `canvas`, in increasing order.
    pub fn visible_tiles(&self, canvas: &Canvas) -> Vec<u32> {
        let (x, y) = (canvas.x(), canvas.y());
        let (Some((x0, x1)), Some((y0, y1))) = (
            Self::tile_span(x.lo(), x.hi(), self.origin.0, self.step.0),
            Self::tile_span(y.lo(), y.hi(), self.origin.1, self.step.1),
        ) else {
            return Vec::new();
        };
        (y0..=y1)
            .flat_map(|ty| (x0..=x1).map(move |tx| ty * TILES_PER_AXIS + tx))
            .collect()
    }

    /// Tile id of point `i`, or `None` if it is missing.
    #[inline(always)]
    pub fn tile_of(&self, i: usize) -> Option<u32> {
        let (qx, qy) = self.code(i);
        if qx == MISSING || qy == MISSING {
            return None;
        }
        Some(tile_id(qx, qy))
    }

    /// Rows in any of `tiles`, in increasing order. Ids past [`TILES`] are ignored.
    pub fn tile_rows(&self, tiles: &[u32]) -> Vec<u32> {
        let set = TileSet::from_ids(tiles);
        (0..self.len())
            .filter(|&i| self.tile_of(i).is_some_and(|t| set.contains(t)))
            .map(|i| i as u32)
            .collect()
    }
}

/// Tile id of a pair of codes.
#[inline(always)]
pub fn tile_id(qx: u16, qy: u16) -> u32 {
    ((qy as u32) >> TILE_SHIFT) * TILES_PER_AXIS + ((qx as u32) >> TILE_SHIFT)
}

/// A set of tile ids as a bitmask: bit `t & 31` of word `t >> 5`, the layout the WGSL
/// kernels read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileSet {
    words: Vec<u32>,
}

impl Default for TileSet {
    fn default() -> Self {
        Self::new()
    }
}

impl TileSet {
    /// Words in the bitmask.
    pub const WORDS: usize = (TILES / 32) as usize;

    pub fn new() -> Self {
        Self {
            words: vec![0; Self::WORDS],
        }
    }

    pub fn from_ids(ids: &[u32]) -> Self {
        let mut s = Self::new();
        ids.iter().for_each(|&t| s.insert(t));
        s
    }

    /// Adds tile `t`; ids past [`TILES`] are ignored.
    pub fn insert(&mut self, t: u32) {
        if t < TILES {
            self.words[(t >> 5) as usize] |= 1 << (t & 31);
        }
    }

    pub fn contains(&self, t: u32) -> bool {
        t < TILES && self.words[(t >> 5) as usize] >> (t & 31) & 1 != 0
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }
}

/// Aggregates quantized points over a view: the float32 aggregate of the dequantized
/// coordinates, binned with [`Quantized::canvas`].
pub fn aggregate<T: Float>(
    reduction: Reduction,
    points: &Quantized,
    values: Option<&[T]>,
    canvas: &Canvas,
    options: &Options,
) -> Result<Grid, Error> {
    let (x, y) = points.dequantize();
    match values {
        Some(v) => {
            let v: Vec<f32> = v.iter().map(|v| v.to_f64() as f32).collect();
            crate::aggregate(reduction, &x, &y, Some(&v), canvas, options)
        }
        None => crate::aggregate::<f32>(reduction, &x, &y, None, canvas, options),
    }
}

/// [`count_cat`](crate::count_cat) of quantized points; see [`aggregate`].
pub fn count_cat(
    points: &Quantized,
    codes: &[i32],
    ncat: usize,
    canvas: &Canvas,
    options: &Options,
) -> Result<CategoricalGrid, Error> {
    let (x, y) = points.dequantize();
    crate::count_cat(&x, &y, codes, ncat, canvas, options)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_covers_extent_and_products_are_exact() {
        for extent in [1.0, 3.7, 1e-6, 12345.678, 1e30, 65534.0] {
            let s = step_for(extent);
            assert_eq!(s.to_bits() & ((1 << STEP_LOW_BITS) - 1), 0);
            assert!(MAX_CODE as f64 * s as f64 >= extent, "{extent}");
            assert!(
                (s as f64) < extent / MAX_CODE as f64 * 1.008,
                "{extent}: {s}"
            );
            for q in [1u16, 255, 4097, 40000, MAX_CODE] {
                assert_eq!(offset(q, s) as f64, q as f64 * s as f64, "{extent} {q}");
            }
        }
        assert_eq!(step_for(0.0), 1.0);
    }

    #[test]
    fn extents_past_f32_steps_are_refused() {
        assert!(quantize(&[-1e300, 1e300], &[0.0, 1.0]).is_err());
        assert!(quantize(&[0.0, 1e38], &[0.0, 1.0]).is_ok());
    }

    #[test]
    fn codes_round_trip_within_half_a_step() {
        let x: Vec<f64> = (0..1000).map(|i| -5.0 + i as f64 * 0.0137).collect();
        let y: Vec<f64> = (0..1000).map(|i| 1e6 + (i as f64).sin()).collect();
        let q = quantize(&x, &y).unwrap();
        let (dx, dy) = q.dequantize();
        let (sx, sy) = q.step();
        for i in 0..x.len() {
            let ex = (q.origin().0 + dx[i] as f64 - x[i]).abs();
            let ey = (q.origin().1 + dy[i] as f64 - y[i]).abs();
            assert!(ex <= 0.5001 * sx as f64, "{i}: {ex}");
            assert!(ey <= 0.5001 * sy as f64, "{i}: {ey}");
        }
        assert_eq!(q.code(0).0, 0);
    }

    #[test]
    fn non_finite_points_are_missing() {
        let q = quantize(
            &[0.0, f64::NAN, 1.0, f64::INFINITY],
            &[0.0, 1.0, f64::NAN, 1.0],
        )
        .unwrap();
        assert_eq!(q.codes()[0], 0);
        assert_eq!(&q.codes()[1..], &[u32::MAX; 3]);
        assert_eq!(q.tile_of(1), None);
        let (dx, _) = q.dequantize();
        assert!(dx[1].is_nan());
    }

    #[test]
    fn tile_set_bits() {
        let s = TileSet::from_ids(&[0, 33, TILES - 1, TILES]);
        assert!(s.contains(0) && s.contains(33) && s.contains(TILES - 1));
        assert!(!s.contains(1) && !s.contains(TILES));
        assert_eq!(s.words()[1], 2);
    }

    #[test]
    fn tile_set_default_matches_new() {
        let mut s = TileSet::default();
        assert_eq!(s, TileSet::new());
        assert_eq!(s.words().len(), TileSet::WORDS);
        s.insert(0);
        assert!(s.contains(0));
    }
}
