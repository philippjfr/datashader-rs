//! Filled polygons on linear axes, following datashader's `glyphs/polygon.py`.
//!
//! Each polygon (each part of a multipolygon) is filled on its own: its pixel bounding box is
//! scanned and a pixel is inside when the nonzero winding number of its centre is nonzero,
//! counting every ring of the part. Unlike datashader, each shell is drawn as if wound
//! counterclockwise and each hole clockwise (by signed area), so the fill, including pixel
//! centres exactly on an edge, does not depend on how the rings are wound and holes cut out
//! (<https://github.com/holoviz/datashader/issues/1580>); polygons oriented that way fill
//! exactly as in datashader. Overlapping parts of one multipolygon contribute twice. A part
//! whose bounding box is one pixel wide or high draws that whole column or row of its box.

use std::ops::Range;

use crate::geometry::{Offsets, Vertices};
use crate::glyph::Glyph;
use crate::{Canvas, Error, Float};

/// GeoArrow polygons or multipolygons. Use with [crate::glyph::aggregate] or
/// [crate::glyph::count_cat]; each row is one polygon or multipolygon. Rings may be wound
/// either way; they are filled as if shells wound counterclockwise and holes clockwise. An
/// unclosed ring has no closing edge. Parts with no vertices or a non-finite vertex are
/// skipped.
pub struct Polygons<'a, T> {
    vertices: Vertices<'a, T>,
    rings: Offsets<'a>,
    polygons: Offsets<'a>,
    multipolygons: Option<Offsets<'a>>,
    rows: usize,
}

impl<'a, T: Float> Polygons<'a, T> {
    /// Polygon `i` has rings `polygons[i]..polygons[i + 1]`, the first of them its shell, and
    /// ring `r` has vertices `rings[r]..rings[r + 1]`.
    pub fn new(
        vertices: Vertices<'a, T>,
        rings: Offsets<'a>,
        polygons: Offsets<'a>,
    ) -> Result<Self, Error> {
        let n = rings.validate(vertices.len())?;
        Ok(Self {
            vertices,
            rings,
            polygons,
            multipolygons: None,
            rows: polygons.validate(n)?,
        })
    }

    /// Multipolygon `i` has polygons `multipolygons[i]..multipolygons[i + 1]`, laid out as for
    /// [`Polygons::new`].
    pub fn multi(
        vertices: Vertices<'a, T>,
        rings: Offsets<'a>,
        polygons: Offsets<'a>,
        multipolygons: Offsets<'a>,
    ) -> Result<Self, Error> {
        let n = polygons.validate(rings.validate(vertices.len())?)?;
        Ok(Self {
            vertices,
            rings,
            polygons,
            multipolygons: Some(multipolygons),
            rows: multipolygons.validate(n)?,
        })
    }

    fn parts(&self, rows: Range<usize>) -> Range<usize> {
        match self.multipolygons {
            Some(m) => m.at(rows.start)..m.at(rows.end),
            None => rows,
        }
    }
}

impl<T: Float> Glyph for Polygons<'_, T> {
    fn rows(&self) -> usize {
        self.rows
    }

    fn work(&self) -> usize {
        let parts = self.parts(0..self.rows);
        let (a, b) = (self.polygons.at(parts.start), self.polygons.at(parts.end));
        self.rings.at(b) - self.rings.at(a)
    }

    fn draw(&self, canvas: &Canvas, rows: Range<usize>, mut emit: impl FnMut(usize, usize)) {
        let mut scratch = Scratch::default();
        for i in rows {
            for p in self.parts(i..i + 1) {
                let rings = self.polygons.at(p)..self.polygons.at(p + 1);
                self.fill(canvas, rings, &mut scratch, |c| emit(i, c));
            }
        }
    }
}

// Edge endpoints in centred pixel coordinates, lower y first. Datashader keeps them in
// float32 arrays, which decides the ties below.
#[derive(Clone, Copy)]
struct Edge {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    up: bool,
}

#[derive(Default)]
struct Scratch {
    edges: Vec<Edge>,
    active: Vec<u32>,
    winding: Vec<i32>,
}

impl<T: Float> Polygons<'_, T> {
    fn fill(
        &self,
        canvas: &Canvas,
        rings: Range<usize>,
        scratch: &mut Scratch,
        mut emit: impl FnMut(usize),
    ) {
        let vertices = self.rings.at(rings.start)..self.rings.at(rings.end);
        if vertices.is_empty() {
            return;
        }
        let (mut xmin, mut xmax) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);
        for j in vertices {
            let (x, y) = self.vertices.at(j);
            if !(x.is_finite() && y.is_finite()) {
                return;
            }
            (xmin, xmax) = (xmin.min(x), xmax.max(x));
            (ymin, ymax) = (ymin.min(y), ymax.max(y));
        }
        let (ax, ay) = (canvas.x(), canvas.y());
        let (cxmin, cxmax) = ax.clip_bounds();
        let (cymin, cymax) = ay.clip_bounds();
        if xmax < cxmin || xmin > cxmax || ymax < cymin || ymin > cymax {
            return;
        }
        let x0 = ax.clipped_pixel(xmin.max(cxmin));
        let y0 = ay.clipped_pixel(ymin.max(cymin));
        let x1 = ax.clipped_pixel(xmax.min(cxmax)) + 1;
        let y1 = ay.clipped_pixel(ymax.min(cymax)) + 1;
        let width = canvas.width();
        if x1 - x0 == 1 || y1 - y0 == 1 {
            for yi in y0..y1 {
                for xi in x0..x1 {
                    emit(yi * width + xi);
                }
            }
            return;
        }

        let edges = &mut scratch.edges;
        edges.clear();
        let shell = rings.start;
        for r in rings {
            let ring = self.rings.at(r)..self.rings.at(r + 1);
            if ring.is_empty() {
                continue;
            }
            let first = edges.len();
            let o = self.vertices.at(ring.start);
            let mut area = 0.0;
            for k in ring.start..ring.end.saturating_sub(1) {
                let (a, b) = (self.vertices.at(k), self.vertices.at(k + 1));
                area += (a.0 - o.0) * (b.1 - o.1) - (b.0 - o.0) * (a.1 - o.1);
                let (ax0, ay0) = (ax.centred(a.0), ay.centred(a.1));
                let (bx0, by0) = (ax.centred(b.0), ay.centred(b.1));
                let edge = |(x0, y0): (f64, f64), (x1, y1): (f64, f64), up| Edge {
                    x0: x0 as f32,
                    y0: y0 as f32,
                    x1: x1 as f32,
                    y1: y1 as f32,
                    up,
                };
                // Horizontal edges are skipped before rounding to float32.
                if by0 > ay0 {
                    edges.push(edge((ax0, ay0), (bx0, by0), true));
                } else if by0 < ay0 {
                    edges.push(edge((bx0, by0), (ax0, ay0), false));
                }
            }
            // Each ring is drawn as datashader draws it once the shell winds counterclockwise
            // and every hole clockwise (by signed area, as spatialpandas orients polygons), so
            // neither the holes nor the tie rule in `cut` depend on how the input winds.
            // Zero-area rings keep their direction.
            if !area.is_finite() || area.abs() < TINY_AREA {
                area = self.rescaled_area(ring);
            }
            if (r == shell && area < 0.0) || (r != shell && area > 0.0) {
                for e in &mut edges[first..] {
                    e.up = !e.up;
                }
            }
        }
        edges.sort_unstable_by(|a, b| a.y0.total_cmp(&b.y0));

        let active = &mut scratch.active;
        active.clear();
        let winding = &mut scratch.winding;
        winding.clear();
        winding.resize(x1 - x0 + 1, 0);
        let mut next = 0;
        for yi in y0..y1 {
            let y = yi as f64;
            // An edge counts for rows above its lower end, up to and including its upper end.
            while next < edges.len() && (edges[next].y0 as f64) < y {
                active.push(next as u32);
                next += 1;
            }
            active.retain(|&e| edges[e as usize].y1 as f64 >= y);
            if active.is_empty() {
                continue;
            }
            for &e in active.iter() {
                let edge = &edges[e as usize];
                let w = if edge.up { 1 } else { -1 };
                winding[0] += w;
                winding[cut(edge, y, x0, x1) - x0] -= w;
            }
            let mut w = 0;
            for xi in x0..x1 {
                w += winding[xi - x0];
                winding[xi - x0] = 0;
                if w != 0 {
                    emit(yi * width + xi);
                }
            }
            winding[x1 - x0] = 0;
        }
    }
}

// Below this a ring's area may have lost its sign to underflow, so it is recomputed.
const TINY_AREA: f64 = 1e-250;

impl<T: Float> Polygons<'_, T> {
    /// The ring's shoelace signed area with its coordinates scaled by a power of two that
    /// brings its extent near 1, so the products neither underflow nor overflow. Scaling by
    /// a power of two keeps the sign; zero only when the ring has no area.
    fn rescaled_area(&self, ring: Range<usize>) -> f64 {
        let (mut xmin, mut xmax) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);
        for k in ring.clone() {
            let (x, y) = self.vertices.at(k);
            (xmin, xmax) = (xmin.min(x), xmax.max(x));
            (ymin, ymax) = (ymin.min(y), ymax.max(y));
        }
        // Halved so the extent of a ring spanning the whole float range stays finite.
        let span = (0.5 * xmax - 0.5 * xmin).max(0.5 * ymax - 0.5 * ymin);
        if span == 0.0 {
            return 0.0;
        }
        let s = 2f64.powi(-(span.log2().floor() as i32).clamp(-1000, 1000));
        let o = self.vertices.at(ring.start);
        // Scale before subtracting when shrinking, so huge deltas cannot overflow.
        let d = |a: f64, b: f64| if s < 1.0 { a * s - b * s } else { (a - b) * s };
        let mut area = 0.0;
        for k in ring.start..ring.end.saturating_sub(1) {
            let (a, b) = (self.vertices.at(k), self.vertices.at(k + 1));
            area += d(a.0, o.0) * d(b.1, o.1) - d(b.0, o.0) * d(a.1, o.1);
        }
        area
    }
}

/// The first pixel column in `x0..x1` at which datashader stops counting `edge` for row `y`:
/// left of it the edge lies to the right of the pixel centre. Datashader tests each pixel in
/// turn and drops the edge for the rest of the row at the first failure; that test is
/// reproduced exactly, after skipping the pixels that pass for certain.
#[inline]
fn cut(edge: &Edge, y: f64, x0: usize, x1: usize) -> usize {
    let (ex0, ey0, ex1, ey1) = (
        edge.x0 as f64,
        edge.y0 as f64,
        edge.x1 as f64,
        edge.y1 as f64,
    );
    let lo = ex0.min(ex1);
    // Pixels up to the edge's left end pass without the cross product.
    let mut xi = if lo < x0 as f64 {
        x0
    } else if lo >= x1 as f64 {
        return x1;
    } else {
        lo as usize + 1
    };
    // Two pixels or more left of the crossing, the cross product is negative even with
    // rounding, as long as the coordinates stay far below 1/epsilon.
    if ex0.abs().max(ex1.abs()) < 1e12 {
        let crossing = ex0 + (y - ey0) * (ex1 - ex0) / (ey1 - ey0);
        let skip = crossing.floor() - 2.0;
        if skip > xi as f64 {
            xi = (skip as usize).min(x1);
        }
    }
    while xi < x1 {
        let x = xi as f64;
        if ex0 < x && ex1 < x {
            return xi;
        }
        if !(x <= ex0 && x <= ex1) {
            let (ax, ay) = (ex0 - x, ey0 - y);
            let (bx, by) = (ex1 - x, ey1 - y);
            let bxa = bx * ay - by * ax;
            if !(bxa < 0.0 || (bxa == 0.0 && edge.up)) {
                return xi;
            }
        }
        xi += 1;
    }
    x1
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Winds each shell counterclockwise and each hole clockwise by shoelace area, as
    /// spatialpandas orients polygons before datashader draws them.
    fn oriented(xy: &[f64], rings: &[usize]) -> Vec<f64> {
        let area = |r: usize| {
            let pts: Vec<(f64, f64)> = (rings[r]..rings[r + 1])
                .map(|j| (xy[2 * j], xy[2 * j + 1]))
                .collect();
            let o = pts.first().copied().unwrap_or_default();
            pts.windows(2)
                .map(|w| (w[0].0 - o.0) * (w[1].1 - o.1) - (w[1].0 - o.0) * (w[0].1 - o.1))
                .sum::<f64>()
        };
        let mut out = xy.to_vec();
        for r in 0..rings.len() - 1 {
            if (r == 0 && area(r) < 0.0) || (r > 0 && area(r) > 0.0) {
                for (k, j) in (rings[r]..rings[r + 1]).rev().enumerate() {
                    out[2 * (rings[r] + k)] = xy[2 * j];
                    out[2 * (rings[r] + k) + 1] = xy[2 * j + 1];
                }
            }
        }
        out
    }

    // datashader's draw_polygon loop as written: every edge for every pixel of the box.
    fn reference(canvas: &Canvas, xy: &[f64], rings: &[usize]) -> Vec<usize> {
        let at = |j: usize| (xy[2 * j], xy[2 * j + 1]);
        let verts = rings[0]..rings[rings.len() - 1];
        let (ax, ay) = (canvas.x(), canvas.y());
        let mut out = vec![];
        if verts.is_empty() {
            return out;
        }
        let xs = verts.clone().map(|j| at(j).0);
        let ys = verts.clone().map(|j| at(j).1);
        let (xmin, xmax) = (
            xs.clone().fold(f64::INFINITY, f64::min),
            xs.fold(f64::NEG_INFINITY, f64::max),
        );
        let (ymin, ymax) = (
            ys.clone().fold(f64::INFINITY, f64::min),
            ys.fold(f64::NEG_INFINITY, f64::max),
        );
        let (cx, cy) = (ax.clip_bounds(), ay.clip_bounds());
        if xmax < cx.0 || xmin > cx.1 || ymax < cy.0 || ymin > cy.1 {
            return out;
        }
        let (sx, sy) = (
            ax.clipped_pixel(xmin.max(cx.0)),
            ay.clipped_pixel(ymin.max(cy.0)),
        );
        let (ex, ey) = (
            ax.clipped_pixel(xmax.min(cx.1)) + 1,
            ay.clipped_pixel(ymax.min(cy.1)) + 1,
        );
        let w = canvas.width();
        if ex - sx == 1 || ey - sy == 1 {
            for yi in sy..ey {
                for xi in sx..ex {
                    out.push(yi * w + xi);
                }
            }
            return out;
        }
        let mut edges = vec![];
        for r in 0..rings.len() - 1 {
            for k in rings[r]..rings[r + 1].saturating_sub(1) {
                let (a, b) = (at(k), at(k + 1));
                let (x0, y0, x1, y1) = (
                    ax.centred(a.0),
                    ay.centred(a.1),
                    ax.centred(b.0),
                    ay.centred(b.1),
                );
                if y1 > y0 {
                    edges.push([x0 as f32, y0 as f32, x1 as f32, y1 as f32, 1.0]);
                } else if y1 < y0 {
                    edges.push([x1 as f32, y1 as f32, x0 as f32, y0 as f32, -1.0]);
                }
            }
        }
        for yi in sy..ey {
            let mut eligible = vec![true; edges.len()];
            for xi in sx..ex {
                let mut winding = 0;
                for (e, edge) in edges.iter().enumerate() {
                    if !eligible[e] {
                        continue;
                    }
                    let [x0, y0, x1, y1, inc] = edge.map(|v| v as f64);
                    let (x, y) = (xi as f64, yi as f64);
                    if y0 >= y || y1 < y || (x0 < x && x1 < x) {
                        eligible[e] = false;
                        continue;
                    }
                    if x <= x0 && x <= x1 {
                        winding += inc as i32;
                    } else {
                        let bxa = (x1 - x) * (y0 - y) - (y1 - y) * (x0 - x);
                        if bxa < 0.0 || (bxa == 0.0 && inc > 0.0) {
                            winding += inc as i32;
                        } else {
                            eligible[e] = false;
                        }
                    }
                }
                if winding != 0 {
                    out.push(yi * w + xi);
                }
            }
        }
        out
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[test]
    fn scanline_matches_per_pixel_loop() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let canvases = [
            Canvas::new((0., 40.), (0., 30.), 40, 30).unwrap(),
            Canvas::new((-3.3, 41.7), (-2.1, 29.9), 37, 23).unwrap(),
            Canvas::new((10.0, 10.5), (10.0, 10.25), 50, 25).unwrap(),
            Canvas::browser((1e6, 1e6 + 40.), (5.0, 35.), 40, 30, (1e6, 0.0)).unwrap(),
            // Vertices about 1e13 pixels away: the crossing estimate is not trusted.
            Canvas::new((0.5, 0.5 + 4e-11), (0.25, 0.25 + 3e-11), 40, 30).unwrap(),
        ];
        let mut filled = 0;
        for trial in 0..4000 {
            let canvas = &canvases[trial % canvases.len()];
            let (cx, cy) = (canvas.x().clip_bounds(), canvas.y().clip_bounds());
            let (mut w, mut h) = (cx.1 - cx.0, cy.1 - cy.0);
            if trial % canvases.len() == 4 {
                (w, h) = (1.0, 1.0);
            }
            // A lattice of quarter pixels in some trials, so vertices and crossings tie.
            let snap = trial % 3 == 0;
            let pick = |rng: &mut Rng, lo: f64, span: f64, n: usize| {
                let v = lo - 0.3 * span + 1.6 * span * rng.next();
                if snap {
                    lo + ((v - lo) / span * n as f64 * 4.0).round() / 4.0 * span / n as f64
                } else {
                    v
                }
            };
            let mut xy = vec![];
            let mut rings = vec![0];
            for _ in 0..1 + (rng.next() * 3.0) as usize {
                let n = 2 + (rng.next() * 12.0) as usize;
                let start = xy.len() / 2;
                for _ in 0..n {
                    xy.push(pick(&mut rng, cx.0, w, canvas.width()));
                    xy.push(pick(&mut rng, cy.0, h, canvas.height()));
                }
                // Mostly closed rings, as GeoArrow requires.
                if rng.next() < 0.9 {
                    xy.push(xy[2 * start]);
                    xy.push(xy[2 * start + 1]);
                }
                rings.push(xy.len() / 2);
            }
            let offsets: Vec<i64> = rings.iter().map(|&r| r as i64).collect();
            let parts = [0i64, offsets.len() as i64 - 1];
            let polygons = Polygons::new(
                Vertices::interleaved(&xy).unwrap(),
                Offsets::I64(&offsets),
                Offsets::I64(&parts),
            )
            .unwrap();
            let mut got = vec![];
            polygons.draw(canvas, 0..1, |_, c| got.push(c));
            assert_eq!(
                got,
                reference(canvas, &oriented(&xy, &rings), &rings),
                "trial {trial}: {xy:?} {rings:?}"
            );
            filled += got.len();
        }
        assert!(filled > 400_000, "{filled}");
    }

    fn draw(canvas: &Canvas, xy: &[f64], rings: &[i64]) -> Vec<usize> {
        let parts = [0i64, rings.len() as i64 - 1];
        let polygons = Polygons::new(
            Vertices::interleaved(xy).unwrap(),
            Offsets::I64(rings),
            Offsets::I64(&parts),
        )
        .unwrap();
        let mut got = vec![];
        polygons.draw(canvas, 0..1, |_, c| got.push(c));
        got.sort_unstable();
        got
    }

    #[test]
    fn holes_cut_out_whichever_way_rings_wind() {
        let canvas = Canvas::new((0., 10.), (0., 10.), 10, 10).unwrap();
        let ccw = |r: &[(f64, f64)]| r.iter().flat_map(|&(x, y)| [x, y]).collect::<Vec<_>>();
        let cw = |r: &[(f64, f64)]| {
            r.iter()
                .rev()
                .flat_map(|&(x, y)| [x, y])
                .collect::<Vec<_>>()
        };
        let shell = [(1.1, 1.2), (8.9, 1.1), (8.8, 8.9), (1.2, 8.8), (1.1, 1.2)];
        let hole = [(3.1, 3.2), (6.9, 3.1), (6.8, 6.9), (3.2, 6.8), (3.1, 3.2)];
        let rings = [0i64, 5, 10];
        let mut want = vec![];
        for yi in 1..9 {
            for xi in 1..9 {
                if !((3..7).contains(&xi) && (3..7).contains(&yi)) {
                    want.push(yi * 10 + xi);
                }
            }
        }
        for s in [ccw, cw] {
            for h in [ccw, cw] {
                let xy = [s(&shell), h(&hole)].concat();
                assert_eq!(draw(&canvas, &xy, &rings), want);
            }
        }
    }

    #[test]
    fn pixel_centre_ties_do_not_depend_on_winding() {
        let flat = |r: &[(f64, f64)]| r.iter().flat_map(|&(x, y)| [x, y]).collect::<Vec<_>>();
        let rev = |r: &[(f64, f64)]| r.iter().rev().copied().collect::<Vec<_>>();
        let canvas = Canvas::new((0., 4.), (0., 4.), 4, 4).unwrap();
        // The hypotenuse passes through pixel centres; datashader counts them only when the
        // triangle winds counterclockwise (10 pixels, 6 when clockwise).
        let triangle = [(0., 0.), (4., 0.), (0., 4.), (0., 0.)];
        let ccw = draw(&canvas, &flat(&triangle), &[0, 4]);
        assert_eq!(ccw.len(), 10);
        assert_eq!(draw(&canvas, &flat(&rev(&triangle)), &[0, 4]), ccw);

        let shell = [(0., 0.), (4., 0.), (4., 4.), (0., 4.), (0., 0.)];
        let hole = [(1., 1.), (1., 3.), (3., 1.), (1., 1.)];
        let want = draw(&canvas, &[flat(&shell), flat(&hole)].concat(), &[0, 5, 9]);
        assert_eq!(want.len(), 15);
        for s in [shell.to_vec(), rev(&shell)] {
            for h in [hole.to_vec(), rev(&hole)] {
                let xy = [flat(&s), flat(&h)].concat();
                assert_eq!(draw(&canvas, &xy, &[0, 5, 9]), want);
            }
        }
    }

    #[test]
    fn tiny_and_huge_rings_keep_their_orientation() {
        // At 1e-100 the areas are about 1e-200, whose product would underflow; at 1e-170 the
        // areas themselves underflow and at 1e170 they overflow, so they are rescaled.
        for scale in [1e-100, 1e-170, 1e-300, 1e170, 1e300] {
            let canvas = Canvas::new((0., 4. * scale), (0., 4. * scale), 4, 4).unwrap();
            let ring = |r: &[(f64, f64)]| {
                r.iter()
                    .flat_map(|&(x, y)| [x * scale, y * scale])
                    .collect::<Vec<_>>()
            };
            let shell = [(0.1, 0.1), (3.9, 0.1), (3.9, 3.9), (0.1, 3.9), (0.1, 0.1)];
            let hole = [(1.1, 1.1), (2.9, 1.1), (2.9, 2.9), (1.1, 2.9), (1.1, 1.1)];
            let rev = |r: &[(f64, f64)]| r.iter().rev().copied().collect::<Vec<_>>();
            for h in [hole.to_vec(), rev(&hole)] {
                let xy = [ring(&shell), ring(&h)].concat();
                assert_eq!(draw(&canvas, &xy, &[0, 5, 10]).len(), 12, "scale {scale}");
            }
        }
    }
}
