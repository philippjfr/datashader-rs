use crate::Error;

/// An axis-aligned rectangle `[x0, x1] x [y0, y1]`, bounds included.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl Rect {
    pub const fn new(x0: f64, y0: f64, x1: f64, y1: f64) -> Self {
        Self { x0, y0, x1, y1 }
    }

    #[inline]
    pub fn contains(&self, x: f64, y: f64) -> bool {
        self.x0 <= x && x <= self.x1 && self.y0 <= y && y <= self.y1
    }

    #[inline]
    pub(crate) fn disjoint(&self, other: &Rect) -> bool {
        other.x1 < self.x0 || other.x0 > self.x1 || other.y1 < self.y0 || other.y0 > self.y1
    }

    #[inline]
    pub(crate) fn within(&self, other: &Rect) -> bool {
        other.x0 <= self.x0 && self.x1 <= other.x1 && other.y0 <= self.y0 && self.y1 <= other.y1
    }
}

/// How a cell block relates to a [`Region`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coverage {
    /// Every point in the rectangle is in the region.
    Inside,
    /// No point in the rectangle is in the region.
    Outside,
    /// Unknown: the points are tested one by one with [`Region::contains`].
    Partial,
}

/// A query shape for [`GridIndex::select`](super::GridIndex::select).
///
/// `classify` may answer [`Coverage::Partial`] whenever it is unsure, but `Inside` and
/// `Outside` must agree with `contains` for every point in the rectangle: the index bulk-sets
/// or skips those blocks without testing their points. The rectangles it receives are
/// already widened beyond the cells by more than the rounding of the cell assignment.
///
/// [`Rect`], [`Circle`] and [`Polygon`] implement it; a great-circle radius on lon/lat
/// coordinates would be another implementation. Regions are `Sync` because a large query
/// classifies and tests from several threads.
pub trait Region: Sync {
    /// Bounding box of the points that can be in the region, or `None` if unbounded.
    fn bounds(&self) -> Option<Rect>;
    fn classify(&self, rect: &Rect) -> Coverage;
    fn contains(&self, x: f64, y: f64) -> bool;
}

impl Region for Rect {
    fn bounds(&self) -> Option<Rect> {
        Some(*self)
    }

    fn classify(&self, rect: &Rect) -> Coverage {
        if self.disjoint(rect) {
            Coverage::Outside
        } else if rect.within(self) {
            Coverage::Inside
        } else {
            Coverage::Partial
        }
    }

    #[inline]
    fn contains(&self, x: f64, y: f64) -> bool {
        Rect::contains(self, x, y)
    }
}

/// Points within a Euclidean distance of a center, in data units, boundary included.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Circle {
    pub cx: f64,
    pub cy: f64,
    pub r: f64,
}

impl Circle {
    pub fn new(cx: f64, cy: f64, r: f64) -> Result<Self, Error> {
        if !(cx.is_finite() && cy.is_finite() && r.is_finite() && r >= 0.0) {
            // No float formatting: it would add Rust's float formatter to WASM builds.
            return Err(Error::InvalidQuery(
                "circle needs a finite center and a finite radius >= 0".into(),
            ));
        }
        Ok(Self { cx, cy, r })
    }
}

/// Squared distances from `(px, py)` to the nearest and farthest points of `rect`.
#[inline]
pub(crate) fn rect_dist2(rect: &Rect, px: f64, py: f64) -> (f64, f64) {
    let near = |p: f64, lo: f64, hi: f64| {
        if p < lo {
            lo - p
        } else if p > hi {
            p - hi
        } else {
            0.0
        }
    };
    let far = |p: f64, lo: f64, hi: f64| (p - lo).abs().max((hi - p).abs());
    let (nx, ny) = (near(px, rect.x0, rect.x1), near(py, rect.y0, rect.y1));
    let (fx, fy) = (far(px, rect.x0, rect.x1), far(py, rect.y0, rect.y1));
    (nx * nx + ny * ny, fx * fx + fy * fy)
}

impl Region for Circle {
    fn bounds(&self) -> Option<Rect> {
        Some(Rect::new(
            self.cx - self.r,
            self.cy - self.r,
            self.cx + self.r,
            self.cy + self.r,
        ))
    }

    fn classify(&self, rect: &Rect) -> Coverage {
        let (near, far) = rect_dist2(rect, self.cx, self.cy);
        let r2 = self.r * self.r;
        // The relative margin covers the rounding of dx * dx + dy * dy in `contains`.
        if near > r2 * (1.0 + 1e-12) {
            Coverage::Outside
        } else if far < r2 * (1.0 - 1e-12) {
            Coverage::Inside
        } else {
            Coverage::Partial
        }
    }

    #[inline]
    fn contains(&self, x: f64, y: f64) -> bool {
        let (dx, dy) = (x - self.cx, y - self.cy);
        dx * dx + dy * dy <= self.r * self.r
    }
}
