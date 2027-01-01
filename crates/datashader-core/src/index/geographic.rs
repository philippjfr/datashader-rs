use super::{Coordinates, Coverage, Rect, Region};

/// A region given in longitude and latitude degrees (a GeoJSON polygon, say), tested against
/// points stored in [`Coordinates`], optionally as offsets from an origin.
///
/// Web Mercator metres are converted back to degrees with [`crate::projection::lnglat`], so a
/// point selects as it would before projection, up to the rounding of the round trip. Both
/// axes convert monotonically, so a cell maps to a box in degrees and the inner region's
/// pruning carries over.
#[derive(Clone, Debug)]
pub struct Geographic<R> {
    region: R,
    coordinates: Coordinates,
    origin: (f64, f64),
}

impl<R: Region> Geographic<R> {
    pub fn new(region: R, coordinates: Coordinates) -> Self {
        Self {
            region,
            coordinates,
            origin: (0.0, 0.0),
        }
    }

    /// For an index storing offsets from an origin in stored coordinates.
    pub fn with_origin(mut self, x: f64, y: f64) -> Self {
        self.origin = (x, y);
        self
    }

    pub fn region(&self) -> &R {
        &self.region
    }
}

// Widens a box in degrees by a few ulps, so a point whose own conversion rounds differently
// from its cell's edges is never bulk-set or skipped on the wrong side.
fn widen(lo: f64, hi: f64) -> (f64, f64) {
    let pad = |v: f64| {
        if v.is_finite() {
            8.0 * f64::EPSILON * v.abs().max(1.0)
        } else {
            0.0
        }
    };
    (lo - pad(lo), hi + pad(hi))
}

impl<R: Region> Region for Geographic<R> {
    fn bounds(&self) -> Option<Rect> {
        let b = self.region.bounds()?;
        if !(b.x0 <= b.x1 && b.y0 <= b.y1) {
            // Empty: keep it inverted rather than turn infinities into NaN.
            return Some(b);
        }
        let c = self.coordinates;
        let (x0, x1) = widen(c.x(b.x0), c.x(b.x1));
        let (y0, y1) = widen(c.y(b.y0), c.y(b.y1));
        let (ox, oy) = self.origin;
        Some(Rect::new(x0 - ox, y0 - oy, x1 - ox, y1 - oy))
    }

    fn classify(&self, rect: &Rect) -> Coverage {
        let (c, (ox, oy)) = (self.coordinates, self.origin);
        let (x0, x1) = widen(c.lng(rect.x0 + ox), c.lng(rect.x1 + ox));
        let (y0, y1) = widen(c.lat(rect.y0 + oy), c.lat(rect.y1 + oy));
        if [x0, x1, y0, y1].iter().any(|v| v.is_nan()) {
            return Coverage::Partial;
        }
        self.region.classify(&Rect::new(x0, y0, x1, y1))
    }

    fn contains(&self, x: f64, y: f64) -> bool {
        let (c, (ox, oy)) = (self.coordinates, self.origin);
        self.region.contains(c.lng(x + ox), c.lat(y + oy))
    }
}
