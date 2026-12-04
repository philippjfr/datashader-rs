use super::region::{Coverage, Rect, Region};
use crate::Error;

/// A polygon query: any number of rings filled with the even-odd rule.
///
/// A point is inside when a ray from it crosses the rings an odd number of times, so holes
/// (inner rings), multipolygons (several outer rings) and self-intersecting lassos all work
/// without knowing which ring is which. Overlapping parts of a multipolygon cancel out,
/// which valid GeoJSON and WKB multipolygons never have. Rings close implicitly; a repeated
/// first vertex at the end is fine.
///
/// Points exactly on an edge follow the half-open crossing rule: a point on a left or bottom
/// edge is inside and on a right or top edge outside, so polygons sharing an edge never both
/// claim a point on it.
///
/// Edges are bucketed into horizontal strips, so testing a point costs the edges in its strip
/// rather than all of them, which matters for boundaries with thousands of vertices.
#[derive(Clone, Debug)]
pub struct Polygon {
    /// `[ax, ay, bx, by]` with `ay <= by`.
    edges: Vec<[f64; 4]>,
    bounds: Rect,
    strip_y0: f64,
    strip_scale: f64,
    nstrips: usize,
    strip_offsets: Vec<u32>,
    strip_edges: Vec<u32>,
}

/// Bounds the strip lists to a few times the edge count, since edges spanning many strips
/// are listed in each.
const MAX_ENTRIES_PER_EDGE: usize = 8;

impl Polygon {
    /// From rings of `[x, y]` vertices.
    pub fn from_rings<I, R>(rings: I) -> Result<Self, Error>
    where
        I: IntoIterator<Item = R>,
        R: IntoIterator<Item = [f64; 2]>,
    {
        let mut edges = Vec::new();
        for ring in rings {
            let mut it = ring.into_iter();
            let Some(first) = it.next() else { continue };
            let mut prev = first;
            for p in it {
                edges.push(edge(prev, p));
                prev = p;
            }
            edges.push(edge(prev, first));
        }
        Self::from_edges(edges)
    }

    /// From interleaved coordinates `[x0, y0, x1, y1, ...]` and GeoArrow-style ring offsets:
    /// ring `i` is vertices `ring_offsets[i]..ring_offsets[i + 1]`. Empty `ring_offsets`
    /// means one ring with every vertex.
    pub fn from_interleaved(coords: &[f64], ring_offsets: &[u32]) -> Result<Self, Error> {
        if !coords.len().is_multiple_of(2) {
            return Err(Error::InvalidQuery(format!(
                "polygon coordinates have odd length {}",
                coords.len()
            )));
        }
        let nv = coords.len() / 2;
        let vertex = |i: usize| [coords[2 * i], coords[2 * i + 1]];
        if ring_offsets.is_empty() {
            return Self::from_rings([(0..nv).map(vertex)]);
        }
        for w in ring_offsets.windows(2) {
            if w[0] > w[1] {
                return Err(Error::InvalidQuery("ring offsets must not decrease".into()));
            }
        }
        if ring_offsets.len() < 2 || *ring_offsets.last().unwrap() as usize > nv {
            return Err(Error::InvalidQuery(format!(
                "ring offsets {:?}..{:?} do not fit {nv} vertices",
                ring_offsets.first(),
                ring_offsets.last()
            )));
        }
        Self::from_rings(
            ring_offsets
                .windows(2)
                .map(|w| (w[0] as usize..w[1] as usize).map(vertex)),
        )
    }

    fn from_edges(edges: Vec<[f64; 4]>) -> Result<Self, Error> {
        let mut bounds = Rect::new(
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        );
        for e in &edges {
            if !e.iter().all(|v| v.is_finite()) {
                return Err(Error::InvalidQuery(
                    "polygon vertices must be finite".into(),
                ));
            }
            bounds.x0 = bounds.x0.min(e[0].min(e[2]));
            bounds.x1 = bounds.x1.max(e[0].max(e[2]));
            bounds.y0 = bounds.y0.min(e[1]);
            bounds.y1 = bounds.y1.max(e[3]);
        }
        let mut poly = Self {
            edges,
            bounds,
            strip_y0: 0.0,
            strip_scale: 0.0,
            nstrips: 1,
            strip_offsets: Vec::new(),
            strip_edges: Vec::new(),
        };
        poly.build_strips();
        Ok(poly)
    }

    fn build_strips(&mut self) {
        let ne = self.edges.len();
        let height = self.bounds.y1 - self.bounds.y0;
        let mut nstrips = if ne == 0 || height.is_nan() || height <= 0.0 {
            1
        } else {
            ne.clamp(1, 1 << 16)
        };
        loop {
            self.set_strips(nstrips);
            let total: usize = self
                .edges
                .iter()
                .map(|e| self.strip_of(e[3]) - self.strip_of(e[1]) + 1)
                .sum();
            if nstrips == 1 || total <= MAX_ENTRIES_PER_EDGE * ne + 1024 {
                break;
            }
            nstrips /= 2;
        }
        let mut counts = vec![0u32; nstrips + 1];
        for e in &self.edges {
            for s in self.strip_of(e[1])..=self.strip_of(e[3]) {
                counts[s + 1] += 1;
            }
        }
        for s in 0..nstrips {
            counts[s + 1] += counts[s];
        }
        let mut fill = counts.clone();
        let mut list = vec![0u32; counts[nstrips] as usize];
        for (i, e) in self.edges.iter().enumerate() {
            for s in self.strip_of(e[1])..=self.strip_of(e[3]) {
                list[fill[s] as usize] = i as u32;
                fill[s] += 1;
            }
        }
        self.strip_offsets = counts;
        self.strip_edges = list;
    }

    fn set_strips(&mut self, nstrips: usize) {
        let height = self.bounds.y1 - self.bounds.y0;
        self.nstrips = nstrips;
        self.strip_y0 = self.bounds.y0;
        self.strip_scale = if nstrips > 1 {
            nstrips as f64 / height
        } else {
            0.0
        };
    }

    /// Monotone in `y`, so an edge's strip range always covers the strip of every `y` in its
    /// span, which keeps the strip lookup exact.
    #[inline]
    fn strip_of(&self, y: f64) -> usize {
        let s = (y - self.strip_y0) * self.strip_scale;
        if s >= 0.0 {
            (s as usize).min(self.nstrips - 1)
        } else {
            0
        }
    }

    #[inline]
    fn strip(&self, s: usize) -> &[u32] {
        &self.strip_edges[self.strip_offsets[s] as usize..self.strip_offsets[s + 1] as usize]
    }

    /// Number of edges, the closing edge of every ring included.
    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    /// The even-odd test against every edge, without the strips: the reference the strip
    /// lookup is tested against.
    pub fn contains_scan(&self, x: f64, y: f64) -> bool {
        let mut inside = false;
        for e in &self.edges {
            inside ^= crosses(e, x, y);
        }
        inside
    }
}

#[inline]
fn edge(a: [f64; 2], b: [f64; 2]) -> [f64; 4] {
    if a[1] <= b[1] {
        [a[0], a[1], b[0], b[1]]
    } else {
        [b[0], b[1], a[0], a[1]]
    }
}

/// Whether the ray from `(x, y)` towards +x crosses the upward edge `e`.
///
/// Half-open in y so a ray through a shared vertex counts once, and decided by the sign of
/// one cross product, so every caller gets the same answer for the same point.
#[inline(always)]
fn crosses(e: &[f64; 4], x: f64, y: f64) -> bool {
    let [ax, ay, bx, by] = *e;
    ay <= y && y < by && (bx - ax) * (y - ay) - (x - ax) * (by - ay) > 0.0
}

/// Whether segment `e` may touch `rect`. Never misses a contact; may report one that the
/// rectangle's margin absorbs.
#[inline]
fn touches(e: &[f64; 4], rect: &Rect) -> bool {
    let [ax, ay, bx, by] = *e;
    if ax.max(bx) < rect.x0 || ax.min(bx) > rect.x1 || by < rect.y0 || ay > rect.y1 {
        return false;
    }
    let (dx, dy) = (bx - ax, by - ay);
    let side = |px: f64, py: f64| dx * (py - ay) - (px - ax) * dy;
    let s = [
        side(rect.x0, rect.y0),
        side(rect.x1, rect.y0),
        side(rect.x0, rect.y1),
        side(rect.x1, rect.y1),
    ];
    !(s.iter().all(|&v| v > 0.0) || s.iter().all(|&v| v < 0.0))
}

impl Region for Polygon {
    fn bounds(&self) -> Option<Rect> {
        Some(self.bounds)
    }

    fn classify(&self, rect: &Rect) -> Coverage {
        if self.edges.is_empty() || self.bounds.disjoint(rect) {
            return Coverage::Outside;
        }
        let (s0, s1) = (self.strip_of(rect.y0), self.strip_of(rect.y1));
        for s in s0..=s1 {
            for &i in self.strip(s) {
                if touches(&self.edges[i as usize], rect) {
                    return Coverage::Partial;
                }
            }
        }
        // No edge comes near the rectangle, so all of it is on the same side as its center.
        let cx = 0.5 * (rect.x0 + rect.x1);
        let cy = 0.5 * (rect.y0 + rect.y1);
        if self.contains(cx, cy) {
            Coverage::Inside
        } else {
            Coverage::Outside
        }
    }

    #[inline]
    fn contains(&self, x: f64, y: f64) -> bool {
        // NaN fails both comparisons and is outside.
        if !(y >= self.bounds.y0 && y <= self.bounds.y1) {
            return false;
        }
        let mut inside = false;
        for &i in self.strip(self.strip_of(y)) {
            inside ^= crosses(&self.edges[i as usize], x, y);
        }
        inside
    }
}
