use super::region::{Coverage, Rect, Region};
use crate::{Error, Projection};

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
/// Edges are bucketed twice: into horizontal strips, so testing a point costs the edges in
/// its strip rather than all of them, and into a 2D grid, so classifying a block of index
/// cells only looks at edges nearby. Both matter for boundaries with thousands of vertices.
#[derive(Clone, Debug)]
pub struct Polygon {
    /// `[ax, ay, bx, by]` with `ay <= by`.
    edges: Vec<[f64; 4]>,
    bounds: Rect,
    strips: Buckets,
    grid: Buckets,
    strict: bool,
}

/// Bounds the bucket lists to a few times the edge count, since edges spanning several
/// buckets are listed in each.
const MAX_ENTRIES_PER_EDGE: usize = 8;

/// A monotone map from coordinates to `0..n`, so an interval's bucket range always covers the
/// bucket of every value in it, which keeps lookups exact.
#[derive(Clone, Copy, Debug)]
struct Lin {
    lo: f64,
    scale: f64,
    n: usize,
}

impl Lin {
    fn new(lo: f64, hi: f64, n: usize) -> Self {
        let n = if hi - lo > 0.0 { n.max(1) } else { 1 };
        let scale = if n > 1 { n as f64 / (hi - lo) } else { 0.0 };
        Self { lo, scale, n }
    }

    #[inline]
    fn of(&self, v: f64) -> usize {
        let s = (v - self.lo) * self.scale;
        if s >= 0.0 {
            (s as usize).min(self.n - 1)
        } else {
            0
        }
    }
}

/// Edge ids by bucket of a `nx` by `ny` grid over the polygon's bounds, each edge listed in
/// every bucket its bounding box overlaps.
#[derive(Clone, Debug)]
struct Buckets {
    x: Lin,
    y: Lin,
    offsets: Vec<u32>,
    items: Vec<u32>,
}

impl Buckets {
    fn span(&self, e: &[f64; 4]) -> ([usize; 2], [usize; 2]) {
        (
            [self.x.of(e[0].min(e[2])), self.x.of(e[0].max(e[2]))],
            [self.y.of(e[1]), self.y.of(e[3])],
        )
    }

    fn entries(&self, edges: &[[f64; 4]]) -> usize {
        edges
            .iter()
            .map(|e| {
                let ([x0, x1], [y0, y1]) = self.span(e);
                (x1 - x0 + 1) * (y1 - y0 + 1)
            })
            .sum()
    }

    /// Halves the finer axis until the lists fit [`MAX_ENTRIES_PER_EDGE`].
    fn build(edges: &[[f64; 4]], b: &Rect, mut nx: usize, mut ny: usize) -> Self {
        let mut out = loop {
            let out = Self {
                x: Lin::new(b.x0, b.x1, nx),
                y: Lin::new(b.y0, b.y1, ny),
                offsets: Vec::new(),
                items: Vec::new(),
            };
            if out.x.n * out.y.n == 1
                || out.entries(edges) <= MAX_ENTRIES_PER_EDGE * edges.len() + 1024
            {
                break out;
            }
            if nx >= ny {
                nx = nx.div_ceil(2);
            } else {
                ny = ny.div_ceil(2);
            }
        };
        let (nx, nb) = (out.x.n, out.x.n * out.y.n);
        let mut counts = vec![0u32; nb + 1];
        for e in edges {
            let ([x0, x1], [y0, y1]) = out.span(e);
            for row in y0..=y1 {
                for c in x0..=x1 {
                    counts[row * nx + c + 1] += 1;
                }
            }
        }
        for c in 0..nb {
            counts[c + 1] += counts[c];
        }
        let mut fill = counts.clone();
        let mut items = vec![0u32; counts[nb] as usize];
        for (i, e) in edges.iter().enumerate() {
            let ([x0, x1], [y0, y1]) = out.span(e);
            for row in y0..=y1 {
                for c in x0..=x1 {
                    let f = &mut fill[row * nx + c];
                    items[*f as usize] = i as u32;
                    *f += 1;
                }
            }
        }
        out.offsets = counts;
        out.items = items;
        out
    }

    #[inline]
    fn bucket(&self, cx: usize, cy: usize) -> &[u32] {
        let b = cy * self.x.n + cx;
        &self.items[self.offsets[b] as usize..self.offsets[b + 1] as usize]
    }
}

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
        let ne = edges.len().clamp(1, 1 << 16);
        let strips = Buckets::build(&edges, &bounds, 1, ne);
        let (w, h) = (bounds.x1 - bounds.x0, bounds.y1 - bounds.y0);
        let aspect = if w > 0.0 && h > 0.0 { w / h } else { 1.0 };
        let nx = ((ne as f64 * aspect).sqrt().round() as usize).clamp(1, ne);
        let grid = Buckets::build(&edges, &bounds, nx, ne.div_ceil(nx));
        Ok(Self {
            edges,
            bounds,
            strips,
            grid,
            strict: false,
        })
    }

    /// The polygon with every vertex projected by `projection`, edges straight between the
    /// projected vertices.
    pub fn projected(&self, projection: Projection) -> Result<Self, Error> {
        if projection == Projection::None {
            return Ok(self.clone());
        }
        let edges = self
            .edges
            .iter()
            .map(|e| {
                edge(
                    [projection.x(e[0]), projection.y(e[1])],
                    [projection.x(e[2]), projection.y(e[3])],
                )
            })
            .collect();
        Ok(Self::from_edges(edges)?.strict(self.strict))
    }

    /// Exclude points on any edge, as in SQL ST_Contains, instead of using half-open edges.
    pub fn strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Number of edges, the closing edge of every ring included.
    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    /// The edges as `[ax, ay, bx, by]` with `ay <= by`, for hosts that run the same test
    /// elsewhere (the GPU selection kernels).
    pub fn edges(&self) -> &[[f64; 4]] {
        &self.edges
    }

    pub(crate) fn bbox(&self) -> Rect {
        self.bounds
    }

    /// Whether `f` holds for an edge that may touch `rect`, looking only at the grid buckets
    /// the rectangle overlaps (or at every edge when that is fewer).
    pub(crate) fn edges_near(&self, rect: &Rect, mut f: impl FnMut(&[f64; 4]) -> bool) -> bool {
        if self.edges.is_empty() || self.bounds.disjoint(rect) {
            return false;
        }
        let g = &self.grid;
        let (x0, x1) = (g.x.of(rect.x0), g.x.of(rect.x1));
        let (y0, y1) = (g.y.of(rect.y0), g.y.of(rect.y1));
        if (x1 - x0 + 1) * (y1 - y0 + 1) * MAX_ENTRIES_PER_EDGE >= self.edges.len() {
            return self.edges.iter().any(f);
        }
        for cy in y0..=y1 {
            for cx in x0..=x1 {
                if g.bucket(cx, cy).iter().any(|&i| f(&self.edges[i as usize])) {
                    return true;
                }
            }
        }
        false
    }

    /// The even-odd test against every edge, without the strips: the reference the strip
    /// lookup is tested against.
    pub fn contains_scan(&self, x: f64, y: f64) -> bool {
        let mut inside = false;
        for e in &self.edges {
            if self.strict && on_edge(e, x, y) {
                return false;
            }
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

#[inline]
fn on_edge(&[ax, ay, bx, by]: &[f64; 4], x: f64, y: f64) -> bool {
    ay <= y
        && y <= by
        && ax.min(bx) <= x
        && x <= ax.max(bx)
        && (bx - ax) * (y - ay) == (x - ax) * (by - ay)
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
        let g = &self.grid;
        let (x0, x1) = (g.x.of(rect.x0), g.x.of(rect.x1));
        for cy in g.y.of(rect.y0)..=g.y.of(rect.y1) {
            for cx in x0..=x1 {
                for &i in g.bucket(cx, cy) {
                    if touches(&self.edges[i as usize], rect) {
                        return Coverage::Partial;
                    }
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
        for &i in self.strips.bucket(0, self.strips.y.of(y)) {
            let edge = &self.edges[i as usize];
            if self.strict && on_edge(edge, x, y) {
                return false;
            }
            inside ^= crosses(edge, x, y);
        }
        inside
    }
}
