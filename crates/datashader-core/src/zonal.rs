//! Points in polygons: count, sum, mean, min, max or per-category counts of points per zone.
//!
//! [`Zones`] holds N polygons (with holes, or multipolygons) and a raster of zone ids over their
//! extent. Each raster cell is classified once, when the zones are built: empty (no zone comes
//! near it), the id of the one zone that covers all of it, or a short list of zones to check.
//! Aggregating then costs one cell lookup per point, and an exact point-in-polygon test only for
//! points in the cells that list a zone's boundary. The result is exact: a point counts in every
//! zone that contains it by the test [`crate::index::Polygon`] makes for selections, whatever the
//! raster's resolution.
//!
//! # The edge rule
//!
//! A zone holds the points inside its rings by the even-odd rule, and a point exactly on an edge
//! follows the half-open rule of datashader's pixels: it belongs to the zone on its right (larger
//! x) or, on a horizontal edge, to the zone above it (larger y). A square `[0, 1] x [0, 1]` holds
//! `(0, 0)` and `(0, 0.5)` but not `(1, 0.5)` or `(0.5, 1)`. Zones that share an edge (the same
//! two vertices in both) therefore never both count a point on it, and a point on a vertex
//! shared by zones that tile the plane counts in exactly one of them.
//!
//! # Resolution
//!
//! The raster's cells are about 1/32 of the median zone's size a side, at most
//! [`DEFAULT_MAX_CELLS`] cells (4 bytes each) unless [`Zones::with_max_cells`] says otherwise.
//! Finer cells put fewer points in boundary cells and cost more memory and build time; the
//! result is the same.

use std::ops::Range;

use crate::geometry::{Offsets, Vertices};
use crate::index::{Coordinates, Coverage, Polygon, Rect, Region};
use crate::projection::{latitude, longitude};
use crate::selection::Selection;
use crate::{check_len, Error, Float, Projection, Reduction};

/// Most raster cells [`Zones::new`] uses: 2^23 cells, 32 MB.
pub const DEFAULT_MAX_CELLS: usize = 1 << 23;

/// Target raster cells along each side of the median zone.
const CELLS_PER_ZONE_SIDE: f64 = 32.0;

/// A cell no zone reaches.
const EMPTY: u32 = u32::MAX;
/// Set on a cell holding the index of its list of zones.
const MIXED: u32 = 1 << 31;
/// Set on a listed zone whose boundary crosses the cell, so each point is tested.
const PARTIAL: u32 = 1 << 31;
/// Zone ids stay below the flag bit.
const MAX_ZONES: usize = (1 << 31) - 1;

/// Rows per unit of parallel work.
#[cfg(feature = "parallel")]
const CHUNK: usize = 1 << 16;

/// The raster's geometry: `nx` by `ny` cells spanning `extent` exactly.
#[derive(Clone, Copy, Debug)]
struct Grid {
    extent: Rect,
    nx: usize,
    ny: usize,
    sx: f64,
    sy: f64,
    /// How far a point can fall outside the cell it is assigned to through rounding, with a wide
    /// margin. Cells are widened by it before they are classified.
    eps_x: f64,
    eps_y: f64,
}

impl Grid {
    fn new(extent: Rect, nx: usize, ny: usize) -> Self {
        let (w, h) = (extent.x1 - extent.x0, extent.y1 - extent.y0);
        let scale = |n: usize, size: f64| if size > 0.0 { n as f64 / size } else { 0.0 };
        let eps = |lo: f64, hi: f64, n: usize| {
            (hi - lo) / n as f64 * 1e-6 + lo.abs().max(hi.abs()) * 64.0 * f64::EPSILON
        };
        Self {
            extent,
            nx,
            ny,
            sx: scale(nx, w),
            sy: scale(ny, h),
            eps_x: eps(extent.x0, extent.x1, nx),
            eps_y: eps(extent.y0, extent.y1, ny),
        }
    }

    #[inline(always)]
    fn col(&self, x: f64) -> usize {
        // Saturating casts: below the extent (within eps) is column 0.
        (((x - self.extent.x0) * self.sx) as usize).min(self.nx - 1)
    }

    #[inline(always)]
    fn row(&self, y: f64) -> usize {
        (((y - self.extent.y0) * self.sy) as usize).min(self.ny - 1)
    }

    /// The cell of a point, or `None` outside the extent (and for NaN).
    #[inline(always)]
    fn cell(&self, x: f64, y: f64) -> Option<usize> {
        let e = &self.extent;
        if x >= e.x0 - self.eps_x
            && x <= e.x1 + self.eps_x
            && y >= e.y0 - self.eps_y
            && y <= e.y1 + self.eps_y
        {
            Some(self.row(y) * self.nx + self.col(x))
        } else {
            None
        }
    }

    /// Cells `cols` x `rows`, widened by the rounding margin.
    fn rect(&self, cols: &Range<usize>, rows: &Range<usize>) -> Rect {
        let edge = |a: usize, b: usize, lo: f64, s: f64, eps: f64, hi: f64| {
            if s == 0.0 {
                (lo - eps, hi + eps)
            } else {
                (lo + a as f64 / s - eps, lo + b as f64 / s + eps)
            }
        };
        let e = &self.extent;
        let (x0, x1) = edge(cols.start, cols.end, e.x0, self.sx, self.eps_x, e.x1);
        let (y0, y1) = edge(rows.start, rows.end, e.y0, self.sy, self.eps_y, e.y1);
        Rect::new(x0, y0, x1, y1)
    }
}

/// N polygons and the raster of zone ids that aggregates points into them. See the
/// [module docs](self).
#[derive(Clone, Debug)]
pub struct Zones {
    zones: Vec<Polygon>,
    grid: Grid,
    /// [`EMPTY`], a zone id, or [`MIXED`] with an index into `offsets`.
    cells: Vec<u32>,
    /// `items[offsets[k]..offsets[k + 1]]` are the zones of mixed cell `k`, in zone order, each
    /// with [`PARTIAL`] when its boundary crosses the cell.
    offsets: Vec<u32>,
    items: Vec<u32>,
}

/// Which rows to aggregate, before the selection (if any) is applied.
#[derive(Clone, Copy, Debug, Default)]
pub enum Rows<'a> {
    /// Every row.
    #[default]
    All,
    /// Row ranges, as a Hilbert index's cover of a box returns them.
    Ranges(&'a [Range<usize>]),
    /// Row indices, as a grid index's query returns them.
    Indices(&'a [u32]),
}

/// How point coordinates become zone coordinates.
#[derive(Clone, Copy, Debug)]
enum Map {
    Same,
    Degrees(Coordinates),
    Project(Projection),
}

/// The points a [`Zones`] aggregation reads.
///
/// `x` and `y` are in the zones' coordinates unless [`ZonalPoints::coordinates`] or
/// [`ZonalPoints::projection`] say how to convert them. Points with a NaN coordinate are in no zone.
#[derive(Clone, Copy)]
pub struct ZonalPoints<'a, T> {
    x: &'a [T],
    y: &'a [T],
    values: Option<&'a [T]>,
    map: Map,
    origin: (f64, f64),
    selection: Option<&'a Selection>,
    rows: Rows<'a>,
    parallel: bool,
}

impl<'a, T: Float> ZonalPoints<'a, T> {
    pub fn new(x: &'a [T], y: &'a [T]) -> Result<Self, Error> {
        check_len("y", y.len(), x.len())?;
        Ok(Self {
            x,
            y,
            values: None,
            map: Map::Same,
            origin: (0.0, 0.0),
            selection: None,
            rows: Rows::All,
            parallel: false,
        })
    }

    /// One value per point, for sum, min, max and mean (and for a count of the points whose
    /// value is not NaN). NaN values are skipped.
    pub fn values(mut self, values: &'a [T]) -> Result<Self, Error> {
        check_len("values", values.len(), self.x.len())?;
        self.values = Some(values);
        Ok(self)
    }

    /// The zones are in longitude and latitude degrees and the points in `coordinates`: Web
    /// Mercator metres are converted back to degrees, so a point lands in the zone it would
    /// before projection, as [`crate::index::Geographic`] selects it.
    pub fn coordinates(mut self, coordinates: Coordinates) -> Self {
        self.map = Map::Degrees(coordinates);
        self
    }

    /// The points are projected with `projection` before they are located: longitude and
    /// latitude points against zones in Web Mercator metres.
    pub fn projection(mut self, projection: Projection) -> Self {
        self.map = Map::Project(projection);
        self
    }

    /// Only the selected rows: a time window, predicates, a lasso, or all of them combined.
    pub fn selection(mut self, selection: &'a Selection) -> Result<Self, Error> {
        check_len("selection", selection.len(), self.x.len())?;
        self.selection = Some(selection);
        Ok(self)
    }

    /// Only these rows. Rows outside `0..len` are an error.
    pub fn rows(mut self, rows: Rows<'a>) -> Result<Self, Error> {
        let n = self.x.len();
        let ok = match rows {
            Rows::All => true,
            Rows::Ranges(r) => r.iter().all(|r| r.start <= r.end && r.end <= n),
            Rows::Indices(r) => r.iter().all(|&i| (i as usize) < n),
        };
        if !ok {
            return Err(Error::Invalid(format!("rows out of range for {n} points")));
        }
        self.rows = rows;
        Ok(self)
    }

    /// The points are offsets from `(x, y)`, as float32 columns offset from an origin keep
    /// them; the origin is added before anything else.
    pub fn origin(mut self, x: f64, y: f64) -> Self {
        self.origin = (x, y);
        self
    }

    /// Converts between the units of the zones and of the points, each `"cartesian"`,
    /// `"lnglat"` or `"mercator"`: Mercator points against zones in degrees are converted
    /// back to degrees ([`ZonalPoints::coordinates`]), longitude and latitude points against
    /// zones in Mercator metres are projected ([`ZonalPoints::projection`]), and any other
    /// pair, including `"cartesian"` on either side, is used as it is.
    pub fn units(self, zones: &str, points: &str) -> Result<Self, Error> {
        for name in [zones, points] {
            if !matches!(name, "cartesian" | "lnglat" | "mercator") {
                return Err(Error::Invalid(format!(
                    "coordinates must be 'cartesian', 'lnglat' or 'mercator', got {name:?}"
                )));
            }
        }
        Ok(match (zones, points) {
            ("lnglat", "mercator") => self.coordinates(Coordinates::WebMercator),
            ("mercator", "lnglat") => self.projection(Projection::WebMercator),
            _ => self,
        })
    }

    /// Spread the points over rayon's thread pool. Ignored without the `parallel` feature.
    pub fn parallel(mut self, parallel: bool) -> Self {
        self.parallel = parallel;
        self
    }

    /// The point's coordinates with the origin added, before any conversion.
    #[inline(always)]
    fn raw(&self, i: usize) -> (f64, f64) {
        (
            self.x[i].to_f64() + self.origin.0,
            self.y[i].to_f64() + self.origin.1,
        )
    }

    #[inline(always)]
    fn at(&self, i: usize) -> (f64, f64) {
        let (x, y) = self.raw(i);
        match self.map {
            Map::Same => (x, y),
            Map::Degrees(c) => (c.lng(x), c.lat(y)),
            Map::Project(p) => (p.x(x), p.y(y)),
        }
    }

    fn work(&self) -> usize {
        match self.rows {
            Rows::All => self.x.len(),
            Rows::Ranges(r) => r.iter().map(|r| r.len()).sum(),
            Rows::Indices(r) => r.len(),
        }
    }

    /// Calls `f` for every row in `rows` (a range of positions in the row set) that passes the
    /// selection.
    #[inline]
    fn each(&self, part: Range<usize>, mut f: impl FnMut(usize)) {
        let mut visit = |i: usize| {
            if self.selection.is_none_or(|s| s.get(i)) {
                f(i)
            }
        };
        match self.rows {
            Rows::All => part.for_each(visit),
            Rows::Indices(r) => r[part].iter().for_each(|&i| visit(i as usize)),
            Rows::Ranges(ranges) => {
                // Positions count rows across the ranges in order.
                let (mut pos, end) = (0, part.end);
                for r in ranges {
                    let (a, b) = (pos, pos + r.len());
                    if b > part.start && a < end {
                        let lo = r.start + part.start.saturating_sub(a);
                        let hi = r.start + (end.min(b) - a);
                        (lo..hi).for_each(&mut visit);
                    }
                    pos = b;
                    if pos >= end {
                        break;
                    }
                }
            }
        }
    }
}

/// Per-zone results of [`Zones::aggregate`].
#[derive(Clone, Debug, PartialEq)]
pub enum ZonalValues {
    /// Points per zone.
    Count(Vec<u64>),
    /// Sum, min, max or mean per zone, NaN for a zone without values.
    Float(Vec<f64>),
}

/// What a worker accumulates.
trait Acc: Send + Sized {
    fn add(&mut self, zone: usize, row: usize);
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    fn merge(&mut self, other: Self);
}

struct Counts(Vec<u64>);

impl Acc for Counts {
    #[inline(always)]
    fn add(&mut self, zone: usize, _: usize) {
        self.0[zone] += 1;
    }

    fn merge(&mut self, other: Self) {
        for (a, b) in self.0.iter_mut().zip(other.0) {
            *a += b;
        }
    }
}

/// Counts of the non-NaN values, and their sum, min or max as the reduction needs.
struct Stats<'a, T> {
    values: &'a [T],
    count: Vec<u64>,
    sum: Vec<f64>,
    min: Vec<f64>,
    max: Vec<f64>,
}

impl<'a, T: Float> Stats<'a, T> {
    fn new(values: &'a [T], zones: usize, reduction: Reduction) -> Self {
        let sized = |yes: bool, v: f64| if yes { vec![v; zones] } else { Vec::new() };
        Self {
            values,
            count: vec![0; zones],
            // -0.0 is the identity of IEEE addition, so a zone of -0.0 values sums to -0.0.
            sum: sized(matches!(reduction, Reduction::Sum | Reduction::Mean), -0.0),
            min: sized(reduction == Reduction::Min, f64::INFINITY),
            max: sized(reduction == Reduction::Max, f64::NEG_INFINITY),
        }
    }
}

// Min and max rank -0.0 below 0.0, as the point kernels do.
#[inline(always)]
fn below(v: f64, acc: f64) -> bool {
    v < acc || (v == acc && v.is_sign_negative() && !acc.is_sign_negative())
}

impl<T: Float> Acc for Stats<'_, T> {
    #[inline(always)]
    fn add(&mut self, zone: usize, row: usize) {
        let v = self.values[row].to_f64();
        if v.is_nan() {
            return;
        }
        self.count[zone] += 1;
        if let Some(s) = self.sum.get_mut(zone) {
            *s += v;
        }
        if let Some(m) = self.min.get_mut(zone) {
            if below(v, *m) {
                *m = v;
            }
        }
        if let Some(m) = self.max.get_mut(zone) {
            if below(*m, v) {
                *m = v;
            }
        }
    }

    fn merge(&mut self, other: Self) {
        for (a, b) in self.count.iter_mut().zip(other.count) {
            *a += b;
        }
        for (a, b) in self.sum.iter_mut().zip(other.sum) {
            *a += b;
        }
        for (a, b) in self.min.iter_mut().zip(other.min) {
            if below(b, *a) {
                *a = b;
            }
        }
        for (a, b) in self.max.iter_mut().zip(other.max) {
            if below(*a, b) {
                *a = b;
            }
        }
    }
}

struct Categories<'a> {
    codes: &'a [i32],
    ncat: usize,
    counts: Vec<u64>,
}

impl Acc for Categories<'_> {
    #[inline(always)]
    fn add(&mut self, zone: usize, row: usize) {
        let c = self.codes[row];
        if c >= 0 && (c as usize) < self.ncat {
            self.counts[zone * self.ncat + c as usize] += 1;
        }
    }

    fn merge(&mut self, other: Self) {
        for (a, b) in self.counts.iter_mut().zip(other.counts) {
            *a += b;
        }
    }
}

impl Zones {
    /// GeoArrow polygons: zone `i` has rings `polygons[i]..polygons[i + 1]` and ring `r` has
    /// vertices `rings[r]..rings[r + 1]`. With `multipolygons`, zone `i` is the polygons
    /// `multipolygons[i]..multipolygons[i + 1]`. A zone without rings holds no points. Rings
    /// close implicitly (a repeated first vertex is fine) and may be wound either way.
    ///
    /// Fails if the offsets do not fit the vertices or a zone has a non-finite vertex.
    pub fn new<T: Float>(
        vertices: Vertices<'_, T>,
        rings: Offsets<'_>,
        polygons: Offsets<'_>,
        multipolygons: Option<Offsets<'_>>,
    ) -> Result<Self, Error> {
        Self::with_max_cells(vertices, rings, polygons, multipolygons, DEFAULT_MAX_CELLS)
    }

    /// [`Zones::new`] with a raster of at most `max_cells` cells.
    pub fn with_max_cells<T: Float>(
        vertices: Vertices<'_, T>,
        rings: Offsets<'_>,
        polygons: Offsets<'_>,
        multipolygons: Option<Offsets<'_>>,
        max_cells: usize,
    ) -> Result<Self, Error> {
        Self::with_validity(vertices, rings, polygons, multipolygons, max_cells, None)
    }

    /// [`Zones::with_max_cells`] where the zones `valid` leaves out (null rows of a GeoArrow
    /// or spatialpandas array) are empty whatever their offsets say.
    pub fn with_validity<T: Float>(
        vertices: Vertices<'_, T>,
        rings: Offsets<'_>,
        polygons: Offsets<'_>,
        multipolygons: Option<Offsets<'_>>,
        max_cells: usize,
        valid: Option<&Selection>,
    ) -> Result<Self, Error> {
        let nrings = rings.validate(vertices.len())?;
        let nparts = polygons.validate(nrings)?;
        let n = match multipolygons {
            Some(m) => m.validate(nparts)?,
            None => nparts,
        };
        if let Some(v) = valid {
            if v.len() != n {
                return Err(Error::Invalid(format!(
                    "the validity has {} rows, the zones {n}",
                    v.len()
                )));
            }
        }
        let parts = |i: usize| match multipolygons {
            Some(m) => m.at(i)..m.at(i + 1),
            None => i..i + 1,
        };
        let zone = |i: usize| -> Result<Polygon, Error> {
            let p = if valid.is_some_and(|v| !v.get(i)) {
                0..0
            } else {
                parts(i)
            };
            let (r0, r1) = (polygons.at(p.start), polygons.at(p.end));
            Polygon::from_rings((r0..r1).map(|r| {
                (rings.at(r)..rings.at(r + 1)).map(|j| {
                    let (x, y) = vertices.at(j);
                    [x, y]
                })
            }))
            .map_err(|_| Error::Invalid(format!("zone {i} has a non-finite vertex")))
        };
        #[cfg(feature = "parallel")]
        let zones = {
            use rayon::prelude::*;
            (0..n).into_par_iter().map(zone).collect::<Result<_, _>>()?
        };
        #[cfg(not(feature = "parallel"))]
        let zones = (0..n).map(zone).collect::<Result<_, _>>()?;
        Self::from_polygons(zones, max_cells)
    }

    /// Zones from polygons built elsewhere (from GeoJSON, WKB or WKT with
    /// [`crate::index::PolygonRings`], say), with a raster of at most `max_cells` cells.
    /// Strict polygons leave out the points on their edges.
    pub fn from_polygons(zones: Vec<Polygon>, max_cells: usize) -> Result<Self, Error> {
        if zones.len() > MAX_ZONES {
            return Err(Error::Invalid(format!(
                "at most {MAX_ZONES} zones, got {}",
                zones.len()
            )));
        }
        // Cell and list indices share a u32 with the MIXED bit.
        let (nx, ny, extent) = shape(&zones, max_cells.clamp(1, MAX_ZONES));
        let grid = Grid::new(extent, nx, ny);
        let cover = |(id, zone): (usize, &Polygon)| {
            let mut out = Vec::new();
            if zone.num_edges() > 0 {
                let b = zone.bbox();
                let cols = grid.col(b.x0 - grid.eps_x)..grid.col(b.x1 + grid.eps_x) + 1;
                let rows = grid.row(b.y0 - grid.eps_y)..grid.row(b.y1 + grid.eps_y) + 1;
                cover(&grid, zone, id as u32, cols, rows, &mut out);
            }
            out
        };
        #[cfg(feature = "parallel")]
        let covers: Vec<Vec<(u32, u32)>> = {
            use rayon::prelude::*;
            zones.par_iter().enumerate().map(cover).collect()
        };
        #[cfg(not(feature = "parallel"))]
        let covers: Vec<Vec<(u32, u32)>> = zones.iter().enumerate().map(cover).collect();

        if covers.iter().map(Vec::len).sum::<usize>() >= u32::MAX as usize {
            return Err(Error::Invalid(
                "the zones cover too many raster cells, lower max_cells".into(),
            ));
        }
        // Count the zones of every cell (the top bit marks a partial one), then give each cell
        // with several zones, or a partial one, a list.
        let mut cells = vec![0u32; nx * ny];
        for &(c, tag) in covers.iter().flatten() {
            let v = &mut cells[c as usize];
            *v = (*v & PARTIAL) | ((*v & !PARTIAL) + 1) | (tag & PARTIAL);
        }
        let mut offsets = vec![0u32];
        for v in &mut cells {
            let (count, partial) = (*v & !PARTIAL, *v & PARTIAL != 0);
            *v = if count == 0 {
                EMPTY
            } else if count == 1 && !partial {
                // Filled in below.
                0
            } else {
                let k = offsets.len() as u32 - 1;
                offsets.push(offsets[k as usize] + count);
                MIXED | k
            };
        }
        let mut fill = offsets.clone();
        let mut items = vec![0u32; *offsets.last().unwrap() as usize];
        for &(c, tag) in covers.iter().flatten() {
            let v = &mut cells[c as usize];
            if *v & MIXED == 0 {
                *v = tag;
            } else {
                let f = &mut fill[(*v & !MIXED) as usize];
                items[*f as usize] = tag;
                *f += 1;
            }
        }
        Ok(Self {
            zones,
            grid,
            cells,
            offsets,
            items,
        })
    }

    /// Number of zones.
    pub fn len(&self) -> usize {
        self.zones.len()
    }

    pub fn is_empty(&self) -> bool {
        self.zones.is_empty()
    }

    /// The zones' polygons.
    pub fn zones(&self) -> &[Polygon] {
        &self.zones
    }

    /// `[width, height]` of the raster in cells.
    pub fn grid_shape(&self) -> [usize; 2] {
        [self.grid.nx, self.grid.ny]
    }

    /// The extent the raster spans: the union of the zones' bounding boxes, or `None` if no
    /// zone has a vertex.
    pub fn extent(&self) -> Option<Rect> {
        (self.zones.iter().any(|z| z.num_edges() > 0)).then_some(self.grid.extent)
    }

    /// Raster cells that list zones to check rather than hold one id.
    pub fn mixed_cells(&self) -> usize {
        self.offsets.len() - 1
    }

    /// The raster of zone ids, row-major from the bottom row (`y0`): a zone id, `u32::MAX`
    /// for a cell no zone reaches and `u32::MAX - 1` for a cell with a boundary or several
    /// zones. For display and for hosts that want the raster as a texture.
    pub fn raster(&self) -> Vec<u32> {
        self.cells
            .iter()
            .map(|&v| match v {
                EMPTY => u32::MAX,
                v if v & MIXED != 0 => u32::MAX - 1,
                v => v,
            })
            .collect()
    }

    /// Heap bytes of the raster and its lists (the polygons not included).
    pub fn bytes(&self) -> usize {
        4 * (self.cells.len() + self.offsets.len() + self.items.len())
    }

    /// Calls `f` with every zone containing `(x, y)`, given in the zones' coordinates, in zone
    /// order.
    #[inline]
    pub fn each_zone(&self, x: f64, y: f64, f: impl FnMut(usize)) {
        if let Some(c) = self.grid.cell(x, y) {
            self.each_in(c, x, || y, f);
        }
    }

    /// The zones of a point in cell `c`, whose y is computed only if a boundary is tested.
    #[inline(always)]
    fn each_in(&self, c: usize, x: f64, y: impl FnOnce() -> f64, mut f: impl FnMut(usize)) {
        let v = self.cells[c];
        if v == EMPTY {
            return;
        }
        if v & MIXED == 0 {
            return f(v as usize);
        }
        let k = (v & !MIXED) as usize;
        let mut y = Lazy::Pending(Some(y));
        for &item in &self.items[self.offsets[k] as usize..self.offsets[k + 1] as usize] {
            let z = (item & !PARTIAL) as usize;
            if item & PARTIAL == 0 || self.zones[z].contains(x, y.get()) {
                f(z);
            }
        }
    }

    /// For Web Mercator points in zones given in degrees, the table that finds a point's raster
    /// row from its northing, so that only points tested against a boundary pay for the
    /// conversion back to latitude.
    fn row_table<T: Float>(&self, points: &ZonalPoints<'_, T>) -> Option<RowTable> {
        match points.map {
            Map::Degrees(Coordinates::WebMercator) => RowTable::new(&self.grid),
            _ => None,
        }
    }

    /// Calls `f` with every zone containing point `i`.
    #[inline(always)]
    fn visit<T: Float>(
        &self,
        points: &ZonalPoints<'_, T>,
        rows: Option<&RowTable>,
        i: usize,
        f: impl FnMut(usize),
    ) {
        let Some(t) = rows else {
            let (x, y) = points.at(i);
            return self.each_zone(x, y, f);
        };
        let (x, y) = points.raw(i);
        let (g, lng) = (&self.grid, longitude(x));
        if !(lng >= g.extent.x0 - g.eps_x && lng <= g.extent.x1 + g.eps_x) {
            return;
        }
        if let Some(r) = t.row(y) {
            self.each_in(r * g.nx + g.col(lng), lng, || latitude(y), f);
        }
    }

    /// The zones containing `(x, y)`, in zone order.
    pub fn zones_at(&self, x: f64, y: f64) -> Vec<usize> {
        let mut out = Vec::new();
        self.each_zone(x, y, |z| out.push(z));
        out
    }

    /// The first zone containing each point, or -1, written to `out` (one entry per point;
    /// rows not aggregated keep their value).
    pub fn locate<T: Float>(
        &self,
        points: &ZonalPoints<'_, T>,
        out: &mut [i64],
    ) -> Result<(), Error> {
        check_len("out", out.len(), points.x.len())?;
        let rows = self.row_table(points);
        let first = |i: usize| {
            let mut zone = -1i64;
            self.visit(points, rows.as_ref(), i, |z| {
                if zone < 0 {
                    zone = z as i64
                }
            });
            zone
        };
        #[cfg(feature = "parallel")]
        if points.parallel && matches!(points.rows, Rows::All) && points.selection.is_none() {
            use rayon::prelude::*;
            out.par_iter_mut()
                .enumerate()
                .with_min_len(CHUNK)
                .for_each(|(i, o)| *o = first(i));
            return Ok(());
        }
        points.each(0..points.work(), |i| out[i] = first(i));
        Ok(())
    }

    /// One value per zone: the count of points (of non-NaN values, with values), or the sum,
    /// min, max or mean of their values.
    ///
    /// Parallel sums and means can round differently from a serial pass because each worker
    /// sums its own points first.
    pub fn aggregate<T: Float>(
        &self,
        points: &ZonalPoints<'_, T>,
        reduction: Reduction,
    ) -> Result<ZonalValues, Error> {
        let n = self.zones.len();
        let Some(values) = points.values else {
            if reduction.needs_values() {
                return Err(Error::MissingValues(reduction));
            }
            return Ok(ZonalValues::Count(
                self.run(points, || Counts(vec![0; n])).0,
            ));
        };
        let s = self.run(points, || Stats::new(values, n, reduction));
        let empty = |i: usize| s.count[i] == 0;
        let floats = |v: Vec<f64>| {
            v.into_iter()
                .enumerate()
                .map(|(i, v)| if empty(i) { f64::NAN } else { v })
                .collect()
        };
        Ok(match reduction {
            Reduction::Count => ZonalValues::Count(s.count.clone()),
            Reduction::Sum => ZonalValues::Float(floats(s.sum.clone())),
            Reduction::Min => ZonalValues::Float(floats(s.min.clone())),
            Reduction::Max => ZonalValues::Float(floats(s.max.clone())),
            Reduction::Mean => ZonalValues::Float(
                s.sum
                    .iter()
                    .zip(&s.count)
                    .map(|(&sum, &c)| if c == 0 { f64::NAN } else { sum / c as f64 })
                    .collect(),
            ),
        })
    }

    /// Points per zone and category, `len() * ncat` counts with the categories of one zone
    /// contiguous. Codes outside `0..ncat` (pandas uses -1 for missing) are skipped.
    pub fn count_cat<T: Float>(
        &self,
        points: &ZonalPoints<'_, T>,
        codes: &[i32],
        ncat: usize,
    ) -> Result<Vec<u64>, Error> {
        check_len("codes", codes.len(), points.x.len())?;
        let size = self
            .zones
            .len()
            .checked_mul(ncat)
            .ok_or_else(|| Error::Invalid("zones times categories overflows".into()))?;
        let acc = self.run(points, || Categories {
            codes,
            ncat,
            counts: vec![0; size],
        });
        Ok(acc.counts)
    }

    fn run<T: Float, A: Acc>(&self, points: &ZonalPoints<'_, T>, make: impl Fn() -> A + Sync) -> A {
        let rows = self.row_table(points);
        let scan = |part: Range<usize>, acc: &mut A| {
            points.each(part, |i| {
                self.visit(points, rows.as_ref(), i, |z| acc.add(z, i));
            });
        };
        let work = points.work();
        #[cfg(feature = "parallel")]
        if points.parallel && work > CHUNK && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            return (0..work.div_ceil(CHUNK))
                .into_par_iter()
                .fold(&make, |mut acc, c| {
                    scan(c * CHUNK..work.min((c + 1) * CHUNK), &mut acc);
                    acc
                })
                .reduce_with(|mut a, b| {
                    a.merge(b);
                    a
                })
                .unwrap_or_else(&make);
        }
        let mut acc = make();
        scan(0..work, &mut acc);
        acc
    }
}

/// A value computed on first use.
enum Lazy<F> {
    Pending(Option<F>),
    Done(f64),
}

impl<F: FnOnce() -> f64> Lazy<F> {
    #[inline(always)]
    fn get(&mut self) -> f64 {
        if let Self::Pending(f) = self {
            *self = Self::Done(f.take().expect("pending")());
        }
        match self {
            Self::Done(v) => *v,
            Self::Pending(_) => unreachable!(),
        }
    }
}

/// The raster rows of a zone raster in degrees by Web Mercator northing: `bounds[r]` is the
/// northing of the bottom of row `r`, and `start[b]` the row holding the bottom of bucket `b`
/// of a uniform split of the northings, from which a point's row is a short scan up.
///
/// A point near a row boundary may land in the row next to the one its converted latitude
/// falls in, by the rounding of the two conversions; rows are classified widened by far more
/// than that, so the point's zones are the same.
struct RowTable {
    bounds: Vec<f64>,
    start: Vec<u32>,
    scale: f64,
    lo: f64,
    hi: f64,
}

impl RowTable {
    /// Rows per bucket on average; more buckets than rows keep the scan short where Mercator
    /// stretches rows near the poles.
    const BUCKETS_PER_ROW: usize = 4;

    fn new(grid: &Grid) -> Option<Self> {
        let north = |lat: f64| Coordinates::WebMercator.y(lat);
        let e = &grid.extent;
        let (lo, hi) = (north(e.y0 - grid.eps_y), north(e.y1 + grid.eps_y));
        if grid.sy == 0.0 || !lo.is_finite() || !hi.is_finite() {
            return None;
        }
        let ny = grid.ny;
        let mut bounds: Vec<f64> = (0..ny).map(|r| north(e.y0 + r as f64 / grid.sy)).collect();
        bounds.push(north(e.y1));
        let span = bounds[ny] - bounds[0];
        if span.is_nan() || span <= 0.0 {
            return None;
        }
        let nb = ny * Self::BUCKETS_PER_ROW;
        let scale = nb as f64 / span;
        let mut start = Vec::with_capacity(nb);
        let mut r = 0;
        for b in 0..nb {
            let y = bounds[0] + b as f64 / scale;
            while r + 1 < ny && bounds[r + 1] <= y {
                r += 1;
            }
            start.push(r as u32);
        }
        Some(Self {
            bounds,
            start,
            scale,
            lo,
            hi,
        })
    }

    #[inline(always)]
    fn row(&self, y: f64) -> Option<usize> {
        if !(y >= self.lo && y <= self.hi) {
            return None;
        }
        let b = (((y - self.bounds[0]) * self.scale) as usize).min(self.start.len() - 1);
        let mut r = self.start[b] as usize;
        let last = self.bounds.len() - 2;
        while r < last && y >= self.bounds[r + 1] {
            r += 1;
        }
        Some(r)
    }
}

/// Raster columns, rows and extent for these zones.
fn shape(zones: &[Polygon], max_cells: usize) -> (usize, usize, Rect) {
    let mut extent = Rect::new(
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    let mut sides = Vec::new();
    for z in zones.iter().filter(|z| z.num_edges() > 0) {
        let b = z.bbox();
        extent.x0 = extent.x0.min(b.x0);
        extent.y0 = extent.y0.min(b.y0);
        extent.x1 = extent.x1.max(b.x1);
        extent.y1 = extent.y1.max(b.y1);
        let (w, h) = (b.x1 - b.x0, b.y1 - b.y0);
        sides.push(if w > 0.0 && h > 0.0 {
            (w * h).sqrt()
        } else {
            w.max(h)
        });
    }
    if sides.is_empty() {
        return (1, 1, Rect::new(0.0, 0.0, 0.0, 0.0));
    }
    let mid = sides.len() / 2;
    let (_, &mut side, _) = sides.select_nth_unstable_by(mid, f64::total_cmp);
    let (w, h) = (extent.x1 - extent.x0, extent.y1 - extent.y0);
    if side.is_nan() || side <= 0.0 {
        return (1, 1, extent);
    }
    let cell = side / CELLS_PER_ZONE_SIDE;
    let mut nx = (w / cell).ceil().clamp(1.0, 1e9);
    let mut ny = (h / cell).ceil().clamp(1.0, 1e9);
    let max = max_cells as f64;
    if nx * ny > max {
        let f = (max / (nx * ny)).sqrt();
        nx = (nx * f).floor().max(1.0);
        ny = (ny * f).floor().max(1.0);
        // One axis at 1 leaves the rest to the other.
        nx = nx.min((max / ny).floor()).max(1.0);
        ny = ny.min((max / nx).floor()).max(1.0);
    }
    (nx as usize, ny as usize, extent)
}

/// Adds `(cell, id)` for every cell of `cols` x `rows` the zone covers, with [`PARTIAL`] where
/// its boundary may cross the cell, classifying blocks of cells before single ones.
fn cover(
    grid: &Grid,
    zone: &Polygon,
    id: u32,
    cols: Range<usize>,
    rows: Range<usize>,
    out: &mut Vec<(u32, u32)>,
) {
    if cols.is_empty() || rows.is_empty() {
        return;
    }
    match zone.classify(&grid.rect(&cols, &rows)) {
        Coverage::Outside => {}
        Coverage::Inside => {
            for r in rows {
                out.extend(cols.clone().map(|c| ((r * grid.nx + c) as u32, id)));
            }
        }
        Coverage::Partial if cols.len() == 1 && rows.len() == 1 => {
            out.push(((rows.start * grid.nx + cols.start) as u32, id | PARTIAL));
        }
        Coverage::Partial => {
            if cols.len() >= rows.len() {
                let mid = cols.start + cols.len() / 2;
                cover(grid, zone, id, cols.start..mid, rows.clone(), out);
                cover(grid, zone, id, mid..cols.end, rows, out);
            } else {
                let mid = rows.start + rows.len() / 2;
                cover(grid, zone, id, cols.clone(), rows.start..mid, out);
                cover(grid, zone, id, cols, mid..rows.end, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<[f64; 2]> {
        vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    }

    fn zones(rings: Vec<Vec<Vec<[f64; 2]>>>, max_cells: usize) -> Zones {
        let polys = rings
            .into_iter()
            .map(|r| Polygon::from_rings(r).unwrap())
            .collect();
        Zones::from_polygons(polys, max_cells).unwrap()
    }

    fn brute(z: &Zones, x: f64, y: f64) -> Vec<usize> {
        (0..z.len())
            .filter(|&i| z.zones()[i].contains(x, y))
            .collect()
    }

    #[test]
    fn shared_edges_count_once() {
        // A 4x4 checkerboard of unit squares: every lattice point belongs to exactly one square
        // inside the board, the one to its upper right.
        let mut rings = Vec::new();
        for j in 0..4 {
            for i in 0..4 {
                let (x, y) = (i as f64, j as f64);
                rings.push(vec![square(x, y, x + 1.0, y + 1.0)]);
            }
        }
        for max_cells in [1, 7, 64, 1 << 12] {
            let z = zones(rings.clone(), max_cells);
            for j in 0..=8 {
                for i in 0..=8 {
                    let (x, y) = (i as f64 * 0.5, j as f64 * 0.5);
                    let hit = z.zones_at(x, y);
                    assert_eq!(hit, brute(&z, x, y));
                    let inside = x < 4.0 && y < 4.0;
                    assert_eq!(hit.len(), inside as usize, "({x}, {y})");
                    if inside {
                        assert_eq!(hit[0], (y as usize) * 4 + x as usize);
                    }
                }
            }
        }
    }

    #[test]
    fn holes_and_multipolygons() {
        let shell = square(0.0, 0.0, 10.0, 10.0);
        let hole = square(2.0, 2.0, 8.0, 8.0);
        let island = square(4.0, 4.0, 6.0, 6.0);
        let z = zones(
            vec![vec![shell, hole.clone(), island], vec![hole], vec![]],
            1 << 10,
        );
        assert_eq!(z.zones_at(1.0, 1.0), [0]);
        assert_eq!(z.zones_at(3.0, 3.0), [1]);
        assert_eq!(z.zones_at(5.0, 5.0), [0, 1]);
        assert_eq!(z.zones_at(2.0, 5.0), [1]);
        assert_eq!(z.zones_at(8.0, 5.0), [0]);
        assert!(z.zones_at(11.0, 5.0).is_empty());
        assert!(z.zones_at(f64::NAN, 5.0).is_empty());
    }

    #[test]
    fn random_points_match_the_polygon_test() {
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut rings = Vec::new();
        for _ in 0..40 {
            let (cx, cy, r) = (rnd() * 100.0, rnd() * 100.0, 1.0 + rnd() * 15.0);
            let n = 3 + (rnd() * 30.0) as usize;
            let ring: Vec<[f64; 2]> = (0..n)
                .map(|k| {
                    let a = k as f64 / n as f64 * std::f64::consts::TAU;
                    let rr = r * (0.3 + 0.7 * rnd());
                    [cx + rr * a.cos(), cy + rr * a.sin()]
                })
                .collect();
            rings.push(vec![ring]);
        }
        let z = zones(rings, 1 << 14);
        assert!(z.mixed_cells() > 0);
        let n = 20000;
        let x: Vec<f64> = (0..n).map(|_| rnd() * 110.0 - 5.0).collect();
        let y: Vec<f64> = (0..n).map(|_| rnd() * 110.0 - 5.0).collect();
        let v: Vec<f64> = (0..n).map(|_| rnd()).collect();
        let mut expect = vec![0u64; z.len()];
        let mut sum = vec![-0.0f64; z.len()];
        for i in 0..n {
            assert_eq!(z.zones_at(x[i], y[i]), brute(&z, x[i], y[i]));
            for k in brute(&z, x[i], y[i]) {
                expect[k] += 1;
                sum[k] += v[i];
            }
        }
        for parallel in [false, true] {
            let p = ZonalPoints::new(&x, &y).unwrap().parallel(parallel);
            assert_eq!(
                z.aggregate(&p, Reduction::Count).unwrap(),
                ZonalValues::Count(expect.clone())
            );
            let p = p.values(&v).unwrap();
            let ZonalValues::Float(s) = z.aggregate(&p, Reduction::Sum).unwrap() else {
                panic!()
            };
            for k in 0..z.len() {
                if expect[k] == 0 {
                    assert!(s[k].is_nan());
                } else {
                    assert!((s[k] - sum[k]).abs() < 1e-9 * expect[k] as f64);
                }
            }
        }
    }

    #[test]
    fn rows_selection_and_categories() {
        let z = zones(
            vec![
                vec![square(0.0, 0.0, 1.0, 1.0)],
                vec![square(1.0, 0.0, 2.0, 1.0)],
            ],
            16,
        );
        let x = [0.5, 1.5, 1.0, 0.0, 2.0, 0.25];
        let y = [0.5; 6];
        let codes = [0, 1, 1, 0, 1, -1];
        let p = ZonalPoints::new(&x, &y).unwrap();
        assert_eq!(z.count_cat(&p, &codes, 2).unwrap(), [2, 0, 0, 2]);
        let sel = Selection::from_indices(6, &[0, 1, 2]).unwrap();
        let ps = p.selection(&sel).unwrap();
        assert_eq!(
            z.aggregate(&ps, Reduction::Count).unwrap(),
            ZonalValues::Count(vec![1, 2])
        );
        let ranges = [0..1, 3..6];
        let pr = p.rows(Rows::Ranges(&ranges)).unwrap();
        assert_eq!(
            z.aggregate(&pr, Reduction::Count).unwrap(),
            ZonalValues::Count(vec![3, 0])
        );
        let idx = [2u32, 4];
        let pi = p.rows(Rows::Indices(&idx)).unwrap();
        assert_eq!(
            z.aggregate(&pi, Reduction::Count).unwrap(),
            ZonalValues::Count(vec![0, 1])
        );
        let mut out = vec![7i64; 6];
        z.locate(&p, &mut out).unwrap();
        assert_eq!(out, [0, 1, 1, 0, -1, 0]);
    }

    #[test]
    fn reductions_skip_nan_and_rank_zeros() {
        let z = zones(
            vec![
                vec![square(0.0, 0.0, 1.0, 1.0)],
                vec![square(5.0, 5.0, 6.0, 6.0)],
            ],
            64,
        );
        let x = [0.1, 0.2, 0.3, 0.4];
        let y = [0.5; 4];
        let v = [0.0, -0.0, f64::NAN, 3.0];
        let p = ZonalPoints::new(&x, &y).unwrap().values(&v).unwrap();
        let get = |r| match z.aggregate(&p, r).unwrap() {
            ZonalValues::Float(v) => v,
            ZonalValues::Count(c) => c.into_iter().map(|c| c as f64).collect(),
        };
        assert_eq!(get(Reduction::Count)[0], 3.0);
        assert_eq!(get(Reduction::Sum)[0], 3.0);
        assert_eq!(get(Reduction::Mean)[0], 1.0);
        assert_eq!(get(Reduction::Max)[0], 3.0);
        let min = get(Reduction::Min)[0];
        assert!(min == 0.0 && min.is_sign_negative());
        assert!(get(Reduction::Sum)[1].is_nan());
        let neg = [-0.0f64];
        let one = ZonalPoints::new(&x[..1], &y[..1])
            .unwrap()
            .values(&neg)
            .unwrap();
        let ZonalValues::Float(s) = z.aggregate(&one, Reduction::Sum).unwrap() else {
            panic!()
        };
        assert!(s[0] == 0.0 && s[0].is_sign_negative());
    }

    #[test]
    fn mercator_points_in_degree_zones() {
        use crate::projection::{easting, northing};
        let z = zones(vec![vec![square(10.0, 40.0, 20.0, 50.0)]], 64);
        let (lng, lat) = ([15.0, 25.0, 10.0], [45.0, 45.0, 40.0]);
        let x: Vec<f64> = lng.iter().map(|&v| easting(v)).collect();
        let y: Vec<f64> = lat.iter().map(|&v| northing(v)).collect();
        let p = ZonalPoints::new(&x, &y)
            .unwrap()
            .coordinates(Coordinates::WebMercator);
        let mut out = vec![0i64; 3];
        z.locate(&p, &mut out).unwrap();
        assert_eq!(out[..2], [0, -1]);

        let metres = zones(
            vec![vec![square(
                easting(10.0),
                northing(40.0),
                easting(20.0),
                northing(50.0),
            )]],
            64,
        );
        let p = ZonalPoints::new(&lng, &lat)
            .unwrap()
            .units("mercator", "lnglat")
            .unwrap();
        metres.locate(&p, &mut out).unwrap();
        assert_eq!(out[..2], [0, -1]);
        assert!(ZonalPoints::new(&lng, &lat)
            .unwrap()
            .units("wgs84", "lnglat")
            .is_err());
    }

    #[test]
    fn mercator_rows_match_the_converted_points() {
        use crate::projection::{easting, latitude, longitude, northing};
        let mut seed = 99u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut rings = Vec::new();
        for _ in 0..30 {
            let (cx, cy, r) = (
                rnd() * 300.0 - 150.0,
                rnd() * 160.0 - 80.0,
                1.0 + rnd() * 10.0,
            );
            let n = 3 + (rnd() * 20.0) as usize;
            let ring: Vec<[f64; 2]> = (0..n)
                .map(|k| {
                    let a = k as f64 / n as f64 * std::f64::consts::TAU;
                    let rr = r * (0.3 + 0.7 * rnd());
                    [cx + rr * a.cos(), (cy + rr * a.sin()).clamp(-84.0, 84.0)]
                })
                .collect();
            rings.push(vec![ring]);
        }
        let z = zones(rings, 1 << 14);
        let [nx, ny] = z.grid_shape();
        let e = z.extent().unwrap();
        let mut x = Vec::new();
        let mut y = Vec::new();
        for _ in 0..20000 {
            x.push(easting(rnd() * 320.0 - 160.0));
            y.push(northing(rnd() * 176.0 - 88.0));
        }
        for r in 0..=ny {
            let lat = e.y0 + (e.y1 - e.y0) * r as f64 / ny as f64;
            for k in 0..20 {
                let lng = e.x0 + (e.x1 - e.x0) * k as f64 / 19.0;
                let (px, py) = (easting(lng), northing(lat));
                for d in [-1.0, 0.0, 1.0] {
                    x.push(px);
                    y.push(py + d * py.abs().max(1.0) * f64::EPSILON);
                }
            }
        }
        let lng: Vec<f64> = x.iter().map(|&v| longitude(v)).collect();
        let lat: Vec<f64> = y.iter().map(|&v| latitude(v)).collect();
        let merc = ZonalPoints::new(&x, &y)
            .unwrap()
            .coordinates(Coordinates::WebMercator);
        let deg = ZonalPoints::new(&lng, &lat).unwrap();
        assert!(z.row_table(&merc).is_some() && nx > 0);
        let (mut a, mut b) = (vec![0i64; x.len()], vec![0i64; x.len()]);
        z.locate(&merc, &mut a).unwrap();
        z.locate(&deg, &mut b).unwrap();
        assert_eq!(a, b);
        assert!(a.iter().any(|&v| v >= 0));
        let count = |p: &ZonalPoints<'_, f64>| match z.aggregate(p, Reduction::Count).unwrap() {
            ZonalValues::Count(c) => c,
            _ => unreachable!(),
        };
        assert_eq!(count(&merc), count(&deg));
    }

    #[test]
    fn resolution_follows_the_zone_size() {
        let mut rings = Vec::new();
        for i in 0..10 {
            let x = i as f64 * 10.0;
            rings.push(vec![square(x, 0.0, x + 10.0, 10.0)]);
        }
        let z = zones(rings.clone(), DEFAULT_MAX_CELLS);
        assert_eq!(z.grid_shape(), [320, 32]);
        let z = zones(rings, 1000);
        let [w, h] = z.grid_shape();
        assert!(w * h <= 1000 && w > h);
    }
}
