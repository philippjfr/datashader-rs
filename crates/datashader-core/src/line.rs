//! Non-antialiased paths on linear axes, following datashader's glyphs/line.py.

use std::ops::Range;

use crate::geometry::Vertices;
use crate::glyph::Glyph;
use crate::{check_len, Canvas, Error, Float};

/// Arrow List or LargeList offsets into a borrowed vertex buffer. Slices may
/// start at a nonzero offset. The final offset is exclusive.
#[derive(Clone, Copy)]
pub enum Offsets<'a> {
    I32(&'a [i32]),
    I64(&'a [i64]),
}

impl Offsets<'_> {
    #[inline]
    pub(crate) fn at(self, i: usize) -> usize {
        match self {
            Self::I32(v) => v[i] as usize,
            Self::I64(v) => v[i] as usize,
        }
    }

    /// Number of lists, after checking the offsets index `0..=len`.
    pub(crate) fn validate(self, len: usize) -> Result<usize, Error> {
        fn check<T: Copy + Ord + TryInto<usize>>(v: &[T], vertices: usize) -> Result<usize, Error> {
            if v.first().is_none_or(|i| (*i).try_into().is_err())
                || !v.is_sorted()
                || v[v.len() - 1].try_into().ok().is_none_or(|i| i > vertices)
            {
                return Err(Error::Invalid(
                    "offsets must be nonempty, nondecreasing and within the vertex buffers".into(),
                ));
            }
            Ok(v.len() - 1)
        }
        match self {
            Self::I32(v) => check(v, len),
            Self::I64(v) => check(v, len),
        }
    }
}

#[derive(Clone, Copy)]
enum Paths<'a> {
    Columns(usize),
    Rows(usize),
    Ragged {
        offsets: Offsets<'a>,
        interleaved: bool,
        starts: Option<&'a [bool]>,
        // Multilinestrings: row i draws lines parts[i]..parts[i + 1].
        parts: Option<Offsets<'a>>,
    },
}

/// Borrowed line coordinates. Use with [crate::glyph::aggregate] or
/// [crate::glyph::count_cat]. Non-finite vertices break the path.
pub struct Lines<'a, T> {
    x: &'a [T],
    y: &'a [T],
    rows: usize,
    paths: Paths<'a>,
}

impl<'a, T: Float> Lines<'a, T> {
    /// One or more consecutive columns of `rows` vertices. A single column on
    /// either axis broadcasts. Segment i to i+1 takes its value from row i.
    pub fn columns(x: &'a [T], y: &'a [T], rows: usize) -> Result<Self, Error> {
        let len = x.len().max(y.len());
        let cols = len / rows.max(1);
        if len != cols * rows || (rows > 0 && cols == 0) {
            return Err(Error::Invalid("expected whole columns of vertices".into()));
        }
        for (name, n) in [("x", x.len()), ("y", y.len())] {
            if n != rows {
                check_len(name, n, len)?;
            }
        }
        Ok(Self {
            x,
            y,
            rows,
            paths: Paths::Columns(cols),
        })
    }

    /// One path per row, in row-major order. A slice of length `cols` supplies
    /// constant coordinates shared by all rows. Two columns give segments.
    pub fn matrix(x: &'a [T], y: &'a [T], rows: usize, cols: usize) -> Result<Self, Error> {
        let len = rows
            .checked_mul(cols)
            .ok_or_else(|| Error::Invalid("matrix too large".into()))?;
        for (name, n) in [("x", x.len()), ("y", y.len())] {
            if n != cols {
                check_len(name, n, len)?;
            }
        }
        Ok(Self {
            x,
            y,
            rows,
            paths: Paths::Rows(cols),
        })
    }

    /// One variable-length path per row, with separate x and y buffers.
    pub fn ragged(x: &'a [T], y: &'a [T], offsets: Offsets<'a>) -> Result<Self, Error> {
        check_len("y", y.len(), x.len())?;
        let rows = offsets.validate(x.len())?;
        Ok(Self {
            x,
            y,
            rows,
            paths: Paths::Ragged {
                offsets,
                interleaved: false,
                starts: None,
                parts: None,
            },
        })
    }

    /// Interleaved GeoArrow linestrings. Offsets count xy pairs. Optionally
    /// suppress the first pixel of individual paths (e.g. closed rings).
    pub fn interleaved(
        xy: &'a [T],
        offsets: Offsets<'a>,
        starts: Option<&'a [bool]>,
    ) -> Result<Self, Error> {
        if !xy.len().is_multiple_of(2) {
            return Err(Error::Invalid("expected xy pairs".into()));
        }
        let rows = offsets.validate(xy.len() / 2)?;
        if let Some(s) = starts {
            check_len("starts", s.len(), rows)?;
        }
        Ok(Self {
            x: xy,
            y: &[],
            rows,
            paths: Paths::Ragged {
                offsets,
                interleaved: true,
                starts,
                parts: None,
            },
        })
    }

    /// GeoArrow linestrings over [`Vertices`], line `i` holding vertices
    /// `lines[i]..lines[i + 1]`, or multilinestrings, row `i` holding lines
    /// `parts[i]..parts[i + 1]`, each part drawn as its own path.
    pub fn geometry(
        vertices: Vertices<'a, T>,
        lines: Offsets<'a>,
        parts: Option<Offsets<'a>>,
    ) -> Result<Self, Error> {
        let n = lines.validate(vertices.len())?;
        let rows = match parts {
            Some(p) => p.validate(n)?,
            None => n,
        };
        Ok(Self {
            x: vertices.x,
            y: vertices.y,
            rows,
            paths: Paths::Ragged {
                offsets: lines,
                interleaved: vertices.interleaved,
                starts: None,
                parts,
            },
        })
    }
}

pub(crate) type Point = (f64, f64);

#[inline]
pub(crate) fn finite((x, y): Point) -> bool {
    x.is_finite() && y.is_finite()
}

impl<T: Float> Glyph for Lines<'_, T> {
    fn rows(&self) -> usize {
        self.rows
    }

    fn work(&self) -> usize {
        match self.paths {
            Paths::Rows(cols) | Paths::Columns(cols) => self.rows * cols,
            Paths::Ragged { offsets, parts, .. } => {
                let (a, b) = parts.map_or((0, self.rows), |p| (p.at(0), p.at(self.rows)));
                offsets.at(b) - offsets.at(a)
            }
        }
    }

    fn draw(&self, canvas: &Canvas, rows: Range<usize>, mut emit: impl FnMut(usize, usize)) {
        let (x, y) = (self.x, self.y);
        let slice = |v: &[T], i: usize, n: usize| if v.len() == n { 0 } else { i * n };
        match self.paths {
            Paths::Columns(cols) => {
                for col in 0..cols {
                    let a = slice(x, col, self.rows);
                    let b = slice(y, col, self.rows);
                    let at = |i: usize| (x[a + i].to_f64(), y[b + i].to_f64());
                    // Each chunk owns segment starts, borrowing the next vertex
                    // and looking back one vertex to distinguish a break from a join.
                    let start = rows.start == 0 || !finite(at(rows.start - 1));
                    let end = rows.end.min(self.rows.saturating_sub(1));
                    path::<T>(canvas, rows.start..end, start, at, &mut emit);
                }
            }
            Paths::Rows(cols) => {
                for i in rows {
                    let a = slice(x, i, cols);
                    let b = slice(y, i, cols);
                    path::<T>(
                        canvas,
                        0..cols.saturating_sub(1),
                        true,
                        |j| (x[a + j].to_f64(), y[b + j].to_f64()),
                        |_, c| emit(i, c),
                    );
                }
            }
            Paths::Ragged {
                offsets,
                interleaved,
                starts,
                parts,
            } => {
                let at = |j: usize| {
                    if interleaved {
                        (x[2 * j].to_f64(), x[2 * j + 1].to_f64())
                    } else {
                        (x[j].to_f64(), y[j].to_f64())
                    }
                };
                for i in rows {
                    let lines = parts.map_or(i..i + 1, |p| p.at(i)..p.at(i + 1));
                    for l in lines {
                        let range = offsets.at(l)..offsets.at(l + 1).saturating_sub(1);
                        path::<T>(canvas, range, starts.is_none_or(|s| s[l]), at, |_, c| {
                            emit(i, c)
                        });
                    }
                }
            }
        }
    }
}

#[inline]
pub(crate) fn path<T: Float>(
    canvas: &Canvas,
    segments: Range<usize>,
    mut start: bool,
    at: impl Fn(usize) -> Point,
    mut emit: impl FnMut(usize, usize),
) {
    if segments.is_empty() {
        return;
    }
    let mut a = at(segments.start);
    for i in segments {
        let b = at(i + 1);
        if finite(a) && finite(b) {
            if let Some((p, q, first, last)) = clip::<T>(canvas, a, b) {
                let x = |v| canvas.x().clipped_pixel(v) as isize;
                let y = |v| canvas.y().clipped_pixel(v) as isize;
                let from = (x(p.0), y(p.1));
                let to = (x(q.0), y(q.1));
                // Even at a join, an unclipped subpixel segment contributes once.
                let include = start || first || (!last && from == to);
                draw(canvas.width(), from, to, include, |c| emit(i, c));
            }
        }
        start = !finite(a);
        a = b;
    }
}

// Liang-Barsky in data space. Keep the original endpoints when not clipped:
// reconstructing them from a delta can change which pixel they snap to.
#[inline]
fn clip<T: Float>(canvas: &Canvas, a: Point, b: Point) -> Option<(Point, Point, bool, bool)> {
    let (xmin, xmax) = canvas.x().clip_bounds();
    let (ymin, ymax) = canvas.y().clip_bounds();
    if a.0 >= xmin
        && a.0 <= xmax
        && a.1 >= ymin
        && a.1 <= ymax
        && b.0 >= xmin
        && b.0 <= xmax
        && b.1 >= ymin
        && b.1 <= ymax
    {
        return Some((a, b, false, false));
    }
    if (a.0 < xmin && b.0 < xmin)
        || (a.0 > xmax && b.0 > xmax)
        || (a.1 < ymin && b.1 < ymin)
        || (a.1 > ymax && b.1 > ymax)
    {
        return None;
    }
    // Numba subtracts the two input coordinates before promoting to f64.
    let dx = T::from_f64(b.0 - a.0).to_f64();
    let dy = T::from_f64(b.1 - a.1).to_f64();
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for (p, q) in [
        (-dx, a.0 - xmin),
        (dx, xmax - a.0),
        (-dy, a.1 - ymin),
        (dy, ymax - a.1),
    ] {
        if p < 0.0 && q < 0.0 {
            lo = lo.max(q / p);
        } else if p > 0.0 && q < p {
            hi = hi.min(q / p);
        } else if q < 0.0 {
            return None;
        }
        if lo > hi {
            return None;
        }
    }
    let point = |t| (a.0 + t * dx, a.1 + t * dy);
    Some((
        if lo > 0.0 { point(lo) } else { a },
        if hi < 1.0 { point(hi) } else { b },
        lo > 0.0,
        hi < 1.0,
    ))
}

// Bresenham with datashader's directional tie break: step the minor axis
// on zero error only when travelling forward along the major axis.
#[inline]
fn draw(
    width: usize,
    (x, y): (isize, isize),
    (u, v): (isize, isize),
    include: bool,
    mut emit: impl FnMut(usize),
) {
    let (dx, dy) = (u - x, v - y);
    let (sx, sy) = (dx.signum(), dy.signum() * width as isize);
    let (major, minor, step, cross) = if dx.abs() >= dy.abs() {
        (dx.abs(), dy.abs(), sx, sy)
    } else {
        (dy.abs(), dx.abs(), sy, sx)
    };
    let mut cell = y * width as isize + x;
    if include {
        emit(cell as usize);
    }
    let mut error = 2 * minor - major;
    for _ in 0..major {
        if error > 0 || (error == 0 && step > 0) {
            error -= 2 * major;
            cell += cross;
        }
        error += 2 * minor;
        cell += step;
        emit(cell as usize);
    }
}
