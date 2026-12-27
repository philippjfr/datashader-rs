//! Point and multipoint geometry, following datashader's `MultiPointGeometry` and
//! `MultiPointGeoPandas`: every vertex contributes its row's value once.

use std::ops::Range;

use crate::geometry::{Offsets, Vertices};
use crate::glyph::Glyph;
use crate::{Canvas, Error, Float};

/// One point per row, or a GeoArrow multipoint (one list of vertices per row). Use with
/// [crate::glyph::aggregate] or [crate::glyph::count_cat]. Vertices with a NaN coordinate,
/// such as GeoArrow's empty points, are skipped.
pub struct MultiPoints<'a, T> {
    vertices: Vertices<'a, T>,
    offsets: Option<Offsets<'a>>,
    rows: usize,
}

impl<'a, T: Float> MultiPoints<'a, T> {
    /// One vertex per row.
    pub fn points(vertices: Vertices<'a, T>) -> Self {
        Self {
            rows: vertices.len(),
            vertices,
            offsets: None,
        }
    }

    /// Row `i` holds vertices `offsets[i]..offsets[i + 1]`.
    pub fn multi(vertices: Vertices<'a, T>, offsets: Offsets<'a>) -> Result<Self, Error> {
        Ok(Self {
            rows: offsets.validate(vertices.len())?,
            vertices,
            offsets: Some(offsets),
        })
    }

    fn span(&self, rows: Range<usize>) -> Range<usize> {
        match self.offsets {
            Some(o) => o.at(rows.start)..o.at(rows.end),
            None => rows,
        }
    }
}

impl<T: Float> Glyph for MultiPoints<'_, T> {
    fn rows(&self) -> usize {
        self.rows
    }

    fn work(&self) -> usize {
        self.span(0..self.rows).len()
    }

    fn draw(&self, canvas: &Canvas, rows: Range<usize>, mut emit: impl FnMut(usize, usize)) {
        let width = canvas.width();
        let (ax, ay) = (canvas.x(), canvas.y());
        for i in rows {
            for j in self.span(i..i + 1) {
                let (x, y) = self.vertices.at(j);
                if let (Some(px), Some(py)) = (ax.vertex_pixel(x), ay.vertex_pixel(y)) {
                    emit(i, py * width + px);
                }
            }
        }
    }
}
