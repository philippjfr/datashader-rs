//! Borrowed GeoArrow-style vertex buffers shared by the geometry glyphs.

pub use crate::line::Offsets;
use crate::{check_len, Error, Float};

/// Vertex coordinates, either as separate x and y buffers (a GeoArrow struct of `x` and `y`)
/// or as interleaved xy pairs (a GeoArrow fixed-size list of two).
#[derive(Clone, Copy)]
pub struct Vertices<'a, T> {
    pub(crate) x: &'a [T],
    pub(crate) y: &'a [T],
    pub(crate) interleaved: bool,
}

impl<'a, T: Float> Vertices<'a, T> {
    pub fn separate(x: &'a [T], y: &'a [T]) -> Result<Self, Error> {
        check_len("y", y.len(), x.len())?;
        Ok(Self {
            x,
            y,
            interleaved: false,
        })
    }

    pub fn interleaved(xy: &'a [T]) -> Result<Self, Error> {
        if !xy.len().is_multiple_of(2) {
            return Err(Error::Invalid("expected xy pairs".into()));
        }
        Ok(Self {
            x: xy,
            y: &[],
            interleaved: true,
        })
    }

    /// Number of vertices.
    pub fn len(&self) -> usize {
        if self.interleaved {
            self.x.len() / 2
        } else {
            self.x.len()
        }
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    #[inline(always)]
    pub(crate) fn at(&self, i: usize) -> (f64, f64) {
        if self.interleaved {
            (self.x[2 * i].to_f64(), self.x[2 * i + 1].to_f64())
        } else {
            (self.x[i].to_f64(), self.y[i].to_f64())
        }
    }
}
