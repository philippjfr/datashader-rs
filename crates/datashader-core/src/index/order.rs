//! A row permutation that sorts points by their [`GridIndex`] cell, so spatially close points
//! get close row numbers.
//!
//! A lasso or box over rows in their original order selects rows scattered over the whole
//! bitmask, which the selection wire format cannot compress (12.5 MB per update at 1e8 rows).
//! Reordering the columns once at load with [`RowOrder::apply`] turns the same selection into
//! a few long runs per grid block. [`RowOrder::to_original`] and
//! [`RowOrder::to_sorted`] translate selections between the two row numberings, for
//! linked views or exports that keep the original order.
//!
//! ```
//! use datashader_core::index::RowOrder;
//! use datashader_core::selection::Selection;
//!
//! let x = [0.9_f64, 0.1, 0.8, 0.2];
//! let y = [0.9_f64, 0.1, 0.9, 0.2];
//! let order = RowOrder::morton(&x, &y)?;
//! let (xs, ys) = (order.apply(&x)?, order.apply(&y)?);
//! assert_eq!(xs[order.sorted_row(1)], x[1]);
//!
//! let sorted = Selection::from_indices(4, &[0, 1])?;
//! let original = order.to_original(&sorted)?;
//! assert_eq!(order.to_sorted(&original)?, sorted);
//! # Ok::<(), datashader_core::Error>(())
//! ```

use super::GridIndex;
use crate::selection::Selection;
use crate::{check_len, Error, Float};

/// Fewest rows for which `apply` and `to_sorted` use rayon's pool.
#[cfg(feature = "parallel")]
const PAR_MIN: usize = 1 << 16;

/// A permutation of rows `0..len`: sorted row `i` is original row `order()[i]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowOrder {
    order: Vec<u32>,
}

impl RowOrder {
    /// Rows sorted by the Morton-ordered cell of a [`GridIndex`] with the default
    /// resolution. Within a cell, and for the rows with a NaN or infinite coordinate (which
    /// go last), rows keep their original order.
    pub fn morton<T: Float>(x: &[T], y: &[T]) -> Result<Self, Error> {
        Ok(Self::from_index(&GridIndex::new(x, y)?))
    }

    /// [`morton`](Self::morton) with about `cells` grid cells; more cells order the points
    /// within what would be one default cell too.
    pub fn morton_with_cells<T: Float>(x: &[T], y: &[T], cells: usize) -> Result<Self, Error> {
        Ok(Self::from_index(&GridIndex::with_cells(x, y, cells)?))
    }

    /// Rows sorted by their distance along a Hilbert curve of order 16 over the extent of
    /// the finite points (see [`HilbertCurve`](super::HilbertCurve)), ties in row order, then
    /// the rows with a NaN or infinite coordinate in row order. Columns reordered by it are
    /// what [`HilbertIndex`](super::HilbertIndex) indexes.
    pub fn hilbert<T: Float>(x: &[T], y: &[T]) -> Result<Self, Error> {
        Ok(Self {
            order: super::hilbert::sort_rows(x, y)?,
        })
    }

    /// The order of an existing index: its indexed rows in cell order, then the rows it left
    /// out. An index built over the reordered coordinates has the identity permutation.
    pub fn from_index(index: &GridIndex) -> Self {
        let mut order = Vec::with_capacity(index.len);
        order.extend_from_slice(&index.perm);
        if order.len() < index.len {
            let mut indexed = Selection::new(index.len);
            for &i in &index.perm {
                indexed.insert(i as usize);
            }
            order.extend((!&indexed).iter());
        }
        Self { order }
    }

    /// Wraps a permutation, `order[i]` being the original row of sorted row `i`. Fails unless
    /// every row in `0..order.len()` appears exactly once.
    pub fn from_order(order: Vec<u32>) -> Result<Self, Error> {
        let n = order.len();
        if n as u64 > crate::selection::MAX_LEN as u64 {
            return Err(Error::InvalidQuery(format!(
                "a row order holds fewer than 2^32 - 1 rows, got {n}"
            )));
        }
        let mut seen = Selection::new(n);
        for &i in &order {
            let i = i as usize;
            if i >= n || seen.get(i) {
                return Err(Error::InvalidQuery(format!(
                    "row order is not a permutation of 0..{n}: row {i} is out of range or repeated"
                )));
            }
            seen.insert(i);
        }
        Ok(Self { order })
    }

    pub fn len(&self) -> usize {
        self.order.len()
    }

    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// Sorted row `i` is original row `order()[i]`.
    pub fn order(&self) -> &[u32] {
        &self.order
    }

    pub fn into_order(self) -> Vec<u32> {
        self.order
    }

    /// The inverse permutation: original row `j` is sorted row `inverse()[j]`.
    pub fn inverse(&self) -> Vec<u32> {
        let mut inv = vec![0u32; self.order.len()];
        for (i, &j) in self.order.iter().enumerate() {
            inv[j as usize] = i as u32;
        }
        inv
    }

    /// The original row of sorted row `i`.
    ///
    /// # Panics
    /// If `i >= len`.
    pub fn original_row(&self, i: usize) -> usize {
        self.order[i] as usize
    }

    /// The sorted row of original row `j`. This is a linear search; use
    /// [`inverse`](Self::inverse) for many lookups.
    ///
    /// # Panics
    /// If `j >= len`.
    pub fn sorted_row(&self, j: usize) -> usize {
        assert!(
            j < self.len(),
            "row {j} out of range for {} rows",
            self.len()
        );
        self.order.iter().position(|&o| o as usize == j).unwrap()
    }

    /// A column in sorted order: `out[i] = values[order()[i]]`.
    pub fn apply<V: Copy + Send + Sync>(&self, values: &[V]) -> Result<Vec<V>, Error> {
        check_len("values", values.len(), self.len())?;
        let get = |&j: &u32| values[j as usize];
        #[cfg(feature = "parallel")]
        if self.len() >= PAR_MIN {
            use rayon::prelude::*;
            return Ok(self.order.par_iter().map(get).collect());
        }
        Ok(self.order.iter().map(get).collect())
    }

    /// A sorted column back in original order, the inverse of [`apply`](Self::apply).
    pub fn restore<V: Copy + Default>(&self, sorted: &[V]) -> Result<Vec<V>, Error> {
        check_len("values", sorted.len(), self.len())?;
        let mut out = vec![V::default(); self.len()];
        for (&j, &v) in self.order.iter().zip(sorted) {
            out[j as usize] = v;
        }
        Ok(out)
    }

    /// A selection over sorted rows as the same rows in original numbering.
    pub fn to_original(&self, sorted: &Selection) -> Result<Selection, Error> {
        check_len("selection", sorted.len(), self.len())?;
        let mut out = Selection::new(self.len());
        let words = out.words_mut();
        for i in sorted.iter() {
            let j = self.order[i as usize] as usize;
            words[j >> 6] |= 1 << (j & 63);
        }
        Ok(out)
    }

    /// A selection over original rows as the same rows in sorted numbering.
    pub fn to_sorted(&self, original: &Selection) -> Result<Selection, Error> {
        check_len("selection", original.len(), self.len())?;
        let src = original.words();
        let gather = |(w, rows): (&mut u64, &[u32])| {
            let mut bits = 0u64;
            for (b, &j) in rows.iter().enumerate() {
                bits |= (src[(j >> 6) as usize] >> (j & 63) & 1) << b;
            }
            *w = bits;
        };
        let mut out = Selection::new(self.len());
        #[cfg(feature = "parallel")]
        if self.len() >= PAR_MIN {
            use rayon::prelude::*;
            out.words_mut()
                .par_chunks_mut(1 << 10)
                .zip(self.order.par_chunks(1 << 16))
                .for_each(|(ws, rows)| ws.iter_mut().zip(rows.chunks(64)).for_each(gather));
            return Ok(out);
        }
        out.words_mut()
            .iter_mut()
            .zip(self.order.chunks(64))
            .for_each(gather);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::{words_for, Polygon};

    fn points(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut s = seed;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let (a, b) = (next(), next());
            if i % 97 == 5 {
                x.push(f64::NAN);
                y.push(b);
            } else {
                x.push(a);
                y.push(b * b);
            }
        }
        (x, y)
    }

    #[test]
    fn is_a_permutation_with_left_out_rows_last() {
        let (x, y) = points(10_000, 1);
        let order = RowOrder::morton(&x, &y).unwrap();
        assert_eq!(RowOrder::from_order(order.order().to_vec()).unwrap(), order);
        let xs = order.apply(&x).unwrap();
        let nan = x.iter().filter(|v| v.is_nan()).count();
        assert!(xs[..xs.len() - nan].iter().all(|v| v.is_finite()));
        assert!(xs[xs.len() - nan..].iter().all(|v| v.is_nan()));
        let tail = &order.order()[xs.len() - nan..];
        assert!(tail.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(order.restore(&xs).unwrap().len(), x.len());
        let back = order.restore(&order.apply(&y).unwrap()).unwrap();
        assert_eq!(back, y);
    }

    #[test]
    fn index_over_sorted_rows_is_the_identity() {
        let (x, y) = points(50_000, 2);
        let order = RowOrder::morton(&x, &y).unwrap();
        let (xs, ys) = (order.apply(&x).unwrap(), order.apply(&y).unwrap());
        let again = RowOrder::morton(&xs, &ys).unwrap();
        assert!(again
            .order()
            .iter()
            .enumerate()
            .all(|(i, &j)| i == j as usize));
    }

    /// Above the parallel thresholds of `GridIndex::new`, `apply` and `to_sorted`.
    #[test]
    fn parallel_paths_match() {
        let (x, y) = points(600_000, 4);
        let order = RowOrder::morton(&x, &y).unwrap();
        let (xs, ys) = (order.apply(&x).unwrap(), order.apply(&y).unwrap());
        let again = RowOrder::morton(&xs, &ys).unwrap();
        assert!(again
            .order()
            .iter()
            .enumerate()
            .all(|(i, &j)| i == j as usize));
        let rows: Vec<u32> = (0..x.len() as u32).filter(|i| i % 3 == 0).collect();
        let original = Selection::from_indices(x.len(), &rows).unwrap();
        let sorted = order.to_sorted(&original).unwrap();
        let inv = order.inverse();
        let mut expect: Vec<u32> = rows.iter().map(|&j| inv[j as usize]).collect();
        expect.sort_unstable();
        assert_eq!(sorted.to_indices(), expect);
        assert_eq!(order.to_original(&sorted).unwrap(), original);
    }

    #[test]
    fn selections_map_between_numberings() {
        let (x, y) = points(70_001, 3);
        let order = RowOrder::morton(&x, &y).unwrap();
        let (xs, ys) = (order.apply(&x).unwrap(), order.apply(&y).unwrap());
        let poly = Polygon::from_rings([[[0.1, 0.1], [0.8, 0.2], [0.5, 0.9], [0.2, 0.6]]]).unwrap();
        let n = x.len();

        let mut w = vec![0u64; words_for(n)];
        GridIndex::new(&x, &y)
            .unwrap()
            .select_polygon(&x, &y, &poly, &mut w)
            .unwrap();
        let original = Selection::from_words(n, w).unwrap();
        let mut w = vec![0u64; words_for(n)];
        GridIndex::new(&xs, &ys)
            .unwrap()
            .select_polygon(&xs, &ys, &poly, &mut w)
            .unwrap();
        let sorted = Selection::from_words(n, w).unwrap();

        assert!(sorted.count() > 1000);
        assert_eq!(order.to_original(&sorted).unwrap(), original);
        assert_eq!(order.to_sorted(&original).unwrap(), sorted);
        assert!(sorted.encode().len() * 4 < original.encode().len());
    }

    #[test]
    fn small_and_empty() {
        let order = RowOrder::morton::<f32>(&[], &[]).unwrap();
        assert!(order.is_empty());
        assert_eq!(
            order.to_original(&Selection::new(0)).unwrap(),
            Selection::new(0)
        );
        let x = [3.0_f32, 1.0, f32::INFINITY, 2.0];
        let y = [3.0_f32, 1.0, 0.0, 2.0];
        assert_eq!(RowOrder::morton(&x, &y).unwrap().order(), [0, 1, 3, 2]);
        let order = RowOrder::morton_with_cells(&x, &y, 16).unwrap();
        assert_eq!(order.order(), [1, 3, 0, 2]);
        assert_eq!(order.inverse(), [2, 0, 3, 1]);
        assert_eq!(order.sorted_row(0), 2);
        assert_eq!(order.original_row(0), 1);
        let s = Selection::from_indices(4, &[0, 2]).unwrap();
        assert_eq!(order.to_original(&s).unwrap().to_indices(), [0, 1]);
        assert_eq!(order.to_sorted(&s).unwrap().to_indices(), [2, 3]);
        assert!(order.apply(&[1.0_f32]).is_err());
        assert!(RowOrder::from_order(vec![0, 0]).is_err());
        assert!(RowOrder::from_order(vec![2, 0]).is_err());
    }
}
