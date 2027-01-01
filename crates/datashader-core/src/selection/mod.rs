//! Row selections as bitmasks.
//!
//! A [`Selection`] marks a subset of the `len` rows of a dataset: bit `i` of the
//! little-endian `u64` words is row `i`. The unused high bits of the last word are kept zero,
//! and every reader (count, iteration, equality, encoding) ignores them in case a write
//! through [`Selection::words_mut`] or a binding's live view set them. It is the shared contract between spatial queries, [predicates](Predicate),
//! selection-aware rendering and the bindings, which expose the words without copying.
//!
//! ```
//! use datashader_core::selection::{select, Predicate, Selection};
//!
//! let expr = [0.5_f32, 3.0, f32::NAN, 7.5, 1.0];
//! let high = select(&expr, &Predicate::Gt(1.0), false);
//! assert_eq!(high.to_indices(), [1, 3]);
//!
//! let lasso = Selection::from_indices(5, &[0, 1, 2])?;
//! assert_eq!((&high & &lasso).to_indices(), [1]);
//!
//! let bytes = high.encode();
//! assert_eq!(Selection::decode(&bytes, expr.len())?, high);
//! # Ok::<(), datashader_core::Error>(())
//! ```

mod encode;
mod labels;
mod predicate;
mod query;
mod stats;
mod time;

use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not, Range};

use crate::Error;

pub use encode::FORMAT_VERSION;
pub use labels::assign_label;
pub use predicate::{select, select_within, Column, Predicate};
pub use query::{ColumnRef, Query, Shape, Source, Table};
pub use stats::{
    aggregate_selected, category_counts, color_sum_selected, column_stats, count_cat_selected,
    count_split, histogram, histogram_bins, percentile_span, quantiles, ColumnStats, Histogram,
};
pub use time::{TimeColumn, TimeUnit, TimeWindow, NAT};

/// The largest number of rows a selection can hold; row indices are `u32`.
pub const MAX_LEN: usize = u32::MAX as usize;

/// A set of rows `0..len` stored as a bitmask, one bit per row.
#[derive(Clone, Default)]
pub struct Selection {
    len: usize,
    words: Vec<u64>,
}

#[inline]
fn word_count(len: usize) -> usize {
    len.div_ceil(64)
}

/// The valid bits of the last word of a selection of `len` rows.
#[inline]
fn tail_mask(len: usize) -> u64 {
    match len % 64 {
        0 => !0,
        r => (1u64 << r) - 1,
    }
}

fn check_len(len: usize) {
    assert!(
        len as u64 <= MAX_LEN as u64,
        "a selection holds at most {MAX_LEN} rows, got {len}"
    );
}

impl PartialEq for Selection {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len
            && self.body() == other.body()
            && self.last_word() == other.last_word()
    }
}

impl Eq for Selection {}

impl Hash for Selection {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.len.hash(state);
        self.body().hash(state);
        self.last_word().hash(state);
    }
}

impl fmt::Debug for Selection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Selection")
            .field("len", &self.len)
            .field("count", &self.count())
            .finish()
    }
}

impl Selection {
    /// No rows selected out of `len`.
    ///
    /// # Panics
    /// If `len > MAX_LEN`.
    pub fn new(len: usize) -> Self {
        check_len(len);
        Self {
            len,
            words: vec![0; word_count(len)],
        }
    }

    /// All `len` rows selected.
    ///
    /// # Panics
    /// If `len > MAX_LEN`.
    pub fn full(len: usize) -> Self {
        check_len(len);
        let mut s = Self {
            len,
            words: vec![!0; word_count(len)],
        };
        s.clear_tail();
        s
    }

    /// Wraps existing words. Fails unless there are `ceil(len / 64)` words with the bits past
    /// `len` clear.
    pub fn from_words(len: usize, words: Vec<u64>) -> Result<Self, Error> {
        if len as u64 > MAX_LEN as u64 {
            return Err(Error::InvalidSelection(format!(
                "a selection holds at most {MAX_LEN} rows, got {len}"
            )));
        }
        if words.len() != word_count(len) {
            return Err(Error::LengthMismatch {
                name: "words",
                len: words.len(),
                expected: word_count(len),
            });
        }
        if words.last().is_some_and(|w| w & !tail_mask(len) != 0) {
            return Err(Error::InvalidSelection(
                "bits past the length are set".to_owned(),
            ));
        }
        Ok(Self { len, words })
    }

    /// The rows in `indices` (any order, duplicates allowed). Fails if one is `>= len`.
    pub fn from_indices(len: usize, indices: &[u32]) -> Result<Self, Error> {
        let mut s = Self::new(len);
        for &i in indices {
            let i = i as usize;
            if i >= len {
                return Err(Error::InvalidSelection(format!(
                    "row {i} is out of range for {len} rows"
                )));
            }
            s.words[i >> 6] |= 1 << (i & 63);
        }
        Ok(s)
    }

    /// The rows whose flag is true.
    pub fn from_bools(flags: &[bool]) -> Self {
        let mut s = Self::new(flags.len());
        for (w, chunk) in s.words.iter_mut().zip(flags.chunks(64)) {
            *w = pack(chunk.iter().copied());
        }
        s
    }

    /// The number of rows, selected or not.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the selection covers zero rows. See [`none`](Self::none) for "nothing selected".
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The bitmask: bit `i % 64` of word `i / 64` is row `i`.
    #[inline]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Mutable access to the words. Bits past `len` must stay clear; call
    /// [`clear_tail`](Self::clear_tail) after writes that might set them.
    #[inline]
    pub fn words_mut(&mut self) -> &mut [u64] {
        &mut self.words
    }

    pub fn into_words(self) -> Vec<u64> {
        self.words
    }

    /// All words but the last.
    #[inline]
    fn body(&self) -> &[u64] {
        &self.words[..self.words.len().saturating_sub(1)]
    }

    /// The last word with the bits past `len` masked off, 0 for zero rows.
    #[inline]
    fn last_word(&self) -> u64 {
        self.words.last().map_or(0, |w| w & tail_mask(self.len))
    }

    /// Clears the unused bits of the last word.
    #[inline]
    pub fn clear_tail(&mut self) {
        let mask = tail_mask(self.len);
        if let Some(w) = self.words.last_mut() {
            *w &= mask;
        }
    }

    /// Whether row `i` is selected.
    ///
    /// # Panics
    /// If `i >= len`.
    #[inline]
    pub fn get(&self, i: usize) -> bool {
        assert!(i < self.len, "row {i} out of range for {} rows", self.len);
        self.words[i >> 6] >> (i & 63) & 1 == 1
    }

    /// Selects (`true`) or deselects row `i`.
    ///
    /// # Panics
    /// If `i >= len`.
    #[inline]
    pub fn set(&mut self, i: usize, selected: bool) {
        assert!(i < self.len, "row {i} out of range for {} rows", self.len);
        let bit = 1u64 << (i & 63);
        if selected {
            self.words[i >> 6] |= bit;
        } else {
            self.words[i >> 6] &= !bit;
        }
    }

    /// Selects row `i`.
    #[inline]
    pub fn insert(&mut self, i: usize) {
        self.set(i, true);
    }

    /// Deselects row `i`.
    #[inline]
    pub fn remove(&mut self, i: usize) {
        self.set(i, false);
    }

    /// Selects every row in `indices`.
    ///
    /// # Panics
    /// If an index is `>= len`.
    pub fn extend_indices(&mut self, indices: &[u32]) {
        for &i in indices {
            self.insert(i as usize);
        }
    }

    /// Selects or deselects the rows in `range`, a word at a time.
    ///
    /// # Panics
    /// If `range.end > len`.
    pub fn set_range(&mut self, range: Range<usize>, selected: bool) {
        let Range { start, end } = range;
        assert!(
            end <= self.len,
            "range end {end} out of range for {} rows",
            self.len
        );
        if start >= end {
            return;
        }
        let (first, last) = (start >> 6, (end - 1) >> 6);
        let lo = !0u64 << (start & 63);
        let hi = !0u64 >> (63 - ((end - 1) & 63));
        let apply = |w: &mut u64, m: u64| {
            if selected {
                *w |= m
            } else {
                *w &= !m
            }
        };
        if first == last {
            apply(&mut self.words[first], lo & hi);
            return;
        }
        apply(&mut self.words[first], lo);
        for w in &mut self.words[first + 1..last] {
            *w = if selected { !0 } else { 0 };
        }
        apply(&mut self.words[last], hi);
    }

    /// The number of selected rows.
    pub fn count(&self) -> usize {
        let body: usize = self.body().iter().map(|w| w.count_ones() as usize).sum();
        body + self.last_word().count_ones() as usize
    }

    /// Whether at least one row is selected.
    pub fn any(&self) -> bool {
        self.body().iter().any(|&w| w != 0) || self.last_word() != 0
    }

    /// Whether no row is selected.
    pub fn none(&self) -> bool {
        !self.any()
    }

    /// Whether every row is selected (true for zero rows).
    pub fn all(&self) -> bool {
        self.count() == self.len
    }

    /// The selected rows in ascending order.
    pub fn iter(&self) -> Iter<'_> {
        Iter {
            words: self.body(),
            last: self.last_word(),
            next_word: 0,
            base: 0,
            current: 0,
        }
    }

    /// The selected rows in ascending order.
    pub fn to_indices(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.count());
        out.extend(self.iter());
        out
    }

    fn zip_assign(&mut self, other: &Selection, op: impl Fn(u64, u64) -> u64) {
        assert_eq!(
            self.len, other.len,
            "selections of {} and {} rows cannot be combined",
            self.len, other.len
        );
        for (a, &b) in self.words.iter_mut().zip(&other.words) {
            *a = op(*a, b);
        }
    }

    /// Keeps only rows also in `other`.
    ///
    /// # Panics
    /// If the lengths differ, as for every binary operation.
    pub fn and_assign(&mut self, other: &Selection) {
        self.zip_assign(other, |a, b| a & b);
    }

    /// Adds the rows of `other`.
    pub fn or_assign(&mut self, other: &Selection) {
        self.zip_assign(other, |a, b| a | b);
    }

    /// Toggles the rows of `other`.
    pub fn xor_assign(&mut self, other: &Selection) {
        self.zip_assign(other, |a, b| a ^ b);
    }

    /// Removes the rows of `other`.
    pub fn andnot_assign(&mut self, other: &Selection) {
        self.zip_assign(other, |a, b| a & !b);
    }

    /// Selects exactly the rows that were not selected.
    pub fn invert(&mut self) {
        for w in &mut self.words {
            *w = !*w;
        }
        self.clear_tail();
    }

    pub fn and(&self, other: &Selection) -> Selection {
        let mut s = self.clone();
        s.and_assign(other);
        s
    }

    pub fn or(&self, other: &Selection) -> Selection {
        let mut s = self.clone();
        s.or_assign(other);
        s
    }

    pub fn xor(&self, other: &Selection) -> Selection {
        let mut s = self.clone();
        s.xor_assign(other);
        s
    }

    /// The rows of `self` that are not in `other`.
    pub fn andnot(&self, other: &Selection) -> Selection {
        let mut s = self.clone();
        s.andnot_assign(other);
        s
    }

    /// The complement.
    pub fn not(&self) -> Selection {
        let mut s = self.clone();
        s.invert();
        s
    }

    /// The compressed wire format described in `docs/selection-format.md`; identical bytes
    /// from Rust, WASM and Python.
    pub fn encode(&self) -> Vec<u8> {
        encode::encode(self)
    }

    /// Reads bytes written by [`encode`](Self::encode). Fails, before allocating, if the
    /// header claims more than `max_len` rows; pass the row count of the dataset the
    /// selection applies to, since a few bytes can describe billions of selected rows.
    pub fn decode(bytes: &[u8], max_len: usize) -> Result<Selection, Error> {
        encode::decode(bytes, max_len)
    }
}

/// Packs up to 64 flags into a word, flag `j` into bit `j`.
#[inline(always)]
fn pack(flags: impl Iterator<Item = bool>) -> u64 {
    let mut w = 0u64;
    for (j, f) in flags.enumerate() {
        w |= (f as u64) << j;
    }
    w
}

/// Iterator over the selected rows of a [`Selection`], ascending.
#[derive(Clone, Debug)]
pub struct Iter<'a> {
    words: &'a [u64],
    /// The masked last word, read after `words`.
    last: u64,
    next_word: usize,
    base: usize,
    current: u64,
}

impl Iterator for Iter<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<u32> {
        while self.current == 0 {
            let w = match self.next_word.cmp(&self.words.len()) {
                std::cmp::Ordering::Less => self.words[self.next_word],
                std::cmp::Ordering::Equal => self.last,
                std::cmp::Ordering::Greater => return None,
            };
            self.base = self.next_word * 64;
            self.next_word += 1;
            self.current = w;
        }
        let bit = self.current.trailing_zeros() as usize;
        self.current &= self.current - 1;
        Some((self.base + bit) as u32)
    }
}

impl<'a> IntoIterator for &'a Selection {
    type Item = u32;
    type IntoIter = Iter<'a>;
    fn into_iter(self) -> Iter<'a> {
        self.iter()
    }
}

macro_rules! binop {
    ($trait:ident, $method:ident, $named:ident, $assign_trait:ident, $assign:ident, $inplace:ident) => {
        impl $trait<&Selection> for &Selection {
            type Output = Selection;
            fn $method(self, rhs: &Selection) -> Selection {
                self.$named(rhs)
            }
        }
        impl $assign_trait<&Selection> for Selection {
            fn $assign(&mut self, rhs: &Selection) {
                self.$inplace(rhs);
            }
        }
    };
}

binop!(BitAnd, bitand, and, BitAndAssign, bitand_assign, and_assign);
binop!(BitOr, bitor, or, BitOrAssign, bitor_assign, or_assign);
binop!(BitXor, bitxor, xor, BitXorAssign, bitxor_assign, xor_assign);

impl Not for &Selection {
    type Output = Selection;
    fn not(self) -> Selection {
        Selection::not(self)
    }
}

impl Not for Selection {
    type Output = Selection;
    fn not(mut self) -> Selection {
        self.invert();
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn construct_and_query() {
        let s = Selection::from_indices(130, &[0, 64, 129, 64]).unwrap();
        assert_eq!(s.count(), 3);
        assert_eq!(s.to_indices(), [0, 64, 129]);
        assert!(s.get(129) && !s.get(128));
        assert!(Selection::from_indices(130, &[130]).is_err());
        assert_eq!(Selection::full(130).count(), 130);
        assert_eq!(Selection::full(130).words()[2], 0b11);
        assert!(Selection::full(0).all() && Selection::new(0).none());
        assert!(Selection::from_words(65, vec![0, 2]).is_err());
        assert!(Selection::from_words(65, vec![0]).is_err());
        assert_eq!(
            Selection::from_bools(&[true, false, true]).to_indices(),
            [0, 2]
        );
    }

    #[test]
    fn ranges() {
        for len in [1, 63, 64, 65, 200] {
            for start in 0..len.min(70) {
                for end in start..=len.min(140) {
                    let mut s = Selection::new(len);
                    s.set_range(start..end, true);
                    let want: Vec<u32> = (start as u32..end as u32).collect();
                    assert_eq!(s.to_indices(), want, "{len} {start}..{end}");
                    let mut f = Selection::full(len);
                    f.set_range(start..end, false);
                    assert_eq!(f.count(), len - (end - start));
                }
            }
        }
    }

    #[test]
    fn readers_ignore_a_dirty_tail() {
        for len in [1, 63, 65, 130] {
            let mut s = Selection::from_indices(len, &[0, len as u32 - 1]).unwrap();
            let clean = s.clone();
            let n = s.words().len();
            s.words_mut()[n - 1] |= !tail_mask(len);
            assert_eq!(s.count(), clean.count(), "{len}");
            assert_eq!(s.to_indices(), clean.to_indices(), "{len}");
            assert!(s.all() == clean.all());
            assert_eq!(s, clean);
            let hash = |x: &Selection| {
                let mut h = std::collections::hash_map::DefaultHasher::new();
                x.hash(&mut h);
                h.finish()
            };
            assert_eq!(hash(&s), hash(&clean));
            let mut only_tail = Selection::new(len);
            only_tail.words_mut()[n - 1] = !tail_mask(len);
            assert!(only_tail.none() && only_tail.iter().next().is_none());
            assert_eq!(only_tail, Selection::new(len));
            assert_eq!((&s | &only_tail).count(), clean.count());
        }
    }

    #[test]
    fn not_keeps_tail_clear() {
        let s = !Selection::new(70);
        assert_eq!(s.count(), 70);
        assert_eq!(s.words()[1], (1 << 6) - 1);
    }
}
