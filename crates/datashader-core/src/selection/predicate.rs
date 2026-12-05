use super::{check_len, pack, Selection};
use crate::Error;

mod sealed {
    pub trait Sealed {}
}

/// Element type of a column a [`Predicate`] can test: floats are compared as `f64`, integers
/// exactly as integers.
pub trait Column: Copy + PartialOrd + Send + Sync + sealed::Sealed + 'static {
    /// Whether the type is an integer, compared through [`to_i128`](Self::to_i128).
    const INTEGER: bool;
    /// The smallest and largest value, for integer types.
    const MIN: i128;
    const MAX: i128;
    /// The value as `f64`; exact for floats.
    fn to_f64(self) -> f64;
    /// The value as `i128`; exact for integers, unused for floats.
    fn to_i128(self) -> i128;
    /// The inverse of `to_i128` for values in `MIN..=MAX`.
    fn from_i128(v: i128) -> Self;
}

macro_rules! column {
    (float: $($t:ty),*) => {$(
        impl sealed::Sealed for $t {}
        impl Column for $t {
            const INTEGER: bool = false;
            const MIN: i128 = 0;
            const MAX: i128 = 0;
            #[inline(always)]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline(always)]
            fn to_i128(self) -> i128 {
                self as i128
            }
            #[inline(always)]
            fn from_i128(v: i128) -> Self {
                v as $t
            }
        }
    )*};
    (int: $($t:ty),*) => {$(
        impl sealed::Sealed for $t {}
        impl Column for $t {
            const INTEGER: bool = true;
            const MIN: i128 = <$t>::MIN as i128;
            const MAX: i128 = <$t>::MAX as i128;
            #[inline(always)]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline(always)]
            fn to_i128(self) -> i128 {
                self as i128
            }
            #[inline(always)]
            fn from_i128(v: i128) -> Self {
                v as $t
            }
        }
    )*};
}

column!(float: f32, f64);
column!(int: i8, i16, i32, i64, u8, u16, u32, u64);

/// A test on one column value. Comparisons are exact for every [`Column`] type: float columns
/// compare in `f64`, integer columns against the integer bounds the thresholds imply (so
/// `Gt(2.5)` on an `i64` column is `v >= 3`, and values past 2^53 are not rounded). NaN fails
/// every test but `IsNan`.
#[derive(Clone, Debug, PartialEq)]
pub enum Predicate {
    Gt(f64),
    Ge(f64),
    Lt(f64),
    Le(f64),
    /// `lo <= v <= hi`.
    Between(f64, f64),
    IsNan,
    NotNan,
    /// The value is one of these integers, e.g. category codes.
    In(Vec<i64>),
    /// `lo <= v <= hi` with integer bounds, for thresholds an `f64` cannot hold exactly (the
    /// Python binding passes integer arguments this way).
    IntBetween(i128, i128),
}

impl Predicate {
    /// Builds a predicate from an operator name and its numeric arguments, as the bindings
    /// receive them: `gt`, `ge`, `lt`, `le` take one, `between` two, `isnan` and `notnan`
    /// none and `in` any number of integers.
    pub fn from_op(op: &str, args: &[f64]) -> Result<Self, Error> {
        let arity = |n: usize| {
            if args.len() == n {
                Ok(())
            } else {
                Err(Error::InvalidSelection(format!(
                    "predicate {op:?} takes {n} argument(s), got {}",
                    args.len()
                )))
            }
        };
        Ok(match op {
            "gt" => arity(1).map(|_| Self::Gt(args[0]))?,
            "ge" => arity(1).map(|_| Self::Ge(args[0]))?,
            "lt" => arity(1).map(|_| Self::Lt(args[0]))?,
            "le" => arity(1).map(|_| Self::Le(args[0]))?,
            "between" => arity(2).map(|_| Self::Between(args[0], args[1]))?,
            "isnan" => arity(0).map(|_| Self::IsNan)?,
            "notnan" => arity(0).map(|_| Self::NotNan)?,
            "in" => {
                let mut set = Vec::with_capacity(args.len());
                for &a in args {
                    if a.fract() != 0.0
                        || !(-9.007_199_254_740_992e15..=9.007_199_254_740_992e15).contains(&a)
                    {
                        return Err(Error::InvalidSelection(
                            "predicate \"in\" takes integers".to_owned(),
                        ));
                    }
                    set.push(a as i64);
                }
                Self::In(set)
            }
            _ => {
                return Err(Error::InvalidSelection(format!(
                    "unknown predicate {op:?}, expected one of gt, ge, lt, le, between, \
                     isnan, notnan, in"
                )))
            }
        })
    }
}

impl Predicate {
    /// The inclusive integer bounds of the values a comparison (`Gt` to `Between` and
    /// `IntBetween`) passes on an integer column, `None` when none pass. For hosts that test
    /// integer columns elsewhere, such as GPU kernels.
    ///
    /// # Panics
    /// For `IsNan`, `NotNan` and `In`, which are not comparisons.
    pub fn int_bounds(&self) -> Option<(i128, i128)> {
        int_range(self).filter(|(lo, hi)| lo <= hi)
    }
}

/// Integer set membership: a bit table for small non-negative members (category codes) and
/// a sorted list for the rest.
struct Members {
    table: Vec<u64>,
    table_bits: f64,
    others: Vec<i64>,
}

const TABLE_MAX_BITS: i64 = 1 << 20;

impl Members {
    fn new(set: &[i64]) -> Self {
        let table_len = set
            .iter()
            .filter(|&&m| (0..TABLE_MAX_BITS).contains(&m))
            .max()
            .map_or(0, |&m| m as usize + 1);
        let mut table = vec![0u64; table_len.div_ceil(64).max(1)];
        let mut others = Vec::new();
        for &m in set {
            if (0..TABLE_MAX_BITS).contains(&m) {
                table[m as usize >> 6] |= 1 << (m & 63);
            } else {
                others.push(m);
            }
        }
        others.sort_unstable();
        others.dedup();
        Self {
            table,
            table_bits: table_len as f64,
            others,
        }
    }

    /// Branch-free so that the packing loop stays tight: NaN and out-of-range values
    /// saturate to an index whose result the range tests then discard.
    #[inline(always)]
    fn in_table(&self, v: f64) -> bool {
        let i = (v as usize).min(self.table.len() * 64 - 1);
        (v >= 0.0)
            & (v < self.table_bits)
            & (i as f64 == v)
            & (self.table[i >> 6] >> (i & 63) & 1 == 1)
    }

    #[inline(always)]
    fn in_table_int(&self, c: i64) -> bool {
        let bits = self.table.len() as u64 * 64;
        let i = (c as u64).min(bits - 1) as usize;
        ((c as u64) < bits) & (self.table[i >> 6] >> (i & 63) & 1 == 1)
    }

    /// Exact membership of an integer value of any [`Column`] type.
    #[inline(always)]
    fn contains_int(&self, c: i128) -> bool {
        match i64::try_from(c) {
            Ok(c) => self.in_table_int(c) || self.others.binary_search(&c).is_ok(),
            Err(_) => false,
        }
    }

    #[inline]
    fn in_others(&self, v: f64) -> bool {
        // Only i64-representable integers can match (`as` saturates outside -2^63..2^63);
        // NaN fails the fract test.
        v.fract() == 0.0
            && (i64::MIN as f64..-(i64::MIN as f64)).contains(&v)
            && self.others.binary_search(&(v as i64)).is_ok()
    }
}

/// Words of 64 values per bit-packed `u64`; parallel runs split into blocks of this many
/// words.
#[cfg(feature = "parallel")]
const BLOCK_WORDS: usize = 4096;

/// Packs `test` over `values` into a selection. With `within`, only words where it has a bit
/// are tested and the result is limited to its rows, so a predicate after a small spatial
/// selection reads a fraction of the column.
fn fill<T: Column>(
    values: &[T],
    within: Option<&[u64]>,
    parallel: bool,
    test: impl Fn(T) -> bool + Sync,
) -> Selection {
    check_len(values.len());
    let mut sel = Selection::new(values.len());
    let fill_block = |words: &mut [u64], values: &[T], within: Option<&[u64]>| match within {
        None => {
            for (w, chunk) in words.iter_mut().zip(values.chunks(64)) {
                *w = pack(chunk.iter().map(|&v| test(v)));
            }
        }
        Some(m) => {
            for ((w, chunk), &m) in words.iter_mut().zip(values.chunks(64)).zip(m) {
                if m != 0 {
                    *w = pack(chunk.iter().map(|&v| test(v))) & m;
                }
            }
        }
    };
    #[cfg(feature = "parallel")]
    if parallel && values.len() > BLOCK_WORDS * 64 {
        use rayon::prelude::*;
        let blocks = sel
            .words
            .par_chunks_mut(BLOCK_WORDS)
            .zip(values.par_chunks(BLOCK_WORDS * 64))
            .enumerate();
        blocks.for_each(|(b, (w, v))| {
            fill_block(w, v, within.map(|m| &m[b * BLOCK_WORDS..][..w.len()]))
        });
        return sel;
    }
    let _ = parallel;
    fill_block(&mut sel.words, values, within);
    sel
}

/// The rows of `values` where `predicate` holds. With `parallel` (and the `parallel`
/// feature) large columns are tested on the rayon pool.
///
/// # Panics
/// If `values.len() > MAX_LEN`.
pub fn select<T: Column>(values: &[T], predicate: &Predicate, parallel: bool) -> Selection {
    select_impl(values, predicate, None, parallel)
}

/// The rows of `within` where `predicate` holds: `select(values, predicate) & within`, but
/// only the 64-row words in which `within` has a row are tested.
///
/// # Panics
/// If `within.len() != values.len()` or `values.len() > MAX_LEN`.
pub fn select_within<T: Column>(
    values: &[T],
    predicate: &Predicate,
    within: &Selection,
    parallel: bool,
) -> Selection {
    assert_eq!(
        within.len(),
        values.len(),
        "within must have one row per value"
    );
    select_impl(values, predicate, Some(&within.words), parallel)
}

pub(super) fn select_impl<T: Column>(
    values: &[T],
    predicate: &Predicate,
    within: Option<&[u64]>,
    parallel: bool,
) -> Selection {
    if T::INTEGER {
        return select_int(values, predicate, within, parallel);
    }
    let f = |v: T| v.to_f64();
    match *predicate {
        Predicate::Gt(t) => fill(values, within, parallel, |v| f(v) > t),
        Predicate::Ge(t) => fill(values, within, parallel, |v| f(v) >= t),
        Predicate::Lt(t) => fill(values, within, parallel, |v| f(v) < t),
        Predicate::Le(t) => fill(values, within, parallel, |v| f(v) <= t),
        Predicate::Between(lo, hi) => {
            fill(values, within, parallel, |v| (lo <= f(v)) & (f(v) <= hi))
        }
        Predicate::IsNan => fill(values, within, parallel, |v| f(v).is_nan()),
        Predicate::NotNan => fill(values, within, parallel, |v| !f(v).is_nan()),
        Predicate::In(ref set) => {
            let m = Members::new(set);
            if m.others.is_empty() {
                fill(values, within, parallel, |v| m.in_table(f(v)))
            } else {
                fill(values, within, parallel, |v| {
                    m.in_table(f(v)) || m.in_others(f(v))
                })
            }
        }
        Predicate::IntBetween(lo, hi) => fill(values, within, parallel, |v| {
            let v = f(v);
            // Exact: v >= lo iff floor(v) >= lo for integer lo, and `as` saturates the
            // infinities onto the right side of every i128 bound. NaN casts to 0, hence the
            // explicit test.
            !v.is_nan() && v.floor() as i128 >= lo && v.ceil() as i128 <= hi
        }),
    }
}

/// Converts an integer-valued `f64` (or an infinity) to `i128`, saturating well outside the
/// range of every integer column so that adding or subtracting one cannot overflow.
fn int_bound(t: f64) -> i128 {
    t.clamp(-1e30, 1e30) as i128
}

/// The inclusive integer bounds a comparison implies, or `None` if no value can pass.
fn int_range(predicate: &Predicate) -> Option<(i128, i128)> {
    const LO: i128 = i128::MIN;
    const HI: i128 = i128::MAX;
    let finite = |t: f64| (!t.is_nan()).then_some(t);
    Some(match *predicate {
        Predicate::Gt(t) => (int_bound(finite(t)?.floor()) + 1, HI),
        Predicate::Ge(t) => (int_bound(finite(t)?.ceil()), HI),
        Predicate::Lt(t) => (LO, int_bound(finite(t)?.ceil()) - 1),
        Predicate::Le(t) => (LO, int_bound(finite(t)?.floor())),
        Predicate::Between(a, b) => (int_bound(finite(a)?.ceil()), int_bound(finite(b)?.floor())),
        Predicate::IntBetween(a, b) => (a, b),
        _ => unreachable!("not a comparison"),
    })
}

/// [`select`] for integer columns: every test is exact, with no round trip through `f64`.
fn select_int<T: Column>(
    values: &[T],
    predicate: &Predicate,
    within: Option<&[u64]>,
    parallel: bool,
) -> Selection {
    match *predicate {
        Predicate::IsNan => fill(values, within, parallel, |_| false),
        Predicate::NotNan => fill(values, within, parallel, |_| true),
        Predicate::In(ref set) => {
            let m = Members::new(set);
            if m.others.is_empty() {
                // Values outside i64 (u64 above 2^63) wrap to negative and miss the table.
                fill(values, within, parallel, |v| {
                    m.in_table_int(v.to_i128() as i64)
                })
            } else {
                fill(values, within, parallel, |v| m.contains_int(v.to_i128()))
            }
        }
        _ => match int_range(predicate) {
            Some((lo, hi)) if lo <= hi && lo <= T::MAX && hi >= T::MIN => {
                // Clamped to the column's type, the bounds compare natively.
                let lo = T::from_i128(lo.max(T::MIN));
                let hi = T::from_i128(hi.min(T::MAX));
                fill(values, within, parallel, |v| (lo <= v) & (v <= hi))
            }
            _ => fill(values, within, parallel, |_| false),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(s: &Selection) -> Vec<u32> {
        s.to_indices()
    }

    #[test]
    fn comparisons() {
        let v = [1.0_f32, 2.0, f32::NAN, 3.0, -1.0];
        assert_eq!(rows(&select(&v, &Predicate::Gt(1.0), false)), [1, 3]);
        assert_eq!(rows(&select(&v, &Predicate::Ge(1.0), false)), [0, 1, 3]);
        assert_eq!(rows(&select(&v, &Predicate::Lt(2.0), false)), [0, 4]);
        assert_eq!(rows(&select(&v, &Predicate::Le(2.0), false)), [0, 1, 4]);
        assert_eq!(
            rows(&select(&v, &Predicate::Between(1.0, 2.0), false)),
            [0, 1]
        );
        assert_eq!(rows(&select(&v, &Predicate::IsNan, false)), [2]);
        assert_eq!(rows(&select(&v, &Predicate::NotNan, false)), [0, 1, 3, 4]);
        assert!(select(&v, &Predicate::Gt(f64::NAN), false).none());
        // 0.1f32 is above 0.1f64; comparing in f64 keeps that exact.
        assert_eq!(rows(&select(&[0.1_f32], &Predicate::Gt(0.1), false)), [0]);
    }

    #[test]
    fn membership() {
        let codes = [0_i32, 3, -1, 7, 3, 1 << 21];
        let p = Predicate::In(vec![3, -1, 1 << 21]);
        assert_eq!(rows(&select(&codes, &p, false)), [1, 2, 4, 5]);
        let f = [3.0_f64, 3.5, f64::NAN, -1.0];
        assert_eq!(rows(&select(&f, &p, false)), [0, 3]);
        assert!(select(&codes, &Predicate::In(vec![]), false).none());
        let huge = [9.25e18_f64, -9.3e18, -(i64::MIN as f64)];
        let p = Predicate::In(vec![i64::MAX, i64::MIN]);
        assert!(select(&huge, &p, false).none());
    }

    #[test]
    fn integer_columns_compare_exactly() {
        let big = 1i64 << 60;
        let v = [i64::MIN, -3, 0, 2, 3, big, big + 1, i64::MAX];
        let rows_of = |p: Predicate| rows(&select(&v, &p, false));
        assert_eq!(rows_of(Predicate::Gt(2.5)), [4, 5, 6, 7]);
        assert_eq!(rows_of(Predicate::Ge(-2.5)), [2, 3, 4, 5, 6, 7]);
        assert_eq!(rows_of(Predicate::Lt(-3.0)), [0]);
        assert_eq!(rows_of(Predicate::Le(-3.0)), [0, 1]);
        assert_eq!(rows_of(Predicate::Between(2.0, 2.0)), [3]);
        assert!(select(&v, &Predicate::Between(2.1, 2.9), false).none());
        // (2^60 + 1) as f64 rounds to 2^60; comparing in f64 would select row 6 for Gt(2^60).
        assert_eq!(rows_of(Predicate::Gt(big as f64)), [6, 7]);
        assert_eq!(
            rows_of(Predicate::IntBetween(big as i128 + 1, big as i128 + 1)),
            [6]
        );
        assert_eq!(rows_of(Predicate::Gt(9.3e18)), Vec::<u32>::new());
        assert_eq!(rows_of(Predicate::Lt(f64::INFINITY)).len(), 8);
        assert_eq!(rows_of(Predicate::Gt(f64::NEG_INFINITY)).len(), 8);
        assert!(select(&v, &Predicate::Gt(f64::NAN), false).none());
        assert!(select(&v, &Predicate::Between(f64::NAN, 1.0), false).none());
        assert!(select(&v, &Predicate::IsNan, false).none());
        assert_eq!(rows_of(Predicate::NotNan).len(), 8);
        assert_eq!(rows_of(Predicate::In(vec![i64::MIN, big + 1])), [0, 6]);
        assert_eq!(rows_of(Predicate::In(vec![3, -3])), [1, 4]);

        let u = [0u64, 1, u64::MAX - 1, u64::MAX];
        let urows = |p: Predicate| rows(&select(&u, &p, false));
        assert_eq!(urows(Predicate::Gt(-1.0)), [0, 1, 2, 3]);
        assert_eq!(urows(Predicate::Lt(0.0)), Vec::<u32>::new());
        assert_eq!(
            urows(Predicate::IntBetween(
                u64::MAX as i128,
                u64::MAX as i128 + 5
            )),
            [3]
        );
        assert_eq!(
            urows(Predicate::IntBetween(i128::from(u64::MAX) - 1, i128::MAX)),
            [2, 3]
        );
        assert_eq!(urows(Predicate::In(vec![1, -1])), [1]);
        assert_eq!(urows(Predicate::In(vec![1, 1 << 40])), [1]);
        // Narrow types clamp bounds past their range rather than wrapping them.
        let b = [-128i8, 0, 127];
        assert_eq!(
            rows(&select(&b, &Predicate::Between(200.0, 300.0), false)),
            Vec::<u32>::new()
        );
        assert_eq!(rows(&select(&b, &Predicate::Ge(-1000.0), false)), [0, 1, 2]);
        assert_eq!(
            rows(&select(&b, &Predicate::IntBetween(127, 1 << 70), false)),
            [2]
        );
    }

    #[test]
    fn int_between_on_floats() {
        let v = [
            f64::NAN,
            2.0,
            2.5,
            3.0,
            f64::INFINITY,
            -f64::INFINITY,
            9.3e18,
            3.5,
            1.5,
            -0.5,
        ];
        let p = Predicate::IntBetween(2, 3);
        assert_eq!(rows(&select(&v, &p, false)), [1, 2, 3]);
        let p = Predicate::IntBetween(-1, 1);
        assert_eq!(rows(&select(&v, &p, false)), [9]);
        let p = Predicate::IntBetween(i64::MAX as i128, i128::MAX);
        assert_eq!(rows(&select(&v, &p, false)), [4, 6]);
    }

    #[test]
    fn from_op() {
        assert_eq!(
            Predicate::from_op("gt", &[1.0]).unwrap(),
            Predicate::Gt(1.0)
        );
        assert_eq!(
            Predicate::from_op("in", &[1.0, 2.0]).unwrap(),
            Predicate::In(vec![1, 2])
        );
        assert!(Predicate::from_op("gt", &[]).is_err());
        assert!(Predicate::from_op("in", &[1.5]).is_err());
        assert!(Predicate::from_op("eq", &[1.0]).is_err());
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_matches_serial() {
        let v: Vec<f32> = (0..1_000_003u64)
            .map(|i| ((i * 7919) % 1000) as f32)
            .collect();
        let p = Predicate::Between(100.0, 400.0);
        assert_eq!(select(&v, &p, true), select(&v, &p, false));
    }
}
