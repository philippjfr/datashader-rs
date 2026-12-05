use super::{check_len, pack, Selection};
use crate::Error;

mod sealed {
    pub trait Sealed {}
}

/// Element type of a column a [`Predicate`] can test. Every type converts to `f64` exactly.
pub trait Column: Copy + Send + Sync + sealed::Sealed + 'static {
    /// Whether the type is an integer, so that [`to_i64`](Self::to_i64) is exact.
    const INTEGER: bool;
    fn to_f64(self) -> f64;
    fn to_i64(self) -> i64;
}

macro_rules! column {
    ($integer:literal: $($t:ty),*) => {$(
        impl sealed::Sealed for $t {}
        impl Column for $t {
            const INTEGER: bool = $integer;
            #[inline(always)]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline(always)]
            fn to_i64(self) -> i64 {
                self as i64
            }
        }
    )*};
}

column!(false: f32, f64);
column!(true: i8, i16, i32, u8, u16, u32);

/// A test on one column value. Comparisons are done in `f64`, so they are exact for every
/// [`Column`] type, and NaN fails all of them.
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

fn fill<T: Column>(values: &[T], parallel: bool, test: impl Fn(T) -> bool + Sync) -> Selection {
    check_len(values.len());
    let mut sel = Selection::new(values.len());
    let fill_block = |words: &mut [u64], values: &[T]| {
        for (w, chunk) in words.iter_mut().zip(values.chunks(64)) {
            *w = pack(chunk.iter().map(|&v| test(v)));
        }
    };
    #[cfg(feature = "parallel")]
    if parallel && values.len() > BLOCK_WORDS * 64 {
        use rayon::prelude::*;
        sel.words
            .par_chunks_mut(BLOCK_WORDS)
            .zip(values.par_chunks(BLOCK_WORDS * 64))
            .for_each(|(w, v)| fill_block(w, v));
        return sel;
    }
    let _ = parallel;
    fill_block(&mut sel.words, values);
    sel
}

/// The rows of `values` where `predicate` holds. With `parallel` (and the `parallel`
/// feature) large columns are tested on the rayon pool.
///
/// # Panics
/// If `values.len() > MAX_LEN`.
pub fn select<T: Column>(values: &[T], predicate: &Predicate, parallel: bool) -> Selection {
    let f = |v: T| v.to_f64();
    match *predicate {
        Predicate::Gt(t) => fill(values, parallel, |v| f(v) > t),
        Predicate::Ge(t) => fill(values, parallel, |v| f(v) >= t),
        Predicate::Lt(t) => fill(values, parallel, |v| f(v) < t),
        Predicate::Le(t) => fill(values, parallel, |v| f(v) <= t),
        Predicate::Between(lo, hi) => fill(values, parallel, |v| (lo <= f(v)) & (f(v) <= hi)),
        Predicate::IsNan => fill(values, parallel, |v| f(v).is_nan()),
        Predicate::NotNan => fill(values, parallel, |v| !f(v).is_nan()),
        Predicate::In(ref set) => {
            let m = Members::new(set);
            match (T::INTEGER, m.others.is_empty()) {
                (true, true) => fill(values, parallel, |v| m.in_table_int(v.to_i64())),
                (false, true) => fill(values, parallel, |v| m.in_table(f(v))),
                _ => fill(values, parallel, |v| m.in_table(f(v)) || m.in_others(f(v))),
            }
        }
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
