use super::{select, select_within, Predicate, Selection};
use crate::index::{Circle, Geographic, Haversine, Polygon, Rect, Region};
use crate::{Error, Float, GridIndex};

/// A borrowed column a [`Query`] can test, of any [`Column`] type.
#[derive(Clone, Copy, Debug)]
pub enum ColumnRef<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
    I8(&'a [i8]),
    I16(&'a [i16]),
    I32(&'a [i32]),
    I64(&'a [i64]),
    U8(&'a [u8]),
    U16(&'a [u16]),
    U32(&'a [u32]),
    U64(&'a [u64]),
}

macro_rules! dispatch {
    ($col:expr, $v:ident => $body:expr) => {
        match $col {
            ColumnRef::F32($v) => $body,
            ColumnRef::F64($v) => $body,
            ColumnRef::I8($v) => $body,
            ColumnRef::I16($v) => $body,
            ColumnRef::I32($v) => $body,
            ColumnRef::I64($v) => $body,
            ColumnRef::U8($v) => $body,
            ColumnRef::U16($v) => $body,
            ColumnRef::U32($v) => $body,
            ColumnRef::U64($v) => $body,
        }
    };
}

impl ColumnRef<'_> {
    pub fn len(&self) -> usize {
        dispatch!(self, v => v.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The rows where `predicate` holds, limited to (and only tested in the words of)
    /// `within` when given.
    ///
    /// # Panics
    /// If `within` is given and `within.len() != self.len()`, or if `self.len() > MAX_LEN`.
    pub fn select(
        &self,
        predicate: &Predicate,
        within: Option<&Selection>,
        parallel: bool,
    ) -> Selection {
        match within {
            Some(w) => dispatch!(*self, v => select_within(v, predicate, w, parallel)),
            None => dispatch!(*self, v => select(v, predicate, parallel)),
        }
    }
}

macro_rules! column_ref_from {
    ($($t:ty => $var:ident),*) => {$(
        impl<'a> From<&'a [$t]> for ColumnRef<'a> {
            fn from(v: &'a [$t]) -> Self {
                Self::$var(v)
            }
        }
    )*};
}

column_ref_from!(f32 => F32, f64 => F64, i8 => I8, i16 => I16, i32 => I32, i64 => I64,
                 u8 => U8, u16 => U16, u32 => U32, u64 => U64);

/// A spatial leaf of a [`Query`], in data coordinates.
#[derive(Clone, Debug)]
pub enum Shape {
    /// `[x0, x1] x [y0, y1]`, bounds included.
    Box(Rect),
    /// Within a distance of a center, boundary included.
    Radius(Circle),
    /// Great-circle distance in meters from a lon/lat center.
    Haversine(Haversine),
    /// Inside a polygon, even-odd rule.
    Polygon(Box<Polygon>),
    /// Inside a polygon given in longitude and latitude degrees, on points stored in
    /// degrees or Web Mercator metres.
    GeoPolygon(Box<Geographic<Polygon>>),
}

impl Shape {
    pub fn region(&self) -> &dyn Region {
        match self {
            Self::Box(r) => r,
            Self::Radius(c) => c,
            Self::Haversine(c) => c,
            Self::Polygon(p) => p.as_ref(),
            Self::GeoPolygon(p) => p.as_ref(),
        }
    }
}

/// A selection expression: predicates on named columns and spatial shapes, combined with
/// and, or and not. This is what "the cells in this lasso expressing GENE above X" compiles
/// to: `And([Within(lasso), Where { column: "GENE", predicate: Gt(x) }])`.
///
/// [`evaluate`](Self::evaluate) runs the cheap, sparse parts of an `And` first (given rows,
/// shapes through the spatial index) and tests each later predicate only in the 64-row words
/// the earlier parts left non-empty. `Not` is the complement within the whole dataset, so
/// `Not(Where { .., Gt(t) })` includes the NaN rows that `Le(t)` would not.
#[derive(Clone, Debug)]
pub enum Query {
    /// Every row.
    All,
    /// Rows where a test on a column holds.
    Where {
        column: String,
        predicate: Predicate,
    },
    /// Rows inside a shape; needs a [`Source`] with coordinates.
    Within(Shape),
    /// A given set of rows, such as an earlier selection.
    Rows(Selection),
    /// Rows in every part; `And([])` is every row.
    And(Vec<Query>),
    /// Rows in any part; `Or([])` is none.
    Or(Vec<Query>),
    Not(Box<Query>),
}

/// The data a [`Query`] runs against: columns by name and, for shapes, coordinates.
pub trait Source {
    /// Rows in the dataset; every column has this many.
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn column(&self, name: &str) -> Option<ColumnRef<'_>>;
    /// Sets the bit of every row inside `region` in `words` (one bit per row, see
    /// [`Selection`]).
    fn select_region(&self, region: &dyn Region, words: &mut [u64]) -> Result<(), Error>;
}

#[derive(Clone, Copy)]
enum Coords<'a> {
    F32(&'a [f32], &'a [f32]),
    F64(&'a [f64], &'a [f64]),
}

/// A [`Source`] over borrowed columns, with optional coordinates and their [`GridIndex`].
pub struct Table<'a> {
    len: usize,
    columns: Vec<(&'a str, ColumnRef<'a>)>,
    coords: Option<(Coords<'a>, &'a GridIndex)>,
}

trait CoordSlices<'a> {
    fn coords(x: &'a [Self], y: &'a [Self]) -> Coords<'a>
    where
        Self: Sized;
}

impl<'a> CoordSlices<'a> for f32 {
    fn coords(x: &'a [f32], y: &'a [f32]) -> Coords<'a> {
        Coords::F32(x, y)
    }
}

impl<'a> CoordSlices<'a> for f64 {
    fn coords(x: &'a [f64], y: &'a [f64]) -> Coords<'a> {
        Coords::F64(x, y)
    }
}

impl<'a> Table<'a> {
    /// A table of `len` rows with no columns yet.
    pub fn new(len: usize) -> Self {
        Self {
            len,
            columns: Vec::new(),
            coords: None,
        }
    }

    /// Adds a column; a later column of the same name replaces it. Fails if its length is
    /// not the table's.
    pub fn column(mut self, name: &'a str, values: ColumnRef<'a>) -> Result<Self, Error> {
        if values.len() != self.len {
            return Err(Error::InvalidSelection(format!(
                "column {name:?} has {} rows, the table {}",
                values.len(),
                self.len
            )));
        }
        self.columns.retain(|(n, _)| *n != name);
        self.columns.push((name, values));
        Ok(self)
    }

    /// Adds the coordinates shapes test, with the index built from them. Fails if the index
    /// or the coordinates do not have the table's length.
    #[allow(private_bounds)]
    pub fn coords<T: Float + CoordSlices<'a>>(
        mut self,
        x: &'a [T],
        y: &'a [T],
        index: &'a GridIndex,
    ) -> Result<Self, Error> {
        if x.len() != self.len || y.len() != self.len || index.len() != self.len {
            return Err(Error::InvalidSelection(format!(
                "coordinates ({} and {} rows) and index ({} rows) must match the table's {} \
                 rows",
                x.len(),
                y.len(),
                index.len(),
                self.len
            )));
        }
        self.coords = Some((T::coords(x, y), index));
        Ok(self)
    }
}

impl Source for Table<'_> {
    fn len(&self) -> usize {
        self.len
    }

    fn column(&self, name: &str) -> Option<ColumnRef<'_>> {
        self.columns
            .iter()
            .rev()
            .find(|(n, _)| *n == name)
            .map(|&(_, c)| c)
    }

    fn select_region(&self, region: &dyn Region, words: &mut [u64]) -> Result<(), Error> {
        let Some((coords, index)) = self.coords else {
            return Err(Error::InvalidSelection(
                "a spatial query needs coordinates and an index".into(),
            ));
        };
        match coords {
            Coords::F32(x, y) => index.select(x, y, region, words),
            Coords::F64(x, y) => index.select(x, y, region, words),
        }
        .map(|_| ())
    }
}

impl Query {
    /// Shorthand for `Where { column, predicate }`.
    pub fn r#where(column: impl Into<String>, predicate: Predicate) -> Self {
        Self::Where {
            column: column.into(),
            predicate,
        }
    }

    /// The rows of `source` the query selects. With `parallel` (and the `parallel` feature)
    /// large predicates and spatial queries run on the rayon pool.
    pub fn evaluate(&self, source: &dyn Source, parallel: bool) -> Result<Selection, Error> {
        self.eval(source, None, parallel)
    }

    /// Ordering of the parts of an `And`: given rows and shapes first, since they are sparse
    /// and do not read columns, then nested expressions, then predicates.
    fn cost(&self) -> u8 {
        match self {
            Self::All | Self::Rows(_) => 0,
            Self::Within(_) => 1,
            Self::And(_) | Self::Or(_) | Self::Not(_) => 2,
            Self::Where { .. } => 3,
        }
    }

    /// The selected rows, a subset of `within` when given.
    fn eval(
        &self,
        source: &dyn Source,
        within: Option<&Selection>,
        parallel: bool,
    ) -> Result<Selection, Error> {
        let n = source.len();
        let limit = |mut s: Selection| {
            if let Some(w) = within {
                s.and_assign(w);
            }
            s
        };
        Ok(match self {
            Self::All => within.cloned().unwrap_or_else(|| Selection::full(n)),
            Self::Rows(rows) => {
                if rows.len() != n {
                    return Err(Error::InvalidSelection(format!(
                        "rows of a selection of {} rows cannot be combined with {n} rows",
                        rows.len()
                    )));
                }
                limit(rows.clone())
            }
            Self::Where { column, predicate } => {
                let col = source.column(column).ok_or_else(|| {
                    Error::InvalidSelection(format!("no column {column:?} to test"))
                })?;
                if col.len() != n {
                    return Err(Error::InvalidSelection(format!(
                        "column {column:?} has {} rows, the source {n}",
                        col.len()
                    )));
                }
                col.select(predicate, within, parallel)
            }
            Self::Within(shape) => {
                let mut sel = Selection::new(n);
                source.select_region(shape.region(), sel.words_mut())?;
                limit(sel)
            }
            Self::And(parts) => {
                let mut order: Vec<&Query> = parts.iter().collect();
                order.sort_by_key(|q| q.cost());
                let mut acc = within.cloned();
                for q in order {
                    let s = q.eval(source, acc.as_ref(), parallel)?;
                    let empty = s.none();
                    acc = Some(s);
                    if empty {
                        break;
                    }
                }
                acc.unwrap_or_else(|| Selection::full(n))
            }
            Self::Or(parts) => {
                let mut acc = Selection::new(n);
                for q in parts {
                    // Rows already selected need no further tests.
                    let rest = match within {
                        Some(w) => w.andnot(&acc),
                        None => acc.not(),
                    };
                    if rest.none() {
                        break;
                    }
                    acc.or_assign(&q.eval(source, Some(&rest), parallel)?);
                }
                acc
            }
            Self::Not(q) => {
                let s = q.eval(source, within, parallel)?;
                match within {
                    Some(w) => w.andnot(&s),
                    None => s.not(),
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::selection::select;

    fn table<'a>(
        x: &'a [f64],
        y: &'a [f64],
        v: &'a [f32],
        c: &'a [i32],
        idx: &'a GridIndex,
    ) -> Table<'a> {
        Table::new(x.len())
            .column("value", v.into())
            .unwrap()
            .column("cat", c.into())
            .unwrap()
            .coords(x, y, idx)
            .unwrap()
    }

    fn data(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f32>, Vec<i32>) {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut r = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let x: Vec<f64> = (0..n).map(|_| r()).collect();
        let y: Vec<f64> = (0..n).map(|_| r()).collect();
        let v: Vec<f32> = (0..n)
            .map(|i| if i % 97 == 0 { f32::NAN } else { r() as f32 })
            .collect();
        let c: Vec<i32> = (0..n).map(|_| (r() * 5.0) as i32 - 1).collect();
        (x, y, v, c)
    }

    /// The query evaluated row by row, as the reference.
    fn naive(q: &Query, x: &[f64], y: &[f64], v: &[f32], c: &[i32], i: usize) -> bool {
        match q {
            Query::All => true,
            Query::Rows(s) => s.get(i),
            Query::Where { column, predicate } => {
                let one = |col: ColumnRef| col.select(predicate, None, false).get(0);
                match column.as_str() {
                    "value" => one(ColumnRef::F32(&v[i..=i])),
                    _ => one(ColumnRef::I32(&c[i..=i])),
                }
            }
            Query::Within(shape) => shape.region().contains(x[i], y[i]),
            Query::And(qs) => qs.iter().all(|q| naive(q, x, y, v, c, i)),
            Query::Or(qs) => qs.iter().any(|q| naive(q, x, y, v, c, i)),
            Query::Not(q) => !naive(q, x, y, v, c, i),
        }
    }

    fn lasso() -> Shape {
        let ring = [0.2, 0.2, 0.8, 0.25, 0.6, 0.9, 0.3, 0.7];
        Shape::Polygon(Box::new(Polygon::from_interleaved(&ring, &[]).unwrap()))
    }

    #[test]
    fn composes_like_the_row_by_row_rule() {
        let n = 20_011;
        let (x, y, v, c) = data(n);
        let idx = GridIndex::new(&x, &y).unwrap();
        let t = table(&x, &y, &v, &c, &idx);
        let some =
            Selection::from_indices(n, &(0..n as u32).step_by(3).collect::<Vec<_>>()).unwrap();
        let gt = Query::r#where("value", Predicate::Gt(0.4));
        let cats = Query::r#where("cat", Predicate::In(vec![0, 2]));
        let queries = vec![
            Query::And(vec![gt.clone(), Query::Within(lasso())]),
            Query::And(vec![
                Query::Within(Shape::Box(Rect::new(0.1, 0.0, 0.5, 1.0))),
                Query::Or(vec![cats.clone(), Query::Not(Box::new(gt.clone()))]),
            ]),
            Query::Or(vec![
                Query::Within(Shape::Radius(Circle::new(0.5, 0.5, 0.2).unwrap())),
                Query::And(vec![cats.clone(), Query::Rows(some.clone())]),
            ]),
            Query::Not(Box::new(Query::And(vec![
                Query::Within(lasso()),
                cats.clone(),
            ]))),
            Query::And(vec![]),
            Query::Or(vec![]),
            Query::And(vec![Query::Rows(Selection::new(n)), gt.clone()]),
            Query::r#where("value", Predicate::IsNan),
        ];
        for q in &queries {
            for parallel in [false, true] {
                let got = q.evaluate(&t, parallel).unwrap();
                let want = Selection::from_bools(
                    &(0..n)
                        .map(|i| naive(q, &x, &y, &v, &c, i))
                        .collect::<Vec<_>>(),
                );
                assert_eq!(got, want, "{q:?}");
            }
        }
        // A predicate alone is the plain select.
        assert_eq!(
            gt.evaluate(&t, true).unwrap(),
            select(&v, &Predicate::Gt(0.4), true)
        );
    }

    #[test]
    fn within_skips_empty_words_but_matches_select() {
        let v: Vec<f64> = (0..300_000).map(|i| (i % 1000) as f64).collect();
        let mut within = Selection::new(v.len());
        within.set_range(70_000..70_100, true);
        within.set_range(250_000..290_000, true);
        let p = Predicate::Between(10.0, 500.0);
        let full = select(&v, &p, false);
        for parallel in [false, true] {
            let got = ColumnRef::from(&v[..]).select(&p, Some(&within), parallel);
            assert_eq!(got, full.and(&within));
        }
        let ints: Vec<u16> = v.iter().map(|&f| f as u16).collect();
        let got = ColumnRef::from(&ints[..]).select(&p, Some(&within), true);
        assert_eq!(got, full.and(&within));
    }

    #[test]
    fn errors() {
        let (x, y, v, c) = data(100);
        let idx = GridIndex::new(&x, &y).unwrap();
        let t = table(&x, &y, &v, &c, &idx);
        let missing = Query::r#where("gene", Predicate::Gt(0.0));
        assert!(missing.evaluate(&t, false).is_err());
        assert!(Query::Rows(Selection::new(5)).evaluate(&t, false).is_err());
        let no_coords = Table::new(100).column("value", (&v[..]).into()).unwrap();
        assert!(Query::Within(lasso()).evaluate(&no_coords, false).is_err());
        assert!(Table::new(5).column("value", (&v[..]).into()).is_err());
        assert!(Table::new(5).coords(&x, &y, &idx).is_err());
        // An empty And short-circuits before the missing column is looked up.
        let q = Query::And(vec![Query::Rows(Selection::new(100)), missing]);
        assert!(q.evaluate(&t, false).unwrap().none());
    }

    #[test]
    #[should_panic(expected = "within must have one row per value")]
    fn column_ref_select_checks_within_len_serial() {
        let v = [1.0f32; 10];
        let within = Selection::full(5);
        let _ = ColumnRef::from(&v[..]).select(&Predicate::Gt(0.0), Some(&within), false);
    }

    #[test]
    #[should_panic(expected = "within must have one row per value")]
    fn column_ref_select_checks_within_len_longer_serial() {
        let v = [1.0f32; 10];
        let within = Selection::full(20);
        let _ = ColumnRef::from(&v[..]).select(&Predicate::Gt(0.0), Some(&within), false);
    }

    #[test]
    #[should_panic(expected = "within must have one row per value")]
    fn column_ref_select_checks_within_len_parallel() {
        let v = vec![1.0f32; 300_000];
        let within = Selection::full(100);
        let _ = ColumnRef::from(&v[..]).select(&Predicate::Gt(0.0), Some(&within), true);
    }
}
