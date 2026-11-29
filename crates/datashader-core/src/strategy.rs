use std::fmt;
use std::str::FromStr;

use crate::Error;

/// Where each accumulator lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// One full-canvas grid per thread, merged at the end.
    Grid,
    /// Points are binned into horizontal stripes that each thread owns exclusively.
    ///
    /// Without the `parallel` feature this runs as [`Kind::Grid`], which gives the same
    /// result.
    Tiled,
}

/// How count and mean cells are laid out. Other reductions have a single `f64` array.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LayoutKind {
    /// Separate sum and u32 count arrays.
    Separate,
    /// Sum and count in one 16-byte cell.
    Interleaved,
    /// Sum and count in one unpadded 12-byte cell.
    Packed,
    /// u16 counters with an exact carry.
    U16,
    /// u8 counters with an exact carry.
    U8,
}

impl LayoutKind {
    fn name(self) -> &'static str {
        match self {
            Self::Separate => "separate",
            Self::Interleaved => "interleaved",
            Self::Packed => "packed",
            Self::U16 => "u16",
            Self::U8 => "u8",
        }
    }
}

/// Knobs of the tiled strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tuning {
    /// Target number of stripes; the actual count follows from the row granularity.
    pub stripes: usize,
    /// Upper bound on one stripe's accumulator size.
    pub tile_bytes: usize,
    /// Points binned per round across all threads; 0 picks a size from the input length.
    pub round: usize,
    /// Upper bound on the bytes of binning buffers; larger requests are an error.
    pub max_buffer_bytes: usize,
}

impl Tuning {
    pub const DEFAULT: Self = Self {
        stripes: 128,
        tile_bytes: 256 << 10,
        round: 0,
        max_buffer_bytes: 2 << 30,
    };
}

impl Default for Tuning {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// How an aggregation is partitioned across threads and how its cells are laid out.
///
/// All strategies give the same result (up to floating point summation order for parallel
/// sum and mean); they differ in speed and memory. [`Strategy::AUTO`] picks one from the
/// canvas size, the number of points and a sample of their spread.
///
/// The string form is `auto` or `<kind>[_<layout>][:<key>=<value>,...]`, for example `grid`,
/// `grid_u8`, `tiled_packed` or `tiled:stripes=64,tile_bytes=131072,round=1048576`. Kinds are
/// `grid` and `tiled`, layouts `separate` (the default), `interleaved`, `packed`, `u16` and
/// `u8`, and the options are the fields of [`Tuning`].
///
/// ```
/// use datashader_core::{Kind, LayoutKind, Strategy};
///
/// let s: Strategy = "tiled_u8:stripes=64".parse()?;
/// assert_eq!((s.kind, s.layout, s.tuning.stripes), (Some(Kind::Tiled), LayoutKind::U8, 64));
/// assert_eq!(s.to_string(), "tiled_u8:stripes=64");
/// # Ok::<(), datashader_core::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Strategy {
    /// `None` lets each call choose, see [`auto_strategy`](crate::auto_strategy).
    pub kind: Option<Kind>,
    pub layout: LayoutKind,
    pub tuning: Tuning,
}

impl Default for Strategy {
    fn default() -> Self {
        Self::AUTO
    }
}

impl Strategy {
    pub const AUTO: Self = Self {
        kind: None,
        layout: LayoutKind::Separate,
        tuning: Tuning::DEFAULT,
    };

    pub const fn new(kind: Kind, layout: LayoutKind) -> Self {
        Self {
            kind: Some(kind),
            layout,
            tuning: Tuning::DEFAULT,
        }
    }

    pub fn parse(s: &str) -> Result<Self, Error> {
        let (name, opts) = s.split_once(':').unwrap_or((s, ""));
        let (kind, layout) = match name {
            "auto" => (None, LayoutKind::Separate),
            _ => {
                let (k, l) = name.split_once('_').unwrap_or((name, "separate"));
                let kind = match k {
                    "grid" => Kind::Grid,
                    "tiled" => Kind::Tiled,
                    _ => return Err(Error::InvalidStrategy(format!("unknown strategy {s:?}"))),
                };
                let layout = match l {
                    "separate" => LayoutKind::Separate,
                    "interleaved" => LayoutKind::Interleaved,
                    "packed" => LayoutKind::Packed,
                    "u16" => LayoutKind::U16,
                    "u8" => LayoutKind::U8,
                    _ => {
                        return Err(Error::InvalidStrategy(format!(
                            "unknown layout in strategy {s:?}"
                        )))
                    }
                };
                (Some(kind), layout)
            }
        };
        let mut tuning = Tuning::DEFAULT;
        for opt in opts.split(',').filter(|o| !o.is_empty()) {
            let bad =
                || Error::InvalidStrategy(format!("invalid option {opt:?} in strategy {s:?}"));
            let (key, val) = opt.split_once('=').ok_or_else(bad)?;
            let val: usize = val.parse().map_err(|_| bad())?;
            match key {
                "stripes" => tuning.stripes = val,
                "tile_bytes" => tuning.tile_bytes = val,
                "round" => tuning.round = val,
                "max_buffer_bytes" => tuning.max_buffer_bytes = val,
                _ => return Err(bad()),
            }
        }
        Ok(Self {
            kind,
            layout,
            tuning,
        })
    }
}

impl FromStr for Strategy {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Error> {
        Self::parse(s)
    }
}

/// The string form that [`Strategy::parse`] reads back; tuning options are only written when
/// they differ from the defaults.
impl fmt::Display for Strategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            None => f.write_str("auto")?,
            Some(kind) => {
                let kind = match kind {
                    Kind::Grid => "grid",
                    Kind::Tiled => "tiled",
                };
                write!(f, "{kind}_{}", self.layout.name())?;
            }
        }
        let (t, d) = (&self.tuning, &Tuning::DEFAULT);
        let opts = [
            ("stripes", t.stripes, d.stripes),
            ("tile_bytes", t.tile_bytes, d.tile_bytes),
            ("round", t.round, d.round),
            ("max_buffer_bytes", t.max_buffer_bytes, d.max_buffer_bytes),
        ];
        let mut sep = ':';
        for (key, val, default) in opts {
            if val != default {
                write!(f, "{sep}{key}={val}")?;
                sep = ',';
            }
        }
        Ok(())
    }
}
