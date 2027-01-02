use std::fmt;

use crate::Reduction;

/// Why an aggregation could not run.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// An axis was given zero bins.
    NoBins,
    /// A range bound is not finite, or `lo >= hi`.
    InvalidRange { lo: f64, hi: f64 },
    /// An input slice does not have the same length as `x`.
    LengthMismatch {
        name: &'static str,
        len: usize,
        expected: usize,
    },
    /// The reduction needs a values slice and none was given.
    MissingValues(Reduction),
    /// [`Reduction::from_str`](std::str::FromStr::from_str) got an unknown name.
    UnknownReduction(String),
    /// [`Strategy::parse`](crate::Strategy::parse) could not parse the string.
    InvalidStrategy(String),
    /// An explicit tiled strategy would need more binning buffer memory than
    /// [`Tuning::max_buffer_bytes`](crate::Tuning::max_buffer_bytes) allows.
    BufferLimit {
        round: usize,
        needed: usize,
        limit: usize,
    },
    /// A shading or spreading parameter is out of range or unknown.
    Invalid(String),
    /// [`parse_color`](crate::shade::parse_color) got neither `#rrggbb` nor a known name.
    InvalidColor(String),
    /// A [`Selection`](crate::selection::Selection) could not be built or decoded.
    InvalidSelection(String),
    /// A spatial index or query got invalid input (non-finite query shapes, malformed
    /// polygon rings, too many points).
    InvalidQuery(String),
    /// Arrow IPC data could not be parsed or a column could not be read as asked.
    InvalidArrow(String),
    /// A Parquet file could not be written, parsed, or is laid out in a way the reader does
    /// not support.
    InvalidParquet(String),
    /// Geometry could not be decoded (WKB), its metadata parsed, or its CRS drawn.
    InvalidGeometry(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoBins => f.write_str("number of bins must be positive"),
            Self::InvalidRange { lo, hi } => {
                write!(f, "invalid range ({lo}, {hi}): must be finite with lo < hi")
            }
            Self::LengthMismatch {
                name,
                len,
                expected,
            } => write!(f, "{name} has length {len}, expected {expected}"),
            Self::MissingValues(r) => write!(f, "{r} requires values"),
            Self::UnknownReduction(name) => write!(f, "unknown reduction {name:?}"),
            Self::InvalidStrategy(msg)
            | Self::Invalid(msg)
            | Self::InvalidSelection(msg)
            | Self::InvalidQuery(msg)
            | Self::InvalidArrow(msg)
            | Self::InvalidParquet(msg)
            | Self::InvalidGeometry(msg) => f.write_str(msg),
            Self::BufferLimit {
                round,
                needed,
                limit,
            } => write!(
                f,
                "tiled round of {round} points needs up to {needed} bytes of buffers, \
                 above the limit of {limit}"
            ),
            Self::InvalidColor(c) => write!(f, "unknown color {c:?}"),
        }
    }
}

impl std::error::Error for Error {}
