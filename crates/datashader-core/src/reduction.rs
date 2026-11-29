use std::fmt;
use std::str::FromStr;

use crate::Error;

/// What each cell of an aggregate holds, like datashader's `ds.count()`, `ds.sum('v')`, ...
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reduction {
    /// Number of points, as `u32`. With values it counts only the points whose value is not
    /// NaN, like `ds.count('v')`.
    Count,
    /// Sum of the non-NaN values, NaN for cells without any.
    Sum,
    /// Smallest non-NaN value, NaN for cells without any.
    Min,
    /// Largest non-NaN value, NaN for cells without any.
    Max,
    /// Mean of the non-NaN values, NaN for cells without any.
    Mean,
}

impl Reduction {
    pub const ALL: [Self; 5] = [Self::Count, Self::Sum, Self::Min, Self::Max, Self::Mean];

    /// The lowercase name used by datashader: `count`, `sum`, `min`, `max` or `mean`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Count => "count",
            Self::Sum => "sum",
            Self::Min => "min",
            Self::Max => "max",
            Self::Mean => "mean",
        }
    }

    /// Whether the reduction reads a values slice. `Count` can take one but does not need it.
    pub fn needs_values(self) -> bool {
        self != Self::Count
    }
}

impl FromStr for Reduction {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self, Error> {
        Self::ALL
            .into_iter()
            .find(|r| r.name() == name)
            .ok_or_else(|| Error::UnknownReduction(name.to_owned()))
    }
}

impl fmt::Display for Reduction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
