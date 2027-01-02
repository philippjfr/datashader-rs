//! Datashader's 2D point aggregation in pure Rust.
//!
//! Points given as `x`, `y` (and optionally `values`) slices are binned onto a
//! [`Canvas`] and reduced per cell, giving the same grid as
//! `ds.Canvas(width, height, x_range, y_range).points(df, 'x', 'y', agg)` with linear axes.
//! The pixel mapping follows datashader's `Point._build_extend` exactly (see [`Axis`]), so
//! counts, minima and maxima match datashader bit for bit and sums and means match up to
//! summation order.
//!
//! ```
//! use datashader_core::{aggregate, Canvas, Options, Reduction};
//!
//! let x = [0.1_f64, 0.2, 0.9, f64::NAN];
//! let y = [0.1_f64, 0.15, 0.9, 0.5];
//! let v = [1.0_f64, 2.0, 5.0, 7.0];
//! let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 2, 2)?;
//!
//! let counts = aggregate(Reduction::Count, &x, &y, None, &canvas, &Options::default())?;
//! assert_eq!(counts.shape(), [2, 2]);
//! assert_eq!(counts.data.as_u32(), Some(&[2, 0, 0, 1][..]));
//!
//! let means = aggregate(Reduction::Mean, &x, &y, Some(&v), &canvas, &Options::default())?;
//! assert_eq!(means.data.as_f64().unwrap()[0], 1.5);
//! assert!(means.data.as_f64().unwrap()[1].is_nan());
//! # Ok::<(), datashader_core::Error>(())
//! ```
//!
//! Inputs are `f32` or `f64` slices ([`Float`]); coordinates are mapped in `f64` either way,
//! as numba does for float32 columns. Results are row-major `Vec`s with their shape:
//! [`Grid`] for [`aggregate`] and [`CategoricalGrid`] for [`count_cat`].
//!
//! [`CategoricalGrid::mixing`] reduces per-category counts to how mixed each pixel is
//! ([`Mixing::Entropy`] or [`Mixing::Purity`]).
//!
//! [`shade`] and [`spread`] turn aggregates into images like datashader's `tf.shade`,
//! `tf.spread`, `tf.dynspread` and `tf.set_background`.
//!
//! # Features
//!
//! - `parallel` (default): multi-threaded aggregation with rayon when
//!   [`Options::parallel`] is set, choosing between per-thread grids and tiling (see
//!   [`Strategy`]). Without it every call runs on the calling thread and the crate has no
//!   dependencies, which is what `wasm32-unknown-unknown` builds use.
//! - `wire`: the [`wire`] module, which encodes and decodes aggregates for sending to a
//!   client that shades them (pulls in `flate2`, `ruzstd`, and on native targets `zstd`).
//! - `arrow`: the [`arrow`] module, a dependency-free reader for Arrow IPC streams and files
//!   that locates columns in the input without copying them.

#[cfg(feature = "arrow")]
pub mod arrow;
mod auto;
mod axis;
pub mod category_passes;
pub mod cluster_labels;
mod color_names;
pub mod color_sum;
pub mod downsample;
mod error;
pub mod geoarrow;
pub mod geometry;
pub mod glyph;
pub mod index;
mod kernels;
mod layout;
pub mod line;
pub mod mixing;
pub mod multipoint;
#[cfg(feature = "parquet")]
pub mod parquet;
pub mod polygon;
pub mod predominance;
pub mod projection;
pub mod pyramid;
pub mod quant;
mod quantile;
pub mod raster;
mod reduction;
pub mod selection;
pub mod shade;
pub mod spread;
mod strategy;
#[cfg(feature = "parallel")]
mod tiled;
pub mod tiles;
pub mod tracks;
#[cfg(feature = "wire")]
pub mod wire;
pub mod zonal;
#[cfg(feature = "zstd-decode")]
pub mod zstd_decode;

#[cfg(test)]
#[allow(dead_code)]
pub(crate) mod test_rng {
    /// Deterministic xorshift64 generator for unit tests.
    pub(crate) struct Xorshift(pub(crate) u64);

    impl Xorshift {
        pub(crate) fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        pub(crate) fn uniform(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }

        pub(crate) fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.uniform()
        }

        pub(crate) fn normal(&mut self) -> f64 {
            let (u, v) = (self.uniform().max(1e-300), self.uniform());
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        }
    }

    /// Deterministic LCG returning uniform `f64`s in `[0, 1)`.
    pub(crate) fn lcg(mut seed: u64) -> impl FnMut() -> f64 {
        move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        }
    }
}

pub use crate::axis::{Axis, Canvas};
pub use crate::error::Error;
pub use crate::index::GridIndex;
pub use crate::layout::Output;
pub use crate::mixing::Mixing;
pub use crate::projection::Projection;
pub use crate::raster::{Downsample, RasterGrid, RasterOptions, Upsample};
pub use crate::reduction::Reduction;
pub use crate::strategy::{Kind, LayoutKind, Strategy, Tuning};

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Element type of the input slices: `f32` or `f64`.
pub trait Float: Copy + PartialEq + Send + Sync + sealed::Sealed + 'static {
    const NAN: Self;
    fn to_f64(self) -> f64;
    fn from_f64(v: f64) -> Self;
    fn is_finite(self) -> bool;
}

impl Float for f32 {
    const NAN: Self = f32::NAN;

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }

    #[inline(always)]
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
}

impl Float for f64 {
    const NAN: Self = f64::NAN;

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }

    #[inline(always)]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
}

/// How a call runs. The default is serial with [`Strategy::AUTO`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    /// Spread the work over rayon's global thread pool. Ignored without the `parallel`
    /// feature.
    pub parallel: bool,
    /// Partitioning and cell layout; see [`Strategy`].
    pub strategy: Strategy,
}

impl Options {
    pub const fn serial() -> Self {
        Self {
            parallel: false,
            strategy: Strategy::AUTO,
        }
    }

    pub const fn parallel() -> Self {
        Self {
            parallel: true,
            strategy: Strategy::AUTO,
        }
    }

    pub const fn with_strategy(mut self, strategy: Strategy) -> Self {
        self.strategy = strategy;
        self
    }
}

/// A 2D aggregate: `height * width` cells in row-major order.
#[derive(Clone, Debug, PartialEq)]
pub struct Grid {
    pub data: Output,
    pub height: usize,
    pub width: usize,
}

impl Grid {
    /// `[height, width]`.
    pub fn shape(&self) -> [usize; 2] {
        [self.height, self.width]
    }
}

/// Per-category counts: `height * width * ncat` cells in row-major order, so the counts of
/// one pixel are contiguous.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CategoricalGrid {
    pub data: Vec<u32>,
    pub height: usize,
    pub width: usize,
    pub ncat: usize,
}

impl CategoricalGrid {
    /// `[height, width, ncat]`.
    pub fn shape(&self) -> [usize; 3] {
        [self.height, self.width, self.ncat]
    }
}

fn check_len(name: &'static str, len: usize, expected: usize) -> Result<(), Error> {
    if len == expected {
        Ok(())
    } else {
        Err(Error::LengthMismatch {
            name,
            len,
            expected,
        })
    }
}

/// Aggregates points onto `canvas` with `reduction`.
///
/// `values` is required for every reduction except [`Reduction::Count`]; for `Count` it
/// restricts the count to points with a non-NaN value, like `ds.count('v')`. Points with a
/// NaN or out-of-range coordinate are dropped, and NaN values are skipped.
///
/// `Count` returns [`Output::U32`] with 0 for empty cells, the others [`Output::F64`] with
/// NaN for empty cells.
///
/// Fails if the slices differ in length, values are missing, or an explicit tiled strategy
/// would exceed [`Tuning::max_buffer_bytes`].
pub fn aggregate<T: Float>(
    reduction: Reduction,
    x: &[T],
    y: &[T],
    values: Option<&[T]>,
    canvas: &Canvas,
    options: &Options,
) -> Result<Grid, Error> {
    check_len("y", y.len(), x.len())?;
    match values {
        Some(v) => check_len("values", v.len(), x.len())?,
        None if reduction.needs_values() => return Err(Error::MissingValues(reduction)),
        None => {}
    }
    let data = kernels::aggregate(
        reduction,
        x,
        y,
        values,
        canvas.x(),
        canvas.y(),
        options.parallel,
        &options.strategy,
    )?;
    Ok(Grid {
        data,
        height: canvas.height(),
        width: canvas.width(),
    })
}

/// Counts points per category, like `ds.by('cat', ds.count())`.
///
/// `codes` holds one category code per point; codes outside `0..ncat` (pandas uses -1 for
/// missing) are skipped. When parallel, [`Kind::Grid`] counts into one full grid per thread
/// and [`Kind::Tiled`] has each thread own a band of rows, so no grids beyond the output are
/// allocated; [`Strategy::AUTO`] picks between them as for `Count`. The layout is ignored.
///
/// Fails if the slices differ in length or an explicit tiled strategy would exceed
/// [`Tuning::max_buffer_bytes`].
pub fn count_cat<T: Float>(
    x: &[T],
    y: &[T],
    codes: &[i32],
    ncat: usize,
    canvas: &Canvas,
    options: &Options,
) -> Result<CategoricalGrid, Error> {
    check_len("y", y.len(), x.len())?;
    check_len("codes", codes.len(), x.len())?;
    let parallel = options.parallel && cfg!(feature = "parallel");
    let data = kernels::count_cat(
        (x, y, codes),
        ncat,
        (canvas.x(), canvas.y()),
        parallel,
        &options.strategy,
    )?;
    Ok(CategoricalGrid {
        data,
        height: canvas.height(),
        width: canvas.width(),
        ncat,
    })
}

/// The explicit strategy that [`Strategy::AUTO`] would run for these inputs.
///
/// The choice depends on the canvas size, the number of points, the number of threads and,
/// for large canvases, on how many cache lines a sample of the points touches.
pub fn auto_strategy<T: Float>(
    reduction: Reduction,
    x: &[T],
    y: &[T],
    canvas: &Canvas,
    parallel: bool,
) -> Result<Strategy, Error> {
    check_len("y", y.len(), x.len())?;
    let parallel = parallel && cfg!(feature = "parallel");
    let (kind, layout) = auto::choose(reduction, (x, y), (canvas.x(), canvas.y()), parallel);
    Ok(Strategy::new(kind, layout))
}
