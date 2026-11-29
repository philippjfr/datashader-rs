//! Datashader's 2D point aggregation on Apple GPUs through Metal.
//!
//! Points are converted to `f32` (optionally shifted to an origin in `f64` first, which
//! keeps precision when zooming far from zero), uploaded to device buffers, and aggregated
//! by compute kernels into a row-major grid. The pixel mapping and reductions follow
//! [`datashader_core`], whose [`Canvas`], [`Reduction`] and [`Output`] types this crate uses;
//! the GPU computes the mapping in `f32`, so a point within `f32` rounding of a bin edge may
//! land one bin away from datashader's result.
//!
//! ```no_run
//! # #[cfg(target_os = "macos")]
//! # fn main() -> Result<(), datashader_metal::Error> {
//! use datashader_metal::{ctx, Canvas, Mapping, Points, Reduction, Request, Src, Strategy};
//!
//! let (x, y) = (vec![0.25_f64, 0.75], vec![0.5_f64, 0.5]);
//! let ctx = ctx()?;
//! let (xs, ys) = (Src::F64(&x), Src::F64(&y));
//! let origin = datashader_metal::data_origin(&xs, &ys);
//! let (points, _) = Points::new(ctx, &xs, &ys, None, Mapping::Offset, origin, false)?;
//! let req = Request {
//!     red: Reduction::Count,
//!     strategy: Strategy::parse("auto")?,
//!     canvas: Canvas::new((0.0, 1.0), (0.0, 1.0), 2, 1)?,
//! };
//! let (grid, _timings) = datashader_metal::aggregate(ctx, &points, &req)?;
//! assert_eq!(grid.as_u32(), Some(&[1, 1][..]));
//! # Ok(())
//! # }
//! # #[cfg(not(target_os = "macos"))]
//! # fn main() {}
//! ```
//!
//! # Safety limits
//!
//! Every request whose Metal buffers would exceed [`memory_limit`] (2 GiB by default), the
//! device's `maxBufferLength` or its recommended working set fails with
//! [`Error::Memory`] before anything is allocated. Points are submitted in command buffers
//! of at most [`chunk_size`] points, and the status of each submission is checked.
//!
//! # Platforms
//!
//! Only macOS has Metal. On other targets the crate compiles to nothing apart from this
//! documentation, so it can sit in a cross-platform dependency tree behind
//! `cfg(target_os = "macos")`.

#[cfg(target_os = "macos")]
mod gpu;

#[cfg(target_os = "macos")]
pub use crate::gpu::*;

#[cfg(target_os = "macos")]
pub use datashader_core::{Canvas, Output, Reduction};
