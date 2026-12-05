//! Prototype: datashader's 2D point aggregation on NVIDIA GPUs through CUDA.
//!
//! The kernels in `kernels.cu` are compiled at runtime with NVRTC, and the CUDA driver and
//! NVRTC libraries are loaded with `dlopen` on first use, so the crate builds without a CUDA
//! toolkit and [`Gpu::get`] returns [`Error::Unavailable`] on machines without one.
//!
//! Unlike the WGSL paths (WebGPU and wgpu), coordinates are mapped in `f64` exactly like
//! [`datashader_core::Axis::pixel`] (the kernels are compiled without FMA contraction), so
//! bins, counts, minima and maxima match the core bit for bit. Sums and means use native
//! `f64` atomics and match up to summation order.
//!
//! ```no_run
//! use datashader_cuda::{Canvas, Gpu, Reduction};
//!
//! let gpu = Gpu::get()?;
//! let (x, y) = ([0.25_f64, 0.75], [0.5_f64, 0.5]);
//! let points = gpu.upload(&x, &y, None)?;
//! let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 2, 1)?;
//! let (grid, _timings) = gpu.aggregate(Reduction::Count, &points, &canvas)?;
//! assert_eq!(grid.data.as_u32(), Some(&[1, 1][..]));
//! # Ok::<(), datashader_cuda::Error>(())
//! ```
//!
//! # Safety limits
//!
//! Every allocation is checked against [`memory_limit`] (2 GiB by default) and the device's
//! free memory before it is made, and fails with [`Error::Memory`] instead. Points are
//! processed in launches of at most [`chunk_size`] points, each a grid-stride loop bounded
//! by the launch's point count, and every cell index is bounds-checked by the pixel mapping.

mod gpu;

pub use crate::gpu::*;
pub use datashader_core::{Canvas, CategoricalGrid, Grid, Output, Reduction};
