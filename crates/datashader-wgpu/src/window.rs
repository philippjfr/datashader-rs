//! Time windows on resident [`Points`]: a timestamp column uploaded next to the points
//! ([`Points::with_times`]) and [`Windower::apply`], which writes the rows inside a
//! [`TimeWindow`] into a [`Mask`] with the `select_window` kernel of
//! [`datashader_wgsl::WINDOW`]. Any aggregation then reads only those rows
//! ([`Filter::Selected`](crate::Filter)), so scrubbing a window moves no point data and no
//! mask between the host and the GPU.
//!
//! The timestamps stay int64 on the GPU, as two u32 planes (low and high words), and the
//! kernel compares them as 64-bit integers, so it selects exactly the rows datashader-core's
//! [`TimeColumn::select`](datashader_core::selection::TimeColumn::select) does.

#[cfg(not(target_arch = "wasm32"))]
use datashader_core::selection::Selection;
use datashader_core::selection::{TimeUnit, TimeWindow};
use datashader_wgsl::{window_keys, WINDOW_AND, WINDOW_AND_NOT, WORKGROUP};

use crate::{
    check_len, chunk_uniforms, compute_layout, compute_pipeline, dispatch_chunks, ms, now, Context,
    Error, Mask, Points, Report, Tracked,
};

/// `Params` of window.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct WindowParams {
    n: u32,
    offset: u32,
    flags: u32,
    _pad: u32,
    lo: [u32; 2],
    hi: [u32; 2],
}

/// The timestamp planes of [`Points`].
pub(crate) struct Times {
    lo: Tracked,
    hi: Tracked,
    unit: TimeUnit,
}

/// How [`Windower::apply`] combines the window with what the mask holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Combine {
    /// The mask becomes the window.
    #[default]
    Replace,
    /// The rows in the window and in the mask (a selection within the window).
    And,
    /// The rows in the window and not in the mask (the unselected rows within the window).
    AndNot,
}

impl Points {
    /// Adds a timestamp column: `i64` counts of `unit` since the epoch, `i64::MIN` for a
    /// missing time (outside every window). 8 bytes a point, as two 4-byte planes.
    pub fn with_times(
        mut self,
        ctx: &Context,
        times: &[i64],
        unit: TimeUnit,
    ) -> Result<Self, Error> {
        check_len("times", times.len(), self.n as usize)?;
        let bytes = times.len().max(1) * 4;
        ctx.check_budget(&[(bytes, true), (bytes, true)])?;
        self.times = Some(Times {
            lo: ctx.storage_from("times lo", times, 0, |&t| t as u32)?,
            hi: ctx.storage_from("times hi", times, 0x8000_0000, |&t| (t >> 32) as u32)?,
            unit,
        });
        ctx.check()?;
        Ok(self)
    }

    /// The unit of the timestamp column, `None` without one.
    pub fn time_unit(&self) -> Option<TimeUnit> {
        self.times.as_ref().map(|t| t.unit)
    }
}

/// The window pipeline of a [`Context`], compiled once.
pub struct Windower {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl std::fmt::Debug for Windower {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Windower").finish_non_exhaustive()
    }
}

impl Windower {
    pub fn new(ctx: &Context) -> Self {
        let device = &ctx.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("datashader-wgpu window"),
            source: wgpu::ShaderSource::Wgsl(datashader_wgsl::WINDOW.into()),
        });
        let layout = compute_layout::<WindowParams>(
            device,
            "datashader-wgpu window",
            true,
            &[true, true, false],
        );
        let pipeline = compute_pipeline(
            device,
            "datashader-wgpu window",
            &layout,
            &module,
            "select_window",
        );
        Self { layout, pipeline }
    }

    /// Writes the rows of `pts` inside `window` into `mask`, combined with what it holds as
    /// `combine` says, in place on the GPU. Blocks until the kernel has run.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn apply(
        &self,
        ctx: &Context,
        pts: &Points,
        window: &TimeWindow,
        mask: &mut Mask,
        combine: Combine,
    ) -> Result<Report, Error> {
        pollster::block_on(self.apply_async(ctx, pts, window, mask, combine))
    }

    /// See [`apply`](Self::apply).
    pub async fn apply_async(
        &self,
        ctx: &Context,
        pts: &Points,
        window: &TimeWindow,
        mask: &mut Mask,
        combine: Combine,
    ) -> Result<Report, Error> {
        ctx.check()?;
        check_len("mask", mask.len(), pts.len())?;
        let times = pts.times.as_ref().ok_or_else(|| {
            Error::Unsupported("a time window needs times (Points::with_times)".into())
        })?;
        if pts.n == 0 {
            return Ok(Report::default());
        }
        // An empty window gets keys no value lies between.
        let (lo, hi) = window
            .bounds(times.unit)
            .and_then(|(lo, hi)| window_keys(lo as i128, hi as i128))
            .unwrap_or(([u32::MAX; 2], [0; 2]));
        let flags = match combine {
            Combine::Replace => 0,
            Combine::And => WINDOW_AND,
            Combine::AndNot => WINDOW_AND_NOT,
        };
        let device = &ctx.device;
        let (ubuf, chunk, nchunks) = chunk_uniforms(
            ctx,
            "datashader-wgpu window params",
            pts.n,
            WORKGROUP * 32,
            |offset, n| WindowParams {
                n,
                offset,
                flags,
                _pad: 0,
                lo,
                hi,
            },
        );
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("datashader-wgpu window"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &ubuf,
                        offset: 0,
                        size: wgpu::BufferSize::new(size_of::<WindowParams>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: times.lo.buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: times.hi.buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: mask.buf.buf.as_entire_binding(),
                },
            ],
        });
        let t0 = now();
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            dispatch_chunks(&mut pass, &bind, pts.n, chunk, nchunks, WORKGROUP * 32);
        }
        ctx.queue.submit([enc.finish()]);
        ctx.wait().await?;
        Ok(Report {
            aggregate_ms: ms(t0),
            readback_ms: 0.0,
            kernel_ms: None,
        })
    }

    /// The rows of `pts` inside `window`, read back as a [`Selection`] (for tests and for
    /// hosts that need the rows themselves).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn select(
        &self,
        ctx: &Context,
        pts: &Points,
        window: &TimeWindow,
    ) -> Result<Selection, Error> {
        let mut mask = Mask::new(ctx, &Selection::new(pts.len()))?;
        self.apply(ctx, pts, window, &mut mask, Combine::Replace)?;
        mask.read(ctx)
    }
}
