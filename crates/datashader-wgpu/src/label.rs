//! Live labeling: the category codes of resident [`Points`] are their label column, and
//! [`Labeler::assign`] writes a label into the rows of a [`Mask`] with the `assign_label` kernel
//! of [`datashader_wgsl::LABEL`], giving the codes datashader-core's
//! [`assign_label`](datashader_core::selection::assign_label) gives.
//!
//! An edit moves only the mask (`len / 8` bytes) and runs one pass over its words; the points
//! stay where they are, so the next [`count_cat`](crate::count_cat) shows the new labels.

use datashader_wgsl::WORKGROUP;

use crate::{
    chunk_uniforms, compute_layout, compute_pipeline, dispatch_chunks, ms, now, Context, Error,
    Mask, Points, Report,
};

/// `Params` of label.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct LabelParams {
    n: u32,
    offset: u32,
    label: u32,
    _pad: u32,
}

/// The labeling pipeline of a [`Context`], compiled once.
pub struct Labeler {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl std::fmt::Debug for Labeler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Labeler").finish_non_exhaustive()
    }
}

impl Labeler {
    pub fn new(ctx: &Context) -> Self {
        let device = &ctx.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("datashader-wgpu label"),
            source: wgpu::ShaderSource::Wgsl(datashader_wgsl::LABEL.into()),
        });
        let layout =
            compute_layout::<LabelParams>(device, "datashader-wgpu label", true, &[true, false]);
        let pipeline = compute_pipeline(
            device,
            "datashader-wgpu label",
            &layout,
            &module,
            "assign_label",
        );
        Self { layout, pipeline }
    }

    /// Sets the code of every row `mask` selects to `label`, in place on the GPU. It takes
    /// `&Points` because only buffer contents change; work submitted after it (a count_cat)
    /// sees the new codes, work already in flight may not. The points need codes
    /// ([`Points::with_codes`]); negative labels, like negative codes, leave a row out of
    /// count_cat, so `-1` works as "unlabeled". Blocks until the kernel has run.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn assign(
        &self,
        ctx: &Context,
        pts: &Points,
        mask: &Mask,
        label: i32,
    ) -> Result<Report, Error> {
        pollster::block_on(self.assign_async(ctx, pts, mask, label))
    }

    /// See [`assign`](Self::assign).
    pub async fn assign_async(
        &self,
        ctx: &Context,
        pts: &Points,
        mask: &Mask,
        label: i32,
    ) -> Result<Report, Error> {
        ctx.check()?;
        crate::check_len("mask", mask.len(), pts.len())?;
        let codes = pts.codes_for("assigning labels")?;
        if pts.n == 0 {
            return Ok(Report::default());
        }
        let device = &ctx.device;
        // Each thread covers 32 rows, as in select_where.
        let (ubuf, chunk, nchunks) = chunk_uniforms(
            ctx,
            "datashader-wgpu label params",
            pts.n,
            WORKGROUP * 32,
            |offset, n| LabelParams {
                n,
                offset,
                label: label as u32,
                _pad: 0,
            },
        );
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("datashader-wgpu label"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &ubuf,
                        offset: 0,
                        size: wgpu::BufferSize::new(size_of::<LabelParams>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: mask.buf.buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: codes.buf.as_entire_binding(),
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
}

impl Points {
    /// Reads the category codes (the label column) back from the GPU, or `None` without codes.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_codes(&self, ctx: &Context) -> Result<Option<Vec<i32>>, Error> {
        pollster::block_on(self.read_codes_async(ctx))
    }

    /// See [`read_codes`](Self::read_codes).
    pub async fn read_codes_async(&self, ctx: &Context) -> Result<Option<Vec<i32>>, Error> {
        let Some(codes) = self.codes.as_ref() else {
            return Ok(None);
        };
        ctx.check()?;
        let n = self.n as usize;
        let bytes = n.max(1) * 4;
        ctx.check_budget(&[(bytes, false)])?;
        let staging = ctx.staging("datashader-wgpu codes staging", bytes);
        let out = ctx
            .read(&codes.buf, &staging.buf, bytes, |w| {
                w[..n].iter().map(|&c| c as i32).collect()
            })
            .await?;
        Ok(Some(out))
    }
}
