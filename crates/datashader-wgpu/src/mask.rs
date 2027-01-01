//! Selection-aware aggregation: a row mask resident next to the [`Points`], read by every
//! aggregation kernel (binding 7 of [`datashader_wgsl::AGGREGATE`]).
//!
//! Changing the selection writes the mask (`len / 8` bytes, 1.25 MB at 1e7 rows) and leaves
//! the point buffers alone. With the same mask a view can aggregate only the selection
//! ([`Filter::Selected`]), only the rest ([`Filter::Unselected`], the dimmed base under it), or
//! both at once as a two-category count ([`count_split`]).

use datashader_core::selection::Selection;
#[cfg(not(target_arch = "wasm32"))]
use datashader_core::Reduction;
use datashader_core::{Canvas, CategoricalGrid, Grid, Mixing};

use crate::{Context, Error, Points, Report, Tracked};

/// A [`Selection`] uploaded to the GPU for [`aggregate_filtered`], [`count_cat_filtered`] and
/// [`count_split`]. Its length must match the points it is used with.
pub struct Mask {
    pub(crate) buf: Tracked,
    len: usize,
}

impl std::fmt::Debug for Mask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mask").field("len", &self.len).finish()
    }
}

/// The selection's bytes as the kernels read them: u32 words, bit `i & 31` of word `i / 32`.
fn words(sel: &Selection) -> &[u8] {
    bytemuck::cast_slice(sel.words())
}

impl Mask {
    /// Uploads `selection`.
    pub fn new(ctx: &Context, selection: &Selection) -> Result<Self, Error> {
        let bytes = words(selection);
        let size = bytes.len().max(16);
        ctx.check()?;
        ctx.check_budget(&[(size, true)])?;
        let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("datashader-wgpu mask"),
            size: size as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mask = Self {
            buf: ctx.tracked(buf, size),
            len: selection.len(),
        };
        if !bytes.is_empty() {
            ctx.queue.write_buffer(&mask.buf.buf, 0, bytes);
        }
        ctx.check()?;
        Ok(mask)
    }

    /// Replaces the mask with `selection`, which must have the same length, in place.
    pub fn update(&mut self, ctx: &Context, selection: &Selection) -> Result<(), Error> {
        crate::check_len("selection", selection.len(), self.len)?;
        ctx.check()?;
        let bytes = words(selection);
        if !bytes.is_empty() {
            ctx.queue.write_buffer(&self.buf.buf, 0, bytes);
        }
        Ok(())
    }

    /// Reads the mask back, for instance after [`Windower::apply`](crate::Windower::apply).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read(&self, ctx: &Context) -> Result<Selection, Error> {
        pollster::block_on(self.read_async(ctx))
    }

    /// See [`read`](Self::read).
    pub async fn read_async(&self, ctx: &Context) -> Result<Selection, Error> {
        ctx.check()?;
        let nwords = self.len.div_ceil(64);
        let bytes = (nwords * 8).max(16);
        ctx.check_budget(&[(bytes, false)])?;
        let staging = ctx.staging("datashader-wgpu mask staging", bytes);
        let words = ctx
            .read(&self.buf.buf, &staging.buf, bytes, |w| {
                w[..2 * nwords]
                    .chunks_exact(2)
                    .map(|p| p[0] as u64 | (p[1] as u64) << 32)
                    .collect::<Vec<u64>>()
            })
            .await?;
        Ok(Selection::from_words(self.len, words)?)
    }

    /// Rows the mask covers.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Which rows an aggregation reads.
#[derive(Clone, Copy, Debug, Default)]
pub enum Filter<'a> {
    #[default]
    All,
    /// Only the rows set in the mask, like [`datashader_core::selection::aggregate_selected`].
    Selected(&'a Mask),
    /// Only the rows clear in the mask: the selection's complement.
    Unselected(&'a Mask),
}

impl<'a> Filter<'a> {
    /// The mask to bind and the flags that apply it, after checking it covers `pts`.
    pub(crate) fn resolve(self, pts: &Points) -> Result<(Option<&'a Mask>, u32), Error> {
        use datashader_wgsl::{FLAG_MASK, FLAG_MASK_INVERT};
        let (mask, flags) = match self {
            Filter::All => return Ok((None, 0)),
            Filter::Selected(m) => (m, FLAG_MASK),
            Filter::Unselected(m) => (m, FLAG_MASK | FLAG_MASK_INVERT),
        };
        crate::check_len("mask", mask.len, pts.len())?;
        Ok((Some(mask), flags))
    }
}

/// [`aggregate`](crate::aggregate) over the rows `filter` keeps.
#[cfg(not(target_arch = "wasm32"))]
pub fn aggregate_filtered(
    ctx: &Context,
    pts: &Points,
    reduction: Reduction,
    canvas: &Canvas,
    filter: Filter,
) -> Result<(Grid, Report), Error> {
    pollster::block_on(crate::aggregate_filtered_async(
        ctx, pts, reduction, canvas, filter,
    ))
}

/// [`count_cat`](crate::count_cat) over the rows `filter` keeps.
#[cfg(not(target_arch = "wasm32"))]
pub fn count_cat_filtered(
    ctx: &Context,
    pts: &Points,
    ncat: usize,
    canvas: &Canvas,
    filter: Filter,
) -> Result<(CategoricalGrid, Report), Error> {
    pollster::block_on(count_cat_filtered_async(ctx, pts, ncat, canvas, filter))
}

/// See [`count_cat_filtered`].
pub async fn count_cat_filtered_async(
    ctx: &Context,
    pts: &Points,
    ncat: usize,
    canvas: &Canvas,
    filter: Filter<'_>,
) -> Result<(CategoricalGrid, Report), Error> {
    pts.codes_for("count_cat")?;
    let (mask, flags) = filter.resolve(pts)?;
    crate::count_cat_impl(ctx, pts, ncat, canvas, mask, flags).await
}

/// [`mixing`](crate::mixing) over the rows `filter` keeps.
#[cfg(not(target_arch = "wasm32"))]
pub fn mixing_filtered(
    ctx: &Context,
    pts: &Points,
    ncat: usize,
    canvas: &Canvas,
    measure: Mixing,
    filter: Filter,
) -> Result<(Grid, Report), Error> {
    pollster::block_on(mixing_filtered_async(
        ctx, pts, ncat, canvas, measure, filter,
    ))
}

/// See [`mixing_filtered`].
pub async fn mixing_filtered_async(
    ctx: &Context,
    pts: &Points,
    ncat: usize,
    canvas: &Canvas,
    measure: Mixing,
    filter: Filter<'_>,
) -> Result<(Grid, Report), Error> {
    pts.codes_for("mixing")?;
    let (mask, flags) = filter.resolve(pts)?;
    crate::mixing_impl(ctx, pts, ncat, canvas, measure, mask, flags).await
}

/// Counts every point by whether `mask` selects it, like
/// [`datashader_core::selection::count_split`]: two categories per pixel,
/// `[unselected, selected]`, in one pass. The points need no category codes.
#[cfg(not(target_arch = "wasm32"))]
pub fn count_split(
    ctx: &Context,
    pts: &Points,
    canvas: &Canvas,
    mask: &Mask,
) -> Result<(CategoricalGrid, Report), Error> {
    pollster::block_on(count_split_async(ctx, pts, canvas, mask))
}

/// See [`count_split`].
pub async fn count_split_async(
    ctx: &Context,
    pts: &Points,
    canvas: &Canvas,
    mask: &Mask,
) -> Result<(CategoricalGrid, Report), Error> {
    crate::check_len("mask", mask.len, pts.len())?;
    let flags = datashader_wgsl::FLAG_MASK_CATEGORY;
    crate::count_cat_impl(ctx, pts, 2, canvas, Some(mask), flags).await
}
