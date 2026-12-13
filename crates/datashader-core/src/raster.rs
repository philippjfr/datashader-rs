//! Regular 2D grid resampling, matching datashader's `Canvas.raster`.
//!
//! Resamples a row-major `(src_height, src_width)` float grid (`f32` or `f64`) with explicit
//! source coordinate ranges onto a [`Canvas`]. Supports datashader's eight downsampling
//! reductions ([`Downsample`]) and two upsampling interpolators ([`Upsample`]), mixed-axis
//! resampling (downsampling one axis while upsampling the other), fractional cell overlap,
//! partial overlap (cells outside the source extent are `NaN`), flipped source axes
//! (descending coordinates where `lo > hi`), and an optional `nodata` sentinel value.

use std::fmt;
use std::str::FromStr;

use crate::{Canvas, Error, Float};

/// Tolerance matching `datashader.resampling._EPS`.
const EPS: f64 = 1e-10;

/// Aggregation method used when downsampling a raster along an axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Downsample {
    /// Area-weighted mean of valid source cells.
    #[default]
    Mean,
    /// Minimum valid source cell (ignoring fractional weights).
    Min,
    /// Maximum valid source cell (ignoring fractional weights).
    Max,
    /// First valid source cell in row-major order (ignoring fractional weights).
    First,
    /// Last valid source cell in row-major order (ignoring fractional weights).
    Last,
    /// Most frequent valid source cell, weighted by contribution area.
    Mode,
    /// Biased area-weighted standard deviation of valid source cells.
    Std,
    /// Biased area-weighted variance of valid source cells.
    Var,
}

impl Downsample {
    pub const ALL: [Self; 8] = [
        Self::Mean,
        Self::Min,
        Self::Max,
        Self::First,
        Self::Last,
        Self::Mode,
        Self::Std,
        Self::Var,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Min => "min",
            Self::Max => "max",
            Self::First => "first",
            Self::Last => "last",
            Self::Mode => "mode",
            Self::Std => "std",
            Self::Var => "var",
        }
    }
}

impl FromStr for Downsample {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self, Error> {
        Self::ALL
            .into_iter()
            .find(|m| m.name() == name)
            .ok_or_else(|| Error::Invalid(format!("unknown downsample method {name:?}")))
    }
}

impl fmt::Display for Downsample {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Interpolation method used when upsampling a raster along an axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Upsample {
    /// Nearest source grid cell.
    Nearest,
    /// Bilinear interpolation between the 4 surrounding source cells, falling back to the
    /// nearest corner when any of the 4 is invalid.
    #[default]
    Linear,
}

impl Upsample {
    pub const ALL: [Self; 2] = [Self::Nearest, Self::Linear];

    pub fn name(self) -> &'static str {
        match self {
            Self::Nearest => "nearest",
            Self::Linear => "linear",
        }
    }
}

impl FromStr for Upsample {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self, Error> {
        Self::ALL
            .into_iter()
            .find(|m| m.name() == name)
            .ok_or_else(|| Error::Invalid(format!("unknown upsample method {name:?}")))
    }
}

impl fmt::Display for Upsample {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Options controlling [`resample`] and [`resample_2d`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RasterOptions {
    pub downsample: Downsample,
    pub upsample: Upsample,
    /// Optional sentinel value treated as missing alongside non-finite values.
    /// Cells with no valid contributions become `NaN` in the output.
    pub nodata: Option<f64>,
    /// Spread row work over rayon's global thread pool. Ignored without the `parallel` feature.
    pub parallel: bool,
}

impl Default for RasterOptions {
    fn default() -> Self {
        Self {
            downsample: Downsample::Mean,
            upsample: Upsample::Linear,
            nodata: None,
            parallel: false,
        }
    }
}

impl RasterOptions {
    pub fn with_downsample(mut self, downsample: Downsample) -> Self {
        self.downsample = downsample;
        self
    }

    pub fn with_upsample(mut self, upsample: Upsample) -> Self {
        self.upsample = upsample;
        self
    }

    pub fn with_nodata(mut self, nodata: Option<f64>) -> Self {
        self.nodata = nodata;
        self
    }

    pub fn with_parallel(mut self, parallel: bool) -> Self {
        self.parallel = parallel;
        self
    }
}

/// A 2D resampled raster: `height * width` cells in row-major order.
#[derive(Clone, Debug, PartialEq)]
pub struct RasterGrid<T> {
    pub data: Vec<T>,
    pub height: usize,
    pub width: usize,
}

impl<T> RasterGrid<T> {
    /// `[height, width]`.
    pub fn shape(&self) -> [usize; 2] {
        [self.height, self.width]
    }
}

/// Read-only view of a cropped window of `src` in canonical ascending orientation, without
/// copying or reversing the source buffer.
struct SrcView<'a, T> {
    data: &'a [T],
    stride: usize,
    src_w: usize,
    src_h: usize,
    rmin: usize,
    cmin: usize,
    win_w: usize,
    win_h: usize,
    x_flip: bool,
    y_flip: bool,
}

impl<'a, T: Copy> SrcView<'a, T> {
    fn full(data: &'a [T], width: usize, height: usize) -> Self {
        Self {
            data,
            stride: width,
            src_w: width,
            src_h: height,
            rmin: 0,
            cmin: 0,
            win_w: width,
            win_h: height,
            x_flip: false,
            y_flip: false,
        }
    }

    /// Physical row index for canonical window row `r` (`0 <= r < win_h`).
    #[inline(always)]
    fn phys_row(&self, r: usize) -> usize {
        let cr = self.rmin + r;
        if self.y_flip {
            self.src_h - 1 - cr
        } else {
            cr
        }
    }

    /// The contiguous slice of the physical row backing canonical window row `r`.
    /// When `!x_flip`, `row[c]` is window column `c`; when `x_flip`, `row[self.x_base() - c]`
    /// is window column `c`.
    #[inline(always)]
    fn row_storage(&self, r: usize) -> &'a [T] {
        let pr = self.phys_row(r);
        let row_start = pr * self.stride;
        if self.x_flip {
            &self.data[row_start..row_start + self.src_w]
        } else {
            &self.data[row_start + self.cmin..row_start + self.cmin + self.win_w]
        }
    }

    #[inline(always)]
    fn x_base(&self) -> usize {
        self.src_w - 1 - self.cmin
    }

    #[inline(always)]
    fn get_from_row(&self, row: &[T], c: usize) -> T {
        if self.x_flip {
            row[self.x_base() - c]
        } else {
            row[c]
        }
    }
}

/// Maps canonical resampled coordinates `(out_y, out_x)` in `0..out_h x 0..out_w` into the
/// full padded and oriented output buffer of size `full_h x full_w`.
#[derive(Clone, Copy)]
struct DstLayout {
    full_w: usize,
    full_h: usize,
    left_pad: usize,
    top_pad: usize,
    out_w: usize,
    out_h: usize,
    x_flip: bool,
    y_flip: bool,
}

impl DstLayout {
    fn unpadded(w: usize, h: usize) -> Self {
        Self {
            full_w: w,
            full_h: h,
            left_pad: 0,
            top_pad: 0,
            out_w: w,
            out_h: h,
            x_flip: false,
            y_flip: false,
        }
    }

    /// Canonical output row `out_y` (`0..out_h`) for physical output row `dst_y`, or `None` if
    /// `dst_y` falls in the top or bottom padding band.
    #[inline(always)]
    fn out_y_for(&self, dst_y: usize) -> Option<usize> {
        let cy = if self.y_flip {
            self.full_h - 1 - dst_y
        } else {
            dst_y
        };
        if cy >= self.top_pad && cy < self.top_pad + self.out_h {
            Some(cy - self.top_pad)
        } else {
            None
        }
    }

    #[inline(always)]
    fn write_pixel<T>(&self, dst_row: &mut [T], out_x: usize, val: T) {
        let cx = self.left_pad + out_x;
        let dst_x = if self.x_flip {
            self.full_w - 1 - cx
        } else {
            cx
        };
        dst_row[dst_x] = val;
    }
}

/// Precomputed source column span and border weights for one output column.
#[derive(Clone, Copy)]
struct Span {
    start: usize,
    end: usize,
    w0: f64,
    w1: f64,
}

#[inline(always)]
fn compute_span(out_i: usize, scale: f64, src_n: usize) -> Span {
    let f0 = scale * out_i as f64;
    let f1 = f0 + scale;
    let start = (f0 as usize).min(src_n - 1);
    let mut end = f1 as usize;
    let w0 = 1.0 - (f0 - start as f64);
    let mut w1 = f1 - end as f64;
    if w1 < EPS {
        w1 = 1.0;
        if end > start {
            end -= 1;
        }
    }
    let end = end.min(src_n - 1);
    Span { start, end, w0, w1 }
}

fn compute_spans(out_n: usize, src_n: usize) -> Vec<Span> {
    let scale = src_n as f64 / out_n as f64;
    (0..out_n).map(|i| compute_span(i, scale, src_n)).collect()
}

#[inline(always)]
fn is_valid<T: Float>(v: T, nodata: Option<T>) -> bool {
    v.is_finite()
        && match nodata {
            Some(nd) => v != nd,
            None => true,
        }
}

fn nodata_as<T: Float>(nodata: Option<f64>) -> Option<T> {
    nodata.and_then(|v| {
        if v.is_nan() {
            None
        } else {
            Some(T::from_f64(v))
        }
    })
}

/// Matches `datashader.utils.get_indices(start, end, coords, res)` expressed in terms of the
/// raster's outer bounding range `[lo, hi]` and length `size`.
fn get_indices(start: f64, end: f64, lo: f64, hi: f64, size: usize) -> (usize, usize) {
    if size <= 1 {
        return (0, size);
    }
    let dx = (hi - lo) / size as f64;
    let half = dx / 2.0;
    let vmin = lo + half;
    let vmax = hi - half;
    let span = vmax - vmin;
    let s = start + half - vmin;
    let e = end - half - vmin;
    // Python's int() truncates toward zero.
    let sidx = ((s / span) * size as f64).trunc() as isize;
    let mut eidx = ((e / span) * size as f64).trunc() as isize;
    if eidx < sidx {
        eidx = sidx;
    }
    let mut start_i = sidx.clamp(0, size as isize) as usize;
    let mut end_excl = (eidx + 1).clamp(0, size as isize) as usize;
    if start_i >= size {
        // The view starts inside the last cell. datashader slices an empty window here and
        // returns zeros; resampling that one cell is the correct result.
        start_i = size - 1;
        end_excl = size;
    } else if end_excl <= start_i {
        end_excl = (start_i + 1).min(size);
    }
    (start_i, end_excl)
}

fn validate_src_range(range: (f64, f64)) -> Result<(f64, f64, bool), Error> {
    let (a, b) = range;
    if !(a.is_finite() && b.is_finite() && a != b) {
        return Err(Error::InvalidRange { lo: a, hi: b });
    }
    if a < b {
        Ok((a, b, false))
    } else {
        Ok((b, a, true))
    }
}

fn check_src_len(len: usize, width: usize, height: usize) -> Result<(), Error> {
    if width == 0 || height == 0 {
        return Err(Error::NoBins);
    }
    let expected = width
        .checked_mul(height)
        .ok_or_else(|| Error::Invalid(format!("raster dimensions {height}x{width} overflow")))?;
    if len != expected {
        return Err(Error::LengthMismatch {
            name: "src",
            len,
            expected,
        });
    }
    Ok(())
}

/// Source window and output layout for one [`resample`] call.
struct Plan {
    rmin: usize,
    cmin: usize,
    win_w: usize,
    win_h: usize,
    x_flip: bool,
    y_flip: bool,
    layout: DstLayout,
}

impl Plan {
    fn view<'a, T: Copy>(
        &self,
        src: &'a [T],
        src_width: usize,
        src_height: usize,
    ) -> SrcView<'a, T> {
        SrcView {
            data: src,
            stride: src_width,
            src_w: src_width,
            src_h: src_height,
            rmin: self.rmin,
            cmin: self.cmin,
            win_w: self.win_w,
            win_h: self.win_h,
            x_flip: self.x_flip,
            y_flip: self.y_flip,
        }
    }
}

/// `None` when the view does not overlap the source.
fn plan(
    src_len: usize,
    src_width: usize,
    src_height: usize,
    src_x_range: (f64, f64),
    src_y_range: (f64, f64),
    canvas: &Canvas,
) -> Result<Option<Plan>, Error> {
    check_src_len(src_len, src_width, src_height)?;
    let (left, right, x_flip) = validate_src_range(src_x_range)?;
    let (bottom, top, y_flip) = validate_src_range(src_y_range)?;

    let plot_w = canvas.width();
    let plot_h = canvas.height();
    let x_lo = canvas.x().lo();
    let x_hi = canvas.x().hi();
    let y_lo = canvas.y().lo();
    let y_hi = canvas.y().hi();

    let xmin = x_lo.max(left);
    let xmax = x_hi.min(right);
    let ymin = y_lo.max(bottom);
    let ymax = y_hi.min(top);

    if xmax <= xmin || ymax <= ymin {
        return Ok(None);
    }

    let width_ratio = ((xmax - xmin) / (x_hi - x_lo)).min(1.0);
    let height_ratio = ((ymax - ymin) / (y_hi - y_lo)).min(1.0);

    let w = ((plot_w as f64 * width_ratio).round_ties_even() as usize).clamp(1, plot_w);
    let h = ((plot_h as f64 * height_ratio).round_ties_even() as usize).clamp(1, plot_h);

    let (cmin, cmax_excl) = get_indices(xmin, xmax, left, right, src_width);
    let (rmin, rmax_excl) = get_indices(ymin, ymax, bottom, top, src_height);

    let left_pad = if w != plot_w {
        let num_width = plot_w - w;
        let lpad = xmin - x_lo;
        let rpad = x_hi - xmax;
        let lpct = if lpad + rpad > 0.0 {
            lpad / (lpad + rpad)
        } else {
            0.0
        };
        ((num_width as f64 * lpct).ceil() as isize).clamp(0, num_width as isize) as usize
    } else {
        0
    };

    let top_pad = if h != plot_h {
        let num_height = plot_h - h;
        let tpad = ymin - y_lo;
        let bpad = y_hi - ymax;
        let tpct = if tpad + bpad > 0.0 {
            tpad / (tpad + bpad)
        } else {
            0.0
        };
        ((num_height as f64 * tpct).ceil() as isize).clamp(0, num_height as isize) as usize
    } else {
        0
    };

    let layout = DstLayout {
        full_w: plot_w,
        full_h: plot_h,
        left_pad,
        top_pad,
        out_w: w,
        out_h: h,
        x_flip,
        y_flip,
    };

    Ok(Some(Plan {
        rmin,
        cmin,
        win_w: cmax_excl - cmin,
        win_h: rmax_excl - rmin,
        x_flip,
        y_flip,
        layout,
    }))
}

fn nan_grid<T: Float>(canvas: &Canvas) -> RasterGrid<T> {
    RasterGrid {
        data: vec![T::NAN; canvas.height() * canvas.width()],
        height: canvas.height(),
        width: canvas.width(),
    }
}

/// Resample a regular 2D grid onto `canvas`, matching datashader's `Canvas.raster`.
///
/// `src` is a row-major `(src_height, src_width)` slice covering `src_x_range` along columns
/// and `src_y_range` along rows. Either source range may be descending (`lo > hi`) to indicate
/// a flipped axis (such as GeoTIFF top-to-bottom rows); the output preserves the source's
/// axis orientation, matching `ds.Canvas.raster`.
///
/// Cells outside the source extent, or with no valid (finite and not `nodata`) source
/// contributions, are `NaN`.
pub fn resample<T: Float>(
    src: &[T],
    src_width: usize,
    src_height: usize,
    src_x_range: (f64, f64),
    src_y_range: (f64, f64),
    canvas: &Canvas,
    options: &RasterOptions,
) -> Result<RasterGrid<T>, Error> {
    let Some(plan) = plan(
        src.len(),
        src_width,
        src_height,
        src_x_range,
        src_y_range,
        canvas,
    )?
    else {
        return Ok(nan_grid(canvas));
    };
    let view = plan.view(src, src_width, src_height);
    // Zero-initialized allocation lets the OS hand out calloc pages lazily; every padding and
    // active cell is written in parallel inside `for_each_row`.
    let mut out = vec![T::from_f64(0.0); canvas.height() * canvas.width()];
    let nodata = nodata_as::<T>(options.nodata);
    dispatch_resample(&view, &mut out, plan.layout, options, nodata);
    Ok(RasterGrid {
        data: out,
        height: canvas.height(),
        width: canvas.width(),
    })
}

/// Like [`resample`] for an `f64` grid, but casts the cropped source window to `f32` first and
/// returns `f32`, as `datashader.Canvas.raster` does for `var` and `std`. `nodata` is matched
/// against the `f64` values before the cast, like datashader's mask.
pub fn resample_f64_as_f32(
    src: &[f64],
    src_width: usize,
    src_height: usize,
    src_x_range: (f64, f64),
    src_y_range: (f64, f64),
    canvas: &Canvas,
    options: &RasterOptions,
) -> Result<RasterGrid<f32>, Error> {
    let Some(plan) = plan(
        src.len(),
        src_width,
        src_height,
        src_x_range,
        src_y_range,
        canvas,
    )?
    else {
        return Ok(nan_grid(canvas));
    };
    let view = plan.view(src, src_width, src_height);
    let nodata = nodata_as::<f64>(options.nodata);
    let mut window = vec![0.0_f32; plan.win_w * plan.win_h];
    for_each_row(
        &mut window,
        DstLayout::unpadded(plan.win_w, plan.win_h),
        options.parallel,
        || (),
        |_, r, dst_row| {
            let srow = view.row_storage(r);
            for (c, px) in dst_row.iter_mut().enumerate() {
                let v = view.get_from_row(srow, c);
                *px = if nodata == Some(v) {
                    f32::NAN
                } else {
                    v as f32
                };
            }
        },
    );
    let window_view = SrcView::full(&window, plan.win_w, plan.win_h);
    let mut out = vec![0.0_f32; canvas.height() * canvas.width()];
    dispatch_resample(&window_view, &mut out, plan.layout, options, None);
    Ok(RasterGrid {
        data: out,
        height: canvas.height(),
        width: canvas.width(),
    })
}

/// Resample a regular 2D grid directly to `(out_height, out_width)` over its full extent,
/// like `datashader.resampling.resample_2d`.
pub fn resample_2d<T: Float>(
    src: &[T],
    src_width: usize,
    src_height: usize,
    out_width: usize,
    out_height: usize,
    options: &RasterOptions,
) -> Result<RasterGrid<T>, Error> {
    check_src_len(src.len(), src_width, src_height)?;
    if out_width == 0 || out_height == 0 {
        return Err(Error::NoBins);
    }
    let view = SrcView::full(src, src_width, src_height);
    let layout = DstLayout::unpadded(out_width, out_height);
    let mut out = vec![T::from_f64(0.0); out_height * out_width];
    let nodata = nodata_as::<T>(options.nodata);
    dispatch_resample(&view, &mut out, layout, options, nodata);
    Ok(RasterGrid {
        data: out,
        height: out_height,
        width: out_width,
    })
}

fn dispatch_resample<T: Float>(
    src: &SrcView<'_, T>,
    dst: &mut [T],
    layout: DstLayout,
    options: &RasterOptions,
    nodata: Option<T>,
) {
    let sw = src.win_w;
    let sh = src.win_h;
    let ow = layout.out_w;
    let oh = layout.out_h;

    if ow == sw && oh == sh {
        copy_1to1(src, dst, layout, nodata, options.parallel);
    } else if ow <= sw && oh <= sh {
        downsample(
            src,
            dst,
            layout,
            options.downsample,
            nodata,
            options.parallel,
        );
    } else if ow >= sw && oh >= sh {
        upsample(src, dst, layout, options.upsample, nodata, options.parallel);
    } else if ow < sw && oh > sh {
        // Mixed: downsample X first to (sh, ow), then upsample Y to (oh, ow).
        // Pass 1 normalizes nodata to NaN, so pass 2 needs no separate nodata check.
        let mut temp = vec![T::from_f64(0.0); sh * ow];
        let temp_layout = DstLayout::unpadded(ow, sh);
        downsample(
            src,
            &mut temp,
            temp_layout,
            options.downsample,
            nodata,
            options.parallel,
        );
        let temp_view = SrcView::full(&temp, ow, sh);
        upsample(
            &temp_view,
            dst,
            layout,
            options.upsample,
            None,
            options.parallel,
        );
    } else {
        // Mixed: downsample Y first to (oh, sw), then upsample X to (oh, ow).
        let mut temp = vec![T::from_f64(0.0); oh * sw];
        let temp_layout = DstLayout::unpadded(sw, oh);
        downsample(
            src,
            &mut temp,
            temp_layout,
            options.downsample,
            nodata,
            options.parallel,
        );
        let temp_view = SrcView::full(&temp, sw, oh);
        upsample(
            &temp_view,
            dst,
            layout,
            options.upsample,
            None,
            options.parallel,
        );
    }
}

fn for_each_row<T, S, I, F>(dst: &mut [T], layout: DstLayout, parallel: bool, init: I, f: F)
where
    T: Float,
    I: Fn() -> S + Sync + Send,
    F: Fn(&mut S, usize, &mut [T]) + Sync,
{
    let run_row = |state: &mut S, dst_y: usize, dst_row: &mut [T]| {
        let Some(out_y) = layout.out_y_for(dst_y) else {
            dst_row.fill(T::NAN);
            return;
        };
        if layout.out_w < layout.full_w {
            if layout.x_flip {
                let right_end = layout.full_w - layout.left_pad;
                let left_start = right_end - layout.out_w;
                dst_row[..left_start].fill(T::NAN);
                dst_row[right_end..].fill(T::NAN);
            } else {
                dst_row[..layout.left_pad].fill(T::NAN);
                dst_row[layout.left_pad + layout.out_w..].fill(T::NAN);
            }
        }
        f(state, out_y, dst_row);
    };
    #[cfg(feature = "parallel")]
    if parallel {
        use rayon::prelude::*;
        let rows_per_chunk = (layout.full_h / (rayon::current_num_threads() * 4)).max(1);
        let chunk_elems = layout.full_w * rows_per_chunk;
        dst.par_chunks_mut(chunk_elems).enumerate().for_each_init(
            init,
            |state, (chunk_idx, chunk)| {
                let base_y = chunk_idx * rows_per_chunk;
                for (dy, dst_row) in chunk.chunks_mut(layout.full_w).enumerate() {
                    run_row(state, base_y + dy, dst_row);
                }
            },
        );
        return;
    }
    let _ = parallel;
    let mut state = init();
    for (dst_y, dst_row) in dst.chunks_mut(layout.full_w).enumerate() {
        run_row(&mut state, dst_y, dst_row);
    }
}

fn copy_1to1<T: Float>(
    src: &SrcView<'_, T>,
    dst: &mut [T],
    layout: DstLayout,
    nodata: Option<T>,
    parallel: bool,
) {
    for_each_row(
        dst,
        layout,
        parallel,
        || (),
        |_, out_y, dst_row| {
            let srow = src.row_storage(out_y);
            if nodata.is_none() && !src.x_flip && !layout.x_flip {
                dst_row[layout.left_pad..layout.left_pad + layout.out_w]
                    .copy_from_slice(&srow[..layout.out_w]);
            } else {
                for out_x in 0..layout.out_w {
                    let v = src.get_from_row(srow, out_x);
                    let out_v = match nodata {
                        Some(nd) if v == nd => T::NAN,
                        _ => v,
                    };
                    layout.write_pixel(dst_row, out_x, out_v);
                }
            }
        },
    );
}

// ---------------------------------------------------------------------------
// Upsampling kernels
// ---------------------------------------------------------------------------

fn upsample<T: Float>(
    src: &SrcView<'_, T>,
    dst: &mut [T],
    layout: DstLayout,
    method: Upsample,
    nodata: Option<T>,
    parallel: bool,
) {
    match method {
        Upsample::Nearest => upsample_nearest(src, dst, layout, nodata, parallel),
        Upsample::Linear => upsample_linear(src, dst, layout, nodata, parallel),
    }
}

fn upsample_nearest<T: Float>(
    src: &SrcView<'_, T>,
    dst: &mut [T],
    layout: DstLayout,
    nodata: Option<T>,
    parallel: bool,
) {
    let scale_x = src.win_w as f64 / layout.out_w as f64;
    let scale_y = src.win_h as f64 / layout.out_h as f64;
    let x_idx: Vec<usize> = (0..layout.out_w)
        .map(|out_x| ((scale_x * out_x as f64) as usize).min(src.win_w - 1))
        .collect();
    let fast = !src.x_flip && !layout.x_flip && nodata.is_none();

    for_each_row(
        dst,
        layout,
        parallel,
        || (),
        |_, out_y, dst_row| {
            let src_y = ((scale_y * out_y as f64) as usize).min(src.win_h - 1);
            let srow = src.row_storage(src_y);
            if fast {
                let out_slice = &mut dst_row[layout.left_pad..layout.left_pad + layout.out_w];
                for (dst_px, &sx) in out_slice.iter_mut().zip(&x_idx) {
                    let v = srow[sx];
                    *dst_px = if v.is_finite() { v } else { T::NAN };
                }
            } else {
                for (out_x, &sx) in x_idx.iter().enumerate() {
                    let v = src.get_from_row(srow, sx);
                    let out_v = if is_valid(v, nodata) { v } else { T::NAN };
                    layout.write_pixel(dst_row, out_x, out_v);
                }
            }
        },
    );
}

// The neighbour differences are rounded to `T` because datashader's kernel subtracts in the
// source dtype before promoting to f64; without it f32 output drifts from datashader.
fn upsample_linear<T: Float>(
    src: &SrcView<'_, T>,
    dst: &mut [T],
    layout: DstLayout,
    nodata: Option<T>,
    parallel: bool,
) {
    let scale_x = (src.win_w as f64 - 1.0)
        / if layout.out_w > 1 {
            (layout.out_w - 1) as f64
        } else {
            1.0
        };
    let scale_y = (src.win_h as f64 - 1.0)
        / if layout.out_h > 1 {
            (layout.out_h - 1) as f64
        } else {
            1.0
        };

    let x_map: Vec<(usize, usize, f64)> = (0..layout.out_w)
        .map(|out_x| {
            let xf = scale_x * out_x as f64;
            let x0 = (xf as usize).min(src.win_w - 1);
            let wx = xf - x0 as f64;
            let x1 = if x0 + 1 < src.win_w { x0 + 1 } else { x0 };
            (x0, x1, wx)
        })
        .collect();
    let fast = !src.x_flip && !layout.x_flip && nodata.is_none();

    for_each_row(
        dst,
        layout,
        parallel,
        || (),
        |_, out_y, dst_row| {
            let yf = scale_y * out_y as f64;
            let y0 = (yf as usize).min(src.win_h - 1);
            let wy = yf - y0 as f64;
            let y1 = if y0 + 1 < src.win_h { y0 + 1 } else { y0 };
            let row0 = src.row_storage(y0);
            let row1 = src.row_storage(y1);

            if fast {
                let out_slice = &mut dst_row[layout.left_pad..layout.left_pad + layout.out_w];
                for (dst_px, &(x0, x1, wx)) in out_slice.iter_mut().zip(&x_map) {
                    let v00 = row0[x0];
                    let v01 = row0[x1];
                    let v10 = row1[x0];
                    let v11 = row1[x1];
                    let ok00 = v00.is_finite();
                    let ok01 = v01.is_finite();
                    let ok10 = v10.is_finite();
                    let ok11 = v11.is_finite();

                    *dst_px = if ok00 && ok01 && ok10 && ok11 {
                        let a00 = v00.to_f64();
                        let a01 = v01.to_f64();
                        let a10 = v10.to_f64();
                        let a11 = v11.to_f64();
                        let v0 = a00 + wx * T::from_f64(a01 - a00).to_f64();
                        let v1 = a10 + wx * T::from_f64(a11 - a10).to_f64();
                        T::from_f64(v0 + wy * (v1 - v0))
                    } else if wx < 0.5 {
                        if wy < 0.5 {
                            if ok00 {
                                v00
                            } else {
                                T::NAN
                            }
                        } else if ok10 {
                            v10
                        } else {
                            T::NAN
                        }
                    } else if wy < 0.5 {
                        if ok01 {
                            v01
                        } else {
                            T::NAN
                        }
                    } else if ok11 {
                        v11
                    } else {
                        T::NAN
                    };
                }
            } else {
                for (out_x, &(x0, x1, wx)) in x_map.iter().enumerate() {
                    let v00 = src.get_from_row(row0, x0);
                    let v01 = src.get_from_row(row0, x1);
                    let v10 = src.get_from_row(row1, x0);
                    let v11 = src.get_from_row(row1, x1);
                    let ok00 = is_valid(v00, nodata);
                    let ok01 = is_valid(v01, nodata);
                    let ok10 = is_valid(v10, nodata);
                    let ok11 = is_valid(v11, nodata);

                    let out_v = if ok00 && ok01 && ok10 && ok11 {
                        let a00 = v00.to_f64();
                        let a01 = v01.to_f64();
                        let a10 = v10.to_f64();
                        let a11 = v11.to_f64();
                        let v0 = a00 + wx * T::from_f64(a01 - a00).to_f64();
                        let v1 = a10 + wx * T::from_f64(a11 - a10).to_f64();
                        T::from_f64(v0 + wy * (v1 - v0))
                    } else if wx < 0.5 {
                        if wy < 0.5 {
                            if ok00 {
                                v00
                            } else {
                                T::NAN
                            }
                        } else if ok10 {
                            v10
                        } else {
                            T::NAN
                        }
                    } else if wy < 0.5 {
                        if ok01 {
                            v01
                        } else {
                            T::NAN
                        }
                    } else if ok11 {
                        v11
                    } else {
                        T::NAN
                    };
                    layout.write_pixel(dst_row, out_x, out_v);
                }
            }
        },
    );
}

// ---------------------------------------------------------------------------
// Downsampling kernels
// ---------------------------------------------------------------------------

fn downsample<T: Float>(
    src: &SrcView<'_, T>,
    dst: &mut [T],
    layout: DstLayout,
    method: Downsample,
    nodata: Option<T>,
    parallel: bool,
) {
    match method {
        Downsample::Mean => downsample_mean(src, dst, layout, nodata, parallel),
        Downsample::Min => downsample_minmax(src, dst, layout, nodata, true, parallel),
        Downsample::Max => downsample_minmax(src, dst, layout, nodata, false, parallel),
        Downsample::First => downsample_first_last(src, dst, layout, nodata, true, parallel),
        Downsample::Last => downsample_first_last(src, dst, layout, nodata, false, parallel),
        Downsample::Mode => downsample_mode(src, dst, layout, nodata, parallel),
        Downsample::Var => downsample_std_var(src, dst, layout, nodata, false, parallel),
        Downsample::Std => downsample_std_var(src, dst, layout, nodata, true, parallel),
    }
}

/// Row-streaming mean: visits source rows sequentially in order `y0..=y1` and updates a
/// per-thread L1-resident row accumulator, preserving the exact per-cell summation order of
/// datashader while reading the source linearly.
fn downsample_mean<T: Float>(
    src: &SrcView<'_, T>,
    dst: &mut [T],
    layout: DstLayout,
    nodata: Option<T>,
    parallel: bool,
) {
    let x_spans = compute_spans(layout.out_w, src.win_w);
    let scale_y = src.win_h as f64 / layout.out_h as f64;
    let ow = layout.out_w;

    for_each_row(
        dst,
        layout,
        parallel,
        || (vec![0.0_f64; ow], vec![0.0_f64; ow]),
        |(v_sum, w_sum), out_y, dst_row| {
            v_sum.fill(0.0);
            w_sum.fill(0.0);
            let yspan = compute_span(out_y, scale_y, src.win_h);

            for src_y in yspan.start..=yspan.end {
                let wy = if src_y == yspan.start {
                    yspan.w0
                } else if src_y == yspan.end {
                    yspan.w1
                } else {
                    1.0
                };
                let srow = src.row_storage(src_y);

                if !src.x_flip && nodata.is_none() {
                    if wy == 1.0 {
                        for (out_x, sp) in x_spans.iter().enumerate() {
                            let mut vs = v_sum[out_x];
                            let mut ws = w_sum[out_x];
                            let v0 = srow[sp.start];
                            if v0.is_finite() {
                                vs += sp.w0 * v0.to_f64();
                                ws += sp.w0;
                            }
                            if sp.end > sp.start {
                                for &v in &srow[sp.start + 1..sp.end] {
                                    if v.is_finite() {
                                        vs += v.to_f64();
                                        ws += 1.0;
                                    }
                                }
                                let v1 = srow[sp.end];
                                if v1.is_finite() {
                                    vs += sp.w1 * v1.to_f64();
                                    ws += sp.w1;
                                }
                            }
                            v_sum[out_x] = vs;
                            w_sum[out_x] = ws;
                        }
                    } else {
                        for (out_x, sp) in x_spans.iter().enumerate() {
                            let mut vs = v_sum[out_x];
                            let mut ws = w_sum[out_x];
                            let v0 = srow[sp.start];
                            if v0.is_finite() {
                                let w = sp.w0 * wy;
                                vs += w * v0.to_f64();
                                ws += w;
                            }
                            if sp.end > sp.start {
                                for &v in &srow[sp.start + 1..sp.end] {
                                    if v.is_finite() {
                                        vs += wy * v.to_f64();
                                        ws += wy;
                                    }
                                }
                                let v1 = srow[sp.end];
                                if v1.is_finite() {
                                    let w = sp.w1 * wy;
                                    vs += w * v1.to_f64();
                                    ws += w;
                                }
                            }
                            v_sum[out_x] = vs;
                            w_sum[out_x] = ws;
                        }
                    }
                } else {
                    for (out_x, sp) in x_spans.iter().enumerate() {
                        let mut vs = v_sum[out_x];
                        let mut ws = w_sum[out_x];
                        for src_x in sp.start..=sp.end {
                            let v = src.get_from_row(srow, src_x);
                            if is_valid(v, nodata) {
                                let wx = if src_x == sp.start {
                                    sp.w0
                                } else if src_x == sp.end {
                                    sp.w1
                                } else {
                                    1.0
                                };
                                let w = wx * wy;
                                vs += w * v.to_f64();
                                ws += w;
                            }
                        }
                        v_sum[out_x] = vs;
                        w_sum[out_x] = ws;
                    }
                }
            }

            for out_x in 0..ow {
                let ws = w_sum[out_x];
                let out_v = if ws < EPS {
                    T::NAN
                } else {
                    T::from_f64(v_sum[out_x] / ws)
                };
                layout.write_pixel(dst_row, out_x, out_v);
            }
        },
    );
}

fn downsample_minmax<T: Float>(
    src: &SrcView<'_, T>,
    dst: &mut [T],
    layout: DstLayout,
    nodata: Option<T>,
    is_min: bool,
    parallel: bool,
) {
    let x_spans = compute_spans(layout.out_w, src.win_w);
    let scale_y = src.win_h as f64 / layout.out_h as f64;
    let ow = layout.out_w;
    let init_val = if is_min {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    };

    for_each_row(
        dst,
        layout,
        parallel,
        || vec![init_val; ow],
        |acc, out_y, dst_row| {
            acc.fill(init_val);
            let yspan = compute_span(out_y, scale_y, src.win_h);

            for src_y in yspan.start..=yspan.end {
                let srow = src.row_storage(src_y);
                if !src.x_flip && nodata.is_none() {
                    if is_min {
                        for (out_x, sp) in x_spans.iter().enumerate() {
                            let mut cur = acc[out_x];
                            for &v in &srow[sp.start..=sp.end] {
                                if v.is_finite() {
                                    let vf = v.to_f64();
                                    if vf < cur {
                                        cur = vf;
                                    }
                                }
                            }
                            acc[out_x] = cur;
                        }
                    } else {
                        for (out_x, sp) in x_spans.iter().enumerate() {
                            let mut cur = acc[out_x];
                            for &v in &srow[sp.start..=sp.end] {
                                if v.is_finite() {
                                    let vf = v.to_f64();
                                    if vf > cur {
                                        cur = vf;
                                    }
                                }
                            }
                            acc[out_x] = cur;
                        }
                    }
                } else {
                    for (out_x, sp) in x_spans.iter().enumerate() {
                        let mut cur = acc[out_x];
                        for src_x in sp.start..=sp.end {
                            let v = src.get_from_row(srow, src_x);
                            if is_valid(v, nodata) {
                                let vf = v.to_f64();
                                if (is_min && vf < cur) || (!is_min && vf > cur) {
                                    cur = vf;
                                }
                            }
                        }
                        acc[out_x] = cur;
                    }
                }
            }

            for (out_x, &val) in acc.iter().enumerate() {
                let out_v = if val.is_finite() {
                    T::from_f64(val)
                } else {
                    T::NAN
                };
                layout.write_pixel(dst_row, out_x, out_v);
            }
        },
    );
}

fn downsample_first_last<T: Float>(
    src: &SrcView<'_, T>,
    dst: &mut [T],
    layout: DstLayout,
    nodata: Option<T>,
    is_first: bool,
    parallel: bool,
) {
    let x_spans = compute_spans(layout.out_w, src.win_w);
    let scale_y = src.win_h as f64 / layout.out_h as f64;

    for_each_row(
        dst,
        layout,
        parallel,
        || (),
        |_, out_y, dst_row| {
            let yspan = compute_span(out_y, scale_y, src.win_h);

            for (out_x, sp) in x_spans.iter().enumerate() {
                let mut found = T::NAN;
                if is_first {
                    'outer_first: for src_y in yspan.start..=yspan.end {
                        let srow = src.row_storage(src_y);
                        for src_x in sp.start..=sp.end {
                            let v = src.get_from_row(srow, src_x);
                            if is_valid(v, nodata) {
                                found = v;
                                break 'outer_first;
                            }
                        }
                    }
                } else {
                    // Scanning in reverse and taking the first valid value is identical to
                    // scanning forward and keeping the last valid value, but exits in O(1) on
                    // non-empty regions.
                    'outer_last: for src_y in (yspan.start..=yspan.end).rev() {
                        let srow = src.row_storage(src_y);
                        for src_x in (sp.start..=sp.end).rev() {
                            let v = src.get_from_row(srow, src_x);
                            if is_valid(v, nodata) {
                                found = v;
                                break 'outer_last;
                            }
                        }
                    }
                }
                layout.write_pixel(dst_row, out_x, found);
            }
        },
    );
}

fn downsample_mode<T: Float>(
    src: &SrcView<'_, T>,
    dst: &mut [T],
    layout: DstLayout,
    nodata: Option<T>,
    parallel: bool,
) {
    let x_spans = compute_spans(layout.out_w, src.win_w);
    let scale_x = src.win_w as f64 / layout.out_w as f64;
    let scale_y = src.win_h as f64 / layout.out_h as f64;
    let cap = (scale_x.ceil() as usize + 1) * (scale_y.ceil() as usize + 1);

    for_each_row(
        dst,
        layout,
        parallel,
        || (Vec::<T>::with_capacity(cap), Vec::<f64>::with_capacity(cap)),
        |(values, weights), out_y, dst_row| {
            let yspan = compute_span(out_y, scale_y, src.win_h);

            for (out_x, sp) in x_spans.iter().enumerate() {
                values.clear();
                weights.clear();

                for src_y in yspan.start..=yspan.end {
                    let wy = if src_y == yspan.start {
                        yspan.w0
                    } else if src_y == yspan.end {
                        yspan.w1
                    } else {
                        1.0
                    };
                    let srow = src.row_storage(src_y);
                    for src_x in sp.start..=sp.end {
                        let v = src.get_from_row(srow, src_x);
                        if is_valid(v, nodata) {
                            let wx = if src_x == sp.start {
                                sp.w0
                            } else if src_x == sp.end {
                                sp.w1
                            } else {
                                1.0
                            };
                            let w = wx * wy;
                            if let Some(pos) = values.iter().position(|&u| u == v) {
                                weights[pos] += w;
                            } else {
                                values.push(v);
                                weights.push(w);
                            }
                        }
                    }
                }

                let mut w_max = -1.0_f64;
                let mut best = T::NAN;
                for (&v, &w) in values.iter().zip(weights.iter()) {
                    if w > w_max {
                        w_max = w;
                        best = v;
                    }
                }
                layout.write_pixel(dst_row, out_x, best);
            }
        },
    );
}

fn downsample_std_var<T: Float>(
    src: &SrcView<'_, T>,
    dst: &mut [T],
    layout: DstLayout,
    nodata: Option<T>,
    take_sqrt: bool,
    parallel: bool,
) {
    let x_spans = compute_spans(layout.out_w, src.win_w);
    let scale_y = src.win_h as f64 / layout.out_h as f64;
    let ow = layout.out_w;

    for_each_row(
        dst,
        layout,
        parallel,
        || (vec![0.0_f64; ow], vec![0.0_f64; ow], vec![0.0_f64; ow]),
        |(w_sum, wv_sum, wvv_sum), out_y, dst_row| {
            w_sum.fill(0.0);
            wv_sum.fill(0.0);
            wvv_sum.fill(0.0);
            let yspan = compute_span(out_y, scale_y, src.win_h);

            for src_y in yspan.start..=yspan.end {
                let wy = if src_y == yspan.start {
                    yspan.w0
                } else if src_y == yspan.end {
                    yspan.w1
                } else {
                    1.0
                };
                let srow = src.row_storage(src_y);
                if !src.x_flip && nodata.is_none() {
                    if wy == 1.0 {
                        for (out_x, sp) in x_spans.iter().enumerate() {
                            let mut ws = w_sum[out_x];
                            let mut wvs = wv_sum[out_x];
                            let mut wvvs = wvv_sum[out_x];
                            let v0 = srow[sp.start];
                            if v0.is_finite() {
                                let vf = v0.to_f64();
                                ws += sp.w0;
                                wvs += sp.w0 * vf;
                                wvvs += sp.w0 * vf * vf;
                            }
                            if sp.end > sp.start {
                                for &v in &srow[sp.start + 1..sp.end] {
                                    if v.is_finite() {
                                        let vf = v.to_f64();
                                        ws += 1.0;
                                        wvs += vf;
                                        wvvs += vf * vf;
                                    }
                                }
                                let v1 = srow[sp.end];
                                if v1.is_finite() {
                                    let vf = v1.to_f64();
                                    ws += sp.w1;
                                    wvs += sp.w1 * vf;
                                    wvvs += sp.w1 * vf * vf;
                                }
                            }
                            w_sum[out_x] = ws;
                            wv_sum[out_x] = wvs;
                            wvv_sum[out_x] = wvvs;
                        }
                    } else {
                        for (out_x, sp) in x_spans.iter().enumerate() {
                            let mut ws = w_sum[out_x];
                            let mut wvs = wv_sum[out_x];
                            let mut wvvs = wvv_sum[out_x];
                            let v0 = srow[sp.start];
                            if v0.is_finite() {
                                let w = sp.w0 * wy;
                                let vf = v0.to_f64();
                                ws += w;
                                wvs += w * vf;
                                wvvs += w * vf * vf;
                            }
                            if sp.end > sp.start {
                                for &v in &srow[sp.start + 1..sp.end] {
                                    if v.is_finite() {
                                        let vf = v.to_f64();
                                        ws += wy;
                                        wvs += wy * vf;
                                        wvvs += wy * vf * vf;
                                    }
                                }
                                let v1 = srow[sp.end];
                                if v1.is_finite() {
                                    let w = sp.w1 * wy;
                                    let vf = v1.to_f64();
                                    ws += w;
                                    wvs += w * vf;
                                    wvvs += w * vf * vf;
                                }
                            }
                            w_sum[out_x] = ws;
                            wv_sum[out_x] = wvs;
                            wvv_sum[out_x] = wvvs;
                        }
                    }
                } else {
                    for (out_x, sp) in x_spans.iter().enumerate() {
                        let mut ws = w_sum[out_x];
                        let mut wvs = wv_sum[out_x];
                        let mut wvvs = wvv_sum[out_x];
                        for src_x in sp.start..=sp.end {
                            let v = src.get_from_row(srow, src_x);
                            if is_valid(v, nodata) {
                                let wx = if src_x == sp.start {
                                    sp.w0
                                } else if src_x == sp.end {
                                    sp.w1
                                } else {
                                    1.0
                                };
                                let w = wx * wy;
                                let vf = v.to_f64();
                                ws += w;
                                wvs += w * vf;
                                wvvs += w * vf * vf;
                            }
                        }
                        w_sum[out_x] = ws;
                        wv_sum[out_x] = wvs;
                        wvv_sum[out_x] = wvvs;
                    }
                }
            }

            for out_x in 0..ow {
                let ws = w_sum[out_x];
                let out_v = if ws < EPS {
                    T::NAN
                } else {
                    let wvs = wv_sum[out_x];
                    let wvvs = wvv_sum[out_x];
                    let var = ((wvvs * ws - wvs * wvs) / ws / ws).max(0.0);
                    if take_sqrt {
                        // datashader stores the variance in the output dtype, then takes sqrt.
                        T::from_f64(T::from_f64(var).to_f64().sqrt())
                    } else {
                        T::from_f64(var)
                    }
                };
                layout.write_pixel(dst_row, out_x, out_v);
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_4x4() -> Vec<f64> {
        (0..16).map(|i| i as f64).collect()
    }

    #[test]
    fn downsample_2x_all_methods() {
        let src = grid_4x4();
        let canvas = Canvas::new((0.0, 4.0), (0.0, 4.0), 2, 2).unwrap();

        let run = |ds| {
            resample(
                &src,
                4,
                4,
                (0.0, 4.0),
                (0.0, 4.0),
                &canvas,
                &RasterOptions::default().with_downsample(ds),
            )
            .unwrap()
            .data
        };

        assert_eq!(run(Downsample::Mean), vec![2.5, 4.5, 10.5, 12.5]);
        assert_eq!(run(Downsample::Min), vec![0.0, 2.0, 8.0, 10.0]);
        assert_eq!(run(Downsample::Max), vec![5.0, 7.0, 13.0, 15.0]);
        assert_eq!(run(Downsample::First), vec![0.0, 2.0, 8.0, 10.0]);
        assert_eq!(run(Downsample::Last), vec![5.0, 7.0, 13.0, 15.0]);
        assert_eq!(run(Downsample::Mode), vec![0.0, 2.0, 8.0, 10.0]);
        assert_eq!(run(Downsample::Var), vec![4.25, 4.25, 4.25, 4.25]);
        let stds = run(Downsample::Std);
        for v in stds {
            assert!((v - 4.25_f64.sqrt()).abs() < 1e-12);
        }
    }

    #[test]
    fn upsample_nearest_and_linear() {
        let src = [0.0_f64, 1.0, 2.0, 3.0];
        let canvas = Canvas::new((0.0, 2.0), (0.0, 2.0), 4, 4).unwrap();

        let nearest = resample(
            &src,
            2,
            2,
            (0.0, 2.0),
            (0.0, 2.0),
            &canvas,
            &RasterOptions::default().with_upsample(Upsample::Nearest),
        )
        .unwrap();
        assert_eq!(
            nearest.data,
            vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 2.0, 2.0, 3.0, 3.0]
        );

        let linear = resample(
            &src,
            2,
            2,
            (0.0, 2.0),
            (0.0, 2.0),
            &canvas,
            &RasterOptions::default().with_upsample(Upsample::Linear),
        )
        .unwrap();
        // Corners must match source exactly.
        assert_eq!(linear.data[0], 0.0);
        assert_eq!(linear.data[3], 1.0);
        assert_eq!(linear.data[12], 2.0);
        assert_eq!(linear.data[15], 3.0);
    }

    #[test]
    fn descending_axes_preserve_orientation() {
        let asc = grid_4x4();
        let canvas = Canvas::new((0.0, 4.0), (0.0, 4.0), 2, 2).unwrap();
        let opts = RasterOptions::default();

        // Reverse rows (descending y)
        let mut desc_y = Vec::with_capacity(16);
        for r in (0..4).rev() {
            desc_y.extend_from_slice(&asc[r * 4..(r + 1) * 4]);
        }
        let r_y = resample(&desc_y, 4, 4, (0.0, 4.0), (4.0, 0.0), &canvas, &opts).unwrap();
        assert_eq!(r_y.data, vec![10.5, 12.5, 2.5, 4.5]);

        // Reverse columns (descending x)
        let mut desc_x = Vec::with_capacity(16);
        for r in 0..4 {
            for c in (0..4).rev() {
                desc_x.push(asc[r * 4 + c]);
            }
        }
        let r_x = resample(&desc_x, 4, 4, (4.0, 0.0), (0.0, 4.0), &canvas, &opts).unwrap();
        assert_eq!(r_x.data, vec![4.5, 2.5, 12.5, 10.5]);
    }

    #[test]
    fn partial_and_disjoint_overlap() {
        let src = vec![10.0_f32; 16];
        let opts = RasterOptions::default();

        // Left half outside
        let canvas = Canvas::new((-4.0, 4.0), (0.0, 4.0), 4, 2).unwrap();
        let g = resample(&src, 4, 4, (0.0, 4.0), (0.0, 4.0), &canvas, &opts).unwrap();
        assert!(g.data[0].is_nan() && g.data[1].is_nan());
        assert_eq!(g.data[2], 10.0);
        assert_eq!(g.data[3], 10.0);

        // Completely disjoint
        let disjoint = Canvas::new((10.0, 20.0), (0.0, 4.0), 4, 2).unwrap();
        let g2 = resample(&src, 4, 4, (0.0, 4.0), (0.0, 4.0), &disjoint, &opts).unwrap();
        assert!(g2.data.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn view_starting_inside_last_cell() {
        let src = grid_4x4();
        let opts = RasterOptions::default();
        let canvas = Canvas::new((3.2, 3.8), (3.2, 3.8), 2, 2).unwrap();
        let g = resample(&src, 4, 4, (0.0, 4.0), (0.0, 4.0), &canvas, &opts).unwrap();
        assert_eq!(g.data, vec![15.0; 4]);

        let column = Canvas::new((3.5, 3.9), (0.0, 4.0), 1, 4).unwrap();
        let g = resample(&src, 4, 4, (0.0, 4.0), (0.0, 4.0), &column, &opts).unwrap();
        assert_eq!(g.data, vec![3.0, 7.0, 11.0, 15.0]);
    }

    #[test]
    fn nodata_copy_keeps_infinity() {
        let src = [1.0_f32, f32::INFINITY, -999.0, f32::NAN];
        let canvas = Canvas::new((0.0, 2.0), (0.0, 2.0), 2, 2).unwrap();
        let opts = RasterOptions::default().with_nodata(Some(-999.0));
        let g = resample(&src, 2, 2, (0.0, 2.0), (0.0, 2.0), &canvas, &opts).unwrap();
        assert_eq!(g.data[0], 1.0);
        assert_eq!(g.data[1], f32::INFINITY);
        assert!(g.data[2].is_nan() && g.data[3].is_nan());
    }

    #[test]
    fn f64_as_f32_matches_masked_f32_input() {
        let nodata = 0.1;
        let src64: Vec<f64> = (0..48)
            .map(|i| match i {
                5 | 17 => nodata,
                // Rounds to the same f32 as `nodata` but is not equal to it in f64.
                9 => nodata + 1e-12,
                30 => f64::NAN,
                _ => (i as f64 * 0.37).sin() * 1e3 + 1.0 / 3.0,
            })
            .collect();
        let src32: Vec<f32> = src64
            .iter()
            .map(|&v| if v == nodata { f32::NAN } else { v as f32 })
            .collect();
        let canvases = [
            Canvas::new((0.0, 8.0), (0.0, 6.0), 3, 2).unwrap(),
            Canvas::new((-2.0, 7.0), (1.0, 9.0), 13, 11).unwrap(),
            Canvas::new((0.0, 8.0), (0.0, 6.0), 3, 9).unwrap(),
        ];
        for canvas in &canvases {
            for (sx, sy) in [((0.0, 8.0), (0.0, 6.0)), ((8.0, 0.0), (6.0, 0.0))] {
                for method in [Downsample::Var, Downsample::Std] {
                    let opts = RasterOptions::default()
                        .with_downsample(method)
                        .with_nodata(Some(nodata));
                    let got = resample_f64_as_f32(&src64, 8, 6, sx, sy, canvas, &opts).unwrap();
                    let want =
                        resample(&src32, 8, 6, sx, sy, canvas, &opts.with_nodata(None)).unwrap();
                    let bits = |g: &RasterGrid<f32>| -> Vec<u32> {
                        g.data.iter().map(|v| v.to_bits()).collect()
                    };
                    assert_eq!(bits(&got), bits(&want), "{method} {sx:?} {sy:?}");
                }
            }
        }
    }

    #[test]
    fn nodata_and_nan_skipped() {
        let src = [
            1.0_f32,
            -999.0,
            3.0,
            4.0,
            -999.0,
            6.0,
            7.0,
            8.0,
            9.0,
            10.0,
            -999.0,
            f32::NAN,
            13.0,
            14.0,
            -999.0,
            -999.0,
        ];
        let canvas = Canvas::new((0.0, 4.0), (0.0, 4.0), 2, 2).unwrap();
        let opts = RasterOptions::default().with_nodata(Some(-999.0));
        let g = resample(&src, 4, 4, (0.0, 4.0), (0.0, 4.0), &canvas, &opts).unwrap();
        assert_eq!(g.data[0], 3.5);
        assert_eq!(g.data[1], 5.5);
        assert_eq!(g.data[2], 11.5);
        assert!(g.data[3].is_nan());
    }

    #[test]
    fn serial_equals_parallel() {
        let src: Vec<f32> = (0..64 * 48)
            .map(|i| {
                if i % 17 == 0 {
                    f32::NAN
                } else {
                    (i % 11) as f32 * 0.5
                }
            })
            .collect();
        let canvas = Canvas::new((-2.0, 10.0), (-1.0, 7.0), 23, 19).unwrap();
        for ds in Downsample::ALL {
            let s = resample(
                &src,
                64,
                48,
                (0.0, 8.0),
                (0.0, 6.0),
                &canvas,
                &RasterOptions::default().with_downsample(ds),
            )
            .unwrap();
            let p = resample(
                &src,
                64,
                48,
                (0.0, 8.0),
                (0.0, 6.0),
                &canvas,
                &RasterOptions::default()
                    .with_downsample(ds)
                    .with_parallel(true),
            )
            .unwrap();
            assert_eq!(s.shape(), p.shape());
            for (a, b) in s.data.iter().zip(&p.data) {
                assert!(
                    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                    "{ds}: {a} != {b}"
                );
            }
        }
    }

    #[test]
    fn mixed_axis_resampling() {
        let src = grid_4x4();
        let opts = RasterOptions::default();
        // Downsample X (4 -> 2), upsample Y (4 -> 6)
        let c1 = Canvas::new((0.0, 4.0), (0.0, 4.0), 2, 6).unwrap();
        let g1 = resample(&src, 4, 4, (0.0, 4.0), (0.0, 4.0), &c1, &opts).unwrap();
        assert_eq!(g1.shape(), [6, 2]);
        assert!(g1.data.iter().all(|v| v.is_finite()));

        // Upsample X (4 -> 6), downsample Y (4 -> 2)
        let c2 = Canvas::new((0.0, 4.0), (0.0, 4.0), 6, 2).unwrap();
        let g2 = resample(&src, 4, 4, (0.0, 4.0), (0.0, 4.0), &c2, &opts).unwrap();
        assert_eq!(g2.shape(), [2, 6]);
        assert!(g2.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn parse_method_names() {
        for m in Downsample::ALL {
            assert_eq!(m.name().parse::<Downsample>().unwrap(), m);
        }
        for m in Upsample::ALL {
            assert_eq!(m.name().parse::<Upsample>().unwrap(), m);
        }
        assert!("bogus".parse::<Downsample>().is_err());
        assert!("bogus".parse::<Upsample>().is_err());
    }

    #[test]
    fn validation_errors() {
        let canvas = Canvas::new((0.0, 4.0), (0.0, 4.0), 2, 2).unwrap();
        let opts = RasterOptions::default();
        assert!(resample(&[1.0_f64; 3], 2, 2, (0.0, 4.0), (0.0, 4.0), &canvas, &opts).is_err());
        assert!(resample(&[1.0_f64; 0], 0, 2, (0.0, 4.0), (0.0, 4.0), &canvas, &opts).is_err());
        assert!(resample(&[1.0_f64; 4], 2, 2, (2.0, 2.0), (0.0, 4.0), &canvas, &opts).is_err());
        assert!(resample(
            &[1.0_f64; 4],
            2,
            2,
            (f64::NAN, 4.0),
            (0.0, 4.0),
            &canvas,
            &opts
        )
        .is_err());
    }
}
