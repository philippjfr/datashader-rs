//! Metal device state, buffers and the aggregation pipeline.

use std::ffi::c_void;
use std::fmt;
use std::ptr::NonNull;
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLanguageVersion, MTLLibrary, MTLMathMode,
    MTLResourceOptions, MTLSize,
};
use rayon::prelude::*;

use datashader_core::{Axis, Canvas, Output, Reduction};

type Device = Retained<ProtocolObject<dyn MTLDevice>>;
type Pso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;

/// Why a GPU aggregation could not run.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// Invalid canvas, reduction or inputs, as reported by `datashader-core`.
    Core(datashader_core::Error),
    /// The request would exceed [`memory_limit`] or what the device can hold. Nothing was
    /// allocated.
    Memory(String),
    /// A strategy, mapping or option string could not be parsed.
    Invalid(String),
    /// The inputs are beyond what the kernels support (too many points, cells or tiles).
    Unsupported(String),
    /// No Metal device, a kernel failed to compile, or a command buffer failed.
    Device(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(e) => e.fmt(f),
            Self::Memory(m) | Self::Invalid(m) | Self::Unsupported(m) | Self::Device(m) => {
                f.write_str(m)
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Core(e) => Some(e),
            _ => None,
        }
    }
}

impl From<datashader_core::Error> for Error {
    fn from(e: datashader_core::Error) -> Self {
        Self::Core(e)
    }
}

fn device(msg: impl Into<String>) -> Error {
    Error::Device(msg.into())
}

const SOURCE: &str = include_str!("kernels.metal");
const TPG: usize = 256;
/// Tile histograms are bounded by 32 KB of threadgroup memory.
const TILE_CELLS_LOG2: u32 = 13;
const MAX_TILES: usize = 2048;
const PAR_CHUNK: usize = 1 << 16;

extern "C" {
    fn getpagesize() -> i32;
}

/// The host page size, which zero-copy buffers must be aligned to.
pub fn page_size() -> usize {
    // SAFETY: plain libc call without arguments.
    unsafe { getpagesize() as usize }
}

/// A retained Metal buffer. Metal objects are thread safe, objc2 just cannot prove it.
pub struct SendBuf(pub Buf);
// SAFETY: MTLBuffer is documented as thread safe.
unsafe impl Send for SendBuf {}
unsafe impl Sync for SendBuf {}

struct Pipelines {
    count_global: Pso,
    sum_global: Pso,
    min_global: Pso,
    max_global: Pso,
    count_private: Pso,
    tile_count: Pso,
    tile_scan: Pso,
    tile_scatter: Pso,
    tile_hist: Pso,
    pixels: Pso,
}

/// The Metal device, command queue and compiled pipelines, created once by [`ctx`].
pub struct Ctx {
    device: Device,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipes: Pipelines,
    /// Device name, e.g. `Apple M3`.
    pub name: String,
    /// `maxThreadgroupMemoryLength` in bytes.
    pub max_tg_mem: usize,
    /// `maxBufferLength` in bytes.
    pub max_buffer: usize,
    /// `recommendedMaxWorkingSetSize` in bytes.
    pub working_set: u64,
}

// SAFETY: the device, queue and pipeline states are thread safe Metal objects.
unsafe impl Send for Ctx {}
unsafe impl Sync for Ctx {}

fn build() -> Result<Ctx, Error> {
    let device =
        MTLCreateSystemDefaultDevice().ok_or_else(|| self::device("no Metal device available"))?;
    let queue = device
        .newCommandQueue()
        .ok_or_else(|| self::device("could not create a command queue"))?;

    let opts = MTLCompileOptions::new();
    // Safe math keeps NaN checks and operation order intact, which matters more than speed here.
    opts.setMathMode(MTLMathMode::Safe);
    opts.setLanguageVersion(MTLLanguageVersion::Version3_0);
    let lib = device
        .newLibraryWithSource_options_error(&NSString::from_str(SOURCE), Some(&opts))
        .map_err(|e| self::device(format!("Metal compile error: {}", e.localizedDescription())))?;

    let pso = |name: &str| -> Result<Pso, Error> {
        let f = lib
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| self::device(format!("missing kernel {name}")))?;
        device
            .newComputePipelineStateWithFunction_error(&f)
            .map_err(|e| self::device(format!("pipeline {name}: {}", e.localizedDescription())))
    };
    let pipes = Pipelines {
        count_global: pso("count_global")?,
        sum_global: pso("sum_global")?,
        min_global: pso("min_global")?,
        max_global: pso("max_global")?,
        count_private: pso("count_private")?,
        tile_count: pso("tile_count")?,
        tile_scan: pso("tile_scan")?,
        tile_scatter: pso("tile_scatter")?,
        tile_hist: pso("tile_hist")?,
        pixels: pso("pixels")?,
    };
    Ok(Ctx {
        name: device.name().to_string(),
        max_tg_mem: device.maxThreadgroupMemoryLength(),
        max_buffer: device.maxBufferLength(),
        working_set: device.recommendedMaxWorkingSetSize(),
        device,
        queue,
        pipes,
    })
}

/// The device, queue, library and pipeline states are created once per process.
///
/// Fails with [`Error::Device`] if there is no Metal device or the kernels do not compile.
pub fn ctx() -> Result<&'static Ctx, Error> {
    static CTX: OnceLock<Result<Ctx, Error>> = OnceLock::new();
    CTX.get_or_init(build).as_ref().map_err(Clone::clone)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Which kernels aggregate the points.
pub enum Kind {
    /// Currently always [`Kind::Global`], which no other kernel beat in benchmarks.
    Auto,
    /// One global atomic per point.
    Global,
    /// Threadgroup-private histograms if the canvas fits, else binned tiles.
    Tg,
    /// One threadgroup-private histogram per group; the canvas must fit threadgroup memory.
    /// Count only, like `Tiled`; other reductions use `Global`.
    Private,
    /// Points are binned into per-tile buckets first, then each tile is histogrammed by
    /// one threadgroup.
    Tiled,
}

/// `kind[:groups=N][,slices=N]`, e.g. `global`, `tiled:groups=512,slices=4`. `groups` is the
/// number of threadgroups that stream the points; `slices` splits each tile of the tiled path.
#[derive(Clone, Copy, Debug)]
pub struct Strategy {
    pub kind: Kind,
    /// Number of threadgroups streaming the points; picked from the input size if `None`.
    pub groups: Option<usize>,
    /// Slices per tile for the tiled path; picked from the input size if `None`.
    pub slices: Option<usize>,
}

impl Strategy {
    pub const AUTO: Self = Self {
        kind: Kind::Auto,
        groups: None,
        slices: None,
    };

    pub fn parse(s: &str) -> Result<Self, Error> {
        let (name, opts) = s.split_once(':').unwrap_or((s, ""));
        let kind = match name {
            "auto" => Kind::Auto,
            "global" => Kind::Global,
            "tg" => Kind::Tg,
            "private" => Kind::Private,
            "tiled" => Kind::Tiled,
            _ => return Err(Error::Invalid(format!("unknown strategy {s:?}"))),
        };
        let mut strategy = Self {
            kind,
            groups: None,
            slices: None,
        };
        for opt in opts.split(',').filter(|o| !o.is_empty()) {
            let bad = || Error::Invalid(format!("invalid option {opt:?} in strategy {s:?}"));
            let (key, val) = opt.split_once('=').ok_or_else(bad)?;
            let val: usize = val.parse().ok().filter(|v| *v > 0).ok_or_else(bad)?;
            match key {
                "groups" => strategy.groups = Some(val),
                "slices" => strategy.slices = Some(val),
                _ => return Err(bad()),
            }
        }
        Ok(strategy)
    }
}

impl Default for Strategy {
    fn default() -> Self {
        Self::AUTO
    }
}

impl FromStr for Strategy {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Error> {
        Self::parse(s)
    }
}

/// How coordinates are made `f32`. See docs/notes/datashader-metal.md in the repository for
/// the measured mismatch of each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mapping {
    /// `f32(x)`, the shader computes `x * s + t` like datashader.
    F32,
    /// `f32(x)`, the shader computes `(x - lo) * s`.
    GpuOffset,
    /// `f32(x - origin)` with the subtraction in `f64` while converting, then `(x - lo) * s`.
    Offset,
}

impl Mapping {
    fn mode(self) -> u32 {
        (self != Self::F32) as u32
    }
}

impl FromStr for Mapping {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Error> {
        match s {
            "f32" => Ok(Self::F32),
            "gpu_offset" => Ok(Self::GpuOffset),
            "offset" => Ok(Self::Offset),
            _ => Err(Error::Invalid(format!("unknown mapping {s:?}"))),
        }
    }
}

/// Layout must match `Params` in kernels.metal.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Params {
    lo_x: f32,
    hi_x: f32,
    sx: f32,
    tx: f32,
    lo_y: f32,
    hi_y: f32,
    sy: f32,
    ty: f32,
    width: u32,
    height: u32,
    n: u32,
    mode: u32,
    has_values: u32,
    tw_shift: u32,
    th_shift: u32,
    tiles_x: u32,
    ntiles: u32,
    base: u32,
    bucket_len: u32,
    pad: u32,
}

/// Seconds spent in each phase of a call.
#[derive(Clone, Copy, Debug, Default)]
pub struct Timings {
    /// CPU time to convert or copy inputs into device buffers (zero for resident or zero-copy data).
    pub upload: f64,
    /// Command buffer GPUEndTime - GPUStartTime.
    pub gpu: f64,
    /// Wall time from encoding start to completion, includes launch latency.
    pub gpu_wall: f64,
    /// Copying and decoding the result into a numpy-ready vector.
    pub readback: f64,
    pub total: f64,
}

/// How an input reached the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Upload {
    /// Converted to `f32` (from `f64`, or shifted to an origin).
    Converted,
    /// Copied as `f32`.
    Copied,
    /// Wrapped in place without a copy.
    ZeroCopy,
}

impl Upload {
    pub fn name(self) -> &'static str {
        match self {
            Self::Converted => "converted",
            Self::Copied => "copied",
            Self::ZeroCopy => "zero_copy",
        }
    }
}

/// Device-resident points. Coordinates are stored as `f32(v - origin)`.
pub struct Points {
    pub x: SendBuf,
    pub y: SendBuf,
    pub v: Option<SendBuf>,
    pub n: usize,
    pub origin: (f64, f64),
    /// 0: datashader's `x * s + t`, 1: `(x - lo) * s`.
    pub mode: u32,
}

impl Points {
    /// Uploads the inputs. `origin` is subtracted from x and y with [`Mapping::Offset`] and
    /// ignored otherwise; [`data_origin`] gives the usual choice. `zero_copy` wraps
    /// page-aligned `f32` slices without copying, see [`upload`] for the requirements.
    pub fn new(
        ctx: &Ctx,
        x: &Src,
        y: &Src,
        v: Option<&Src>,
        mapping: Mapping,
        origin: (f64, f64),
        zero_copy: bool,
    ) -> Result<(Self, Vec<Upload>), Error> {
        let check = |name, len: usize| {
            if len == x.len() {
                Ok(())
            } else {
                Err(datashader_core::Error::LengthMismatch {
                    name,
                    len,
                    expected: x.len(),
                })
            }
        };
        check("y", y.len())?;
        if let Some(v) = v {
            check("values", v.len())?;
        }
        let (ox, oy) = if mapping == Mapping::Offset {
            origin
        } else {
            (0.0, 0.0)
        };
        // Zero-copy arrays add no device memory, but count them anyway to stay conservative.
        let each = x.len() * 4;
        let (bx, kx) = upload(ctx, x, ox, zero_copy, 0)?;
        let (by, ky) = upload(ctx, y, oy, zero_copy, each)?;
        let mut kinds = vec![kx, ky];
        let bv = match v {
            Some(v) => {
                let (b, k) = upload(ctx, v, 0.0, zero_copy, 2 * each)?;
                kinds.push(k);
                Some(b)
            }
            None => None,
        };
        let pts = Self {
            x: bx,
            y: by,
            v: bv,
            n: x.len(),
            origin: (ox, oy),
            mode: mapping.mode(),
        };
        Ok((pts, kinds))
    }
}

/// A host input slice.
#[derive(Clone, Copy, Debug)]
pub enum Src<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl Src<'_> {
    pub fn len(&self) -> usize {
        match self {
            Src::F32(s) => s.len(),
            Src::F64(s) => s.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Smallest non-NaN entry, or NaN if there is none.
    pub fn nanmin(&self) -> f64 {
        match self {
            Src::F32(s) => nanmin_f32(s),
            Src::F64(s) => nanmin_f64(s),
        }
    }
}

/// The minimum of x and y (0 where an input has no finite entries), the origin that
/// [`Mapping::Offset`] uses for data resident across many views.
pub fn data_origin(x: &Src, y: &Src) -> (f64, f64) {
    let finite = |v: f64| if v.is_finite() { v } else { 0.0 };
    (finite(x.nanmin()), finite(y.nanmin()))
}

/// Largest total of Metal buffers one call (or one [`Points`]) may request, in bytes.
static LIMIT: AtomicUsize = AtomicUsize::new(2 << 30);

/// Sets the limit checked before every allocation, see [`memory_limit`].
pub fn set_memory_limit(bytes: usize) {
    LIMIT.store(bytes, Ordering::Relaxed);
}

/// Largest total of Metal buffers one call (or one [`Points`]) may request (default 2 GiB).
pub fn memory_limit() -> usize {
    LIMIT.load(Ordering::Relaxed)
}

/// Refuses requests that exceed the configured limit or what the device can hold, instead of
/// attempting them. `already` is memory this call has requested before `bytes`.
fn check_budget(ctx: &Ctx, already: usize, bytes: usize) -> Result<(), Error> {
    let total = already + bytes;
    let limit = memory_limit();
    let max_buffer = ctx.device.maxBufferLength();
    let working_set = ctx.device.recommendedMaxWorkingSetSize() as usize;
    let resident = ctx.device.currentAllocatedSize();
    if bytes > max_buffer {
        return Err(Error::Memory(format!(
            "a {bytes} byte Metal buffer exceeds the device maxBufferLength of {max_buffer}"
        )));
    }
    if total > limit {
        return Err(Error::Memory(format!(
            "Metal buffers of {total} bytes exceed the memory limit of {limit} bytes \
             (see set_memory_limit)"
        )));
    }
    if resident + bytes > working_set {
        return Err(Error::Memory(format!(
            "{resident} bytes already allocated plus {bytes} requested exceed the device's \
             recommendedMaxWorkingSetSize of {working_set}"
        )));
    }
    Ok(())
}

/// Bytes of temporary device buffers `aggregate` allocates for this request.
pub fn scratch_bytes(red: Reduction, kind: Kind, cells: usize, n: usize, ntiles: usize) -> usize {
    let out = cells
        * if matches!(red, Reduction::Sum | Reduction::Mean) {
            8
        } else {
            4
        };
    let tiled = if kind == Kind::Tiled {
        3 * ntiles * 4 + n * 2 + 4
    } else {
        0
    };
    out + tiled
}

fn shared(ctx: &Ctx, already: usize, bytes: usize) -> Result<Buf, Error> {
    check_budget(ctx, already, bytes)?;
    ctx.device
        .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
        .ok_or_else(|| device(format!("could not allocate a {bytes} byte Metal buffer")))
}

fn par_map<T: Copy + Sync, U: Send>(dst: &mut [U], src: &[T], f: impl Fn(T) -> U + Sync) {
    dst.par_chunks_mut(PAR_CHUNK)
        .zip(src.par_chunks(PAR_CHUNK))
        .for_each(|(d, s)| {
            for (a, &b) in d.iter_mut().zip(s) {
                *a = f(b);
            }
        });
}

/// Puts `src` on the device as f32, shifted by `origin` in f64 so that the subtraction does
/// not lose precision. `zero_copy` wraps page-aligned f32 memory instead of copying it, which
/// is only valid if the allocation extends to the next page boundary (see `aligned_empty`).
pub fn upload(
    ctx: &Ctx,
    src: &Src,
    origin: f64,
    zero_copy: bool,
    already: usize,
) -> Result<(SendBuf, Upload), Error> {
    let n = src.len();
    if let (Src::F32(s), true, 0.0) = (src, zero_copy, origin) {
        let page = page_size();
        let ptr = s.as_ptr() as usize;
        if ptr.is_multiple_of(page) && n > 0 {
            let len = (n * 4).div_ceil(page) * page;
            // SAFETY: the pointer is page aligned and the caller guarantees the allocation covers
            // `len` bytes. No deallocator: Python owns the memory and outlives the buffer.
            let buf = unsafe {
                ctx.device
                    .newBufferWithBytesNoCopy_length_options_deallocator(
                        NonNull::new_unchecked(s.as_ptr() as *mut c_void),
                        len,
                        MTLResourceOptions::StorageModeShared,
                        None,
                    )
            };
            if let Some(buf) = buf {
                return Ok((SendBuf(buf), Upload::ZeroCopy));
            }
        }
    }
    let buf = shared(ctx, already, n * 4)?;
    // SAFETY: the buffer holds at least n f32 and is not yet visible to the GPU.
    let dst = unsafe { std::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut f32, n) };
    let kind = match src {
        Src::F32(s) if origin == 0.0 => {
            par_map(dst, s, |v| v);
            Upload::Copied
        }
        Src::F32(s) => {
            par_map(dst, s, |v| (v as f64 - origin) as f32);
            Upload::Converted
        }
        Src::F64(s) if origin == 0.0 => {
            par_map(dst, s, |v| v as f32);
            Upload::Converted
        }
        Src::F64(s) => {
            par_map(dst, s, |v| (v - origin) as f32);
            Upload::Converted
        }
    };
    Ok((SendBuf(buf), kind))
}

fn nanmin_f64(s: &[f64]) -> f64 {
    let m = s
        .par_chunks(PAR_CHUNK)
        .map(|c| {
            c.iter()
                .copied()
                .filter(|v| !v.is_nan())
                .fold(f64::INFINITY, f64::min)
        })
        .reduce(|| f64::INFINITY, f64::min);
    if m.is_finite() {
        m
    } else {
        f64::NAN
    }
}

fn nanmin_f32(s: &[f32]) -> f64 {
    let m = s
        .par_chunks(PAR_CHUNK)
        .map(|c| {
            c.iter()
                .copied()
                .filter(|v| !v.is_nan())
                .fold(f32::INFINITY, f32::min)
        })
        .reduce(|| f32::INFINITY, f32::min);
    if m.is_finite() {
        m as f64
    } else {
        f64::NAN
    }
}

fn size(w: usize) -> MTLSize {
    MTLSize {
        width: w,
        height: 1,
        depth: 1,
    }
}

type Enc<'a> = &'a ProtocolObject<dyn MTLComputeCommandEncoder>;

fn set_params(enc: Enc, p: &Params, index: usize) {
    // SAFETY: Params is plain data and setBytes copies it.
    unsafe {
        enc.setBytes_length_atIndex(
            NonNull::from(p).cast(),
            std::mem::size_of::<Params>(),
            index,
        )
    }
}

fn set_buf(enc: Enc, buf: &Buf, index: usize) {
    // SAFETY: the buffer outlives the command buffer, which is awaited before return.
    unsafe { enc.setBuffer_offset_atIndex(Some(buf), 0, index) }
}

fn ceil_log2(v: usize) -> u32 {
    v.next_power_of_two().trailing_zeros()
}

/// Cheap enough to be the default everywhere; see the README for why not something fancier.
fn pick_kind(kind: Kind, red: Reduction, cells: usize, ctx: &Ctx) -> Kind {
    let fits = cells * 4 <= ctx.max_tg_mem;
    match (kind, red) {
        (Kind::Auto, _) => Kind::Global,
        // The private and tiled kernels only exist for count.
        (_, r) if r != Reduction::Count => Kind::Global,
        (Kind::Tg, _) => {
            if fits {
                Kind::Private
            } else {
                Kind::Tiled
            }
        }
        (Kind::Private, _) if !fits => Kind::Tiled,
        (k, _) => k,
    }
}

/// One aggregation of resident [`Points`].
#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub red: Reduction,
    pub strategy: Strategy,
    pub canvas: Canvas,
}

fn params(pts: &Points, req: &Request, with_values: bool) -> Result<Params, Error> {
    // The range is shifted to the points' origin in f64 before rounding to f32.
    let axis = |a: &Axis, origin: f64| {
        let lo = a.lo() - origin;
        let hi = a.hi() - origin;
        (
            lo as f32,
            hi as f32,
            a.scale() as f32,
            (-lo * a.scale()) as f32,
        )
    };
    let c = &req.canvas;
    if pts.n > u32::MAX as usize || c.cells() >= 1 << 30 {
        return Err(Error::Unsupported("too many points or canvas cells".into()));
    }
    let (lo_x, hi_x, sx, tx) = axis(c.x(), pts.origin.0);
    let (lo_y, hi_y, sy, ty) = axis(c.y(), pts.origin.1);
    Ok(Params {
        lo_x,
        hi_x,
        sx,
        tx,
        lo_y,
        hi_y,
        sy,
        ty,
        width: c.width() as u32,
        height: c.height() as u32,
        n: pts.n as u32,
        mode: pts.mode,
        has_values: with_values as u32,
        ..Default::default()
    })
}

fn groups_for(n: usize, per_group: usize, cap: usize, forced: Option<usize>) -> usize {
    forced.unwrap_or_else(|| n.div_ceil(per_group).clamp(1, cap))
}

/// Points handled by one command buffer. Kernel time is ~1 ms per 1e7 points for count and
/// ~10 ms per 1e8 in the worst measured case, so even the 4e7 default keeps a submission far
/// below the ~1 s mark at which macOS may reset the GPU.
pub const MAX_CHUNK: usize = 1 << 25;

/// Overrides `MAX_CHUNK`, so tests can exercise multi-submission runs on small inputs.
static CHUNK: AtomicUsize = AtomicUsize::new(MAX_CHUNK);

pub fn set_chunk(points: usize) {
    CHUNK.store(points.clamp(1, MAX_CHUNK), Ordering::Relaxed);
}

pub fn chunk_size() -> usize {
    CHUNK.load(Ordering::Relaxed)
}

/// Time limit for a single submission; commit fails loudly instead of waiting forever.
fn finish_cmd(cmd: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<f64, Error> {
    cmd.commit();
    cmd.waitUntilCompleted();
    match cmd.status() {
        MTLCommandBufferStatus::Completed => {}
        status => {
            let detail = cmd
                .error()
                .map_or_else(String::new, |e| e.localizedDescription().to_string());
            return Err(device(format!(
                "Metal command buffer ended with status {status:?}: {detail}"
            )));
        }
    }
    if let Some(err) = cmd.error() {
        return Err(device(format!(
            "Metal command failed: {}",
            err.localizedDescription()
        )));
    }
    Ok(cmd.GPUEndTime() - cmd.GPUStartTime())
}

struct Tiling {
    counts: Buf,
    offsets: Buf,
    cursors: Buf,
    bucket: Buf,
}

/// Aggregates resident points into a row-major `(height, width)` grid.
///
/// `Count` returns [`Output::U32`], the other reductions [`Output::F64`] with NaN for empty
/// cells. Sums and means accumulate in `f32` on the device; means divide in `f64`.
pub fn aggregate(ctx: &Ctx, pts: &Points, req: &Request) -> Result<(Output, Timings), Error> {
    let t_total = Instant::now();
    let (w, h) = (req.canvas.width(), req.canvas.height());
    let cells = w * h;
    let red = req.red;
    let with_values = match (&pts.v, red) {
        (None, Reduction::Count) => false,
        (None, red) => return Err(datashader_core::Error::MissingValues(red).into()),
        (Some(_), _) => true,
    };
    let mut p = params(pts, req, with_values)?;
    let mut timings = Timings::default();

    let (cell_bytes, fill) = match red {
        Reduction::Count | Reduction::Max => (4, 0u8),
        Reduction::Min => (4, 0xFF),
        Reduction::Sum | Reduction::Mean => (8, 0),
    };
    if pts.n == 0 {
        return Ok((empty_output(red, cells), timings));
    }

    let kind = pick_kind(req.strategy.kind, red, cells, ctx);
    let chunk = pts.n.min(chunk_size());

    // Tile geometry is fixed by the canvas; the scratch buffers are sized for one chunk.
    let mut ntiles = 0;
    if kind == Kind::Tiled {
        let a = ceil_log2(w).min(7);
        let b = ceil_log2(h).min(TILE_CELLS_LOG2 - a);
        p.tw_shift = a;
        p.th_shift = b;
        p.tiles_x = w.div_ceil(1 << a) as u32;
        ntiles = p.tiles_x as usize * h.div_ceil(1 << b);
        if ntiles > MAX_TILES {
            return Err(Error::Unsupported(format!(
                "canvas needs {ntiles} tiles, the tiled strategy supports {MAX_TILES}"
            )));
        }
        p.ntiles = ntiles as u32;
        p.bucket_len = chunk as u32;
    }
    let need = scratch_bytes(red, kind, cells, chunk, ntiles);
    check_budget(ctx, 0, need)?;
    let out = shared(ctx, 0, cells * cell_bytes)?;
    let tiling = if kind == Kind::Tiled {
        let used = cells * cell_bytes;
        Some(Tiling {
            counts: shared(ctx, used, ntiles * 4)?,
            offsets: shared(ctx, used, (ntiles + 1) * 4)?,
            cursors: shared(ctx, used, ntiles * 4)?,
            bucket: shared(ctx, used, chunk * 2)?,
        })
    } else {
        None
    };

    let t_gpu = Instant::now();
    {
        let cmd = ctx
            .queue
            .commandBuffer()
            .ok_or_else(|| device("could not create a command buffer"))?;
        let blit = cmd
            .blitCommandEncoder()
            .ok_or_else(|| device("could not create a blit encoder"))?;
        blit.fillBuffer_range_value(&out, NSRange::new(0, cells * cell_bytes), fill);
        blit.endEncoding();
        timings.gpu += finish_cmd(&cmd)?;
    }
    for start in (0..pts.n).step_by(chunk) {
        p.base = start as u32;
        p.n = (pts.n - start).min(chunk) as u32;
        let cmd = ctx
            .queue
            .commandBuffer()
            .ok_or_else(|| device("could not create a command buffer"))?;
        encode_chunk(ctx, &cmd, pts, req, kind, &p, &out, tiling.as_ref())?;
        timings.gpu += finish_cmd(&cmd)?;
    }
    timings.gpu_wall = t_gpu.elapsed().as_secs_f64();

    let t_read = Instant::now();
    let output = decode(red, &out, cells);
    timings.readback = t_read.elapsed().as_secs_f64();
    timings.total = t_total.elapsed().as_secs_f64();
    Ok((output, timings))
}

#[allow(clippy::too_many_arguments)]
fn encode_chunk(
    ctx: &Ctx,
    cmd: &ProtocolObject<dyn MTLCommandBuffer>,
    pts: &Points,
    req: &Request,
    kind: Kind,
    p: &Params,
    out: &Buf,
    tiling: Option<&Tiling>,
) -> Result<(), Error> {
    let red = req.red;
    let n = p.n as usize;
    let cells = req.canvas.cells();
    if let Some(t) = tiling {
        let blit = cmd
            .blitCommandEncoder()
            .ok_or_else(|| device("could not create a blit encoder"))?;
        blit.fillBuffer_range_value(&t.counts, NSRange::new(0, p.ntiles as usize * 4), 0);
        blit.endEncoding();
    }
    let enc = cmd
        .computeCommandEncoder()
        .ok_or_else(|| device("could not create a compute encoder"))?;
    let pipes = &ctx.pipes;
    let inputs = |enc: Enc| {
        set_buf(enc, &pts.x.0, 0);
        set_buf(enc, &pts.y.0, 1);
        // Count without values never reads this, but the slot must hold a valid buffer.
        set_buf(enc, &pts.v.as_ref().map_or(&pts.x, |v| v).0, 2);
    };
    let forced = req.strategy.groups;
    match kind {
        Kind::Global | Kind::Auto | Kind::Tg => {
            let pso = match red {
                Reduction::Count => &pipes.count_global,
                Reduction::Sum | Reduction::Mean => &pipes.sum_global,
                Reduction::Min => &pipes.min_global,
                Reduction::Max => &pipes.max_global,
            };
            enc.setComputePipelineState(pso);
            inputs(&enc);
            set_buf(&enc, out, 3);
            set_params(&enc, p, 4);
            let g = groups_for(n, TPG * 16, 4096, forced);
            enc.dispatchThreadgroups_threadsPerThreadgroup(size(g), size(TPG));
        }
        Kind::Private => {
            enc.setComputePipelineState(&pipes.count_private);
            inputs(&enc);
            set_buf(&enc, out, 3);
            set_params(&enc, p, 4);
            // SAFETY: the length is a multiple of 16 and the canvas fits (checked by pick_kind).
            unsafe { enc.setThreadgroupMemoryLength_atIndex((cells * 4).div_ceil(16) * 16, 0) };
            let g = groups_for(n, TPG * 64, 1024, forced);
            enc.dispatchThreadgroups_threadsPerThreadgroup(size(g), size(TPG));
        }
        Kind::Tiled => {
            let t = tiling.ok_or_else(|| device("missing tiling buffers"))?;
            let ntiles = p.ntiles as usize;
            let g = groups_for(n, TPG * 16, 1024, forced);

            enc.setComputePipelineState(&pipes.tile_count);
            inputs(&enc);
            set_buf(&enc, &t.counts, 3);
            set_params(&enc, p, 4);
            // SAFETY: lengths are multiples of 16 (ntiles <= 2048 -> <= 8 KB each).
            unsafe { enc.setThreadgroupMemoryLength_atIndex((ntiles * 4).div_ceil(16) * 16, 0) };
            enc.dispatchThreadgroups_threadsPerThreadgroup(size(g), size(TPG));

            enc.setComputePipelineState(&pipes.tile_scan);
            set_buf(&enc, &t.counts, 0);
            set_buf(&enc, &t.offsets, 1);
            set_buf(&enc, &t.cursors, 2);
            set_params(&enc, p, 3);
            // SAFETY: as above.
            unsafe { enc.setThreadgroupMemoryLength_atIndex(TPG * 4, 0) };
            enc.dispatchThreadgroups_threadsPerThreadgroup(size(1), size(TPG));

            enc.setComputePipelineState(&pipes.tile_scatter);
            inputs(&enc);
            set_buf(&enc, &t.cursors, 3);
            set_buf(&enc, &t.bucket, 4);
            set_params(&enc, p, 5);
            let tg = (ntiles * 4).div_ceil(16) * 16;
            // SAFETY: as above; two 8 KB regions stay under the 32 KB limit.
            unsafe {
                enc.setThreadgroupMemoryLength_atIndex(tg, 0);
                enc.setThreadgroupMemoryLength_atIndex(tg, 1);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(size(g), size(TPG));

            enc.setComputePipelineState(&pipes.tile_hist);
            set_buf(&enc, &t.bucket, 0);
            set_buf(&enc, &t.offsets, 1);
            set_buf(&enc, out, 2);
            set_params(&enc, p, 3);
            // SAFETY: at most 8192 cells * 4 bytes = 32 KB.
            unsafe {
                enc.setThreadgroupMemoryLength_atIndex(4usize << (p.tw_shift + p.th_shift), 0)
            };
            // Slices keep one crowded tile from serializing on a single group.
            let slices = req
                .strategy
                .slices
                .unwrap_or_else(|| (n / ntiles / (1 << 17)).clamp(1, 64));
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: ntiles,
                    height: slices,
                    depth: 1,
                },
                size(TPG),
            );
        }
    }
    enc.endEncoding();
    Ok(())
}

/// Per-point cell index of every point (`u32::MAX` if dropped), for measuring mismatches.
pub fn pixels(ctx: &Ctx, pts: &Points, req: &Request) -> Result<Vec<u32>, Error> {
    let mut p = params(pts, req, false)?;
    if pts.n == 0 {
        return Ok(Vec::new());
    }
    let out = shared(ctx, 0, pts.n * 4)?;
    let chunk = pts.n.min(chunk_size());
    for start in (0..pts.n).step_by(chunk) {
        p.base = start as u32;
        p.n = (pts.n - start).min(chunk) as u32;
        let cmd = ctx
            .queue
            .commandBuffer()
            .ok_or_else(|| device("could not create a command buffer"))?;
        let enc = cmd
            .computeCommandEncoder()
            .ok_or_else(|| device("could not create a compute encoder"))?;
        enc.setComputePipelineState(&ctx.pipes.pixels);
        set_buf(&enc, &pts.x.0, 0);
        set_buf(&enc, &pts.y.0, 1);
        // The kernel writes out[tid] for tid < n, so offset the output to this chunk.
        // SAFETY: the offset stays inside the buffer, which outlives the awaited command buffer.
        unsafe { enc.setBuffer_offset_atIndex(Some(&out), start * 4, 3) };
        set_params(&enc, &p, 4);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            size((p.n as usize).div_ceil(TPG)),
            size(TPG),
        );
        enc.endEncoding();
        finish_cmd(&cmd)?;
    }
    // SAFETY: the buffer holds n u32 written by the finished command buffers.
    let s = unsafe { std::slice::from_raw_parts(out.contents().as_ptr() as *const u32, pts.n) };
    Ok(s.to_vec())
}

fn empty_output(red: Reduction, cells: usize) -> Output {
    match red {
        Reduction::Count => Output::U32(vec![0; cells]),
        _ => Output::F64(vec![f64::NAN; cells]),
    }
}

/// Inverse of `float_key` in the shader; the init values (0xFFFFFFFF, 0) map to NaN.
fn key_to_f64(key: u32, empty: u32) -> f64 {
    if key == empty {
        return f64::NAN;
    }
    let bits = if key & 0x8000_0000 != 0 {
        key & 0x7FFF_FFFF
    } else {
        !key
    };
    f32::from_bits(bits) as f64
}

fn decode(red: Reduction, out: &Buf, cells: usize) -> Output {
    // SAFETY: the buffer holds `cells` entries of the layout of `red`, finished by the GPU.
    let base = out.contents().as_ptr();
    match red {
        Reduction::Count => {
            let src = unsafe { std::slice::from_raw_parts(base as *const u32, cells) };
            let mut v = vec![0u32; cells];
            par_map(&mut v, src, |c| c);
            Output::U32(v)
        }
        Reduction::Min | Reduction::Max => {
            let src = unsafe { std::slice::from_raw_parts(base as *const u32, cells) };
            let empty = if red == Reduction::Min { u32::MAX } else { 0 };
            let mut v = vec![0f64; cells];
            par_map(&mut v, src, |k| key_to_f64(k, empty));
            Output::F64(v)
        }
        Reduction::Sum | Reduction::Mean => {
            let src = unsafe { std::slice::from_raw_parts(base as *const [u32; 2], cells) };
            let mean = red == Reduction::Mean;
            let mut v = vec![0f64; cells];
            // Dividing in f64 keeps the mean's rounding to the f32 sum alone.
            par_map(&mut v, src, |[s, c]| {
                if c == 0 {
                    f64::NAN
                } else if mean {
                    f32::from_bits(s) as f64 / c as f64
                } else {
                    f32::from_bits(s) as f64
                }
            });
            Output::F64(v)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strategies_parse() {
        let s = Strategy::parse("tiled:groups=512,slices=4").unwrap();
        assert_eq!(
            (s.kind, s.groups, s.slices),
            (Kind::Tiled, Some(512), Some(4))
        );
        for bad in ["fast", "global:groups", "global:groups=0", "tiled:foo=1"] {
            assert!(
                matches!(Strategy::parse(bad), Err(Error::Invalid(_))),
                "{bad}"
            );
        }
        assert!("offset".parse::<Mapping>().is_ok());
        assert!("f16".parse::<Mapping>().is_err());
    }

    #[test]
    fn float_keys_decode() {
        // Same as float_key in kernels.metal.
        let key = |v: f32| {
            let b = v.to_bits();
            if b & 0x8000_0000 != 0 {
                !b
            } else {
                b | 0x8000_0000
            }
        };
        for v in [-3.5f32, -0.0, 0.0, 1e-30, 7.25, f32::MAX] {
            assert_eq!(key_to_f64(key(v), u32::MAX), v as f64);
        }
        assert!(key_to_f64(u32::MAX, u32::MAX).is_nan());
        assert!(key_to_f64(0, 0).is_nan());
    }

    #[test]
    fn nanmin_skips_nan() {
        let v = [f64::NAN, 3.0, -1.0, f64::NAN];
        assert_eq!(Src::F64(&v).nanmin(), -1.0);
        assert!(Src::F32(&[f32::NAN]).nanmin().is_nan());
        assert_eq!(data_origin(&Src::F64(&[]), &Src::F64(&v)), (0.0, -1.0));
    }
}
