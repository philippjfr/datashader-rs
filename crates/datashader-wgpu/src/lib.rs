//! Datashader's 2D point aggregation on any GPU through [wgpu]: Vulkan, Metal and DX12 natively,
//! WebGPU in the browser, with one set of WGSL kernels.
//!
//! The kernels are the WGSL of [`datashader_wgsl`], the same source datashader-js runs on
//! WebGPU in the browser.
//!
//! Points are shifted to an `f64` origin (their minimum), converted to `f32` and uploaded once
//! as [`Points`], together with the `f32` residual of each offset when it is not exact. Each
//! [`aggregate`] or [`count_cat`] call then bins them with compute kernels and reads the grid
//! back. The pixel mapping follows [`datashader_core::Axis`] but runs in `f32` relative to the
//! view, so a point within `f32` rounding of a bin edge may land one bin away from core. Views
//! whose bins are narrower than the `f32` spacing of their offset from the origin (a 1-unit
//! window at 5e5 from the data minimum, say) read the residuals, so deep zooms far from the
//! data minimum keep their resolution.
//!
//! ```no_run
//! # fn main() -> Result<(), datashader_wgpu::Error> {
//! use datashader_wgpu::{Canvas, Context, Points, Reduction};
//!
//! let ctx = Context::new()?;
//! let (x, y, v) = ([0.25_f64, 0.75], [0.5_f64, 0.5], [1.0_f64, 3.0]);
//! let points = Points::new(&ctx, &x, &y, Some(&v))?;
//! let canvas = Canvas::new((0.0, 1.0), (0.0, 1.0), 2, 1)?;
//! let (grid, _report) = datashader_wgpu::aggregate(&ctx, &points, Reduction::Count, &canvas)?;
//! assert_eq!(grid.data.as_u32(), Some(&[1, 1][..]));
//! # Ok(())
//! # }
//! ```
//!
//! # Sums without float atomics
//!
//! WGSL has 32-bit integer atomics only. Sums and means quantize each value to a 64-bit
//! integer with a power-of-two scale chosen from the largest `|value|` at upload
//! (`max|value| * 2^k < 2^62`) and accumulate a 96-bit fixed-point sum from three `u32`
//! atomics with carries. The result is exact for the quantized values and independent of
//! order, and values down to `max|value| * 2^-38` keep full `f32` precision, so one outlier
//! does not coarsen every other cell. Infinite values are flagged per cell and give `inf`,
//! `-inf`, or NaN when both signs meet, as on the CPU.
//!
//! # Safety limits
//!
//! Every request whose buffers would exceed [`Context::memory_limit`] (2 GiB by default) or
//! the device's buffer limits fails with [`Error::Memory`] before anything is allocated.
//! Kernels run one thread per point with bounds-checked indices; points are dispatched in
//! chunks so each dispatch stays far below the GPU watchdog.

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub use datashader_core::mixing::SummaryKind;
pub use datashader_core::{Canvas, CategoricalGrid, Float, Grid, Mixing, Output, Reduction};
pub use label::Labeler;
#[cfg(not(target_arch = "wasm32"))]
pub use mask::{aggregate_filtered, count_cat_filtered, count_split, mixing_filtered};
pub use mask::{count_cat_filtered_async, count_split_async, mixing_filtered_async, Filter, Mask};
pub use select::{where_params, Selector, Shape, WhereColumn, WhereTest};
pub use window::{Combine, Windower};

mod label;
mod mask;
mod select;
mod window;
use wgpu::util::DeviceExt;

use datashader_core::quant::{Quantized, TileSet};
use datashader_wgsl::{
    FLAG_HAS_VALUES, FLAG_PRECISE, FLAG_QUANT, FLAG_ROWS, SUM_STRIDE, WORKGROUP,
};

/// Points per dispatch.
const CHUNK_POINTS: u32 = 1 << 22;
/// Dynamic uniform offsets must be aligned to this on every backend.
const PARAMS_STRIDE: u64 = 256;
/// Most categories a count_cat aggregate may have, as in datashader.js.
pub const MAX_CATEGORIES: usize = 256;
pub const DEFAULT_MEMORY_LIMIT: usize = 2 << 30;

/// Why a GPU aggregation could not run.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// Invalid inputs, as reported by datashader-core.
    Core(datashader_core::Error),
    /// No adapter, no device, or a wgpu validation error.
    Device(String),
    /// The device was lost (driver reset, GPU removed); create a new [`Context`].
    DeviceLost(String),
    /// The request would exceed [`Context::memory_limit`] or what the device can hold.
    /// Nothing was allocated.
    Memory(String),
    /// The request is outside what the kernels support.
    Unsupported(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(e) => e.fmt(f),
            Self::Device(m) => write!(f, "GPU device error: {m}"),
            Self::DeviceLost(m) => write!(f, "GPU device lost: {m}"),
            Self::Memory(m) => f.write_str(m),
            Self::Unsupported(m) => f.write_str(m),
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

/// What one aggregation did. Times are wall clock in milliseconds and 0 on wasm32.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Report {
    /// Clear, dispatch and wait for the kernels.
    pub aggregate_ms: f64,
    /// Copy to a mappable buffer, map, and decode into the output.
    pub readback_ms: f64,
    /// GPU time of the compute pass from timestamp queries, when the adapter supports them.
    pub kernel_ms: Option<f64>,
}

/// `MP` of mixing.wgsl in datashader-wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct MixParams {
    n: u32,
    ncat: u32,
    mode: u32,
    nan_bits: u32,
}

/// A second pass that reduces the count_cat counters into `words` `u32` words per cell
/// (mixing.wgsl) before readback: 1 `f32` bit pattern for mixing, or `kind.planes()` planes for
/// a summary (3 for predominance, 2 for entropy).
#[derive(Clone, Copy, Debug)]
struct MixPass {
    /// `MIX_*` of datashader-wgsl.
    mode: u32,
    ncat: u32,
    cells: usize,
    /// Output `u32` words per cell: 1 for mixing, `kind.planes()` for a summary.
    words: usize,
}

impl MixPass {
    fn measure(measure: Mixing, ncat: u32, cells: usize) -> Self {
        let mode = match measure {
            Mixing::Entropy => datashader_wgsl::MIX_ENTROPY,
            Mixing::Purity => datashader_wgsl::MIX_PURITY,
        };
        Self {
            mode,
            ncat,
            cells,
            words: 1,
        }
    }

    fn out_bytes(&self) -> usize {
        self.cells.max(1) * self.words * 4
    }
}

/// Timestamp queries around the compute pass.
struct Timer {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    period_ns: f64,
}

/// `Params` of aggregate.wgsl in datashader-wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n: u32,
    offset: u32,
    width: u32,
    height: u32,
    xlo: f32,
    xhi: f32,
    xscale: f32,
    ncat: u32,
    ylo: f32,
    yhi: f32,
    yscale: f32,
    vexp: i32,
    xlo_lo: f32,
    xhi_lo: f32,
    ylo_lo: f32,
    yhi_lo: f32,
    flags: u32,
    /// Quantized points: word of the tile bitmask in `aux`, and the f32 bits of each step.
    tiles: u32,
    qstep_x: u32,
    qstep_y: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kernel {
    Count,
    CountCat,
    MinKey,
    MaxKey,
    SumFixed,
}

impl Kernel {
    const ALL: [Self; 5] = [
        Self::Count,
        Self::CountCat,
        Self::MinKey,
        Self::MaxKey,
        Self::SumFixed,
    ];

    fn entry(self) -> &'static str {
        match self {
            Self::Count => "count",
            Self::CountCat => "count_cat",
            Self::MinKey => "min_key",
            Self::MaxKey => "max_key",
            Self::SumFixed => "sum_fixed",
        }
    }
}

/// A buffer counted against the context's memory budget while it lives.
struct Tracked {
    buf: wgpu::Buffer,
    bytes: usize,
    allocated: Arc<AtomicUsize>,
}

impl Drop for Tracked {
    fn drop(&mut self) {
        self.allocated.fetch_sub(self.bytes, Ordering::Relaxed);
        self.buf.destroy();
    }
}

/// Output and staging buffers, kept between calls and grown when a request needs more.
struct Scratch {
    out: Tracked,
    staging: Tracked,
}

/// A wgpu device with the compiled kernels.
pub struct Context {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    limits: wgpu::Limits,
    layout: wgpu::BindGroupLayout,
    pipelines: Vec<wgpu::ComputePipeline>,
    mix_layout: wgpu::BindGroupLayout,
    mix_pipeline: wgpu::ComputePipeline,
    /// Bound in place of the residuals of points that have none (binding 6). Its own buffer:
    /// the values placeholder is 4 bytes, under the 8 a `vec2<f32>` array needs.
    no_residuals: wgpu::Buffer,
    allocated: Arc<AtomicUsize>,
    memory_limit: AtomicUsize,
    lost: Arc<Mutex<Option<String>>>,
    error: Arc<Mutex<Option<String>>>,
    scratch: Mutex<Option<Scratch>>,
    timer: Mutex<Option<Timer>>,
}

impl fmt::Debug for Context {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Context")
            .field("adapter", &self.info.name)
            .field("backend", &self.info.backend)
            .finish_non_exhaustive()
    }
}

impl Context {
    /// Opens the default high-performance adapter. Blocks until the device is ready.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Result<Self, Error> {
        pollster::block_on(Self::new_async())
    }

    /// Opens the default high-performance adapter (the GL backend is not used).
    pub async fn new_async() -> Result<Self, Error> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::PRIMARY;
        let instance = wgpu::Instance::new(desc);
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| Error::Device(format!("no GPU adapter: {e}")))?;
        Self::from_adapter(adapter).await
    }

    /// Opens a device on `adapter` with its full limits, so large point buffers can be bound.
    pub async fn from_adapter(adapter: wgpu::Adapter) -> Result<Self, Error> {
        let info = adapter.get_info();
        let limits = adapter.limits();
        let features = adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("datashader-wgpu"),
                required_limits: limits.clone(),
                required_features: features,
                ..Default::default()
            })
            .await
            .map_err(|e| Error::Device(format!("request_device failed: {e}")))?;

        let lost = Arc::new(Mutex::new(None));
        let lost2 = lost.clone();
        device.set_device_lost_callback(move |reason, msg| {
            *lost2.lock().unwrap() = Some(format!("{reason:?}: {msg}"));
        });
        let error = Arc::new(Mutex::new(None::<String>));
        let error2 = error.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            let mut slot = error2.lock().unwrap();
            if slot.is_none() {
                *slot = Some(e.to_string());
            }
        }));

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("datashader-wgpu kernels"),
            source: wgpu::ShaderSource::Wgsl(datashader_wgsl::AGGREGATE.into()),
        });
        let layout = compute_layout::<Params>(
            &device,
            "datashader-wgpu",
            true,
            &[true, true, true, true, false, true, true, true],
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("datashader-wgpu"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipelines = Kernel::ALL
            .iter()
            .map(|k| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(k.entry()),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(k.entry()),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();

        let mix_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("datashader-wgpu mixing"),
            source: wgpu::ShaderSource::Wgsl(datashader_wgsl::MIXING.into()),
        });
        let mix_layout =
            compute_layout::<MixParams>(&device, "datashader-wgpu mixing", false, &[true, false]);
        let mix_pipeline = compute_pipeline(
            &device,
            "datashader-wgpu mixing",
            &mix_layout,
            &mix_module,
            "mix",
        );

        let no_residuals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("datashader-wgpu no residuals"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let ctx = Self {
            device,
            queue,
            info,
            limits,
            layout,
            pipelines,
            mix_layout,
            mix_pipeline,
            no_residuals,
            allocated: Arc::new(AtomicUsize::new(0)),
            memory_limit: AtomicUsize::new(DEFAULT_MEMORY_LIMIT),
            lost,
            error,
            scratch: Mutex::new(None),
            timer: Mutex::new(None),
        };
        let timer = features.contains(wgpu::Features::TIMESTAMP_QUERY).then(|| {
            let buffer = |usage| {
                ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("datashader-wgpu timestamps"),
                    size: 16,
                    usage,
                    mapped_at_creation: false,
                })
            };
            Timer {
                set: ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("datashader-wgpu timestamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2,
                }),
                resolve: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
                read: buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
                period_ns: ctx.queue.get_timestamp_period() as f64,
            }
        });
        *ctx.timer.lock().unwrap() = timer;
        ctx.check()?;
        Ok(ctx)
    }

    /// Adapter name, backend and driver.
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.info
    }

    /// Bytes this context may hold in GPU buffers at once (points, output and staging).
    pub fn memory_limit(&self) -> usize {
        self.memory_limit.load(Ordering::Relaxed)
    }

    pub fn set_memory_limit(&self, bytes: usize) {
        self.memory_limit.store(bytes, Ordering::Relaxed);
    }

    /// Bytes currently held in buffers created by this context.
    pub fn allocated(&self) -> usize {
        self.allocated.load(Ordering::Relaxed)
    }

    /// Waits until all submitted GPU work, including pending uploads, has finished.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn finish(&self) -> Result<(), Error> {
        self.queue.submit([]);
        pollster::block_on(self.wait())
    }

    /// Drops the cached output and staging buffers.
    pub fn release_scratch(&self) {
        *self.scratch.lock().unwrap() = None;
    }

    fn check(&self) -> Result<(), Error> {
        if let Some(m) = self.lost.lock().unwrap().clone() {
            return Err(Error::DeviceLost(m));
        }
        if let Some(m) = self.error.lock().unwrap().take() {
            return Err(Error::Device(m));
        }
        Ok(())
    }

    /// Refuses `sizes` (one new buffer each) when any exceeds the device's limits or all of
    /// them together, on top of what is allocated, exceed the memory limit.
    fn check_budget(&self, sizes: &[(usize, bool)]) -> Result<(), Error> {
        self.check_budget_after_free(0, sizes)
    }

    fn check_budget_after_free(&self, freed: usize, sizes: &[(usize, bool)]) -> Result<(), Error> {
        let max_buffer = self.limits.max_buffer_size as usize;
        let max_binding = self.limits.max_storage_buffer_binding_size as usize;
        let mut total = self.allocated().saturating_sub(freed);
        for &(bytes, bound) in sizes {
            if bytes > max_buffer {
                return Err(Error::Memory(format!(
                    "a {bytes} byte buffer exceeds the device max_buffer_size of {max_buffer}"
                )));
            }
            if bound && bytes > max_binding {
                return Err(Error::Memory(format!(
                    "a {bytes} byte storage buffer exceeds the device \
                     max_storage_buffer_binding_size of {max_binding}"
                )));
            }
            total = total.saturating_add(bytes);
        }
        let limit = self.memory_limit();
        if total > limit {
            return Err(Error::Memory(format!(
                "GPU buffers of {total} bytes exceed the memory limit of {limit} bytes \
                 (see Context::set_memory_limit)"
            )));
        }
        Ok(())
    }

    fn tracked(&self, buf: wgpu::Buffer, bytes: usize) -> Tracked {
        self.allocated.fetch_add(bytes, Ordering::Relaxed);
        Tracked {
            buf,
            bytes,
            allocated: self.allocated.clone(),
        }
    }

    /// A storage buffer with `f` of each element of `src` (or just `empty` when `src` is
    /// empty, since bindings cannot be empty), written straight into the mapping.
    fn storage_from<S: Sync>(
        &self,
        label: &str,
        src: &[S],
        empty: u32,
        f: impl Fn(&S) -> u32 + Sync,
    ) -> Result<Tracked, Error> {
        self.storage_with(label, src, empty, wgpu::BufferUsages::empty(), f)
    }

    /// [`storage_from`](Self::storage_from) with `usage` added to `STORAGE`.
    fn storage_with<S: Sync>(
        &self,
        label: &str,
        src: &[S],
        empty: u32,
        usage: wgpu::BufferUsages,
        f: impl Fn(&S) -> u32 + Sync,
    ) -> Result<Tracked, Error> {
        let bytes = src.len().max(1) * 4;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes as u64,
            usage: wgpu::BufferUsages::STORAGE | usage,
            mapped_at_creation: true,
        });
        let buf = self.tracked(buf, bytes);
        {
            let mut view = buf
                .buf
                .slice(..)
                .get_mapped_range_mut()
                .map_err(|e| Error::Device(format!("get_mapped_range_mut failed: {e}")))?;
            let dst = view.slice(..);
            if src.is_empty() {
                let mut dst = dst;
                dst.copy_from_slice(&empty.to_ne_bytes());
            } else {
                par_write(dst, src, f);
            }
        }
        buf.buf.unmap();
        Ok(buf)
    }

    pub(crate) fn staging(&self, label: &str, bytes: usize) -> Tracked {
        self.tracked(
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            bytes,
        )
    }

    /// Output and staging buffers of at least `bytes`, taken out of the cache for the call so
    /// no lock is held across an await. A concurrent call that finds the cache empty or too
    /// small allocates its own.
    fn take_scratch(&self, bytes: usize) -> Result<Scratch, Error> {
        let cached = self.scratch.lock().unwrap().take();
        if let Some(s) = cached.filter(|s| s.out.bytes >= bytes) {
            return Ok(s);
        }
        self.check_budget(&[(bytes, true), (bytes, false)])?;
        let out = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("datashader-wgpu out"),
            size: bytes as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Scratch {
            out: self.tracked(out, bytes),
            staging: self.staging("datashader-wgpu staging", bytes),
        })
    }

    /// Returns scratch buffers to the cache, keeping the larger set.
    fn put_scratch(&self, s: Scratch) {
        let mut slot = self.scratch.lock().unwrap();
        if slot.as_ref().is_none_or(|c| c.out.bytes < s.out.bytes) {
            *slot = Some(s);
        }
    }

    async fn wait(&self) -> Result<(), Error> {
        #[cfg(not(target_arch = "wasm32"))]
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| Error::Device(format!("poll failed: {e}")))?;
        #[cfg(target_arch = "wasm32")]
        {
            let (tx, rx) = futures_channel::oneshot::channel();
            self.queue.on_submitted_work_done(move || {
                let _ = tx.send(());
            });
            let _ = rx.await;
        }
        self.check()
    }

    /// Copies `bytes` of `src` into `staging` and decodes the `u32` words straight from the
    /// mapping, which saves a copy of the whole grid.
    async fn read<T>(
        &self,
        src: &wgpu::Buffer,
        staging: &wgpu::Buffer,
        bytes: usize,
        decode: impl FnOnce(&[u32]) -> T,
    ) -> Result<T, Error> {
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(src, 0, staging, 0, Some(bytes as u64));
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..bytes as u64);
        let (tx, rx) = futures_channel::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.wait().await?;
        rx.await
            .map_err(|_| Error::Device("buffer map was cancelled".into()))?
            .map_err(|e| Error::Device(format!("buffer map failed: {e}")))?;
        let words = {
            let view = slice
                .get_mapped_range()
                .map_err(|e| Error::Device(format!("get_mapped_range failed: {e}")))?;
            decode(bytemuck::cast_slice::<u8, u32>(&view))
        };
        staging.unmap();
        Ok(words)
    }
}

/// Points uploaded to the GPU once, as `f32` offsets from an `f64` origin.
pub struct Points {
    x: Tracked,
    y: Tracked,
    values: Tracked,
    codes: Option<Tracked>,
    /// (x, y) residuals of the f32 offsets, interleaved; None when every residual is 0.
    residuals: Option<Tracked>,
    /// The timestamp planes of [`Points::with_times`].
    times: Option<window::Times>,
    n: u32,
    origin: (f64, f64),
    has_values: bool,
    vexp: i32,
    quant: Option<Quant>,
}

/// Coordinates of quantized [`Points`]: codes on the GPU, plus full-precision refined rows.
struct Quant {
    step: (f32, f32),
    /// The packed codes, then the refined-tile bitmask ([`TileSet::WORDS`] words).
    aux: Tracked,
    tiles: TileSet,
    refined: Option<Refined>,
}

/// Rows of the refined tiles at full precision, binned by a second pass.
struct Refined {
    x: Tracked,
    y: Tracked,
    residuals: Option<Tracked>,
    rows: Tracked,
    n: u32,
}

impl fmt::Debug for Points {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Points")
            .field("n", &self.n)
            .field("origin", &self.origin)
            .field("has_values", &self.has_values)
            .field("quantized", &self.quant.is_some())
            .finish_non_exhaustive()
    }
}

/// `src` copied on [`threads`] threads. A grid read back from a mapped staging buffer is
/// tens of MB at large canvases, which one thread copies at a fraction of the bandwidth.
fn copy_words(src: &[u32]) -> Vec<u32> {
    let n = threads(src.len());
    if n == 1 {
        return src.to_vec();
    }
    let mut out = vec![0u32; src.len()];
    let chunk = src.len().div_ceil(n);
    std::thread::scope(|s| {
        for (dst, part) in out.chunks_mut(chunk).zip(src.chunks(chunk)) {
            s.spawn(move || dst.copy_from_slice(part));
        }
    });
    out
}

/// Threads for the host-side conversions; one on wasm32.
fn threads(len: usize) -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    let n = std::thread::available_parallelism().map_or(1, |n| n.get());
    #[cfg(target_arch = "wasm32")]
    let n = 1;
    n.min(len / (1 << 16)).max(1)
}

/// Writes `f(&src[i])` as the `i`-th `u32` of `dst`, split over threads. Mapped memory is
/// write-only (it may be write-combining), so each thread converts blocks into a small
/// buffer and copies them in.
fn par_write<S: Sync>(dst: wgpu::WriteOnly<'_, [u8]>, src: &[S], f: impl Fn(&S) -> u32 + Sync) {
    const BLOCK: usize = 4096;
    let write = |mut dst: wgpu::WriteOnly<'_, [u8]>, src: &[S]| {
        let mut tmp = [0u32; BLOCK];
        for (i, s) in src.chunks(BLOCK).enumerate() {
            tmp.iter_mut().zip(s).for_each(|(t, v)| *t = f(v));
            let at = i * BLOCK * 4;
            dst.slice(at..at + s.len() * 4)
                .copy_from_slice(bytemuck::cast_slice(&tmp[..s.len()]));
        }
    };
    let chunk = src.len().div_ceil(threads(src.len())).max(1);
    let mut parts = Vec::new();
    let mut rest = dst;
    for s in src.chunks(chunk) {
        let (head, tail) = rest.split_at(s.len() * 4);
        parts.push((head, s));
        rest = tail;
    }
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::scope(|scope| {
        for (d, s) in parts {
            let write = &write;
            scope.spawn(move || write(d, s));
        }
    });
    #[cfg(target_arch = "wasm32")]
    parts.into_iter().for_each(|(d, s)| write(d, s));
}

/// `f` of each `stride`-word cell of `raw`, split over threads. Decoding the 5-word sums of a
/// large canvas on one thread took longer than the kernel and the copy together.
fn par_decode(raw: &[u32], stride: usize, f: impl Fn(&[u32]) -> f64 + Sync) -> Vec<f64> {
    let cells = raw.len() / stride;
    let mut out = vec![0.0; cells];
    let chunk = cells.div_ceil(threads(raw.len())).max(1);
    let decode = |dst: &mut [f64], src: &[u32]| {
        dst.iter_mut()
            .zip(src.chunks_exact(stride))
            .for_each(|(d, w)| *d = f(w));
    };
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::scope(|scope| {
        for (d, s) in out.chunks_mut(chunk).zip(raw.chunks(chunk * stride)) {
            let decode = &decode;
            scope.spawn(move || decode(d, s));
        }
    });
    #[cfg(target_arch = "wasm32")]
    decode(&mut out, raw);
    out
}

/// Folds `f` over `src` on several threads and combines the partial results with `f` too.
fn par_fold<T: Float>(src: &[T], init: f64, f: impl Fn(f64, f64) -> f64 + Sync) -> f64 {
    let chunk = src.len().div_ceil(threads(src.len())).max(1);
    let fold = |s: &[T]| s.iter().fold(init, |acc, v| f(acc, v.to_f64()));
    #[cfg(not(target_arch = "wasm32"))]
    let parts: Vec<f64> = std::thread::scope(|scope| {
        let handles: Vec<_> = src
            .chunks(chunk)
            .map(|s| scope.spawn(move || fold(s)))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    #[cfg(target_arch = "wasm32")]
    let parts: Vec<f64> = src.chunks(chunk).map(fold).collect();
    parts.into_iter().fold(init, &f)
}

/// Smallest finite value, or 0 when there is none.
fn nanmin<T: Float>(s: &[T]) -> f64 {
    let m = par_fold(
        s,
        f64::INFINITY,
        |m, v| if v.is_finite() && v < m { v } else { m },
    );
    if m.is_finite() {
        m
    } else {
        0.0
    }
}

/// Largest finite `|v|` after conversion to `f32`.
fn max_abs_f32<T: Float>(s: &[T]) -> f32 {
    let m = par_fold(s, 0.0, |m, v| {
        let a = (v as f32).abs() as f64;
        if a.is_finite() && a > m {
            a
        } else {
            m
        }
    });
    m as f32
}

impl Points {
    /// Uploads `x`, `y` and optionally `values`. NaN coordinates are dropped by the kernels,
    /// NaN values skipped.
    pub fn new<T: Float>(
        ctx: &Context,
        x: &[T],
        y: &[T],
        values: Option<&[T]>,
    ) -> Result<Self, Error> {
        Self::with_origin(ctx, x, y, values, None)
    }

    /// Points from longitude and latitude in degrees: projected to Web Mercator metres in
    /// float64 on the host ([`datashader_core::Projection`]), then uploaded as float32 offsets
    /// from `origin` (the centre of the Web Mercator square by default) with their residuals,
    /// always, so views at street level of data spanning the globe bin like float64.
    pub fn from_lnglat<T: Float>(
        ctx: &Context,
        lng: &[T],
        lat: &[T],
        values: Option<&[T]>,
        origin: Option<(f64, f64)>,
    ) -> Result<Self, Error> {
        let (x, y) = datashader_core::Projection::WebMercator.project(lng, lat, true)?;
        Self::upload(ctx, &x, &y, values, Some(origin.unwrap_or_default()), true)
    }

    /// Points already in Web Mercator metres, uploaded like [`from_lnglat`](Self::from_lnglat)
    /// without the projection: float32 offsets from `origin` (the centre of the Web Mercator
    /// square by default) with their residuals, always, so deep zooms bin like float64 even
    /// when the offsets happen to be exact float32 values.
    pub fn from_mercator<T: Float>(
        ctx: &Context,
        x: &[T],
        y: &[T],
        values: Option<&[T]>,
        origin: Option<(f64, f64)>,
    ) -> Result<Self, Error> {
        Self::upload(ctx, x, y, values, Some(origin.unwrap_or_default()), true)
    }

    /// [`new`](Self::new) with the coordinates offset from `origin` instead of their minimum,
    /// so that points uploaded elsewhere with the same origin bin the same way.
    pub fn with_origin<T: Float>(
        ctx: &Context,
        x: &[T],
        y: &[T],
        values: Option<&[T]>,
        origin: Option<(f64, f64)>,
    ) -> Result<Self, Error> {
        Self::upload(ctx, x, y, values, origin, false)
    }

    fn upload<T: Float, V: Float>(
        ctx: &Context,
        x: &[T],
        y: &[T],
        values: Option<&[V]>,
        origin: Option<(f64, f64)>,
        projected: bool,
    ) -> Result<Self, Error> {
        if let Some((ox, oy)) = origin {
            if !(ox.is_finite() && oy.is_finite()) {
                return Err(Error::Unsupported(format!(
                    "origin ({ox}, {oy}) is not finite"
                )));
            }
        }
        check_len("y", y.len(), x.len())?;
        if let Some(v) = values {
            check_len("values", v.len(), x.len())?;
        }
        let n = u32::try_from(x.len())
            .map_err(|_| Error::Unsupported("more than 2^32 - 1 points".into()))?;
        let bytes = x.len().max(1) * 4;
        let vbytes = if values.is_some() { bytes } else { 4 };
        let origin = origin.unwrap_or_else(|| (nanmin(x), nanmin(y)));
        let need_residuals = projected || has_residuals(x, y, origin);
        let rbytes = if need_residuals { 2 * bytes } else { 0 };
        ctx.check()?;
        ctx.check_budget(&[
            (bytes, true),
            (bytes, true),
            (vbytes, true),
            (4, true),
            (rbytes, true),
        ])?;

        let nan = f32::NAN.to_bits();
        let to_f32 = |v: &V| (v.to_f64() as f32).to_bits();
        let (x, y, residuals) =
            upload_offsets(ctx, ("x", "y", "residuals"), x, y, origin, need_residuals)?;
        let pts = Self {
            x,
            y,
            values: ctx.storage_from("values", values.unwrap_or(&[]), nan, to_f32)?,
            codes: None,
            residuals,
            times: None,
            n,
            origin,
            has_values: values.is_some(),
            vexp: datashader_wgsl::fixed_exponent(max_abs_f32(values.unwrap_or(&[]))),
            quant: None,
        };
        ctx.check()?;
        Ok(pts)
    }

    /// Uploads quantized coordinates (4 bytes a point) and optionally `values`. The origin is
    /// the quantization origin, so views bin the dequantized coordinates exactly like the
    /// float32 path does; [`refine`](Self::refine) bins chosen tiles at full precision.
    pub fn quantized<T: Float>(
        ctx: &Context,
        q: &Quantized,
        values: Option<&[T]>,
    ) -> Result<Self, Error> {
        if let Some(v) = values {
            check_len("values", v.len(), q.len())?;
        }
        let n = u32::try_from(q.len())
            .ok()
            .filter(|&n| n as usize + TileSet::WORDS <= u32::MAX as usize)
            .ok_or_else(|| Error::Unsupported("too many points".into()))?;
        let abytes = (q.len() + TileSet::WORDS) * 4;
        let vbytes = values.map_or(4, |v| v.len().max(1) * 4);
        ctx.check()?;
        ctx.check_budget(&[(abytes, true), (vbytes, true), (4, true), (4, true)])?;
        let aux = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quantized"),
            size: abytes as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        let aux = ctx.tracked(aux, abytes);
        {
            let mut view = aux
                .buf
                .slice(..)
                .get_mapped_range_mut()
                .map_err(|e| Error::Device(format!("get_mapped_range_mut failed: {e}")))?;
            let (codes, bits) = view.slice(..).split_at(q.len() * 4);
            if !q.is_empty() {
                par_write(codes, q.codes(), |&w| w);
            }
            let mut bits = bits;
            bits.fill(0);
        }
        aux.buf.unmap();
        let to_f32 = |v: &T| (v.to_f64() as f32).to_bits();
        let nan = f32::NAN.to_bits();
        let pts = Self {
            x: ctx.storage_from::<u32>("x", &[], nan, |&w| w)?,
            y: ctx.storage_from::<u32>("y", &[], nan, |&w| w)?,
            values: ctx.storage_from("values", values.unwrap_or(&[]), nan, to_f32)?,
            codes: None,
            residuals: None,
            times: None,
            n,
            origin: q.origin(),
            has_values: values.is_some(),
            vexp: datashader_wgsl::fixed_exponent(max_abs_f32(values.unwrap_or(&[]))),
            quant: Some(Quant {
                step: q.step(),
                aux,
                tiles: TileSet::new(),
                refined: None,
            }),
        };
        ctx.check()?;
        Ok(pts)
    }

    /// Whether the coordinates are quantized ([`Points::quantized`]).
    pub fn is_quantized(&self) -> bool {
        self.quant.is_some()
    }

    /// The refined tiles of quantized points (empty otherwise).
    pub fn refined_tiles(&self) -> Vec<u32> {
        let Some(q) = &self.quant else {
            return Vec::new();
        };
        (0..datashader_core::quant::TILES)
            .filter(|&t| q.tiles.contains(t))
            .collect()
    }

    /// Bins `tiles` of quantized points at full precision from now on, replacing any earlier
    /// refinement: `rows` must be exactly the rows in those tiles
    /// ([`Quantized::tile_rows`]) and `x`, `y` their original coordinates. Their offsets from
    /// the origin are uploaded like [`Points::new`] uploads them, with residuals, so a view
    /// whose visible tiles are all refined bins exactly like the full-precision points.
    /// Pass empty slices to drop the refinement.
    pub fn refine<T: Float>(
        &mut self,
        ctx: &Context,
        tiles: &[u32],
        rows: &[u32],
        x: &[T],
        y: &[T],
    ) -> Result<(), Error> {
        let n = self.n;
        let origin = self.origin;
        let Some(q) = self.quant.as_mut() else {
            return Err(Error::Unsupported("refine needs quantized points".into()));
        };
        check_len("x", x.len(), rows.len())?;
        check_len("y", y.len(), rows.len())?;
        if let Some(&r) = rows.iter().find(|&&r| r >= n) {
            return Err(Error::Unsupported(format!(
                "row {r} is past the {n} points"
            )));
        }
        if let Some(&t) = tiles.iter().find(|&&t| t >= datashader_core::quant::TILES) {
            return Err(Error::Unsupported(format!("tile {t} does not exist")));
        }
        let tileset = TileSet::from_ids(tiles);
        let need_residuals = !rows.is_empty() && has_residuals(x, y, origin);
        if !rows.is_empty() {
            let bytes = rows.len() * 4;
            let rbytes = if need_residuals { 2 * bytes } else { 0 };
            let old_bytes = q.refined.as_ref().map_or(0, |r| {
                r.x.bytes + r.y.bytes + r.rows.bytes + r.residuals.as_ref().map_or(0, |b| b.bytes)
            });
            // Check the budget before dropping the old rows, counting their memory as free.
            ctx.check_budget_after_free(
                old_bytes,
                &[(bytes, true), (bytes, true), (bytes, true), (rbytes, true)],
            )?;
        }
        // Drop the old rows before allocating the replacements so peak GPU memory stays low.
        q.refined = None;
        let alloc = (|| -> Result<Option<Refined>, Error> {
            if rows.is_empty() {
                return Ok(None);
            }
            let (x, y, residuals) = upload_offsets(
                ctx,
                ("refined x", "refined y", "refined residuals"),
                x,
                y,
                origin,
                need_residuals,
            )?;
            Ok(Some(Refined {
                x,
                y,
                residuals,
                rows: ctx.storage_from("refined rows", rows, 0, |&r| r)?,
                n: rows.len() as u32,
            }))
        })();
        let refined = match alloc {
            Ok(r) => r,
            Err(e) => {
                // Keep the GPU bitmask consistent with q.refined == None so quantized points stay visible.
                let empty = TileSet::new();
                ctx.queue.write_buffer(
                    &q.aux.buf,
                    n as u64 * 4,
                    bytemuck::cast_slice(empty.words()),
                );
                q.tiles = empty;
                return Err(e);
            }
        };
        ctx.queue.write_buffer(
            &q.aux.buf,
            n as u64 * 4,
            bytemuck::cast_slice(tileset.words()),
        );
        q.tiles = tileset;
        q.refined = refined;
        ctx.check()
    }

    /// Adds one category code per point for [`count_cat`]; codes outside `0..ncat` are skipped.
    /// The codes stay mutable on the GPU as a label column (see [`Labeler`]).
    pub fn with_codes(mut self, ctx: &Context, codes: &[i32]) -> Result<Self, Error> {
        check_len("codes", codes.len(), self.n as usize)?;
        ctx.check_budget(&[(codes.len().max(1) * 4, true)])?;
        // COPY_SRC so the label column can be read back after Labeler edits.
        let usage = wgpu::BufferUsages::COPY_SRC;
        self.codes = Some(ctx.storage_with("codes", codes, u32::MAX, usage, |&c| c as u32)?);
        ctx.check()?;
        Ok(self)
    }

    pub(crate) fn codes_for(&self, op: &str) -> Result<&Tracked, Error> {
        self.codes.as_ref().ok_or_else(|| {
            Error::Unsupported(format!("{op} needs category codes (Points::with_codes)"))
        })
    }

    pub fn len(&self) -> usize {
        self.n as usize
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// The `f64` point subtracted from every coordinate before conversion to `f32`.
    pub fn origin(&self) -> (f64, f64) {
        self.origin
    }

    /// Whether `canvas` reads the coordinate residuals (see [`datashader_wgsl::needs_precise`]).
    pub fn precise(&self, canvas: &Canvas) -> bool {
        let (x, y) = (canvas.x(), canvas.y());
        let needs = |lo: f64, hi: f64, o: f64, scale: f64| {
            datashader_wgsl::needs_precise((lo - o).abs().max((hi - o).abs()), 1.0 / scale)
        };
        let residuals = match &self.quant {
            Some(q) => q.refined.as_ref().is_some_and(|r| r.residuals.is_some()),
            None => self.residuals.is_some(),
        };
        residuals
            && (needs(x.lo(), x.hi(), self.origin.0, x.scale())
                || needs(y.lo(), y.hi(), self.origin.1, y.scale()))
    }

    fn params(&self, canvas: &Canvas, ncat: u32) -> Params {
        let (x, y) = (canvas.x(), canvas.y());
        let (xlo, xlo_lo) = datashader_wgsl::split(x.lo() - self.origin.0);
        let (xhi, xhi_lo) = datashader_wgsl::split(x.hi() - self.origin.0);
        let (ylo, ylo_lo) = datashader_wgsl::split(y.lo() - self.origin.1);
        let (yhi, yhi_lo) = datashader_wgsl::split(y.hi() - self.origin.1);
        let flags = if self.has_values { FLAG_HAS_VALUES } else { 0 }
            | if self.precise(canvas) {
                FLAG_PRECISE
            } else {
                0
            };
        Params {
            n: 0,
            offset: 0,
            width: x.bins() as u32,
            height: y.bins() as u32,
            xlo,
            xhi,
            xscale: x.scale() as f32,
            ncat,
            ylo,
            yhi,
            yscale: y.scale() as f32,
            vexp: self.vexp,
            xlo_lo,
            xhi_lo,
            ylo_lo,
            yhi_lo,
            flags,
            tiles: self.n,
            qstep_x: self.quant.as_ref().map_or(0, |q| q.step.0.to_bits()),
            qstep_y: self.quant.as_ref().map_or(0, |q| q.step.1.to_bits()),
        }
    }
}

fn has_residuals<T: Float>(x: &[T], y: &[T], origin: (f64, f64)) -> bool {
    let inexact = |s: &[T], o: f64| {
        s.iter().any(|v| {
            let r = datashader_wgsl::split(v.to_f64() - o).1;
            r.is_finite() && r != 0.0
        })
    };
    inexact(x, origin.0) || inexact(y, origin.1)
}

fn upload_offsets<T: Float>(
    ctx: &Context,
    labels: (&str, &str, &str),
    x: &[T],
    y: &[T],
    origin: (f64, f64),
    need_residuals: bool,
) -> Result<(Tracked, Tracked, Option<Tracked>), Error> {
    let residuals = if need_residuals {
        // Interleaved (x, y) as WGSL vec2<f32>; NaN and infinite coordinates are dropped by
        // the kernels, so their residual is 0.
        let finite = |v: &T, o: f64| {
            let r = datashader_wgsl::split(v.to_f64() - o).1;
            if r.is_finite() {
                r
            } else {
                0.0
            }
        };
        let pairs: Vec<[u32; 2]> = x
            .iter()
            .zip(y)
            .map(|(a, b)| [finite(a, origin.0).to_bits(), finite(b, origin.1).to_bits()])
            .collect();
        let words: &[u32] = bytemuck::cast_slice(&pairs);
        Some(ctx.storage_from(labels.2, words, 0, |&w| w)?)
    } else {
        None
    };
    let nan = f32::NAN.to_bits();
    let shift = |o: f64| move |v: &T| ((v.to_f64() - o) as f32).to_bits();
    Ok((
        ctx.storage_from(labels.0, x, nan, shift(origin.0))?,
        ctx.storage_from(labels.1, y, nan, shift(origin.1))?,
        residuals,
    ))
}

pub(crate) fn compute_layout<P>(
    device: &wgpu::Device,
    label: &str,
    dynamic: bool,
    storages: &[bool],
) -> wgpu::BindGroupLayout {
    let mut entries = Vec::with_capacity(1 + storages.len());
    entries.push(wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: wgpu::BufferSize::new(size_of::<P>() as u64),
        },
        count: None,
    });
    for (i, &read_only) in storages.iter().enumerate() {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: (i + 1) as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
    }
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

pub(crate) fn compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::ComputePipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&pipeline_layout),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

pub(crate) fn chunk_rows(ctx: &Context, rows_per_group: u32) -> u32 {
    CHUNK_POINTS
        .min(
            ctx.limits
                .max_compute_workgroups_per_dimension
                .saturating_mul(rows_per_group),
        )
        .max(rows_per_group)
}

pub(crate) fn chunk_uniforms<P: bytemuck::Pod>(
    ctx: &Context,
    label: &str,
    n: u32,
    rows_per_group: u32,
    mut make: impl FnMut(u32, u32) -> P,
) -> (wgpu::Buffer, u32, u32) {
    let chunk = chunk_rows(ctx, rows_per_group);
    let nchunks = n.div_ceil(chunk).max(1);
    let mut uniforms = vec![0u8; nchunks as usize * PARAMS_STRIDE as usize];
    for i in 0..nchunks {
        let offset = i * chunk;
        let rows = chunk.min(n - offset.min(n));
        let p = make(offset, rows);
        let at = i as usize * PARAMS_STRIDE as usize;
        uniforms[at..at + size_of::<P>()].copy_from_slice(bytemuck::bytes_of(&p));
    }
    let ubuf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: &uniforms,
            usage: wgpu::BufferUsages::UNIFORM,
        });
    (ubuf, chunk, nchunks)
}

pub(crate) fn dispatch_chunks(
    pass: &mut wgpu::ComputePass<'_>,
    bind: &wgpu::BindGroup,
    n: u32,
    chunk: u32,
    nchunks: u32,
    rows_per_group: u32,
) {
    for i in 0..nchunks {
        let rows = chunk.min(n - (i * chunk).min(n));
        if rows == 0 {
            continue;
        }
        pass.set_bind_group(0, bind, &[(i as u64 * PARAMS_STRIDE) as u32]);
        pass.dispatch_workgroups(rows.div_ceil(rows_per_group), 1, 1);
    }
}

fn check_len(name: &'static str, len: usize, expected: usize) -> Result<(), Error> {
    if len == expected {
        Ok(())
    } else {
        Err(datashader_core::Error::LengthMismatch {
            name,
            len,
            expected,
        }
        .into())
    }
}

/// Wall-clock start time; there is no clock without JS bindings on wasm32, so times are 0.
#[derive(Clone, Copy)]
struct Clock {
    #[cfg(not(target_arch = "wasm32"))]
    start: std::time::Instant,
}

fn now() -> Clock {
    Clock {
        #[cfg(not(target_arch = "wasm32"))]
        start: std::time::Instant::now(),
    }
}

#[cfg_attr(target_arch = "wasm32", allow(unused_variables))]
fn ms(since: Clock) -> f64 {
    #[cfg(not(target_arch = "wasm32"))]
    return since.start.elapsed().as_secs_f64() * 1e3;
    #[cfg(target_arch = "wasm32")]
    return 0.0;
}

/// One dispatch sequence of [`run`]: the coordinate bindings and the points they hold.
#[derive(Clone, Copy)]
struct Pass<'a> {
    x: &'a wgpu::Buffer,
    y: &'a wgpu::Buffer,
    residuals: &'a wgpu::Buffer,
    aux: &'a wgpu::Buffer,
    n: u32,
    flags: u32,
}

struct ScratchGuard<'a> {
    ctx: &'a Context,
    scratch: Option<Scratch>,
}

impl Drop for ScratchGuard<'_> {
    fn drop(&mut self) {
        if let Some(s) = self.scratch.take() {
            s.staging.buf.unmap();
            self.ctx.put_scratch(s);
        }
    }
}

struct TimerGuard<'a> {
    ctx: &'a Context,
    timer: Option<Timer>,
}

impl Drop for TimerGuard<'_> {
    fn drop(&mut self) {
        if let Some(t) = self.timer.take() {
            t.read.unmap();
            *self.ctx.timer.lock().unwrap() = Some(t);
        }
    }
}

/// Runs `kernel` over all points into a zeroed output of `words` u32s and decodes it.
#[allow(clippy::too_many_arguments)]
async fn run<T>(
    ctx: &Context,
    pts: &Points,
    kernel: Kernel,
    params: Params,
    mask: Option<&Mask>,
    words: usize,
    mix: Option<MixPass>,
    decode: impl FnOnce(&[u32]) -> T,
) -> Result<(T, Report), Error> {
    ctx.check()?;
    let bytes = words.max(1) * 4;
    let scratch_guard = ScratchGuard {
        ctx,
        scratch: Some(ctx.take_scratch(bytes)?),
    };
    let scratch = scratch_guard.scratch.as_ref().unwrap();
    // The mixing or summary result: `m.words` u32 words per cell, read back instead of the counters.
    let mixed = match mix {
        Some(m) => {
            let mbytes = m.out_bytes();
            ctx.check_budget(&[(mbytes, true)])?;
            let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("datashader-wgpu mixing"),
                size: mbytes as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            Some((m, ctx.tracked(buf, mbytes)))
        }
        None => None,
    };
    // Taken for the call like the scratch buffers, so concurrent calls never share it.
    let timer_guard = TimerGuard {
        ctx,
        timer: ctx.timer.lock().unwrap().take(),
    };
    let timer = timer_guard.timer.as_ref();

    let max_groups = ctx.limits.max_compute_workgroups_per_dimension;
    let chunk = chunk_rows(ctx, WORKGROUP);
    let codes = pts.codes.as_ref().unwrap_or(&pts.values);
    // Unread without a mask flag; any storage buffer satisfies the layout.
    let mask = mask.map_or(&pts.values.buf, |m| &m.buf.buf);
    // Each pass: coordinate buffers (x, y, residuals, aux), points and extra flags. Quantized
    // points run one pass over the codes and one over the refined rows.
    let passes: Vec<Pass> = match &pts.quant {
        None => vec![Pass {
            x: &pts.x.buf,
            y: &pts.y.buf,
            residuals: pts.residuals.as_ref().map_or(&ctx.no_residuals, |r| &r.buf),
            aux: &pts.values.buf,
            n: pts.n,
            flags: 0,
        }],
        Some(q) => {
            let mut v = vec![Pass {
                x: &pts.x.buf,
                y: &pts.y.buf,
                residuals: &ctx.no_residuals,
                aux: &q.aux.buf,
                n: pts.n,
                flags: FLAG_QUANT,
            }];
            if let Some(r) = &q.refined {
                v.push(Pass {
                    x: &r.x.buf,
                    y: &r.y.buf,
                    residuals: r.residuals.as_ref().map_or(&ctx.no_residuals, |b| &b.buf),
                    aux: &r.rows.buf,
                    n: r.n,
                    flags: FLAG_ROWS,
                });
            }
            v
        }
    };
    let nchunks: Vec<u32> = passes.iter().map(|p| p.n.div_ceil(chunk).max(1)).collect();
    let total: u32 = nchunks.iter().sum();
    let mut uniforms = vec![0u8; total as usize * PARAMS_STRIDE as usize];
    let mut slot = 0usize;
    for (pass, &nc) in passes.iter().zip(&nchunks) {
        for i in 0..nc {
            let offset = i * chunk;
            let p = Params {
                n: chunk.min(pass.n - offset.min(pass.n)),
                offset,
                flags: params.flags | pass.flags,
                ..params
            };
            let at = slot * PARAMS_STRIDE as usize;
            uniforms[at..at + size_of::<Params>()].copy_from_slice(bytemuck::bytes_of(&p));
            slot += 1;
        }
    }
    let ubuf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("datashader-wgpu params"),
            contents: &uniforms,
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let binds: Vec<wgpu::BindGroup> = passes
        .iter()
        .map(|p| {
            let Pass {
                x,
                y,
                residuals,
                aux,
                ..
            } = *p;
            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("datashader-wgpu"),
                layout: &ctx.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &ubuf,
                            offset: 0,
                            size: wgpu::BufferSize::new(size_of::<Params>() as u64),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: x.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: y.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: pts.values.buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: codes.buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &scratch.out.buf,
                            offset: 0,
                            size: wgpu::BufferSize::new(bytes as u64),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: residuals.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: mask.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: aux.as_entire_binding(),
                    },
                ],
            })
        })
        .collect();

    let t0 = now();
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.clear_buffer(&scratch.out.buf, 0, Some(bytes as u64));
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(kernel.entry()),
            timestamp_writes: timer.as_ref().map(|t| wgpu::ComputePassTimestampWrites {
                query_set: &t.set,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            }),
        });
        pass.set_pipeline(&ctx.pipelines[kernel as usize]);
        let mut slot = 0u64;
        for ((p, bind), &nc) in passes.iter().zip(&binds).zip(&nchunks) {
            for i in 0..nc {
                let n = chunk.min(p.n - (i * chunk).min(p.n));
                if n > 0 {
                    pass.set_bind_group(0, bind, &[(slot * PARAMS_STRIDE) as u32]);
                    pass.dispatch_workgroups(n.div_ceil(WORKGROUP), 1, 1);
                }
                slot += 1;
            }
        }
    }
    let mut mix_uniform = None;
    if let Some((m, res)) = &mixed {
        let params = MixParams {
            n: m.cells as u32,
            ncat: m.ncat,
            mode: m.mode,
            nan_bits: 0x7fc0_0000,
        };
        let ubuf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("datashader-wgpu mixing params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("datashader-wgpu mixing"),
            layout: &ctx.mix_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &scratch.out.buf,
                        offset: 0,
                        size: wgpu::BufferSize::new(bytes as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: res.buf.as_entire_binding(),
                },
            ],
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("mix"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.mix_pipeline);
        pass.set_bind_group(0, &bind, &[]);
        let groups = (m.cells as u32).div_ceil(WORKGROUP).max(1);
        let gx = groups.min(max_groups);
        pass.dispatch_workgroups(gx, groups.div_ceil(gx), 1);
        drop(pass);
        mix_uniform = Some(ubuf);
    }
    if let Some(t) = timer {
        enc.resolve_query_set(&t.set, 0..2, &t.resolve, 0);
    }
    ctx.queue.submit([enc.finish()]);
    drop(mix_uniform);
    ctx.wait().await?;
    let aggregate_ms = ms(t0);
    let kernel_ms = match timer {
        Some(t) => {
            let ticks = ctx
                .read(&t.resolve, &t.read, 16, |w| {
                    let t0 = w[0] as u64 | (w[1] as u64) << 32;
                    let t1 = w[2] as u64 | (w[3] as u64) << 32;
                    t1.saturating_sub(t0)
                })
                .await?;
            Some(ticks as f64 * t.period_ns * 1e-6)
        }
        None => None,
    };

    let t1 = now();
    drop(timer_guard);
    let data = match &mixed {
        Some((m, res)) => {
            ctx.read(&res.buf, &scratch.staging.buf, m.out_bytes(), decode)
                .await?
        }
        None => {
            ctx.read(&scratch.out.buf, &scratch.staging.buf, bytes, decode)
                .await?
        }
    };
    drop(scratch_guard);
    let report = Report {
        aggregate_ms,
        readback_ms: ms(t1),
        kernel_ms,
    };
    Ok((data, report))
}

fn key_to_f64(key: u32) -> f64 {
    let bits = if key & 0x8000_0000 != 0 {
        key ^ 0x8000_0000
    } else {
        !key
    };
    f32::from_bits(bits) as f64
}

/// Aggregates `pts` onto `canvas`, like [`datashader_core::aggregate`]: `Count` gives
/// [`Output::U32`], the others [`Output::F64`] with NaN for empty cells. `Count` on points
/// with values counts the non-NaN values.
#[cfg(not(target_arch = "wasm32"))]
pub fn aggregate(
    ctx: &Context,
    pts: &Points,
    reduction: Reduction,
    canvas: &Canvas,
) -> Result<(Grid, Report), Error> {
    pollster::block_on(aggregate_async(ctx, pts, reduction, canvas))
}

/// See [`aggregate`].
pub async fn aggregate_async(
    ctx: &Context,
    pts: &Points,
    reduction: Reduction,
    canvas: &Canvas,
) -> Result<(Grid, Report), Error> {
    aggregate_filtered_async(ctx, pts, reduction, canvas, Filter::All).await
}

/// See [`aggregate_filtered`].
pub async fn aggregate_filtered_async(
    ctx: &Context,
    pts: &Points,
    reduction: Reduction,
    canvas: &Canvas,
    filter: Filter<'_>,
) -> Result<(Grid, Report), Error> {
    if reduction.needs_values() && !pts.has_values {
        return Err(datashader_core::Error::MissingValues(reduction).into());
    }
    let (mask, flags) = filter.resolve(pts)?;
    let cells = canvas.cells();
    check_cells(cells)?;
    let mut params = pts.params(canvas, 0);
    params.flags |= flags;
    let stride = SUM_STRIDE as usize;
    let (kernel, words) = match reduction {
        Reduction::Count => (Kernel::Count, cells),
        Reduction::Min => (Kernel::MinKey, cells),
        Reduction::Max => (Kernel::MaxKey, cells),
        Reduction::Sum | Reduction::Mean => (
            Kernel::SumFixed,
            cells.checked_mul(stride).ok_or_else(too_big)?,
        ),
    };
    let mean = reduction == Reduction::Mean;
    let scale = datashader_wgsl::sum_scale(pts.vexp);
    let decode = |raw: &[u32]| -> Output {
        let keys = |invert: bool| {
            raw[..cells]
                .iter()
                .map(|&w| match w {
                    0 => f64::NAN,
                    w if invert => key_to_f64(!w),
                    w => key_to_f64(w),
                })
                .collect()
        };
        match kernel {
            Kernel::Count => Output::U32(copy_words(&raw[..cells])),
            Kernel::MinKey => Output::F64(keys(true)),
            Kernel::MaxKey => Output::F64(keys(false)),
            Kernel::SumFixed => Output::F64(par_decode(&raw[..stride * cells], stride, |w| {
                let (s, n) = datashader_wgsl::decode_sum(w, scale);
                if mean {
                    s / n as f64
                } else {
                    s
                }
            })),
            Kernel::CountCat => unreachable!("count_cat has its own entry point"),
        }
    };
    let (data, report) = run(ctx, pts, kernel, params, mask, words, None, decode).await?;
    Ok((
        Grid {
            data,
            height: canvas.height(),
            width: canvas.width(),
        },
        report,
    ))
}

/// Counts points per category, like [`datashader_core::count_cat`]. The points need codes
/// ([`Points::with_codes`]) and `ncat` is at most [`MAX_CATEGORIES`].
#[cfg(not(target_arch = "wasm32"))]
pub fn count_cat(
    ctx: &Context,
    pts: &Points,
    ncat: usize,
    canvas: &Canvas,
) -> Result<(CategoricalGrid, Report), Error> {
    pollster::block_on(count_cat_async(ctx, pts, ncat, canvas))
}

/// See [`count_cat`].
pub async fn count_cat_async(
    ctx: &Context,
    pts: &Points,
    ncat: usize,
    canvas: &Canvas,
) -> Result<(CategoricalGrid, Report), Error> {
    count_cat_filtered_async(ctx, pts, ncat, canvas, Filter::All).await
}

fn cat_setup(
    pts: &Points,
    canvas: &Canvas,
    ncat: usize,
    max_ncat: usize,
    summary: bool,
    flags: u32,
) -> Result<(usize, usize, Params), Error> {
    if ncat == 0 || ncat > max_ncat {
        let prefix = if summary {
            "a summary needs ncat in"
        } else {
            "ncat must be in"
        };
        return Err(Error::Unsupported(format!(
            "{prefix} 1..={max_ncat}, got {ncat}"
        )));
    }
    let cells = canvas.cells();
    check_cells(cells)?;
    let words = cells.checked_mul(ncat).ok_or_else(too_big)?;
    check_cells(words)?;
    let mut params = pts.params(canvas, ncat as u32);
    params.flags |= flags;
    Ok((cells, words, params))
}

/// count_cat with the mask and flags already resolved: codes are checked by the callers that
/// read them, [`count_split`] counts by the mask bit instead.
async fn count_cat_impl(
    ctx: &Context,
    pts: &Points,
    ncat: usize,
    canvas: &Canvas,
    mask: Option<&Mask>,
    flags: u32,
) -> Result<(CategoricalGrid, Report), Error> {
    let (_, words, params) = cat_setup(pts, canvas, ncat, MAX_CATEGORIES, false, flags)?;
    let decode = |raw: &[u32]| copy_words(&raw[..words]);
    let (raw, report) = run(
        ctx,
        pts,
        Kernel::CountCat,
        params,
        mask,
        words,
        None,
        decode,
    )
    .await?;
    Ok((
        CategoricalGrid {
            data: raw,
            height: canvas.height(),
            width: canvas.width(),
            ncat,
        },
        report,
    ))
}

/// The [`Mixing`] measure of every pixel of the points' count_cat aggregate, like
/// [`CategoricalGrid::mixing`] of [`count_cat`]: an [`Output::F64`] grid with NaN for empty
/// pixels. The counters stay on the device; a second kernel reduces them in `f32`, within
/// about 1e-6 of datashader-core.
#[cfg(not(target_arch = "wasm32"))]
pub fn mixing(
    ctx: &Context,
    pts: &Points,
    ncat: usize,
    canvas: &Canvas,
    measure: Mixing,
) -> Result<(Grid, Report), Error> {
    pollster::block_on(mixing_async(ctx, pts, ncat, canvas, measure))
}

/// See [`mixing`].
pub async fn mixing_async(
    ctx: &Context,
    pts: &Points,
    ncat: usize,
    canvas: &Canvas,
    measure: Mixing,
) -> Result<(Grid, Report), Error> {
    mixing_filtered_async(ctx, pts, ncat, canvas, measure, Filter::All).await
}

async fn mixing_impl(
    ctx: &Context,
    pts: &Points,
    ncat: usize,
    canvas: &Canvas,
    measure: Mixing,
    mask: Option<&Mask>,
    flags: u32,
) -> Result<(Grid, Report), Error> {
    let (cells, words, params) = cat_setup(pts, canvas, ncat, MAX_CATEGORIES, false, flags)?;
    let mix = MixPass::measure(measure, ncat as u32, cells);
    let decode = |raw: &[u32]| {
        raw[..cells]
            .iter()
            .map(|&w| f32::from_bits(w) as f64)
            .collect::<Vec<f64>>()
    };
    let (data, report) = run(
        ctx,
        pts,
        Kernel::CountCat,
        params,
        mask,
        words,
        Some(mix),
        decode,
    )
    .await?;
    Ok((
        Grid {
            data: Output::F64(data),
            height: canvas.height(),
            width: canvas.width(),
        },
        report,
    ))
}

/// The `kind` summary of the points' count_cat aggregate, like
/// `datashader_core::mixing::summary` of [`count_cat`], plane after plane. The counters stay
/// on the device and `kind.planes()` words a pixel come back instead of `ncat`. The
/// predominance planes are exact; the entropy is computed in `f32`, so its 12-bit value can
/// differ from datashader-core's by one.
#[cfg(not(target_arch = "wasm32"))]
pub fn summary(
    ctx: &Context,
    pts: &Points,
    ncat: usize,
    canvas: &Canvas,
    kind: SummaryKind,
) -> Result<(Vec<u32>, Report), Error> {
    pollster::block_on(summary_async(ctx, pts, ncat, canvas, kind))
}

/// See [`summary`].
pub async fn summary_async(
    ctx: &Context,
    pts: &Points,
    ncat: usize,
    canvas: &Canvas,
    kind: SummaryKind,
) -> Result<(Vec<u32>, Report), Error> {
    pts.codes_for("summary")?;
    let (cells, words, params) = cat_setup(
        pts,
        canvas,
        ncat,
        datashader_core::mixing::SUMMARY_MAX_CATEGORIES,
        true,
        0,
    )?;
    let planes = kind.planes();
    let mix = MixPass {
        mode: match kind {
            SummaryKind::Predominance => datashader_wgsl::MIX_PREDOMINANCE,
            SummaryKind::Entropy => datashader_wgsl::MIX_ENTROPY_SUMMARY,
        },
        ncat: ncat as u32,
        cells,
        words: planes,
    };
    let decode = |raw: &[u32]| raw[..planes * cells].to_vec();
    // The staging buffer is sized for the counters; with few categories a summary is larger.
    let words = words.max(planes * cells);
    run(
        ctx,
        pts,
        Kernel::CountCat,
        params,
        None,
        words,
        Some(mix),
        decode,
    )
    .await
}

fn too_big() -> Error {
    Error::Unsupported("too many canvas cells".into())
}

/// Cell indices are u32 in the kernels, with room for the fixed-point layout.
fn check_cells(cells: usize) -> Result<(), Error> {
    if cells.saturating_mul(SUM_STRIDE as usize) >= u32::MAX as usize {
        return Err(too_big());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_round_trip() {
        fn f2key(f: f32) -> u32 {
            let b = f.to_bits();
            if b & 0x8000_0000 != 0 {
                !b
            } else {
                b ^ 0x8000_0000
            }
        }
        for v in [-3.5_f32, -0.0, 0.0, 1e-30, 2.0, f32::MAX, f32::MIN] {
            assert_eq!(key_to_f64(f2key(v)), v as f64);
        }
        assert!(f2key(-1.0) < f2key(0.5));
    }

    #[test]
    fn nanmin_skips_non_finite() {
        assert_eq!(nanmin(&[f64::NAN, 3.0, -1.0, f64::NEG_INFINITY]), -1.0);
    }
}
