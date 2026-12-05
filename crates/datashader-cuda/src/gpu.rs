use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use cudarc::driver::{
    sys, CudaContext, CudaFunction, CudaSlice, CudaStream, CudaView, DeviceRepr, DriverError,
    LaunchConfig, PushKernelArg, ValidAsZeroBits,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use datashader_core::{Canvas, CategoricalGrid, Grid, Output, Reduction};

const SOURCE: &str = include_str!("kernels.cu");
const BLOCK: u32 = 256;
/// Resident blocks per SM for the grid-stride launches; more only adds scheduling overhead.
const BLOCKS_PER_SM: u32 = 16;

/// Why a CUDA call could not run.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// No CUDA driver, NVRTC library or device was found.
    Unavailable(String),
    /// The request would exceed [`memory_limit`] or the device's free memory. Nothing was
    /// allocated.
    Memory(String),
    /// NVRTC failed to compile the kernels.
    Compile(String),
    /// A CUDA driver call failed.
    Driver(String),
    /// Invalid input, as reported by datashader-core.
    Core(datashader_core::Error),
    /// The canvas or category count is too large for 32-bit cell indices.
    TooLarge(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(m) => write!(f, "CUDA unavailable: {m}"),
            Self::Memory(m) | Self::Compile(m) | Self::Driver(m) | Self::TooLarge(m) => {
                f.write_str(m)
            }
            Self::Core(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<DriverError> for Error {
    fn from(e: DriverError) -> Self {
        Self::Driver(format!("CUDA driver error: {e:?}"))
    }
}

impl From<datashader_core::Error> for Error {
    fn from(e: datashader_core::Error) -> Self {
        Self::Core(e)
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Element type of the point columns: `f32` or `f64`, uploaded as is.
pub trait Float: datashader_core::Float + DeviceRepr + ValidAsZeroBits + sealed::Sealed {
    #[doc(hidden)]
    const SUFFIX: usize;
}

impl Float for f32 {
    const SUFFIX: usize = 0;
}

impl Float for f64 {
    const SUFFIX: usize = 1;
}

/// Layout must match `Params` in kernels.cu.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Params {
    lo_x: f64,
    hi_x: f64,
    sx: f64,
    tx: f64,
    lo_y: f64,
    hi_y: f64,
    sy: f64,
    ty: f64,
    width: u32,
    height: u32,
    n: u32,
    has_values: u32,
    ncat: u32,
    pad: u32,
}

// SAFETY: plain repr(C) data matching the kernel's struct.
unsafe impl DeviceRepr for Params {}

impl Params {
    fn new(canvas: &Canvas, has_values: bool, ncat: u32) -> Self {
        let (ax, ay) = (canvas.x(), canvas.y());
        Self {
            lo_x: ax.lo(),
            hi_x: ax.hi(),
            sx: ax.scale(),
            tx: ax.translate(),
            lo_y: ay.lo(),
            hi_y: ay.hi(),
            sy: ay.scale(),
            ty: ay.translate(),
            width: ax.bins() as u32,
            height: ay.bins() as u32,
            n: 0,
            has_values: has_values as u32,
            ncat,
            pad: 0,
        }
    }
}

/// The aggregation kernels for one input type, indexed by [`Float::SUFFIX`].
struct Kernels {
    count: CudaFunction,
    sum: CudaFunction,
    min: CudaFunction,
    max: CudaFunction,
    count_cat: CudaFunction,
}

/// A CUDA device with the kernels compiled and loaded. All work goes through one stream.
pub struct Gpu {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    typed: [Kernels; 2],
    fill_u64: CudaFunction,
    finish_sum: CudaFunction,
    finish_minmax: CudaFunction,
    sms: u32,
    /// Device name, e.g. "NVIDIA TITAN RTX".
    pub name: String,
    /// Compute capability (major, minor).
    pub compute_capability: (i32, i32),
    /// Time spent compiling the kernels with NVRTC and loading them.
    pub compile_time: Duration,
}

static GPU: OnceLock<Result<Gpu, Error>> = OnceLock::new();

fn libraries_present() -> Result<(), Error> {
    // SAFETY: these only try to dlopen the libraries; they do not call into them.
    let driver = unsafe { cudarc::driver::sys::is_culib_present() };
    let nvrtc = unsafe { cudarc::nvrtc::sys::is_culib_present() };
    match (driver, nvrtc) {
        (true, true) => Ok(()),
        (false, _) => Err(Error::Unavailable("libcuda not found".into())),
        (_, false) => Err(Error::Unavailable(
            "libnvrtc not found (add the CUDA lib64 directory to LD_LIBRARY_PATH)".into(),
        )),
    }
}

impl Gpu {
    /// The first CUDA device, initialized and with its kernels compiled on first call.
    pub fn get() -> Result<&'static Gpu, Error> {
        GPU.get_or_init(Self::init).as_ref().map_err(Clone::clone)
    }

    fn init() -> Result<Self, Error> {
        libraries_present()?;
        let count = CudaContext::device_count()
            .map_err(|e| Error::Unavailable(format!("no CUDA device: {e:?}")))?;
        if count < 1 {
            return Err(Error::Unavailable("no CUDA device".into()));
        }
        let ctx = CudaContext::new(0)?;
        let compute_capability = ctx.compute_capability()?;
        if compute_capability.0 < 6 {
            // f64 atomicAdd needs sm_60.
            return Err(Error::Unavailable(format!(
                "compute capability {}.{} is below 6.0",
                compute_capability.0, compute_capability.1
            )));
        }
        let start = Instant::now();
        let opts = CompileOptions {
            fmad: Some(false),
            options: vec![format!(
                "--gpu-architecture=compute_{}{}",
                compute_capability.0, compute_capability.1
            )],
            ..Default::default()
        };
        let ptx = compile_ptx_with_opts(SOURCE, opts)
            .map_err(|e| Error::Compile(format!("NVRTC failed: {e:?}")))?;
        let module = ctx.load_module(ptx)?;
        let f = |name: &str| module.load_function(name);
        let typed = |s: &str| -> Result<Kernels, DriverError> {
            Ok(Kernels {
                count: f(&format!("count_{s}"))?,
                sum: f(&format!("sum_{s}"))?,
                min: f(&format!("min_{s}"))?,
                max: f(&format!("max_{s}"))?,
                count_cat: f(&format!("count_cat_{s}"))?,
            })
        };
        let gpu = Self {
            typed: [typed("f32")?, typed("f64")?],
            fill_u64: f("fill_u64")?,
            finish_sum: f("finish_sum")?,
            finish_minmax: f("finish_minmax")?,
            sms: ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?
                as u32,
            name: ctx.name()?,
            compute_capability,
            compile_time: start.elapsed(),
            stream: ctx.default_stream(),
            ctx,
        };
        Ok(gpu)
    }

    /// Total and free device memory in bytes.
    pub fn memory(&self) -> Result<(usize, usize), Error> {
        let (free, total) = self.ctx.mem_get_info()?;
        Ok((total, free))
    }

    /// Refuses allocations above the configured limit or the device's free memory.
    fn check_memory(&self, what: &str, bytes: usize) -> Result<(), Error> {
        let limit = memory_limit();
        if bytes > limit {
            return Err(Error::Memory(format!(
                "{what} needs {bytes} bytes of device memory, above the limit of {limit} \
                 bytes (see set_memory_limit)"
            )));
        }
        let (_, free) = self.memory()?;
        if bytes > free {
            return Err(Error::Memory(format!(
                "{what} needs {bytes} bytes of device memory, but only {free} are free"
            )));
        }
        Ok(())
    }

    fn launch_config(&self, n: usize) -> LaunchConfig {
        let blocks = (n as u64).div_ceil(BLOCK as u64).max(1);
        let cap = (self.sms * BLOCKS_PER_SM) as u64;
        LaunchConfig {
            grid_dim: (blocks.min(cap) as u32, 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    /// Copies point columns to the device. `values` is needed for every reduction except
    /// count; for count it restricts the count to points with a non-NaN value.
    pub fn upload<T: Float>(
        &self,
        x: &[T],
        y: &[T],
        values: Option<&[T]>,
    ) -> Result<Points<T>, Error> {
        check_len("y", y.len(), x.len())?;
        if let Some(v) = values {
            check_len("values", v.len(), x.len())?;
        }
        let columns = 2 + values.is_some() as usize;
        self.check_memory("the point columns", columns * x.len() * size_of::<T>())?;
        let start = Instant::now();
        let xs = self.stream.clone_htod(x)?;
        let ys = self.stream.clone_htod(y)?;
        let vs = values.map(|v| self.stream.clone_htod(v)).transpose()?;
        self.stream.synchronize()?;
        Ok(Points {
            x: xs,
            y: ys,
            values: vs,
            n: x.len(),
            upload_time: start.elapsed(),
        })
    }

    /// Copies category codes to the device, one per point.
    pub fn upload_codes(&self, codes: &[i32]) -> Result<Codes, Error> {
        self.check_memory("the category codes", std::mem::size_of_val(codes))?;
        let start = Instant::now();
        let data = self.stream.clone_htod(codes)?;
        self.stream.synchronize()?;
        Ok(Codes {
            data,
            upload_time: start.elapsed(),
        })
    }

    /// Runs `launch(params, range)` for each chunk of at most [`chunk_size`] points.
    fn chunked(
        &self,
        n: usize,
        mut params: Params,
        mut launch: impl FnMut(&Params, std::ops::Range<usize>, LaunchConfig) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let chunk = chunk_size();
        for start in (0..n).step_by(chunk) {
            let end = (start + chunk).min(n);
            params.n = (end - start) as u32;
            launch(&params, start..end, self.launch_config(end - start))?;
        }
        Ok(())
    }

    /// Aggregates uploaded points onto `canvas`. Matches [`datashader_core::aggregate`]:
    /// `Count` gives [`Output::U32`], the others [`Output::F64`] with NaN for empty cells.
    pub fn aggregate<T: Float>(
        &self,
        red: Reduction,
        points: &Points<T>,
        canvas: &Canvas,
    ) -> Result<(Grid, Timings), Error> {
        if red.needs_values() && points.values.is_none() {
            return Err(datashader_core::Error::MissingValues(red).into());
        }
        let cells = cells(canvas, 1)?;
        let k = &self.typed[T::SUFFIX];
        let params = Params::new(canvas, points.values.is_some(), 0);
        let vs = points.values.as_ref().unwrap_or(&points.x);
        let start = Instant::now();
        let data = match red {
            Reduction::Count => {
                self.check_memory("the count grid", cells * 4)?;
                let mut out = self.stream.alloc_zeros::<u32>(cells)?;
                self.chunked(points.n, params, |p, r, cfg| {
                    let (x, y, v) = (
                        points.x.slice(r.clone()),
                        points.y.slice(r.clone()),
                        vs.slice(r),
                    );
                    let mut b = self.stream.launch_builder(&k.count);
                    b.arg(&x).arg(&y).arg(&v).arg(&mut out).arg(p);
                    unsafe { b.launch(cfg) }?;
                    Ok(())
                })?;
                Acc::U32(out)
            }
            Reduction::Sum | Reduction::Mean => {
                self.check_memory("the sum grid", cells * 24)?;
                let mut acc = self.stream.alloc_zeros::<f64>(cells * 2)?;
                self.chunked(points.n, params, |p, r, cfg| {
                    let (x, y, v) = (
                        points.x.slice(r.clone()),
                        points.y.slice(r.clone()),
                        vs.slice(r),
                    );
                    let mut b = self.stream.launch_builder(&k.sum);
                    b.arg(&x).arg(&y).arg(&v).arg(&mut acc).arg(p);
                    unsafe { b.launch(cfg) }?;
                    Ok(())
                })?;
                let mean = (red == Reduction::Mean) as u32;
                let cells32 = cells as u32;
                // SAFETY: finish_sum writes every cell.
                let mut out = unsafe { self.stream.alloc::<f64>(cells) }?;
                let mut b = self.stream.launch_builder(&self.finish_sum);
                b.arg(&acc).arg(&mut out).arg(&cells32).arg(&mean);
                unsafe { b.launch(self.launch_config(cells)) }?;
                Acc::F64(out)
            }
            Reduction::Min | Reduction::Max => {
                self.check_memory("the min/max grid", cells * 8)?;
                let (func, empty) = match red {
                    Reduction::Min => (&k.min, u64::MAX),
                    _ => (&k.max, 0u64),
                };
                // SAFETY: filled by fill_u64 below before any read.
                let mut keys = unsafe { self.stream.alloc::<u64>(cells) }?;
                let cells32 = cells as u32;
                let mut b = self.stream.launch_builder(&self.fill_u64);
                b.arg(&mut keys).arg(&empty).arg(&cells32);
                unsafe { b.launch(self.launch_config(cells)) }?;
                self.chunked(points.n, params, |p, r, cfg| {
                    let (x, y, v) = (
                        points.x.slice(r.clone()),
                        points.y.slice(r.clone()),
                        vs.slice(r),
                    );
                    let mut b = self.stream.launch_builder(func);
                    b.arg(&x).arg(&y).arg(&v).arg(&mut keys).arg(p);
                    unsafe { b.launch(cfg) }?;
                    Ok(())
                })?;
                let mut b = self.stream.launch_builder(&self.finish_minmax);
                b.arg(&mut keys).arg(&empty).arg(&cells32);
                unsafe { b.launch(self.launch_config(cells)) }?;
                Acc::U64(keys)
            }
        };
        self.stream.synchronize()?;
        let aggregate = start.elapsed();
        let start = Instant::now();
        let data = match data {
            Acc::U32(d) => Output::U32(self.stream.clone_dtoh(&d)?),
            Acc::F64(d) => Output::F64(self.stream.clone_dtoh(&d)?),
            Acc::U64(d) => Output::F64(
                self.stream
                    .clone_dtoh(&d)?
                    .into_iter()
                    .map(f64::from_bits)
                    .collect(),
            ),
        };
        let readback = start.elapsed();
        let grid = Grid {
            data,
            height: canvas.height(),
            width: canvas.width(),
        };
        Ok((
            grid,
            Timings {
                aggregate,
                readback,
            },
        ))
    }

    /// Counts uploaded points per category, like [`datashader_core::count_cat`]. Codes
    /// outside `0..ncat` are skipped.
    pub fn count_cat<T: Float>(
        &self,
        points: &Points<T>,
        codes: &Codes,
        ncat: usize,
        canvas: &Canvas,
    ) -> Result<(CategoricalGrid, Timings), Error> {
        check_len("codes", codes.data.len(), points.n)?;
        let total = cells(canvas, ncat)?;
        let ncat32 =
            u32::try_from(ncat).map_err(|_| Error::TooLarge("too many categories".into()))?;
        let bytes = total
            .checked_mul(4)
            .ok_or_else(|| Error::TooLarge("categorical grid size overflows".into()))?;
        self.check_memory("the categorical grid", bytes)?;
        let k = &self.typed[T::SUFFIX];
        let start = Instant::now();
        let mut out = self.stream.alloc_zeros::<u32>(total)?;
        let params = Params::new(canvas, false, ncat32);
        self.chunked(points.n, params, |p, r, cfg| {
            let x: CudaView<T> = points.x.slice(r.clone());
            let y = points.y.slice(r.clone());
            let c = codes.data.slice(r);
            let mut b = self.stream.launch_builder(&k.count_cat);
            b.arg(&x).arg(&y).arg(&c).arg(&mut out).arg(p);
            unsafe { b.launch(cfg) }?;
            Ok(())
        })?;
        self.stream.synchronize()?;
        let aggregate = start.elapsed();
        let start = Instant::now();
        let data = self.stream.clone_dtoh(&out)?;
        let readback = start.elapsed();
        let grid = CategoricalGrid {
            data,
            height: canvas.height(),
            width: canvas.width(),
            ncat,
        };
        Ok((
            grid,
            Timings {
                aggregate,
                readback,
            },
        ))
    }
}

enum Acc {
    U32(CudaSlice<u32>),
    F64(CudaSlice<f64>),
    U64(CudaSlice<u64>),
}

/// Grid cells times `per_cell`, refused if a kernel's 32-bit cell index could overflow.
fn cells(canvas: &Canvas, per_cell: usize) -> Result<usize, Error> {
    let cells = canvas.cells();
    if cells > u32::MAX as usize {
        return Err(Error::TooLarge(format!(
            "a canvas of {cells} cells exceeds the 32-bit cell index"
        )));
    }
    cells
        .checked_mul(per_cell)
        .ok_or_else(|| Error::TooLarge("categorical grid size overflows".into()))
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

/// Point columns resident on the device.
pub struct Points<T: Float> {
    x: CudaSlice<T>,
    y: CudaSlice<T>,
    values: Option<CudaSlice<T>>,
    n: usize,
    /// Host to device copy time, including the synchronize.
    pub upload_time: Duration,
}

impl<T: Float> Points<T> {
    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}

/// Category codes resident on the device.
pub struct Codes {
    data: CudaSlice<i32>,
    /// Host to device copy time, including the synchronize.
    pub upload_time: Duration,
}

/// Wall-clock times of one call, each ending in a stream synchronize.
#[derive(Clone, Copy, Debug, Default)]
pub struct Timings {
    /// Allocating and initializing the grid, the kernels and the finishing pass.
    pub aggregate: Duration,
    /// Device to host copy of the finished grid.
    pub readback: Duration,
}

static MEMORY_LIMIT: AtomicUsize = AtomicUsize::new(2 << 30);

/// Sets the limit checked before every allocation, see [`memory_limit`].
pub fn set_memory_limit(bytes: usize) {
    MEMORY_LIMIT.store(bytes, Ordering::Relaxed);
}

/// Most device memory a single allocation request may take; 2 GiB by default.
pub fn memory_limit() -> usize {
    MEMORY_LIMIT.load(Ordering::Relaxed)
}

/// Largest number of points per kernel launch.
pub const MAX_CHUNK: usize = 1 << 30;
static CHUNK: AtomicUsize = AtomicUsize::new(1 << 24);

/// Sets the points per launch, clamped to `1..=MAX_CHUNK`.
pub fn set_chunk(points: usize) {
    CHUNK.store(points.clamp(1, MAX_CHUNK), Ordering::Relaxed);
}

/// Points per kernel launch; 2^24 by default.
pub fn chunk_size() -> usize {
    CHUNK.load(Ordering::Relaxed)
}

/// Uploads, aggregates and reads back in one call. See [`Gpu::aggregate`].
pub fn aggregate<T: Float>(
    red: Reduction,
    x: &[T],
    y: &[T],
    values: Option<&[T]>,
    canvas: &Canvas,
) -> Result<Grid, Error> {
    let gpu = Gpu::get()?;
    let points = gpu.upload(x, y, values)?;
    Ok(gpu.aggregate(red, &points, canvas)?.0)
}

/// Uploads, counts per category and reads back in one call. See [`Gpu::count_cat`].
pub fn count_cat<T: Float>(
    x: &[T],
    y: &[T],
    codes: &[i32],
    ncat: usize,
    canvas: &Canvas,
) -> Result<CategoricalGrid, Error> {
    let gpu = Gpu::get()?;
    check_len("codes", codes.len(), x.len())?;
    let points = gpu.upload(x, y, None)?;
    let codes = gpu.upload_codes(codes)?;
    Ok(gpu.count_cat(&points, &codes, ncat, canvas)?.0)
}
