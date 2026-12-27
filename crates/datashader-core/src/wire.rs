//! The aggregate wire format: a 96-byte little-endian header and a filtered, compressed
//! payload. It is what a server sends to a browser that shades the aggregate itself, and the
//! decoders in datashader-js and `datashader_rs` read the same bytes. The full layout is in
//! `docs/aggregate-wire-format.md`.
//!
//! ```
//! use datashader_core::wire::{decode, encode, DataRef, EncodeOptions, Meta, WireReduction};
//!
//! let counts = [0_u32, 3, 0, 7, 1, 0];
//! let meta = Meta::grid(WireReduction::Count, 3, 2, (0.0, 1.0), (0.0, 2.0));
//! let bytes = encode(&meta, DataRef::U32(&counts), &EncodeOptions::default()).unwrap();
//! let decoded = decode(&bytes).unwrap();
//! assert_eq!(decoded.header.span, (1.0, 7.0));
//! assert_eq!(decoded.data.as_u32(), Some(&counts[..]));
//! ```

use std::borrow::Cow;
use std::fmt;
use std::io::{Read, Write};

use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;

pub const MAGIC: [u8; 4] = *b"DSAG";
pub const VERSION: u16 = 1;
pub const HEADER_BYTES: usize = 96;

/// Delta filter: each u32 minus the one `stride` elements earlier (wrapping), with
/// `stride = max(ncat, 1)`, so count_cat deltas compare the same category across pixels.
pub const FILTER_DELTA: u8 = 1;
/// Byte shuffle: byte `b` of element `i` moves to `b * n + i`.
pub const FILTER_SHUFFLE: u8 = 2;

/// Decoded payloads above this size are rejected before anything is allocated, so a
/// corrupt or hostile header cannot ask for an unbounded buffer. 2 GiB covers a 16k x 16k
/// float64 grid.
pub const MAX_RAW_BYTES: u64 = 1 << 31;

macro_rules! code_enum {
    ($(#[$m:meta])* $name:ident { $($(#[$vm:meta])* $var:ident = $code:literal => $label:literal),* $(,)? }) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum $name { $($(#[$vm])* $var),* }

        impl $name {
            pub const ALL: &'static [Self] = &[$(Self::$var),*];

            pub fn code(self) -> u8 {
                match self { $(Self::$var => $code),* }
            }

            pub fn from_code(code: u8) -> Option<Self> {
                match code { $($code => Some(Self::$var),)* _ => None }
            }

            pub fn name(self) -> &'static str {
                match self { $(Self::$var => $label),* }
            }

            pub fn from_name(name: &str) -> Option<Self> {
                Self::ALL.iter().copied().find(|v| v.name() == name)
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.name())
            }
        }
    };
}

code_enum! {
    /// The reduction that produced the aggregate.
    WireReduction {
        Count = 0 => "count",
        Sum = 1 => "sum",
        Min = 2 => "min",
        Max = 3 => "max",
        Mean = 4 => "mean",
        CountCat = 5 => "count_cat",
        Entropy = 6 => "entropy",
        Purity = 7 => "purity",
        /// [`SummaryKind::Predominance`](crate::mixing::SummaryKind) of a count_cat
        /// aggregate: `ncat` is the number of categories and the u32 payload holds three
        /// planes, the totals, the totals minus the largest counts and the dominant categories.
        Predominance = 8 => "predominance",
        /// [`SummaryKind::Entropy`](crate::mixing::SummaryKind): two u32 planes, the totals and
        /// the entropies in 12 bits.
        EntropyCount = 9 => "entropy_count",
        /// [`ColorSumGrid`](crate::color_sum::ColorSumGrid) of a count_cat aggregate: `ncat`
        /// is the number of categories and the u32 payload holds four planes, the totals and
        /// the sums of the red, green and blue components of the category colours.
        ColorSum = 10 => "color_sum",
    }
}

code_enum! {
    /// Element type of the payload.
    Dtype {
        U32 = 0 => "uint32",
        F32 = 1 => "float32",
        F64 = 2 => "float64",
    }
}

code_enum! {
    /// How the filtered payload is compressed.
    Codec {
        None = 0 => "none",
        /// zlib-wrapped deflate (RFC 1950), what `DecompressionStream('deflate')` reads.
        Deflate = 1 => "deflate",
        /// Zstandard stream (RFC 8878), one or more frames.
        Zstd = 2 => "zstd",
    }
}

impl Dtype {
    pub fn size(self) -> usize {
        match self {
            Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }
}

impl From<crate::Reduction> for WireReduction {
    fn from(r: crate::Reduction) -> Self {
        match r {
            crate::Reduction::Count => Self::Count,
            crate::Reduction::Sum => Self::Sum,
            crate::Reduction::Min => Self::Min,
            crate::Reduction::Max => Self::Max,
            crate::Reduction::Mean => Self::Mean,
        }
    }
}

/// What the encoder is told about an aggregate besides its values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Meta {
    pub reduction: WireReduction,
    pub width: u32,
    pub height: u32,
    /// 0 for a `(height, width)` grid, or the number of categories for `count_cat` and planar
    /// reductions (summaries and colour sums).
    pub ncat: u32,
    /// Request id, echoed back so a client can drop stale responses.
    pub id: u64,
    pub x_range: (f64, f64),
    pub y_range: (f64, f64),
}

impl Meta {
    pub fn grid(
        reduction: WireReduction,
        width: u32,
        height: u32,
        x_range: (f64, f64),
        y_range: (f64, f64),
    ) -> Self {
        Self {
            reduction,
            width,
            height,
            ncat: 0,
            id: 0,
            x_range,
            y_range,
        }
    }

    fn cells(&self) -> Option<u64> {
        self.reduction.cells(self.width, self.height, self.ncat)
    }
}

impl WireReduction {
    fn cells(self, width: u32, height: u32, ncat: u32) -> Option<u64> {
        (width as u64)
            .checked_mul(height as u64)?
            .checked_mul(self.values_per_pixel(ncat))
    }
    /// Payload elements per pixel: `ncat` for count_cat, the plane count for summaries and colour
    /// sums, otherwise 1.
    pub fn values_per_pixel(self, ncat: u32) -> u64 {
        match self.planes() {
            Some(planes) => planes as u64,
            None => ncat.max(1) as u64,
        }
    }

    /// The planes of a planar reduction (a summary or colour sums), each `height * width`
    /// u32 values with the totals first; None for the others.
    pub fn planes(self) -> Option<usize> {
        match self {
            Self::ColorSum => Some(crate::color_sum::COLOR_SUM_PLANES),
            _ => self.summary().map(|kind| kind.planes()),
        }
    }

    /// The summary this reduction carries, if it is one.
    pub fn summary(self) -> Option<crate::mixing::SummaryKind> {
        match self {
            Self::Predominance => Some(crate::mixing::SummaryKind::Predominance),
            Self::EntropyCount => Some(crate::mixing::SummaryKind::Entropy),
            _ => None,
        }
    }

    /// Whether `ncat` is the number of categories (positive) rather than 0.
    pub fn has_categories(self) -> bool {
        self == Self::CountCat || self.planes().is_some()
    }
}

fn check_ncat(reduction: WireReduction, ncat: u32) -> Result<(), String> {
    if reduction.has_categories() != (ncat > 0) {
        return Err(
            "ncat must be positive for count_cat, summaries and colour sums and 0 otherwise".into(),
        );
    }
    if reduction.summary().is_some() && ncat as usize > crate::mixing::SUMMARY_MAX_CATEGORIES {
        return Err(format!(
            "a summary holds at most {} categories, got {ncat}",
            crate::mixing::SUMMARY_MAX_CATEGORIES
        ));
    }
    Ok(())
}

/// A decoded header.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Header {
    pub version: u16,
    pub header_bytes: u16,
    pub reduction: WireReduction,
    pub dtype: Dtype,
    pub codec: Codec,
    pub filters: u8,
    pub width: u32,
    pub height: u32,
    pub ncat: u32,
    pub id: u64,
    pub x_range: (f64, f64),
    pub y_range: (f64, f64),
    /// Smallest and largest value over non-empty cells (count > 0, or not NaN); for
    /// count_cat over the per-pixel totals. NaN when every cell is empty.
    pub span: (f64, f64),
    pub raw_bytes: u64,
    pub payload_bytes: u64,
}

impl Header {
    /// `[height, width]`, `[height, width, ncat]` for `count_cat`, or `[planes, height, width]`
    /// for a planar reduction (summary or colour sums).
    pub fn shape(&self) -> Vec<usize> {
        if let Some(planes) = self.reduction.planes() {
            return vec![planes, self.height as usize, self.width as usize];
        }
        let mut s = vec![self.height as usize, self.width as usize];
        if self.ncat > 0 {
            s.push(self.ncat as usize);
        }
        s
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DataRef<'a> {
    U32(&'a [u32]),
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl<'a> DataRef<'a> {
    pub fn dtype(&self) -> Dtype {
        match self {
            Self::U32(_) => Dtype::U32,
            Self::F32(_) => Dtype::F32,
            Self::F64(_) => Dtype::F64,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::U32(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[cfg(feature = "parallel")]
    fn slice(self, r: std::ops::Range<usize>) -> Self {
        match self {
            Self::U32(v) => Self::U32(&v[r]),
            Self::F32(v) => Self::F32(&v[r]),
            Self::F64(v) => Self::F64(&v[r]),
        }
    }

    /// The values as little-endian bytes, borrowed where that is the memory layout.
    fn le_bytes(self) -> Cow<'a, [u8]> {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: u32, f32 and f64 have no padding, every byte is a valid u8 and u8 has
            // alignment 1, so the middle slice is the whole input.
            let bytes = match self {
                Self::U32(v) => unsafe { v.align_to::<u8>().1 },
                Self::F32(v) => unsafe { v.align_to::<u8>().1 },
                Self::F64(v) => unsafe { v.align_to::<u8>().1 },
            };
            Cow::Borrowed(bytes)
        }
        #[cfg(not(target_endian = "little"))]
        Cow::Owned(self.to_le_bytes())
    }

    fn to_le_bytes(self) -> Vec<u8> {
        fn copy<const N: usize, T: Copy>(v: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
            let mut out = vec![0u8; v.len() * N];
            for (dst, &x) in out.chunks_exact_mut(N).zip(v) {
                dst.copy_from_slice(&f(x));
            }
            out
        }
        match self {
            Self::U32(v) => copy(v, u32::to_le_bytes),
            Self::F32(v) => copy(v, f32::to_le_bytes),
            Self::F64(v) => copy(v, f64::to_le_bytes),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    U32(Vec<u32>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl Data {
    pub fn as_ref(&self) -> DataRef<'_> {
        match self {
            Self::U32(v) => DataRef::U32(v),
            Self::F32(v) => DataRef::F32(v),
            Self::F64(v) => DataRef::F64(v),
        }
    }

    pub fn as_u32(&self) -> Option<&[u32]> {
        match self {
            Self::U32(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            Self::F32(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<&[f64]> {
        match self {
            Self::F64(v) => Some(v),
            _ => None,
        }
    }

    fn from_le_bytes(dtype: Dtype, bytes: &[u8]) -> Self {
        match dtype {
            Dtype::U32 => Self::U32(
                bytes
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            ),
            Dtype::F32 => Self::F32(
                bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            ),
            Dtype::F64 => Self::F64(
                bytes
                    .chunks_exact(8)
                    .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodeOptions {
    pub codec: Codec,
    /// Compression level: 0-9 for deflate, 0-22 for zstd (0 uses zstd's default, 3).
    /// [`Codec::default_level`] gives the level [`EncodeOptions::new`] picks.
    pub level: u32,
    /// Filter bitmask; `None` picks [`EncodeOptions::default_filters`].
    pub filters: Option<u8>,
}

impl Codec {
    /// The default compression level. Deflate uses 2: zlib-rs's level 1 is zlib-ng's quick
    /// strategy, which writes aggregates 12% to over 2x larger than level 2 for a small time saving.
    pub fn default_level(self) -> u32 {
        match self {
            Codec::None => 0,
            Codec::Deflate => 2,
            Codec::Zstd => 1,
        }
    }
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self::new(Codec::Deflate)
    }
}

impl EncodeOptions {
    /// `codec` at its [`Codec::default_level`] with the default filters.
    pub fn new(codec: Codec) -> Self {
        Self {
            codec,
            level: codec.default_level(),
            filters: None,
        }
    }

    /// Byte shuffle for every dtype. On sparse count grids delta makes deflate output 1.5-3x
    /// larger (it turns runs of zeros into noise at every edge), so it is opt-in.
    pub fn default_filters(_dtype: Dtype) -> u8 {
        FILTER_SHUFFLE
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Decoded {
    pub header: Header,
    pub data: Data,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WireError {
    /// The values do not have `width * height * values_per_pixel(ncat)` elements.
    LengthMismatch { len: u64, expected: u64 },
    /// An unsupported combination of reduction, dtype, `ncat` or filters (for example,
    /// non-u32 counts, unknown filter bits, delta on non-u32 or planar reductions, or an
    /// out-of-range `ncat`).
    InvalidCombination(String),
    /// The buffer is not an aggregate this decoder can read.
    Invalid(String),
    /// The decoded payload would exceed [`MAX_RAW_BYTES`].
    TooLarge(u64),
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { len, expected } => {
                write!(f, "aggregate has {len} values, expected {expected}")
            }
            Self::InvalidCombination(msg) | Self::Invalid(msg) => f.write_str(msg),
            Self::TooLarge(n) => write!(
                f,
                "aggregate payload of {n} bytes exceeds the limit of {MAX_RAW_BYTES}"
            ),
        }
    }
}

impl std::error::Error for WireError {}

fn check_combination(reduction: WireReduction, dtype: Dtype, filters: u8) -> Result<(), WireError> {
    let counts = matches!(reduction, WireReduction::Count | WireReduction::CountCat)
        || reduction.planes().is_some();
    if counts != (dtype == Dtype::U32) {
        return Err(WireError::InvalidCombination(format!(
            "{reduction} aggregates cannot be {dtype}"
        )));
    }
    if filters & !(FILTER_DELTA | FILTER_SHUFFLE) != 0 {
        return Err(WireError::InvalidCombination(format!(
            "unknown filter bits {filters:#04x}"
        )));
    }
    if filters & FILTER_DELTA != 0 && dtype != Dtype::U32 {
        return Err(WireError::InvalidCombination(
            "the delta filter only applies to uint32".into(),
        ));
    }
    if filters & FILTER_DELTA != 0 && reduction.planes().is_some() {
        return Err(WireError::InvalidCombination(
            "the delta filter does not apply to a summary or colour sums".into(),
        ));
    }
    Ok(())
}

/// Smallest and largest non-empty value; see [`Header::span`].
pub fn span(data: DataRef<'_>, ncat: u32) -> (f64, f64) {
    #[cfg(feature = "parallel")]
    if data.len() * data.dtype().size() >= PAR_BYTES && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        // Blocks of whole pixels, so count_cat totals are not split.
        let block = (1 << 16) * ncat.max(1) as usize;
        let parts: Vec<(f64, f64)> = (0..data.len().div_ceil(block))
            .into_par_iter()
            .map(|i| {
                let r = i * block..((i + 1) * block).min(data.len());
                span_serial(data.slice(r), ncat)
            })
            .collect();
        return parts
            .into_iter()
            .fold((f64::NAN, f64::NAN), |(lo, hi), (a, b)| {
                (lo.min(a), hi.max(b))
            });
    }
    span_serial(data, ncat)
}

fn span_serial(data: DataRef<'_>, ncat: u32) -> (f64, f64) {
    fn fold(it: impl Iterator<Item = f64>) -> (f64, f64) {
        it.fold((f64::NAN, f64::NAN), |(lo, hi), v| (lo.min(v), hi.max(v)))
    }
    match data {
        DataRef::U32(v) if ncat > 0 => fold(
            v.chunks_exact(ncat as usize)
                .map(|px| px.iter().map(|&c| c as u64).sum::<u64>())
                .filter(|&t| t > 0)
                .map(|t| t as f64),
        ),
        DataRef::U32(v) => fold(v.iter().filter(|&&c| c > 0).map(|&c| c as f64)),
        DataRef::F32(v) => fold(v.iter().filter(|x| !x.is_nan()).map(|&x| x as f64)),
        DataRef::F64(v) => fold(v.iter().copied().filter(|x| !x.is_nan())),
    }
}

fn delta_encode(v: &[u32], stride: usize) -> Vec<u32> {
    let mut out = v.to_vec();
    for i in (stride..v.len()).rev() {
        out[i] = v[i].wrapping_sub(v[i - stride]);
    }
    out
}

fn delta_decode(v: &mut [u32], stride: usize) {
    for i in stride..v.len() {
        v[i] = v[i].wrapping_add(v[i - stride]);
    }
}

// One pass per byte plane with sequential writes; with N a constant the compiler drops the
// bounds checks and vectorizes, several times faster than one pass scattering every byte.
fn shuffle_n<const N: usize>(bytes: &[u8]) -> Vec<u8> {
    let n = bytes.len() / N;
    let mut out = vec![0u8; bytes.len()];
    if n == 0 {
        return out;
    }
    #[cfg(feature = "parallel")]
    if bytes.len() >= PAR_BYTES && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        const BLOCK: usize = 1 << 16;
        out.par_chunks_exact_mut(n)
            .enumerate()
            .for_each(|(b, plane)| {
                plane
                    .par_chunks_mut(BLOCK)
                    .zip(bytes.par_chunks(BLOCK * N))
                    .for_each(|(dst, src)| {
                        for (d, elem) in dst.iter_mut().zip(src.chunks_exact(N)) {
                            *d = elem[b];
                        }
                    })
            });
        return out;
    }
    for (b, plane) in out.chunks_exact_mut(n).enumerate() {
        for (dst, elem) in plane.iter_mut().zip(bytes.chunks_exact(N)) {
            *dst = elem[b];
        }
    }
    out
}

fn unshuffle_n<const N: usize>(bytes: &[u8]) -> Vec<u8> {
    let n = bytes.len() / N;
    let mut out = vec![0u8; bytes.len()];
    if n == 0 {
        return out;
    }
    for (b, plane) in bytes.chunks_exact(n).enumerate() {
        for (elem, &src) in out.chunks_exact_mut(N).zip(plane) {
            elem[b] = src;
        }
    }
    out
}

fn shuffle(bytes: &[u8], size: usize) -> Vec<u8> {
    match size {
        4 => shuffle_n::<4>(bytes),
        8 => shuffle_n::<8>(bytes),
        _ => unreachable!("dtype sizes are 4 or 8"),
    }
}

fn unshuffle(bytes: &[u8], size: usize) -> Vec<u8> {
    match size {
        4 => unshuffle_n::<4>(bytes),
        8 => unshuffle_n::<8>(bytes),
        _ => unreachable!("dtype sizes are 4 or 8"),
    }
}

/// Payloads from this size on are shuffled and compressed on the rayon pool.
#[cfg(feature = "parallel")]
const PAR_BYTES: usize = 4 << 20;
/// Input bytes per independently compressed piece of a parallel deflate.
#[cfg(feature = "parallel")]
const DEFLATE_PIECE: usize = 1 << 20;

/// A zlib stream of `raw`.
///
/// Large payloads are compressed as pigz does: pieces of [`DEFLATE_PIECE`] bytes are deflated
/// on their own, each ending in a sync flush so they concatenate into one raw deflate stream,
/// and their Adler-32 checksums are combined. Any zlib reader decodes the result; pieces
/// don't share a dictionary, which costs a little ratio.
fn deflate(raw: &[u8], level: u32) -> Vec<u8> {
    #[cfg(feature = "parallel")]
    if raw.len() >= PAR_BYTES && rayon::current_num_threads() > 1 {
        if let Some(out) = deflate_par(raw, level) {
            return out;
        }
    }
    let mut enc = ZlibEncoder::new(Vec::with_capacity(raw.len() / 4), Compression::new(level));
    enc.write_all(raw).expect("writing to a Vec cannot fail");
    enc.finish().expect("writing to a Vec cannot fail")
}

/// One piece of a parallel deflate as raw deflate bytes, ending in a sync flush (or the final
/// block when `last`), or None if the encoder didn't finish it in a single call.
///
/// The output buffer is sized past the worst-case expansion so one call always completes:
/// resuming a sync flush after the buffer filled up mid-flush is where backends have lost
/// output (miniz_oxide did), so a piece that needs a second call falls back to serial. The
/// worst case is not the stored-block bound: zlib-rs's level 1 (zlib-ng's quick strategy)
/// writes incompressible bytes as fixed-Huffman literals, 9 bits for the bytes 144-255, so
/// 1 MiB of random bytes takes about 1.05 MiB and at most 9/8 of the input.
#[cfg(feature = "parallel")]
fn deflate_piece(piece: &[u8], level: u32, last: bool) -> Option<Vec<u8>> {
    use flate2::{Compress, FlushCompress, Status};

    let flush = if last {
        FlushCompress::Finish
    } else {
        FlushCompress::Sync
    };
    let mut c = Compress::new(Compression::new(level), false);
    // 9 bits per fixed-Huffman literal, plus block headers and the flush.
    let mut out = Vec::with_capacity(piece.len() + piece.len() / 8 + piece.len() / 1024 + 1024);
    let status = c.compress_vec(piece, &mut out, flush).ok()?;
    let complete = c.total_in() as usize == piece.len()
        && out.len() < out.capacity()
        && if last {
            status == Status::StreamEnd
        } else {
            out.ends_with(&[0, 0, 0xff, 0xff])
        };
    complete.then(|| {
        out.shrink_to_fit();
        out
    })
}

/// [`deflate`] on the rayon pool, or None if a piece didn't compress in one call.
#[cfg(feature = "parallel")]
fn deflate_par(raw: &[u8], level: u32) -> Option<Vec<u8>> {
    use rayon::prelude::*;

    let pieces = raw.len().div_ceil(DEFLATE_PIECE);
    let parts: Vec<(Vec<u8>, u32)> = raw
        .par_chunks(DEFLATE_PIECE)
        .enumerate()
        .map(|(i, piece)| {
            Some((
                deflate_piece(piece, level, i + 1 == pieces)?,
                adler32(piece),
            ))
        })
        .collect::<Option<_>>()?;
    let mut out = Vec::with_capacity(6 + parts.iter().map(|p| p.0.len()).sum::<usize>());
    // CMF: deflate with a 32 KiB window; FLG makes CMF * 256 + FLG a multiple of 31.
    out.extend_from_slice(&[0x78, 0x01]);
    let mut sum = 1u32;
    for (i, (bytes, piece_sum)) in parts.iter().enumerate() {
        out.extend_from_slice(bytes);
        let len = (raw.len() - i * DEFLATE_PIECE).min(DEFLATE_PIECE);
        sum = adler32_combine(sum, *piece_sum, len as u64);
    }
    out.extend_from_slice(&sum.to_be_bytes());
    Some(out)
}

#[cfg(feature = "parallel")]
const ADLER_BASE: u32 = 65521;

#[cfg(feature = "parallel")]
fn adler32(bytes: &[u8]) -> u32 {
    // 5552 is the most bytes before the sums can overflow a u32 (zlib's NMAX).
    let (mut a, mut b) = (1u32, 0u32);
    for block in bytes.chunks(5552) {
        for &x in block {
            a += x as u32;
            b += a;
        }
        a %= ADLER_BASE;
        b %= ADLER_BASE;
    }
    (b << 16) | a
}

/// The Adler-32 of two byte strings joined, from their checksums and the second's length
/// (zlib's adler32_combine).
#[cfg(feature = "parallel")]
fn adler32_combine(first: u32, second: u32, len2: u64) -> u32 {
    let base = ADLER_BASE as u64;
    let rem = len2 % base;
    let (a1, b1) = ((first & 0xffff) as u64, (first >> 16) as u64);
    let (a2, b2) = ((second & 0xffff) as u64, (second >> 16) as u64);
    let a = (a1 + a2 + base - 1) % base;
    let b = (rem * a1 % base + b1 + b2 + base - rem) % base;
    ((b << 16) | a) as u32
}

/// Input bytes per independently compressed piece of a parallel zstd stream.
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
const ZSTD_PIECE: usize = 2 << 20;

/// A Zstandard stream (RFC 8878) of `raw`.
///
/// Large payloads are compressed as independent concatenated frames on the rayon pool, which
/// any RFC 8878 decoder (including `zstd` and `ruzstd`) reads as one stream.
#[cfg(not(target_arch = "wasm32"))]
fn zstd_compress(raw: &[u8], level: u32) -> Vec<u8> {
    let level = level.min(22) as i32;
    #[cfg(feature = "parallel")]
    if raw.len() >= PAR_BYTES && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        let parts: Vec<Vec<u8>> = raw
            .par_chunks(ZSTD_PIECE)
            .map(|piece| zstd::bulk::compress(piece, level).expect("zstd compression failed"))
            .collect();
        let total: usize = parts.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for part in parts {
            out.extend_from_slice(&part);
        }
        return out;
    }
    zstd::bulk::compress(raw, level).expect("zstd compression failed")
}

/// On wasm32 the pure-Rust encoder has a single level, whatever `level` asks for.
#[cfg(target_arch = "wasm32")]
fn zstd_compress(raw: &[u8], _level: u32) -> Vec<u8> {
    ruzstd::encoding::compress_to_vec(raw, ruzstd::encoding::CompressionLevel::Fastest)
}

#[cfg(not(target_arch = "wasm32"))]
fn zstd_decompress(payload: &[u8], expected: usize) -> Result<Vec<u8>, WireError> {
    if payload.is_empty() {
        return Err(invalid("corrupt zstd payload: empty stream"));
    }
    let mut dec = zstd::stream::read::Decoder::new(payload)
        .map_err(|e| invalid(format!("corrupt zstd payload: {e}")))?;
    let mut out = vec![0u8; expected];
    let mut written = 0;
    crate::zstd_decode::read_bounded(&mut dec, &mut out, &mut written).map_err(invalid)?;
    if written != expected {
        return Err(invalid(format!(
            "payload decodes to {written} bytes, expected {expected}"
        )));
    }
    Ok(out)
}

#[cfg(target_arch = "wasm32")]
fn zstd_decompress(payload: &[u8], expected: usize) -> Result<Vec<u8>, WireError> {
    crate::zstd_decode::decompress_zstd(payload, expected).map_err(invalid)
}

/// Encodes an aggregate. `data` is row-major `(height, width)` or `(height, width, ncat)`.
pub fn encode(
    meta: &Meta,
    data: DataRef<'_>,
    options: &EncodeOptions,
) -> Result<Vec<u8>, WireError> {
    let dtype = data.dtype();
    let filters = options
        .filters
        .unwrap_or_else(|| EncodeOptions::default_filters(dtype));
    check_combination(meta.reduction, dtype, filters)?;
    check_ncat(meta.reduction, meta.ncat).map_err(WireError::InvalidCombination)?;
    let expected = meta.cells().ok_or(WireError::TooLarge(u64::MAX))?;
    if data.len() as u64 != expected {
        return Err(WireError::LengthMismatch {
            len: data.len() as u64,
            expected,
        });
    }
    let raw_bytes = expected * dtype.size() as u64;
    if raw_bytes > MAX_RAW_BYTES {
        return Err(WireError::TooLarge(raw_bytes));
    }

    let mut raw = match data {
        DataRef::U32(v) if filters & FILTER_DELTA != 0 => {
            Cow::Owned(DataRef::U32(&delta_encode(v, meta.ncat.max(1) as usize)).to_le_bytes())
        }
        d => d.le_bytes(),
    };
    if filters & FILTER_SHUFFLE != 0 {
        raw = Cow::Owned(shuffle(&raw, dtype.size()));
    }
    let payload = match options.codec {
        Codec::None => raw.into_owned(),
        Codec::Deflate => deflate(&raw, options.level.min(9)),
        Codec::Zstd => zstd_compress(&raw, options.level),
    };

    let (lo, hi) = match data {
        // The span of the totals, which come first.
        DataRef::U32(v) if meta.reduction.planes().is_some() => {
            let n = meta.width as usize * meta.height as usize;
            span(DataRef::U32(&v[..n]), 0)
        }
        d => span(d, meta.ncat),
    };
    let mut out = Vec::with_capacity(HEADER_BYTES + payload.len());
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(HEADER_BYTES as u16).to_le_bytes());
    out.extend_from_slice(&[
        meta.reduction.code(),
        dtype.code(),
        options.codec.code(),
        filters,
    ]);
    for v in [meta.width, meta.height, meta.ncat] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&meta.id.to_le_bytes());
    for v in [
        meta.x_range.0,
        meta.x_range.1,
        meta.y_range.0,
        meta.y_range.1,
        lo,
        hi,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&raw_bytes.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    debug_assert_eq!(out.len(), HEADER_BYTES);
    out.extend_from_slice(&payload);
    Ok(out)
}

fn invalid(msg: impl Into<String>) -> WireError {
    WireError::Invalid(msg.into())
}

/// Reads and validates the header without touching the payload.
pub fn read_header(bytes: &[u8]) -> Result<Header, WireError> {
    if bytes.len() < 8 || bytes[..4] != MAGIC {
        return Err(invalid("not an aggregate: missing DSAG magic"));
    }
    let u16_at = |o: usize| u16::from_le_bytes(bytes[o..o + 2].try_into().unwrap());
    let version = u16_at(4);
    if version != VERSION {
        return Err(invalid(format!("unsupported aggregate version {version}")));
    }
    let header_bytes = u16_at(6);
    if (header_bytes as usize) < HEADER_BYTES || bytes.len() < header_bytes as usize {
        return Err(invalid("truncated aggregate header"));
    }
    let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
    let f64_at = |o: usize| f64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
    let reduction = WireReduction::from_code(bytes[8])
        .ok_or_else(|| invalid(format!("unknown reduction code {}", bytes[8])))?;
    let dtype = Dtype::from_code(bytes[9])
        .ok_or_else(|| invalid(format!("unknown dtype code {}", bytes[9])))?;
    let codec = Codec::from_code(bytes[10])
        .ok_or_else(|| invalid(format!("unknown codec {}", bytes[10])))?;
    let filters = bytes[11];
    check_combination(reduction, dtype, filters).map_err(|e| invalid(e.to_string()))?;
    let header = Header {
        version,
        header_bytes,
        reduction,
        dtype,
        codec,
        filters,
        width: u32_at(12),
        height: u32_at(16),
        ncat: u32_at(20),
        id: u64_at(24),
        x_range: (f64_at(32), f64_at(40)),
        y_range: (f64_at(48), f64_at(56)),
        span: (f64_at(64), f64_at(72)),
        raw_bytes: u64_at(80),
        payload_bytes: u64_at(88),
    };
    check_ncat(reduction, header.ncat).map_err(invalid)?;
    let expected = reduction
        .cells(header.width, header.height, header.ncat)
        .and_then(|c| c.checked_mul(dtype.size() as u64))
        .ok_or(WireError::TooLarge(u64::MAX))?;
    if header.raw_bytes != expected {
        return Err(invalid(format!(
            "raw_bytes is {}, expected {expected} for the shape and dtype",
            header.raw_bytes
        )));
    }
    if expected > MAX_RAW_BYTES {
        return Err(WireError::TooLarge(expected));
    }
    if header.payload_bytes > bytes.len() as u64 - header_bytes as u64 {
        return Err(invalid("truncated aggregate payload"));
    }
    Ok(header)
}

/// Decodes an aggregate written by [`encode`] or any other v1 encoder.
pub fn decode(bytes: &[u8]) -> Result<Decoded, WireError> {
    let header = read_header(bytes)?;
    let start = header.header_bytes as usize;
    let payload = &bytes[start..start + header.payload_bytes as usize];
    let raw_len = header.raw_bytes as usize;
    let mut raw = match header.codec {
        Codec::None => payload.to_vec(),
        Codec::Deflate => {
            let mut out = Vec::with_capacity(raw_len);
            // One byte past raw_bytes is read so an oversized stream is caught without
            // inflating all of it.
            ZlibDecoder::new(payload)
                .take(raw_len as u64 + 1)
                .read_to_end(&mut out)
                .map_err(|e| invalid(format!("corrupt deflate payload: {e}")))?;
            out
        }
        Codec::Zstd => zstd_decompress(payload, raw_len)?,
    };
    if raw.len() != raw_len {
        return Err(invalid(format!(
            "payload decodes to {} bytes, expected {raw_len}",
            raw.len()
        )));
    }
    let size = header.dtype.size();
    if header.filters & FILTER_SHUFFLE != 0 {
        raw = unshuffle(&raw, size);
    }
    let mut data = Data::from_le_bytes(header.dtype, &raw);
    if header.filters & FILTER_DELTA != 0 {
        if let Data::U32(v) = &mut data {
            delta_decode(v, header.ncat.max(1) as usize);
        }
    }
    Ok(Decoded { header, data })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(reduction: WireReduction, w: u32, h: u32, ncat: u32) -> Meta {
        Meta {
            ncat,
            id: 42,
            ..Meta::grid(reduction, w, h, (-1.5, 2.0), (10.0, 20.0))
        }
    }

    #[test]
    fn round_trips_every_codec_and_filter() {
        let counts: Vec<u32> = (0..60).map(|i| (i * 7919) % 13 * (i % 3)).collect();
        let means: Vec<f64> = (0..60)
            .map(|i| {
                if i % 4 == 0 {
                    f64::NAN
                } else {
                    i as f64 * 0.1 - 2.0
                }
            })
            .collect();
        let floats: Vec<f32> = means.iter().map(|&v| v as f32).collect();
        let cases = [
            (meta(WireReduction::Count, 10, 6, 0), DataRef::U32(&counts)),
            (
                meta(WireReduction::CountCat, 5, 4, 3),
                DataRef::U32(&counts),
            ),
            (meta(WireReduction::Mean, 6, 10, 0), DataRef::F64(&means)),
            (meta(WireReduction::Sum, 6, 10, 0), DataRef::F32(&floats)),
        ];
        for (m, data) in cases {
            for codec in Codec::ALL {
                for filters in [
                    0,
                    FILTER_SHUFFLE,
                    FILTER_DELTA,
                    FILTER_DELTA | FILTER_SHUFFLE,
                ] {
                    if filters & FILTER_DELTA != 0 && data.dtype() != Dtype::U32 {
                        continue;
                    }
                    let opts = EncodeOptions {
                        codec: *codec,
                        level: 6,
                        filters: Some(filters),
                    };
                    let bytes = encode(&m, data, &opts).unwrap();
                    let d = decode(&bytes).unwrap();
                    assert_eq!(d.header.width, m.width);
                    assert_eq!(d.header.ncat, m.ncat);
                    assert_eq!(d.header.id, 42);
                    assert_eq!(d.header.x_range, m.x_range);
                    let (a, b) = (d.data.as_ref().to_le_bytes(), data.to_le_bytes());
                    assert_eq!(a, b, "{m:?} {codec} {filters}");
                }
            }
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn large_payloads_round_trip_through_the_parallel_path() {
        // 1500 x 900 x 5 counts: 27 MB, mostly zeros with dense patches, as a zoomed-in
        // count_cat frame looks; the last deflate piece is a partial one.
        let (w, h, ncat) = (1500u32, 900u32, 5u32);
        let counts: Vec<u32> = (0..(w * h * ncat) as usize)
            .map(|i| {
                let px = i / ncat as usize;
                if (px % w as usize) < 300 {
                    ((i * 2_654_435_761) >> 7) as u32 % 900
                } else {
                    0
                }
            })
            .collect();
        assert!(counts.len() * 4 >= PAR_BYTES && !(counts.len() * 4).is_multiple_of(DEFLATE_PIECE));
        let m = meta(WireReduction::CountCat, w, h, ncat);
        let serial = span_serial(DataRef::U32(&counts), ncat);
        assert_eq!(span(DataRef::U32(&counts), ncat), serial);
        assert!(serial.1 > serial.0);
        // An explicit pool, so the test does not depend on RAYON_NUM_THREADS: two threads
        // take the parallel path, one the serial one.
        for threads in [1, 2] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                for filters in [0, FILTER_SHUFFLE, FILTER_DELTA | FILTER_SHUFFLE] {
                    for codec in [Codec::Deflate, Codec::Zstd] {
                        let opts = EncodeOptions {
                            codec,
                            level: 1,
                            filters: Some(filters),
                        };
                        let bytes = encode(&m, DataRef::U32(&counts), &opts).unwrap();
                        if codec == Codec::Deflate {
                            // A plain zlib reader, which checks the combined Adler-32.
                            let mut raw = Vec::new();
                            ZlibDecoder::new(&bytes[HEADER_BYTES..])
                                .read_to_end(&mut raw)
                                .unwrap();
                            assert_eq!(raw.len(), counts.len() * 4);
                        } else {
                            let payload = &bytes[HEADER_BYTES..];
                            let first =
                                zstd::zstd_safe::find_frame_compressed_size(payload).unwrap();
                            // One thread compresses serially, into one frame.
                            assert_eq!(first < payload.len(), threads > 1, "{threads} threads");
                            // The pure-Rust WASM decoder reads the multi-frame parallel zstd stream too.
                            let raw = crate::zstd_decode::decompress_zstd(
                                &bytes[HEADER_BYTES..],
                                counts.len() * 4,
                            )
                            .unwrap();
                            assert_eq!(raw.len(), counts.len() * 4);
                        }
                        let d = decode(&bytes).unwrap();
                        assert_eq!(
                            d.data,
                            Data::U32(counts.clone()),
                            "{codec} filters {filters}, {threads} threads"
                        );
                    }
                }
            });
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_deflate_round_trips_pieces_that_overflow_a_small_buffer() {
        // About 7.6% pseudo-random bytes: each 1 MiB piece deflates to about 160 KB.
        // Incompressible (xorshift32) and all-zero pieces cover the extremes of the buffer
        // size; the last piece is half a piece.
        let n = 4 * DEFLATE_PIECE + DEFLATE_PIECE / 2;
        let sparse = (0..n as u64).map(|i| {
            let h = (i.wrapping_add(305 << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            if (h >> 40) % 4000 < 305 {
                (h >> 24) as u8
            } else {
                0
            }
        });
        let mut state = 1u32;
        let noise = std::iter::repeat_with(|| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        })
        .take(n);
        let zeros = std::iter::repeat_n(0u8, n);
        for (name, raw) in [
            ("sparse", sparse.collect::<Vec<u8>>()),
            ("noise", noise.collect()),
            ("zeros", zeros.collect()),
        ] {
            for level in [1, 2, 6] {
                for (i, piece) in raw.chunks(DEFLATE_PIECE).enumerate() {
                    let last = (i + 1) * DEFLATE_PIECE >= raw.len();
                    assert!(
                        deflate_piece(piece, level, last).is_some(),
                        "{name} piece {i} at level {level} needs a second call"
                    );
                }
                let bytes = deflate_par(&raw, level).expect("every piece completes in one call");
                let mut out = Vec::new();
                ZlibDecoder::new(&bytes[..]).read_to_end(&mut out).unwrap();
                assert!(out == raw, "{name} at level {level}");
            }
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn adler32_combines_like_one_pass() {
        let bytes: Vec<u8> = (0..20_000u32).map(|i| (i * 31 % 251) as u8).collect();
        for split in [0, 1, 5552, 7000, 20_000] {
            let (a, b) = bytes.split_at(split);
            let joined = adler32_combine(adler32(a), adler32(b), b.len() as u64);
            assert_eq!(joined, adler32(&bytes), "split at {split}");
        }
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    }

    #[test]
    fn colour_sums_are_planes_with_the_totals_first() {
        // 3x2 pixels: totals, then the red, green and blue sums.
        let sums: Vec<u32> = vec![
            0, 2, 1, 5, 0, 3, //
            0, 510, 255, 600, 0, 30, //
            0, 0, 0, 255, 0, 765, //
            0, 255, 0, 0, 0, 3,
        ];
        let m = meta(WireReduction::ColorSum, 3, 2, 77);
        let bytes = encode(&m, DataRef::U32(&sums), &EncodeOptions::default()).unwrap();
        let d = decode(&bytes).unwrap();
        assert_eq!(d.header.reduction, WireReduction::ColorSum);
        assert_eq!(d.header.shape(), vec![4, 2, 3]);
        assert_eq!(d.header.ncat, 77);
        assert_eq!(d.header.span, (1.0, 5.0));
        assert_eq!(d.data.as_u32().unwrap(), &sums[..]);
        let delta = EncodeOptions {
            filters: Some(FILTER_DELTA),
            ..EncodeOptions::default()
        };
        assert!(encode(&m, DataRef::U32(&sums), &delta).is_err());
        assert!(encode(
            &meta(WireReduction::ColorSum, 3, 2, 0),
            DataRef::U32(&sums),
            &EncodeOptions::default()
        )
        .is_err());
        assert!(encode(&m, DataRef::U32(&sums[..18]), &EncodeOptions::default()).is_err());
    }

    #[test]
    fn span_skips_empty_cells() {
        assert_eq!(span(DataRef::U32(&[0, 4, 2, 0]), 0), (2.0, 4.0));
        assert_eq!(span(DataRef::U32(&[1, 4, 2, 0, 0, 0]), 2), (2.0, 5.0));
        assert_eq!(span(DataRef::F64(&[f64::NAN, -1.0, 3.0]), 0), (-1.0, 3.0));
        let (lo, hi) = span(DataRef::U32(&[0, 0]), 0);
        assert!(lo.is_nan() && hi.is_nan());
    }

    #[test]
    fn rejects_bad_input() {
        let m = meta(WireReduction::Count, 2, 2, 0);
        assert!(matches!(
            encode(&m, DataRef::U32(&[1, 2, 3]), &EncodeOptions::default()),
            Err(WireError::LengthMismatch { .. })
        ));
        assert!(matches!(
            encode(&m, DataRef::F64(&[1.0; 4]), &EncodeOptions::default()),
            Err(WireError::InvalidCombination(_))
        ));
        let bytes = encode(&m, DataRef::U32(&[1, 2, 3, 4]), &EncodeOptions::default()).unwrap();
        assert!(matches!(
            decode(&bytes[..50]),
            Err(WireError::Invalid(ref msg)) if msg.contains("header")
        ));
        assert!(matches!(
            decode(&bytes[..bytes.len() - 1]),
            Err(WireError::Invalid(ref msg)) if msg.contains("payload")
        ));
        let mut bad = bytes.clone();
        bad[4] = 9;
        assert!(matches!(
            decode(&bad),
            Err(WireError::Invalid(ref msg)) if msg.contains("version")
        ));
        let mut huge = bytes.clone();
        huge[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        huge[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(decode(&huge), Err(WireError::TooLarge(u64::MAX))));
        let mut too_big = bytes.clone();
        let (bw, bh) = (1u32 << 16, 1u32 << 14);
        let raw = bw as u64 * bh as u64 * 4;
        too_big[12..16].copy_from_slice(&bw.to_le_bytes());
        too_big[16..20].copy_from_slice(&bh.to_le_bytes());
        too_big[80..88].copy_from_slice(&raw.to_le_bytes());
        assert!(matches!(decode(&too_big), Err(WireError::TooLarge(n)) if n == raw));
        let mut corrupt = bytes;
        let n = corrupt.len();
        corrupt[n - 3] ^= 0xff;
        assert!(matches!(
            decode(&corrupt),
            Err(WireError::Invalid(ref msg)) if msg.contains("deflate")
        ));

        // zstd: corrupt payload, truncated payload, and oversized stream (decompression bomb).
        let zopts = EncodeOptions {
            codec: Codec::Zstd,
            level: 1,
            filters: Some(FILTER_SHUFFLE),
        };
        let zbytes = encode(&m, DataRef::U32(&[1, 2, 3, 4]), &zopts).unwrap();
        assert_eq!(
            decode(&zbytes).unwrap().data.as_u32().unwrap(),
            &[1, 2, 3, 4]
        );
        let mut zcorrupt = zbytes.clone();
        let zn = zcorrupt.len();
        zcorrupt[zn - 2] ^= 0xff;
        assert!(decode(&zcorrupt).is_err());
        assert!(crate::zstd_decode::decompress_zstd(&zcorrupt[HEADER_BYTES..], 16).is_err());
        // A valid zstd stream that decompresses to 64 KiB stuffed into a 16-byte frame header.
        let big = zstd_compress(&vec![0u8; 65536], 1);
        let mut zbomb = zbytes[..HEADER_BYTES].to_vec();
        zbomb[88..96].copy_from_slice(&(big.len() as u64).to_le_bytes());
        zbomb.extend_from_slice(&big);
        assert!(decode(&zbomb).is_err());
        assert!(crate::zstd_decode::decompress_zstd(&big, 16).is_err());
    }
}
