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
    /// 0 for a `(height, width)` grid, the number of categories for `(height, width, ncat)`.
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
        (self.width as u64)
            .checked_mul(self.height as u64)?
            .checked_mul(self.ncat.max(1) as u64)
    }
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
    /// `[height, width]`, or `[height, width, ncat]` for categorical aggregates.
    pub fn shape(&self) -> Vec<usize> {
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

impl DataRef<'_> {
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

    fn to_le_bytes(self) -> Vec<u8> {
        match self {
            Self::U32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Self::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Self::F64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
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
    /// Deflate level, 0-9.
    pub level: u32,
    /// Filter bitmask; `None` picks [`EncodeOptions::default_filters`].
    pub filters: Option<u8>,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            codec: Codec::Deflate,
            level: 1,
            filters: None,
        }
    }
}

impl EncodeOptions {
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
    /// The values do not have `width * height * max(ncat, 1)` elements.
    LengthMismatch { len: u64, expected: u64 },
    /// The dtype does not fit the reduction (counts are u32, the rest floats) or the
    /// filters (delta is for u32 only).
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
    let counts = matches!(reduction, WireReduction::Count | WireReduction::CountCat);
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
    Ok(())
}

/// Smallest and largest non-empty value; see [`Header::span`].
pub fn span(data: DataRef<'_>, ncat: u32) -> (f64, f64) {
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
    if (meta.reduction == WireReduction::CountCat) != (meta.ncat > 0) {
        return Err(WireError::InvalidCombination(
            "ncat must be positive for count_cat and 0 otherwise".into(),
        ));
    }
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
            DataRef::U32(&delta_encode(v, meta.ncat.max(1) as usize)).to_le_bytes()
        }
        d => d.to_le_bytes(),
    };
    if filters & FILTER_SHUFFLE != 0 {
        raw = shuffle(&raw, dtype.size());
    }
    let payload = match options.codec {
        Codec::None => raw,
        Codec::Deflate => {
            let mut enc = ZlibEncoder::new(
                Vec::with_capacity(raw.len() / 4),
                Compression::new(options.level.min(9)),
            );
            enc.write_all(&raw).expect("writing to a Vec cannot fail");
            enc.finish().expect("writing to a Vec cannot fail")
        }
    };

    let (lo, hi) = span(data, meta.ncat);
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
    if (reduction == WireReduction::CountCat) != (header.ncat > 0) {
        return Err(invalid(
            "ncat must be positive for count_cat and 0 otherwise",
        ));
    }
    let expected = (header.width as u64)
        .checked_mul(header.height as u64)
        .and_then(|c| c.checked_mul(header.ncat.max(1) as u64))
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
        assert!(encode(&m, DataRef::F64(&[1.0; 4]), &EncodeOptions::default()).is_err());
        let bytes = encode(&m, DataRef::U32(&[1, 2, 3, 4]), &EncodeOptions::default()).unwrap();
        assert!(decode(&bytes[..50]).is_err());
        assert!(decode(&bytes[..bytes.len() - 1]).is_err());
        let mut bad = bytes.clone();
        bad[4] = 9;
        assert!(decode(&bad).is_err());
        let mut huge = bytes.clone();
        huge[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        huge[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode(&huge).is_err());
        let mut corrupt = bytes;
        let n = corrupt.len();
        corrupt[n - 3] ^= 0xff;
        assert!(decode(&corrupt).is_err());
    }
}
