//! A minimal Parquet writer and reader for columns that are read a row group at a time from a
//! memory-mapped file.
//!
//! [`Writer`] writes uncompressed files any Parquet reader opens: one data page per column
//! chunk, fixed-width columns PLAIN-encoded with their values aligned to 64 bytes in the
//! file, and categorical columns as dictionary-encoded strings (an optional column whose
//! negative codes are nulls), with min/max statistics for every numeric chunk. Readers that
//! map the file can then view a row group's numbers in place.
//!
//! [`read_layout`] parses the footer and every chunk's page headers and returns where each
//! chunk's values live, its statistics and the key-value metadata, without touching column
//! data. [`read_codes`] decodes the codes of a dictionary-encoded chunk. Only what the
//! writer writes is readable: chunks that are compressed, have several data pages or use
//! other encodings are reported per field as [`FieldKind::Other`] with the reason, and the
//! other fields stay readable.

use std::io::Write;

use crate::Error;

fn err(msg: impl Into<String>) -> Error {
    Error::InvalidParquet(msg.into())
}

/// Values of PLAIN-encoded chunks start at a multiple of this many bytes in the file.
pub const ALIGN: usize = 64;

const MAGIC: &[u8; 4] = b"PAR1";

// Physical types, encodings and other enums of parquet.thrift.
const T_INT32: i32 = 1;
const T_INT64: i32 = 2;
const T_FLOAT: i32 = 4;
const T_DOUBLE: i32 = 5;
const T_BYTE_ARRAY: i32 = 6;
const REQUIRED: i32 = 0;
const OPTIONAL: i32 = 1;
const ENC_PLAIN: i32 = 0;
const ENC_PLAIN_DICTIONARY: i32 = 2;
const ENC_RLE: i32 = 3;
const ENC_RLE_DICTIONARY: i32 = 8;
const PAGE_DATA: i32 = 0;
const PAGE_DICTIONARY: i32 = 2;
const CONVERTED_UTF8: i32 = 0;
const CONVERTED_UINT_32: i32 = 13;

// ---------------------------------------------------------------------------
// Thrift compact protocol.
// ---------------------------------------------------------------------------

const CT_TRUE: u8 = 1;
const CT_FALSE: u8 = 2;
const CT_BYTE: u8 = 3;
const CT_I16: u8 = 4;
const CT_I32: u8 = 5;
const CT_I64: u8 = 6;
const CT_DOUBLE: u8 = 7;
const CT_BINARY: u8 = 8;
const CT_LIST: u8 = 9;
const CT_SET: u8 = 10;
const CT_MAP: u8 = 11;
const CT_STRUCT: u8 = 12;

fn put_varint(buf: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        buf.push((v as u8) | 0x80);
        v >>= 7;
    }
    buf.push(v as u8);
}

fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

/// Writes thrift structs field by field; nested structs and list elements share the stack of
/// last field ids.
#[derive(Default)]
struct ThriftWriter {
    buf: Vec<u8>,
    last: Vec<i16>,
}

impl ThriftWriter {
    fn begin(&mut self) {
        self.last.push(0);
    }

    fn end(&mut self) {
        self.buf.push(0);
        self.last.pop();
    }

    fn header(&mut self, id: i16, ty: u8) {
        let last = self.last.last_mut().expect("inside a struct");
        let delta = id - *last;
        if (1..=15).contains(&delta) {
            self.buf.push(((delta as u8) << 4) | ty);
        } else {
            self.buf.push(ty);
            put_varint(&mut self.buf, zigzag(id as i64));
        }
        *last = id;
    }

    fn i32(&mut self, id: i16, v: i32) {
        self.header(id, CT_I32);
        put_varint(&mut self.buf, zigzag(v as i64));
    }

    fn i64(&mut self, id: i16, v: i64) {
        self.header(id, CT_I64);
        put_varint(&mut self.buf, zigzag(v));
    }

    fn i8(&mut self, id: i16, v: i8) {
        self.header(id, CT_BYTE);
        self.buf.push(v as u8);
    }

    fn bool(&mut self, id: i16, v: bool) {
        self.header(id, if v { CT_TRUE } else { CT_FALSE });
    }

    fn binary(&mut self, id: i16, v: &[u8]) {
        self.header(id, CT_BINARY);
        self.raw_binary(v);
    }

    fn raw_binary(&mut self, v: &[u8]) {
        put_varint(&mut self.buf, v.len() as u64);
        self.buf.extend_from_slice(v);
    }

    fn list(&mut self, id: i16, elem: u8, n: usize) {
        self.header(id, CT_LIST);
        if n < 15 {
            self.buf.push(((n as u8) << 4) | elem);
        } else {
            self.buf.push(0xf0 | elem);
            put_varint(&mut self.buf, n as u64);
        }
    }

    fn struct_field(&mut self, id: i16) {
        self.header(id, CT_STRUCT);
        self.begin();
    }

    fn empty_struct(&mut self, id: i16) {
        self.struct_field(id);
        self.end();
    }

    fn i32_list(&mut self, id: i16, values: &[i32]) {
        self.list(id, CT_I32, values.len());
        for &v in values {
            put_varint(&mut self.buf, zigzag(v as i64));
        }
    }
}

/// A parsed thrift value. Structs keep their fields in file order.
#[derive(Clone, Debug)]
enum Value<'a> {
    Int(i64),
    Binary(&'a [u8]),
    List(Vec<Value<'a>>),
    Struct(Fields<'a>),
    Other,
}

#[derive(Clone, Debug, Default)]
struct Fields<'a>(Vec<(i16, Value<'a>)>);

impl<'a> Fields<'a> {
    fn get(&self, id: i16) -> Option<&Value<'a>> {
        self.0.iter().find(|(i, _)| *i == id).map(|(_, v)| v)
    }

    fn int(&self, id: i16) -> Option<i64> {
        match self.get(id) {
            Some(Value::Int(v)) => Some(*v),
            _ => None,
        }
    }

    fn need_int(&self, id: i16, what: &str) -> Result<i64, Error> {
        self.int(id)
            .ok_or_else(|| err(format!("{what} is missing")))
    }

    fn binary(&self, id: i16) -> Option<&'a [u8]> {
        match self.get(id) {
            Some(Value::Binary(v)) => Some(v),
            _ => None,
        }
    }

    fn string(&self, id: i16) -> Option<String> {
        self.binary(id)
            .map(|b| String::from_utf8_lossy(b).into_owned())
    }

    fn list(&self, id: i16) -> &[Value<'a>] {
        match self.get(id) {
            Some(Value::List(v)) => v,
            _ => &[],
        }
    }

    fn strukt(&self, id: i16) -> Option<&Fields<'a>> {
        match self.get(id) {
            Some(Value::Struct(f)) => Some(f),
            _ => None,
        }
    }
}

/// Nesting deeper than this is refused rather than recursed into.
const MAX_DEPTH: usize = 32;

struct ThriftReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ThriftReader<'a> {
    fn byte(&mut self) -> Result<u8, Error> {
        let b = *self
            .buf
            .get(self.pos)
            .ok_or_else(|| err("thrift data ends early"))?;
        self.pos += 1;
        Ok(b)
    }

    fn varint(&mut self) -> Result<u64, Error> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = self.byte()?;
            v |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(err("thrift varint is too long"))
    }

    fn zigzag(&mut self) -> Result<i64, Error> {
        let v = self.varint()?;
        Ok(((v >> 1) as i64) ^ -((v & 1) as i64))
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| err("thrift data ends early"))?;
        let out = &self.buf[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn value(&mut self, ty: u8, depth: usize) -> Result<Value<'a>, Error> {
        if depth > MAX_DEPTH {
            return Err(err("thrift data is nested too deeply"));
        }
        Ok(match ty {
            CT_TRUE => Value::Int(1),
            CT_FALSE => Value::Int(0),
            CT_BYTE => Value::Int(self.byte()? as i8 as i64),
            CT_I16 | CT_I32 | CT_I64 => Value::Int(self.zigzag()?),
            CT_DOUBLE => {
                self.bytes(8)?;
                Value::Other
            }
            CT_BINARY => {
                let n = self.varint()? as usize;
                Value::Binary(self.bytes(n)?)
            }
            CT_LIST | CT_SET => {
                let h = self.byte()?;
                let elem = h & 0x0f;
                let n = match h >> 4 {
                    15 => self.varint()? as usize,
                    n => n as usize,
                };
                // Every element takes at least a byte.
                if n > self.buf.len() - self.pos {
                    return Err(err("thrift list is longer than the data"));
                }
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    items.push(self.element(elem, depth + 1)?);
                }
                Value::List(items)
            }
            CT_MAP => {
                let n = self.varint()? as usize;
                if n > 0 {
                    let kv = self.byte()?;
                    if n > self.buf.len() - self.pos {
                        return Err(err("thrift map is longer than the data"));
                    }
                    for _ in 0..n {
                        self.element(kv >> 4, depth + 1)?;
                        self.element(kv & 0x0f, depth + 1)?;
                    }
                }
                Value::Other
            }
            CT_STRUCT => Value::Struct(self.fields(depth + 1)?),
            other => return Err(err(format!("unknown thrift type {other}"))),
        })
    }

    /// An element of a list, set or map: booleans there are a byte each, 1 for true, unlike
    /// boolean fields, whose value is in the field header.
    fn element(&mut self, ty: u8, depth: usize) -> Result<Value<'a>, Error> {
        if ty == CT_TRUE || ty == CT_FALSE {
            return Ok(Value::Int((self.byte()? == 1) as i64));
        }
        self.value(ty, depth)
    }

    fn fields(&mut self, depth: usize) -> Result<Fields<'a>, Error> {
        let mut out = Vec::new();
        let mut last = 0i16;
        loop {
            let h = self.byte()?;
            if h == 0 {
                return Ok(Fields(out));
            }
            let ty = h & 0x0f;
            let id = match h >> 4 {
                0 => self.zigzag()? as i16,
                d => last.wrapping_add(d as i16),
            };
            last = id;
            out.push((id, self.value(ty, depth)?));
        }
    }
}

fn parse_struct(buf: &[u8]) -> Result<(Fields<'_>, usize), Error> {
    let mut r = ThriftReader { buf, pos: 0 };
    let f = r.fields(0)?;
    Ok((f, r.pos))
}

// ---------------------------------------------------------------------------
// RLE / bit-packing hybrid.
// ---------------------------------------------------------------------------

/// Bits needed for the values `0..n`, at least 1.
pub fn bit_width(n: usize) -> u8 {
    let max = n.saturating_sub(1) as u64;
    (64 - max.leading_zeros()).max(1) as u8
}

/// Appends `values` in the RLE / bit-packing hybrid encoding with `width` bits each: runs of 8
/// or more equal values as RLE runs, the rest bit-packed in groups of 8.
fn encode_hybrid(out: &mut Vec<u8>, values: &[u32], width: u8) {
    let n = values.len();
    let width = width as usize;
    let rle_bytes = width.div_ceil(8);
    let run_at = |i: usize| {
        let mut j = i;
        while j < n && values[j] == values[i] {
            j += 1;
        }
        j - i
    };
    let mut i = 0;
    while i < n {
        let run = run_at(i);
        if run >= 8 {
            put_varint(out, (run as u64) << 1);
            out.extend_from_slice(&values[i].to_le_bytes()[..rle_bytes]);
            i += run;
            continue;
        }
        // Literal groups of 8 until a long run starts at a group boundary (or 63 groups, as
        // other writers cap them).
        let start = i;
        let mut groups = 0;
        while i < n && groups < 63 {
            i = (i + 8).min(n);
            groups += 1;
            if i < n && run_at(i) >= 8 {
                break;
            }
        }
        put_varint(out, ((groups as u64) << 1) | 1);
        let mut acc = 0u64;
        let mut bits = 0usize;
        for k in 0..groups * 8 {
            let v = values.get(start + k).copied().unwrap_or(0) as u64;
            acc |= v << bits;
            bits += width;
            while bits >= 8 {
                out.push(acc as u8);
                acc >>= 8;
                bits -= 8;
            }
        }
        if bits > 0 {
            out.push(acc as u8);
        }
    }
}

/// Decodes `n` values of `width` bits from the hybrid encoding into `emit`.
fn decode_hybrid(buf: &[u8], width: u8, n: usize, mut emit: impl FnMut(u32)) -> Result<(), Error> {
    if width > 32 {
        return Err(err(format!("bit width {width} is above 32")));
    }
    let width = width as usize;
    let mask = if width == 32 {
        u32::MAX as u64
    } else {
        (1u64 << width) - 1
    };
    let mut r = ThriftReader { buf, pos: 0 };
    let mut done = 0;
    while done < n {
        let h = r.varint()?;
        if h & 1 == 0 {
            let run = (h >> 1) as usize;
            let b = r.bytes(width.div_ceil(8))?;
            let mut v = 0u32;
            for (k, &byte) in b.iter().enumerate() {
                v |= (byte as u32) << (8 * k);
            }
            let take = run.min(n - done);
            for _ in 0..take {
                emit(v);
            }
            done += take;
        } else {
            let count = ((h >> 1) as usize)
                .checked_mul(8)
                .ok_or_else(|| err("bit-packed run is too long"))?;
            let b = r.bytes(
                count
                    .checked_mul(width)
                    .ok_or_else(|| err("bit-packed run is too long"))?
                    .div_ceil(8),
            )?;
            let take = count.min(n - done);
            let mut acc = 0u64;
            let mut bits = 0usize;
            let mut bytes = b.iter();
            for _ in 0..take {
                while bits < width {
                    acc |= (*bytes.next().unwrap_or(&0) as u64) << bits;
                    bits += 8;
                }
                emit((acc & mask) as u32);
                acc >>= width;
                bits -= width;
            }
            done += take;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Writer.
// ---------------------------------------------------------------------------

/// The type of a column the [`Writer`] writes.
#[derive(Clone, Debug, PartialEq)]
pub enum FieldType {
    F32,
    F64,
    I32,
    I64,
    /// INT32 annotated as unsigned, for row numbers below 2^32.
    U32,
    /// Strings stored as a dictionary of these categories and int32 codes into it; negative
    /// codes are nulls.
    Dictionary(Vec<String>),
}

/// One row group's data for a field of the same [`FieldType`].
#[derive(Clone, Copy, Debug)]
pub enum ColumnData<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
    I32(&'a [i32]),
    I64(&'a [i64]),
    U32(&'a [u32]),
    /// Codes into the field's categories.
    Codes(&'a [i32]),
}

impl ColumnData<'_> {
    fn len(&self) -> usize {
        match self {
            ColumnData::F32(v) => v.len(),
            ColumnData::F64(v) => v.len(),
            ColumnData::I32(v) | ColumnData::Codes(v) => v.len(),
            ColumnData::I64(v) => v.len(),
            ColumnData::U32(v) => v.len(),
        }
    }
}

struct ChunkMeta {
    field: usize,
    num_values: i64,
    size: i64,
    data_page_offset: i64,
    dictionary_page_offset: Option<i64>,
    min: Option<Vec<u8>>,
    max: Option<Vec<u8>>,
    null_count: i64,
}

struct GroupMeta {
    num_rows: i64,
    chunks: Vec<ChunkMeta>,
}

/// Writes a Parquet file one row group at a time; see the [module documentation](self).
pub struct Writer<W: Write> {
    out: W,
    pos: u64,
    fields: Vec<(String, FieldType)>,
    groups: Vec<GroupMeta>,
    key_value: Vec<(String, String)>,
}

fn min_max<T: Copy + PartialOrd>(v: &[T], keep: impl Fn(T) -> bool) -> Option<(T, T)> {
    let mut it = v.iter().copied().filter(|&x| keep(x));
    let first = it.next()?;
    Some(it.fold((first, first), |(lo, hi), x| {
        (if x < lo { x } else { lo }, if x > hi { x } else { hi })
    }))
}

fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: the element types written are plain numbers without padding, and the file is
    // little-endian like every target this crate builds for.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

fn page_header(kind: i32, size: usize, num_values: usize, encoding: i32) -> Result<Vec<u8>, Error> {
    let size = i32::try_from(size)
        .map_err(|_| err("Parquet page exceeds 2^31 - 1 bytes; use smaller row groups"))?;
    let num_values =
        i32::try_from(num_values).map_err(|_| err("Parquet page holds at most 2^31 - 1 values"))?;
    let mut t = ThriftWriter::default();
    t.begin();
    t.i32(1, kind);
    t.i32(2, size);
    t.i32(3, size);
    if kind == PAGE_DICTIONARY {
        t.struct_field(7);
        t.i32(1, num_values);
        t.i32(2, encoding);
        t.end();
    } else {
        t.struct_field(5);
        t.i32(1, num_values);
        t.i32(2, encoding);
        t.i32(3, ENC_RLE);
        t.i32(4, ENC_RLE);
        t.end();
    }
    t.end();
    Ok(t.buf)
}

impl<W: Write> Writer<W> {
    /// Starts a file with these fields, written in this order in every row group, and
    /// key-value metadata stored in the footer.
    pub fn new(
        mut out: W,
        fields: Vec<(String, FieldType)>,
        key_value: Vec<(String, String)>,
    ) -> Result<Self, Error> {
        if fields.is_empty() {
            return Err(err("a Parquet file needs at least one field"));
        }
        for (name, ty) in &fields {
            if let FieldType::Dictionary(cats) = ty {
                if cats.len() > i32::MAX as usize {
                    return Err(err(format!("field {name:?} has too many categories")));
                }
            }
        }
        out.write_all(MAGIC).map_err(io)?;
        Ok(Self {
            out,
            pos: MAGIC.len() as u64,
            fields,
            groups: Vec::new(),
            key_value,
        })
    }

    fn write(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.out.write_all(bytes).map_err(io)?;
        self.pos += bytes.len() as u64;
        Ok(())
    }

    /// Writes zeros so that `ahead` bytes from now the position is a multiple of [`ALIGN`].
    fn pad_for(&mut self, ahead: usize) -> Result<(), Error> {
        let at = (self.pos as usize + ahead) % ALIGN;
        if at != 0 {
            self.write(&[0u8; ALIGN][..ALIGN - at])?;
        }
        Ok(())
    }

    /// Writes one row group: one column per field, all of the same length.
    pub fn write_row_group(&mut self, columns: &[ColumnData<'_>]) -> Result<(), Error> {
        if columns.len() != self.fields.len() {
            return Err(err(format!(
                "a row group needs {} columns, got {}",
                self.fields.len(),
                columns.len()
            )));
        }
        let n = columns[0].len();
        if n > i32::MAX as usize {
            return Err(err("a row group holds at most 2^31 - 1 rows"));
        }
        for (c, (name, _)) in columns.iter().zip(&self.fields) {
            if c.len() != n {
                return Err(err(format!(
                    "column {name:?} has {} rows, expected {n}",
                    c.len()
                )));
            }
            let plain_bytes = match c {
                ColumnData::F32(v) => std::mem::size_of_val(*v),
                ColumnData::F64(v) => std::mem::size_of_val(*v),
                ColumnData::I32(v) => std::mem::size_of_val(*v),
                ColumnData::I64(v) => std::mem::size_of_val(*v),
                ColumnData::U32(v) => std::mem::size_of_val(*v),
                ColumnData::Codes(_) => 0,
            };
            if plain_bytes > i32::MAX as usize {
                return Err(err(format!(
                    "column {name:?} page exceeds 2^31 - 1 bytes; use smaller row groups"
                )));
            }
        }
        let mut chunks = Vec::with_capacity(columns.len());
        for (f, col) in columns.iter().enumerate() {
            chunks.push(self.write_chunk(f, *col)?);
        }
        self.groups.push(GroupMeta {
            num_rows: n as i64,
            chunks,
        });
        Ok(())
    }

    fn write_plain(
        &mut self,
        field: usize,
        values: &[u8],
        n: usize,
        stats: Option<(Vec<u8>, Vec<u8>)>,
    ) -> Result<ChunkMeta, Error> {
        let header = page_header(PAGE_DATA, values.len(), n, ENC_PLAIN)?;
        self.pad_for(header.len())?;
        let offset = self.pos as i64;
        self.write(&header)?;
        self.write(values)?;
        let (min, max) = match stats {
            Some((lo, hi)) => (Some(lo), Some(hi)),
            None => (None, None),
        };
        Ok(ChunkMeta {
            field,
            num_values: n as i64,
            size: (header.len() + values.len()) as i64,
            data_page_offset: offset,
            dictionary_page_offset: None,
            min,
            max,
            null_count: 0,
        })
    }

    fn write_chunk(&mut self, field: usize, col: ColumnData<'_>) -> Result<ChunkMeta, Error> {
        let (name, ty) = &self.fields[field];
        let mismatch = || err(format!("column {name:?} does not hold {ty:?} data"));
        let n = col.len();
        match (ty, col) {
            (FieldType::F32, ColumnData::F32(v)) => {
                let s = min_max(v, |x: f32| !x.is_nan())
                    .map(|(a, b)| (a.to_le_bytes().to_vec(), b.to_le_bytes().to_vec()));
                self.write_plain(field, as_bytes(v), n, s)
            }
            (FieldType::F64, ColumnData::F64(v)) => {
                let s = min_max(v, |x: f64| !x.is_nan())
                    .map(|(a, b)| (a.to_le_bytes().to_vec(), b.to_le_bytes().to_vec()));
                self.write_plain(field, as_bytes(v), n, s)
            }
            (FieldType::I32, ColumnData::I32(v)) => {
                let s = min_max(v, |_| true)
                    .map(|(a, b)| (a.to_le_bytes().to_vec(), b.to_le_bytes().to_vec()));
                self.write_plain(field, as_bytes(v), n, s)
            }
            (FieldType::I64, ColumnData::I64(v)) => {
                let s = min_max(v, |_| true)
                    .map(|(a, b)| (a.to_le_bytes().to_vec(), b.to_le_bytes().to_vec()));
                self.write_plain(field, as_bytes(v), n, s)
            }
            (FieldType::U32, ColumnData::U32(v)) => {
                let s = min_max(v, |_| true)
                    .map(|(a, b)| (a.to_le_bytes().to_vec(), b.to_le_bytes().to_vec()));
                self.write_plain(field, as_bytes(v), n, s)
            }
            (FieldType::Dictionary(cats), ColumnData::Codes(codes)) => {
                let ncat = cats.len();
                if let Some(bad) = codes.iter().find(|&&c| c >= 0 && c as usize >= ncat) {
                    return Err(err(format!(
                        "column {name:?} has code {bad} for {ncat} categories"
                    )));
                }
                let mut dict = Vec::new();
                for c in cats {
                    let clen = u32::try_from(c.len())
                        .map_err(|_| err("Parquet dictionary string exceeds 2^32 - 1 bytes"))?;
                    dict.extend_from_slice(&clen.to_le_bytes());
                    dict.extend_from_slice(c.as_bytes());
                }
                let dict_header = page_header(PAGE_DICTIONARY, dict.len(), ncat, ENC_PLAIN)?;

                let levels: Vec<u32> = codes.iter().map(|&c| (c >= 0) as u32).collect();
                let present: Vec<u32> = codes
                    .iter()
                    .filter(|&&c| c >= 0)
                    .map(|&c| c as u32)
                    .collect();
                let null_count = (n - present.len()) as i64;
                let mut body = vec![0u8; 4];
                encode_hybrid(&mut body, &levels, 1);
                let def_len = u32::try_from(body.len() - 4).map_err(|_| {
                    err("Parquet page exceeds 2^31 - 1 bytes; use smaller row groups")
                })?;
                body[..4].copy_from_slice(&def_len.to_le_bytes());
                let width = bit_width(ncat);
                body.push(width);
                encode_hybrid(&mut body, &present, width);
                let data_header = page_header(PAGE_DATA, body.len(), n, ENC_RLE_DICTIONARY)?;

                let dict_offset = self.pos as i64;
                self.write(&dict_header)?;
                self.write(&dict)?;
                let data_offset = self.pos as i64;
                self.write(&data_header)?;
                self.write(&body)?;
                Ok(ChunkMeta {
                    field,
                    num_values: n as i64,
                    size: (dict_header.len() + dict.len() + data_header.len() + body.len()) as i64,
                    data_page_offset: data_offset,
                    dictionary_page_offset: Some(dict_offset),
                    min: None,
                    max: None,
                    null_count,
                })
            }
            _ => Err(mismatch()),
        }
    }

    /// Writes the footer and returns the output.
    pub fn finish(mut self) -> Result<W, Error> {
        let mut t = ThriftWriter::default();
        t.begin();
        t.i32(1, 1);
        t.list(2, CT_STRUCT, self.fields.len() + 1);
        t.begin();
        t.binary(4, b"schema");
        t.i32(5, self.fields.len() as i32);
        t.end();
        for (name, ty) in &self.fields {
            t.begin();
            let physical = match ty {
                FieldType::F32 => T_FLOAT,
                FieldType::F64 => T_DOUBLE,
                FieldType::I32 | FieldType::U32 => T_INT32,
                FieldType::I64 => T_INT64,
                FieldType::Dictionary(_) => T_BYTE_ARRAY,
            };
            t.i32(1, physical);
            let dictionary = matches!(ty, FieldType::Dictionary(_));
            t.i32(3, if dictionary { OPTIONAL } else { REQUIRED });
            t.binary(4, name.as_bytes());
            match ty {
                FieldType::Dictionary(_) => {
                    t.i32(6, CONVERTED_UTF8);
                    t.struct_field(10);
                    t.empty_struct(1);
                    t.end();
                }
                FieldType::U32 => {
                    t.i32(6, CONVERTED_UINT_32);
                    t.struct_field(10);
                    t.struct_field(10);
                    t.i8(1, 32);
                    t.bool(2, false);
                    t.end();
                    t.end();
                }
                _ => {}
            }
            t.end();
        }
        let num_rows: i64 = self.groups.iter().map(|g| g.num_rows).sum();
        t.i64(3, num_rows);
        t.list(4, CT_STRUCT, self.groups.len());
        for g in &self.groups {
            t.begin();
            t.list(1, CT_STRUCT, g.chunks.len());
            for c in &g.chunks {
                let (name, ty) = &self.fields[c.field];
                let start = c.dictionary_page_offset.unwrap_or(c.data_page_offset);
                t.begin();
                t.i64(2, start);
                t.struct_field(3);
                let (physical, encodings): (i32, &[i32]) = match ty {
                    FieldType::F32 => (T_FLOAT, &[ENC_PLAIN, ENC_RLE]),
                    FieldType::F64 => (T_DOUBLE, &[ENC_PLAIN, ENC_RLE]),
                    FieldType::I32 | FieldType::U32 => (T_INT32, &[ENC_PLAIN, ENC_RLE]),
                    FieldType::I64 => (T_INT64, &[ENC_PLAIN, ENC_RLE]),
                    FieldType::Dictionary(_) => {
                        (T_BYTE_ARRAY, &[ENC_PLAIN, ENC_RLE, ENC_RLE_DICTIONARY])
                    }
                };
                t.i32(1, physical);
                t.i32_list(2, encodings);
                t.list(3, CT_BINARY, 1);
                t.raw_binary(name.as_bytes());
                t.i32(4, 0);
                t.i64(5, c.num_values);
                t.i64(6, c.size);
                t.i64(7, c.size);
                t.i64(9, c.data_page_offset);
                if let Some(d) = c.dictionary_page_offset {
                    t.i64(11, d);
                }
                t.struct_field(12);
                t.i64(3, c.null_count);
                if let (Some(lo), Some(hi)) = (&c.min, &c.max) {
                    t.binary(5, hi);
                    t.binary(6, lo);
                }
                t.end();
                t.end();
                t.end();
            }
            let size: i64 = g.chunks.iter().map(|c| c.size).sum();
            t.i64(2, size);
            t.i64(3, g.num_rows);
            if let Some(c) = g.chunks.first() {
                t.i64(5, c.dictionary_page_offset.unwrap_or(c.data_page_offset));
            }
            t.i64(6, size);
            t.end();
        }
        if !self.key_value.is_empty() {
            t.list(5, CT_STRUCT, self.key_value.len());
            for (k, v) in &self.key_value {
                t.begin();
                t.binary(1, k.as_bytes());
                t.binary(2, v.as_bytes());
                t.end();
            }
        }
        t.binary(
            6,
            concat!("datashader-rs version ", env!("CARGO_PKG_VERSION")).as_bytes(),
        );
        // TypeDefinedOrder for every column, so readers trust min_value and max_value.
        t.list(7, CT_STRUCT, self.fields.len());
        for _ in &self.fields {
            t.begin();
            t.empty_struct(1);
            t.end();
        }
        t.end();
        let footer = t.buf;
        self.write(&footer)?;
        self.write(&(footer.len() as u32).to_le_bytes())?;
        self.write(MAGIC)?;
        self.out.flush().map_err(io)?;
        Ok(self.out)
    }
}

fn io(e: std::io::Error) -> Error {
    err(format!("writing Parquet failed: {e}"))
}

// ---------------------------------------------------------------------------
// Reader.
// ---------------------------------------------------------------------------

/// What a field holds, as far as this reader can read it.
#[derive(Clone, Debug, PartialEq)]
pub enum FieldKind {
    F32,
    F64,
    I32,
    I64,
    U32,
    /// Dictionary-encoded strings, read as int32 codes into the categories of the first
    /// row group's dictionary (every row group must have the same one).
    Dictionary(Vec<String>),
    /// Not readable here, and why.
    Other(String),
}

impl FieldKind {
    /// Bytes per value of a fixed-width kind.
    pub fn width(&self) -> Option<usize> {
        match self {
            FieldKind::F32 | FieldKind::I32 | FieldKind::U32 => Some(4),
            FieldKind::F64 | FieldKind::I64 => Some(8),
            _ => None,
        }
    }

    pub fn name(&self) -> &str {
        match self {
            FieldKind::F32 => "float32",
            FieldKind::F64 => "float64",
            FieldKind::I32 => "int32",
            FieldKind::I64 => "int64",
            FieldKind::U32 => "uint32",
            FieldKind::Dictionary(_) => "dictionary",
            FieldKind::Other(_) => "other",
        }
    }
}

/// Where one column chunk's data is.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Chunk {
    /// Byte offset of the values (the PLAIN values of a fixed-width chunk, or the bit width
    /// byte and indices of a dictionary chunk).
    pub values: usize,
    /// Bytes from `values` to the end of the page.
    pub values_len: usize,
    /// Byte offset of the definition levels (with their 4-byte length) of an optional chunk.
    pub levels: Option<usize>,
    pub num_values: usize,
    pub null_count: Option<u64>,
    /// The chunk's statistics as float64, when it has them and they are numbers.
    pub min: Option<f64>,
    pub max: Option<f64>,
    /// Bytes of the chunk in the file, headers included.
    pub size: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RowGroup {
    pub num_rows: usize,
    /// Row of the file this group starts at.
    pub first_row: usize,
    /// One per field; default (empty) for fields that are [`FieldKind::Other`].
    pub chunks: Vec<Chunk>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub num_rows: usize,
    pub fields: Vec<(String, FieldKind)>,
    pub row_groups: Vec<RowGroup>,
    pub key_value: Vec<(String, String)>,
}

fn stat(bytes: Option<&[u8]>, kind: &FieldKind) -> Option<f64> {
    let b = bytes?;
    Some(match (kind, b.len()) {
        (FieldKind::F32, 4) => f32::from_le_bytes(b.try_into().ok()?) as f64,
        (FieldKind::F64, 8) => f64::from_le_bytes(b.try_into().ok()?),
        (FieldKind::I32, 4) => i32::from_le_bytes(b.try_into().ok()?) as f64,
        (FieldKind::U32, 4) => u32::from_le_bytes(b.try_into().ok()?) as f64,
        (FieldKind::I64, 8) => i64::from_le_bytes(b.try_into().ok()?) as f64,
        _ => return None,
    })
}

/// The schema type of a leaf, or why it is not readable.
fn leaf_kind(e: &Fields<'_>) -> FieldKind {
    let unsigned = e.int(6) == Some(CONVERTED_UINT_32 as i64);
    match e.int(1).map(|t| t as i32) {
        Some(T_BYTE_ARRAY) => FieldKind::Dictionary(Vec::new()),
        Some(T_FLOAT) => FieldKind::F32,
        Some(T_DOUBLE) => FieldKind::F64,
        Some(T_INT32) if unsigned => FieldKind::U32,
        Some(T_INT32) if e.int(6).is_none() => FieldKind::I32,
        Some(T_INT64) if e.int(6).is_none() => FieldKind::I64,
        _ => FieldKind::Other("unsupported column type".into()),
    }
}

/// The chunk of a field in one row group, from its metadata and page headers. An `optional`
/// field's data pages start with definition levels; numbers are readable only without nulls.
fn read_chunk(
    buf: &[u8],
    meta: &Fields<'_>,
    kind: &mut FieldKind,
    optional: bool,
) -> Result<Chunk, String> {
    if meta.int(4).unwrap_or(0) != 0 {
        return Err("compressed columns are not supported".into());
    }
    let num_values = meta.int(5).unwrap_or(-1);
    let num_values = usize::try_from(num_values).map_err(|_| "bad value count".to_string())?;
    let size = meta.int(7).unwrap_or(0).max(0) as usize;
    let data_offset = meta.int(9).ok_or("no data page offset")? as usize;
    let stats = meta.strukt(12);
    let header_at = |at: usize| -> Result<(Fields<'_>, usize), String> {
        let b = buf.get(at..).ok_or("page offset out of bounds")?;
        let (h, len) = parse_struct(b).map_err(|e| e.to_string())?;
        Ok((h, at + len))
    };
    let dictionary = matches!(kind, FieldKind::Dictionary(_));
    if dictionary {
        let dict_at = meta
            .int(11)
            .ok_or("dictionary column without a dictionary page")? as usize;
        let (h, body) = header_at(dict_at)?;
        if h.int(1) != Some(PAGE_DICTIONARY as i64) {
            return Err("expected a dictionary page".into());
        }
        let dh = h.strukt(7).ok_or("dictionary page without its header")?;
        if !matches!(
            dh.int(2).map(|e| e as i32),
            Some(ENC_PLAIN | ENC_PLAIN_DICTIONARY)
        ) {
            return Err("dictionary page is not PLAIN".into());
        }
        let n = dh.int(1).unwrap_or(0).max(0) as usize;
        let len = h.int(3).unwrap_or(-1);
        let len = usize::try_from(len).map_err(|_| "bad dictionary page size".to_string())?;
        let end = body
            .checked_add(len)
            .ok_or("dictionary page out of bounds")?;
        let page = buf.get(body..end).ok_or("dictionary page out of bounds")?;
        let mut cats = Vec::with_capacity(n.min(page.len() / 4));
        let mut at = 0usize;
        for _ in 0..n {
            let l_end = at.checked_add(4).ok_or("dictionary page ends early")?;
            let l = page
                .get(at..l_end)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize)
                .ok_or("dictionary page ends early")?;
            let s_end = l_end.checked_add(l).ok_or("dictionary page ends early")?;
            let s = page.get(l_end..s_end).ok_or("dictionary page ends early")?;
            cats.push(String::from_utf8_lossy(s).into_owned());
            at = s_end;
        }
        match kind {
            FieldKind::Dictionary(c) if c.is_empty() => *c = cats,
            FieldKind::Dictionary(c) if *c == cats => {}
            _ => return Err("row groups have different dictionaries".into()),
        }
    } else if meta.int(11).is_some() {
        return Err("dictionary-encoded numbers are not supported".into());
    }
    let (h, body) = header_at(data_offset)?;
    if h.int(1) != Some(PAGE_DATA as i64) {
        return Err("only version 1 data pages are supported".into());
    }
    let dh = h.strukt(5).ok_or("data page without its header")?;
    if dh.int(1) != Some(num_values as i64) {
        return Err("chunks with several data pages are not supported".into());
    }
    let len = h.int(3).unwrap_or(-1);
    let len = usize::try_from(len).map_err(|_| "bad page size".to_string())?;
    if body.checked_add(len).is_none_or(|e| e > buf.len()) {
        return Err("data page out of bounds".into());
    }
    let encoding = dh.int(2).map(|e| e as i32);
    let null_count = stats.and_then(|s| s.int(3)).map(|v| v.max(0) as u64);
    let (start, levels) = if optional {
        let dl = buf.get(body..body + 4).ok_or("data page ends early")?;
        let dl = u32::from_le_bytes(dl.try_into().unwrap()) as usize;
        let hdr = dl
            .checked_add(4)
            .ok_or("definition levels run past the page")?;
        if hdr > len {
            return Err("definition levels run past the page".into());
        }
        (body + hdr, Some(body))
    } else {
        (body, None)
    };
    let values = if dictionary {
        if !matches!(encoding, Some(ENC_RLE_DICTIONARY | ENC_PLAIN_DICTIONARY)) {
            return Err("strings that are not dictionary-encoded are not supported".into());
        }
        start
    } else {
        if encoding != Some(ENC_PLAIN) {
            return Err("only PLAIN numbers are supported".into());
        }
        if optional && null_count != Some(0) {
            return Err("numeric columns with nulls are not supported".into());
        }
        let width = kind.width().unwrap_or(0);
        let needed = num_values
            .checked_mul(width)
            .and_then(|b| start.checked_add(b))
            .ok_or("data page is shorter than its values")?;
        if body + len < needed {
            return Err("data page is shorter than its values".into());
        }
        start
    };
    let (min, max) = match stats {
        Some(s) => (
            stat(s.binary(6).or_else(|| s.binary(2)), kind),
            stat(s.binary(5).or_else(|| s.binary(1)), kind),
        ),
        None => (None, None),
    };
    Ok(Chunk {
        values,
        values_len: body + len - values,
        // Numbers without nulls are read without their levels.
        levels: levels.filter(|_| dictionary),
        num_values,
        null_count,
        min,
        max,
        size,
    })
}

/// Parses the footer of a Parquet file and the page headers of its chunks; see the [module
/// documentation](self). Fails only when the file itself is malformed or nested (columns
/// inside structs or lists).
pub fn read_layout(buf: &[u8]) -> Result<Layout, Error> {
    let n = buf.len();
    if n < 12 || &buf[..4] != MAGIC || &buf[n - 4..] != MAGIC {
        return Err(err("not a Parquet file"));
    }
    let footer_len = u32::from_le_bytes(buf[n - 8..n - 4].try_into().unwrap()) as usize;
    if footer_len + 12 > n {
        return Err(err("Parquet footer length is out of bounds"));
    }
    let (meta, _) = parse_struct(&buf[n - 8 - footer_len..n - 8])?;
    let num_rows = meta.need_int(3, "num_rows")?.max(0) as usize;
    let schema: Vec<&Fields<'_>> = meta
        .list(2)
        .iter()
        .filter_map(|v| match v {
            Value::Struct(f) => Some(f),
            _ => None,
        })
        .collect();
    if schema.is_empty() {
        return Err(err("Parquet schema is empty"));
    }
    let mut fields = Vec::with_capacity(schema.len() - 1);
    let mut optional = Vec::with_capacity(schema.len() - 1);
    for e in &schema[1..] {
        if e.int(5).unwrap_or(0) > 0 {
            return Err(err("nested Parquet columns are not supported"));
        }
        fields.push((e.string(4).unwrap_or_default(), leaf_kind(e)));
        optional.push(e.int(3) == Some(OPTIONAL as i64));
    }
    let mut row_groups = Vec::new();
    let mut first_row = 0usize;
    for g in meta.list(4) {
        let Value::Struct(g) = g else {
            return Err(err("malformed row group"));
        };
        let rows = g.need_int(3, "row group num_rows")?.max(0) as usize;
        let cols = g.list(1);
        if cols.len() != fields.len() {
            return Err(err("row group has the wrong number of columns"));
        }
        let mut chunks = Vec::with_capacity(cols.len());
        for ((c, (name, kind)), &optional) in cols.iter().zip(fields.iter_mut()).zip(&optional) {
            let meta = match c {
                Value::Struct(f) => f.strukt(3),
                _ => None,
            };
            let chunk = match (&kind, meta) {
                (FieldKind::Other(_), _) => Chunk::default(),
                (_, None) => {
                    *kind = FieldKind::Other("column chunk without metadata".into());
                    Chunk::default()
                }
                (_, Some(m)) => match read_chunk(buf, m, kind, optional) {
                    Ok(ch) if ch.num_values == rows => ch,
                    Ok(_) => {
                        *kind = FieldKind::Other(format!("{name}: repeated values"));
                        Chunk::default()
                    }
                    Err(why) => {
                        *kind = FieldKind::Other(why);
                        Chunk::default()
                    }
                },
            };
            chunks.push(chunk);
        }
        row_groups.push(RowGroup {
            num_rows: rows,
            first_row,
            chunks,
        });
        first_row = first_row
            .checked_add(rows)
            .ok_or_else(|| err("row count overflow"))?;
    }
    if first_row != num_rows {
        return Err(err("row groups do not add up to the file's rows"));
    }
    let key_value = meta
        .list(5)
        .iter()
        .filter_map(|v| match v {
            Value::Struct(f) => Some((f.string(1)?, f.string(2).unwrap_or_default())),
            _ => None,
        })
        .collect();
    Ok(Layout {
        num_rows,
        fields,
        row_groups,
        key_value,
    })
}

/// The codes of a dictionary-encoded chunk ([`FieldKind::Dictionary`]) into `out`, with -1
/// for nulls. `out` must hold the chunk's values.
pub fn read_codes(buf: &[u8], chunk: &Chunk, out: &mut [i32]) -> Result<(), Error> {
    let n = chunk.num_values;
    if out.len() != n {
        return Err(err(format!("codes need {n} slots, got {}", out.len())));
    }
    let page_end = chunk.values + chunk.values_len;
    let page = buf
        .get(chunk.values..page_end)
        .ok_or_else(|| err("chunk out of bounds"))?;
    let mut present = 0usize;
    match chunk.levels {
        Some(at) => {
            let len = u32::from_le_bytes(
                buf.get(at..at + 4)
                    .ok_or_else(|| err("chunk out of bounds"))?
                    .try_into()
                    .unwrap(),
            ) as usize;
            let levels = buf
                .get(at + 4..at + 4 + len)
                .ok_or_else(|| err("chunk out of bounds"))?;
            let mut i = 0;
            decode_hybrid(levels, 1, n, |v| {
                // 1 marks a value, 0 a null; the codes fill in below.
                out[i] = v as i32 - 1;
                present += v as usize;
                i += 1;
            })?;
        }
        None => {
            out.fill(0);
            present = n;
        }
    }
    let (&width, indices) = page
        .split_first()
        .ok_or_else(|| err("dictionary data page has no bit width"))?;
    let mut codes = Vec::with_capacity(present);
    decode_hybrid(indices, width, present, |v| codes.push(v as i32))?;
    let mut it = codes.into_iter();
    for slot in out.iter_mut().filter(|s| **s == 0) {
        *slot = it.next().unwrap_or(-1);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(values: &[u32], width: u8) {
        let mut buf = Vec::new();
        encode_hybrid(&mut buf, values, width);
        let mut out = Vec::new();
        decode_hybrid(&buf, width, values.len(), |v| out.push(v)).unwrap();
        assert_eq!(out, values);
    }

    #[test]
    fn hybrid_encoding_round_trips() {
        roundtrip(&[], 3);
        roundtrip(&[5], 3);
        roundtrip(&[1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], 1);
        let mut s = 7u64;
        for width in [1u8, 2, 3, 5, 8, 13, 17, 32] {
            let max = if width == 32 {
                u32::MAX as u64
            } else {
                (1u64 << width) - 1
            };
            let mut v = Vec::new();
            for i in 0..5000 {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                // Stretches of repeats mixed with noise, to exercise both run kinds.
                let x = if (i / 37) % 3 == 0 { 3 } else { s >> 33 };
                v.push((x & max) as u32);
            }
            roundtrip(&v, width);
        }
    }

    fn sample() -> Vec<u8> {
        let fields = vec![
            ("x".to_string(), FieldType::F32),
            ("v".to_string(), FieldType::F64),
            ("row".to_string(), FieldType::U32),
            (
                "cat".to_string(),
                FieldType::Dictionary(vec!["a".into(), "bb".into(), "ccc".into()]),
            ),
        ];
        let mut w =
            Writer::new(Vec::new(), fields, vec![("datashader".into(), "{}".into())]).unwrap();
        let x = [1.5f32, f32::NAN, -2.0];
        let v = [0.25f64, 1.0, 3.0];
        let row = [2u32, 0, 1];
        let cat = [2i32, -1, 0];
        w.write_row_group(&[
            ColumnData::F32(&x),
            ColumnData::F64(&v),
            ColumnData::U32(&row),
            ColumnData::Codes(&cat),
        ])
        .unwrap();
        let x = [7.0f32; 20];
        let v = [f64::NAN; 20];
        let row: Vec<u32> = (3..23).collect();
        let cat: Vec<i32> = (0..20).map(|i| i % 3).collect();
        w.write_row_group(&[
            ColumnData::F32(&x),
            ColumnData::F64(&v),
            ColumnData::U32(&row),
            ColumnData::Codes(&cat),
        ])
        .unwrap();
        w.finish().unwrap()
    }

    #[test]
    fn layout_finds_aligned_values_and_statistics() {
        let buf = sample();
        let l = read_layout(&buf).unwrap();
        assert_eq!(l.num_rows, 23);
        assert_eq!(l.key_value, vec![("datashader".into(), "{}".into())]);
        let kinds: Vec<_> = l
            .fields
            .iter()
            .map(|(n, k)| (n.as_str(), k.name()))
            .collect();
        assert_eq!(
            kinds,
            [
                ("x", "float32"),
                ("v", "float64"),
                ("row", "uint32"),
                ("cat", "dictionary")
            ]
        );
        assert_eq!(
            l.fields[3].1,
            FieldKind::Dictionary(vec!["a".into(), "bb".into(), "ccc".into()])
        );
        let g = &l.row_groups[0];
        assert_eq!((g.num_rows, g.first_row), (3, 0));
        assert_eq!(l.row_groups[1].first_row, 3);
        for c in &g.chunks[..3] {
            assert_eq!(c.values % ALIGN, 0);
        }
        let x = &g.chunks[0];
        let xs: Vec<f32> = buf[x.values..x.values + 12]
            .chunks(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(xs[0], 1.5);
        assert!(xs[1].is_nan());
        assert_eq!((x.min, x.max), (Some(-2.0), Some(1.5)));
        assert_eq!(l.row_groups[1].chunks[1].min, None);
        assert_eq!(l.row_groups[1].chunks[2].min, Some(3.0));
        assert_eq!(l.row_groups[1].chunks[2].max, Some(22.0));

        let mut codes = vec![0; 3];
        read_codes(&buf, &g.chunks[3], &mut codes).unwrap();
        assert_eq!(codes, [2, -1, 0]);
        assert_eq!(g.chunks[3].null_count, Some(1));
        let mut codes = vec![0; 20];
        read_codes(&buf, &l.row_groups[1].chunks[3], &mut codes).unwrap();
        assert_eq!(codes, (0..20).map(|i| i % 3).collect::<Vec<_>>());
    }

    #[test]
    fn writer_checks_its_input() {
        let mut w = Writer::new(
            Vec::new(),
            vec![
                ("x".into(), FieldType::F32),
                ("c".into(), FieldType::Dictionary(vec!["a".into()])),
            ],
            vec![],
        )
        .unwrap();
        let x = [1.0f32, 2.0];
        assert!(w
            .write_row_group(&[ColumnData::F32(&x), ColumnData::Codes(&[0])])
            .is_err());
        assert!(w
            .write_row_group(&[ColumnData::F64(&[1.0, 2.0]), ColumnData::Codes(&[0, 0])])
            .is_err());
        assert!(w
            .write_row_group(&[ColumnData::F32(&x), ColumnData::Codes(&[0, 1])])
            .is_err());
        assert!(Writer::new(Vec::new(), vec![], vec![]).is_err());
    }

    #[test]
    fn malformed_files_are_errors_not_panics() {
        let buf = sample();
        assert!(read_layout(b"PAR1").is_err());
        assert!(read_layout(&buf[..buf.len() - 1]).is_err());
        for cut in [10usize, 50, 100, 200] {
            let mut b = buf.clone();
            let n = b.len();
            let footer_len = u32::from_le_bytes(b[n - 8..n - 4].try_into().unwrap()) as usize;
            let start = n - 8 - footer_len;
            // Garbage in the footer must not panic.
            for i in (start..n - 8).step_by(cut) {
                b[i] ^= 0x5a;
            }
            let _ = read_layout(&b);
        }
        // A map of 2^63 boolean pairs in a few bytes must be refused, not iterated.
        let mut footer = vec![0x1b];
        footer.extend_from_slice(&[0xff; 9]);
        footer.extend_from_slice(&[0x01, 0x11]);
        let mut b = MAGIC.to_vec();
        b.extend_from_slice(&footer);
        b.extend_from_slice(&(footer.len() as u32).to_le_bytes());
        b.extend_from_slice(MAGIC);
        assert!(read_layout(&b).is_err());
    }

    #[test]
    fn page_header_rejects_sizes_over_i32_max() {
        assert!(page_header(PAGE_DATA, i32::MAX as usize + 1, 1, ENC_PLAIN).is_err());
        assert!(page_header(PAGE_DICTIONARY, i32::MAX as usize + 1, 1, ENC_PLAIN).is_err());
        assert!(page_header(PAGE_DATA, i32::MAX as usize, 1, ENC_PLAIN).is_ok());
    }

    #[test]
    fn read_layout_rejects_overflowing_num_values() {
        // Craft a minimal F64 Parquet file with 1 value (8 bytes) but num_values = (1<<61)+1.
        let fake_n: i64 = (1 << 61) + 1;
        let mut buf = MAGIC.to_vec();
        let data_offset = buf.len() as i64;
        let mut ph = ThriftWriter::default();
        ph.begin();
        ph.i32(1, PAGE_DATA);
        ph.i32(2, 8);
        ph.i32(3, 8);
        ph.struct_field(5);
        ph.i64(1, fake_n);
        ph.i32(2, ENC_PLAIN);
        ph.i32(3, ENC_RLE);
        ph.i32(4, ENC_RLE);
        ph.end();
        ph.end();
        let chunk_size = (ph.buf.len() + 8) as i64;
        buf.extend_from_slice(&ph.buf);
        buf.extend_from_slice(&1.0f64.to_le_bytes());

        let mut t = ThriftWriter::default();
        t.begin();
        t.i32(1, 1);
        t.list(2, CT_STRUCT, 2);
        t.begin();
        t.binary(4, b"schema");
        t.i32(5, 1);
        t.end();
        t.begin();
        t.i32(1, T_DOUBLE);
        t.i32(3, REQUIRED);
        t.binary(4, b"v");
        t.end();
        t.i64(3, fake_n);
        t.list(4, CT_STRUCT, 1);
        t.begin();
        t.list(1, CT_STRUCT, 1);
        t.begin();
        t.i64(2, data_offset);
        t.struct_field(3);
        t.i32(1, T_DOUBLE);
        t.i32_list(2, &[ENC_PLAIN, ENC_RLE]);
        t.list(3, CT_BINARY, 1);
        t.raw_binary(b"v");
        t.i32(4, 0);
        t.i64(5, fake_n);
        t.i64(6, chunk_size);
        t.i64(7, chunk_size);
        t.i64(9, data_offset);
        t.end();
        t.end();
        t.i64(2, chunk_size);
        t.i64(3, fake_n);
        t.end();
        t.end();
        buf.extend_from_slice(&t.buf);
        buf.extend_from_slice(&(t.buf.len() as u32).to_le_bytes());
        buf.extend_from_slice(MAGIC);

        let layout = read_layout(&buf).unwrap();
        assert!(
            matches!(layout.fields[0].1, FieldKind::Other(_)),
            "expected FieldKind::Other for overflowing num_values, got {:?}",
            layout.fields[0].1
        );
    }
}
