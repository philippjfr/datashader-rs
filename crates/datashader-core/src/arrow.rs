//! A minimal reader for the Arrow IPC stream and file formats.
//!
//! [`read_ipc`] parses the schema, record batches and dictionary batches of an IPC buffer
//! without copying any column data: it returns where each column's buffers live in the
//! input, so callers (the Python bindings, the tests that hold datashader.js to the same
//! layout) can view them in place. [`Ipc::column`] and [`Ipc::codes`] assemble a typed column
//! for Rust callers, borrowing when the column is a single aligned chunk without nulls.
//!
//! Columns of float32, float64, (un)signed 8 to 64 bit integers and dictionary-encoded
//! strings are readable; columns of other types are parsed past and reported as
//! [`DataType::Other`]. Compressed bodies, big-endian data and dictionary replacement
//! (as opposed to deltas) are rejected.

use std::borrow::Cow;
use std::collections::HashMap;

use crate::geoarrow::OffsetBuffer;
use crate::Error;

fn err(msg: impl Into<String>) -> Error {
    Error::InvalidArrow(msg.into())
}

// ---------------------------------------------------------------------------
// FlatBuffers, read with every offset bounds-checked.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Table<'a> {
    buf: &'a [u8],
    pos: usize,
    vtable: usize,
    vtable_len: usize,
}

fn read_u16(buf: &[u8], pos: usize) -> Result<u16, Error> {
    buf.get(pos..pos + 2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .ok_or_else(|| err("flatbuffer offset out of bounds"))
}

fn read_u32(buf: &[u8], pos: usize) -> Result<u32, Error> {
    buf.get(pos..pos + 4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .ok_or_else(|| err("flatbuffer offset out of bounds"))
}

fn read_i64(buf: &[u8], pos: usize) -> Result<i64, Error> {
    buf.get(pos..pos + 8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .ok_or_else(|| err("flatbuffer offset out of bounds"))
}

/// Follows the uoffset stored at `pos`.
fn deref(buf: &[u8], pos: usize) -> Result<usize, Error> {
    pos.checked_add(read_u32(buf, pos)? as usize)
        .filter(|&p| p < buf.len())
        .ok_or_else(|| err("flatbuffer offset out of bounds"))
}

impl<'a> Table<'a> {
    fn at(buf: &'a [u8], pos: usize) -> Result<Self, Error> {
        let soffset = read_u32(buf, pos)? as i32 as i64;
        let vtable = usize::try_from(pos as i64 - soffset)
            .map_err(|_| err("flatbuffer vtable out of bounds"))?;
        let vtable_len = read_u16(buf, vtable)? as usize;
        if vtable_len < 4 || vtable + vtable_len > buf.len() {
            return Err(err("flatbuffer vtable out of bounds"));
        }
        Ok(Self {
            buf,
            pos,
            vtable,
            vtable_len,
        })
    }

    fn root(buf: &'a [u8]) -> Result<Self, Error> {
        Self::at(buf, deref(buf, 0)?)
    }

    fn field(&self, i: usize) -> Result<Option<usize>, Error> {
        let slot = 4 + 2 * i;
        if slot + 2 > self.vtable_len {
            return Ok(None);
        }
        let off = read_u16(self.buf, self.vtable + slot)? as usize;
        Ok((off != 0).then_some(self.pos + off))
    }

    fn u8(&self, i: usize, default: u8) -> Result<u8, Error> {
        match self.field(i)? {
            Some(p) => self
                .buf
                .get(p)
                .copied()
                .ok_or_else(|| err("field out of bounds")),
            None => Ok(default),
        }
    }

    fn i16(&self, i: usize, default: i16) -> Result<i16, Error> {
        Ok(match self.field(i)? {
            Some(p) => read_u16(self.buf, p)? as i16,
            None => default,
        })
    }

    fn i32(&self, i: usize, default: i32) -> Result<i32, Error> {
        Ok(match self.field(i)? {
            Some(p) => read_u32(self.buf, p)? as i32,
            None => default,
        })
    }

    fn i64(&self, i: usize, default: i64) -> Result<i64, Error> {
        Ok(match self.field(i)? {
            Some(p) => read_i64(self.buf, p)?,
            None => default,
        })
    }

    fn table(&self, i: usize) -> Result<Option<Table<'a>>, Error> {
        self.field(i)?
            .map(|p| Table::at(self.buf, deref(self.buf, p)?))
            .transpose()
    }

    /// The position of the first element and the length of a vector field.
    fn vector(&self, i: usize, elem: usize) -> Result<Option<(usize, usize)>, Error> {
        let Some(p) = self.field(i)? else {
            return Ok(None);
        };
        let start = deref(self.buf, p)?;
        let len = read_u32(self.buf, start)? as usize;
        let data = start + 4;
        if len
            .checked_mul(elem)
            .and_then(|b| b.checked_add(data))
            .is_none_or(|end| end > self.buf.len())
        {
            return Err(err("flatbuffer vector out of bounds"));
        }
        Ok(Some((data, len)))
    }

    fn string(&self, i: usize) -> Result<Option<String>, Error> {
        Ok(self
            .vector(i, 1)?
            .map(|(p, n)| String::from_utf8_lossy(&self.buf[p..p + n]).into_owned()))
    }

    fn tables(&self, i: usize) -> Result<Vec<Table<'a>>, Error> {
        let Some((p, n)) = self.vector(i, 4)? else {
            return Ok(Vec::new());
        };
        (0..n)
            .map(|k| Table::at(self.buf, deref(self.buf, p + 4 * k)?))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Schema
// ---------------------------------------------------------------------------

/// The logical type of a column, as far as this reader distinguishes them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DataType {
    /// IEEE float of 16, 32 or 64 bits. Half floats are parsed but not readable.
    Float { bits: u8 },
    /// Integer of 8, 16, 32 or 64 bits.
    Int { bits: u8, signed: bool },
    /// UTF-8 strings with int32 offsets (`large`: int64 offsets). Only readable as the
    /// values of a dictionary.
    Utf8 { large: bool },
    /// Any other Arrow type, by its name in the schema; parsed past but not readable.
    Other(&'static str),
}

impl DataType {
    /// Bytes per element of a fixed-width numeric type.
    pub fn width(&self) -> Option<usize> {
        match *self {
            DataType::Float { bits } | DataType::Int { bits, .. } => Some(bits as usize / 8),
            _ => None,
        }
    }

    /// The numpy-style name, e.g. `float32` or `uint8`.
    pub fn name(&self) -> String {
        match self {
            DataType::Float { bits } => format!("float{bits}"),
            DataType::Int { bits, signed } => {
                format!("{}int{bits}", if *signed { "" } else { "u" })
            }
            DataType::Utf8 { large: false } => "utf8".into(),
            DataType::Utf8 { large: true } => "large_utf8".into(),
            DataType::Other(name) => (*name).into(),
        }
    }
}

/// How a dictionary-encoded column refers to its dictionary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dictionary {
    pub id: i64,
    /// The type of the indices stored in the record batches.
    pub index: DataType,
}

/// A top-level column of the schema.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Field {
    pub name: String,
    /// The type of the values; for a dictionary-encoded column, that of the dictionary.
    pub data_type: DataType,
    pub dictionary: Option<Dictionary>,
    /// The field's custom metadata, e.g. `ARROW:extension:name`.
    pub metadata: Vec<(String, String)>,
}

impl Field {
    /// The value of a custom metadata key.
    pub fn meta(&self, key: &str) -> Option<&str> {
        self.metadata
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

/// One field of the schema tree with what is needed to walk its buffers.
#[derive(Clone, Debug)]
struct Node {
    data_type: DataType,
    dictionary: Option<Dictionary>,
    buffers: usize,
    variadic: bool,
    children: Vec<Node>,
    type_id: usize,
    // The size of a fixed_size_list.
    list_size: usize,
}

/// The buffers of one nested column in one record batch, children in schema order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tree {
    pub(crate) len: usize,
    pub(crate) null_count: usize,
    pub(crate) buffers: Vec<Span>,
    pub(crate) children: Vec<Tree>,
}

fn key_values(t: &Table<'_>, slot: usize) -> Result<Vec<(String, String)>, Error> {
    t.tables(slot)?
        .iter()
        .map(|kv| {
            Ok((
                kv.string(0)?.unwrap_or_default(),
                kv.string(1)?.unwrap_or_default(),
            ))
        })
        .collect()
}

const TYPE_NAMES: [&str; 27] = [
    "none",
    "null",
    "int",
    "float",
    "binary",
    "utf8",
    "bool",
    "decimal",
    "date",
    "time",
    "timestamp",
    "interval",
    "list",
    "struct",
    "union",
    "fixed_size_binary",
    "fixed_size_list",
    "map",
    "duration",
    "large_binary",
    "large_utf8",
    "large_list",
    "run_end_encoded",
    "binary_view",
    "utf8_view",
    "list_view",
    "large_list_view",
];

/// Deepest nesting of child fields accepted in a schema.
const MAX_DEPTH: usize = 64;

fn parse_node(field: &Table<'_>, depth: usize, budget: &mut usize) -> Result<Node, Error> {
    if depth > MAX_DEPTH {
        return Err(err(format!("schema nested deeper than {MAX_DEPTH} levels")));
    }
    *budget = budget
        .checked_sub(1)
        .ok_or_else(|| err("schema lists more fields than its metadata can hold"))?;
    let type_id = field.u8(2, 0)? as usize;
    let ty = field.table(3)?;
    let children = field
        .tables(5)?
        .iter()
        .map(|c| parse_node(c, depth + 1, budget))
        .collect::<Result<Vec<_>, _>>()?;
    let (data_type, buffers, variadic) = match type_id {
        2 => {
            let t = ty.ok_or_else(|| err("Int type without parameters"))?;
            let bits = t.i32(0, 0)?;
            if ![8, 16, 32, 64].contains(&bits) {
                return Err(err(format!("unsupported integer width {bits}")));
            }
            let signed = t.u8(1, 0)? != 0;
            (
                DataType::Int {
                    bits: bits as u8,
                    signed,
                },
                2,
                false,
            )
        }
        3 => {
            let precision = ty.map(|t| t.i16(0, 0)).transpose()?.unwrap_or(0);
            let bits = match precision {
                0 => 16,
                1 => 32,
                2 => 64,
                p => return Err(err(format!("unknown float precision {p}"))),
            };
            (DataType::Float { bits }, 2, false)
        }
        5 => (DataType::Utf8 { large: false }, 3, false),
        20 => (DataType::Utf8 { large: true }, 3, false),
        1 | 22 => (DataType::Other(TYPE_NAMES[type_id]), 0, false),
        13 | 16 => (DataType::Other(TYPE_NAMES[type_id]), 1, false),
        6..=12 | 15 | 17 | 18 | 21 => (DataType::Other(TYPE_NAMES[type_id]), 2, false),
        4 | 19 | 25 | 26 => (DataType::Other(TYPE_NAMES[type_id]), 3, false),
        14 => {
            // Sparse unions have only type ids, dense ones also offsets (no validity since v5).
            let dense = ty.map(|t| t.i16(0, 0)).transpose()?.unwrap_or(0) == 1;
            (DataType::Other("union"), if dense { 2 } else { 1 }, false)
        }
        23 | 24 => (DataType::Other(TYPE_NAMES[type_id]), 2, true),
        t => return Err(err(format!("unknown Arrow type id {t}"))),
    };
    let list_size = if type_id == 16 {
        let size = ty.map(|t| t.i32(0, 0)).transpose()?.unwrap_or(0);
        usize::try_from(size).map_err(|_| err("negative fixed_size_list size"))?
    } else {
        0
    };
    let dictionary = match field.table(4)? {
        None => None,
        Some(d) => {
            let index = match d.table(1)? {
                None => DataType::Int {
                    bits: 32,
                    signed: true,
                },
                Some(t) => {
                    let bits = t.i32(0, 32)?;
                    if ![8, 16, 32, 64].contains(&bits) {
                        return Err(err(format!("unsupported dictionary index width {bits}")));
                    }
                    DataType::Int {
                        bits: bits as u8,
                        signed: t.u8(1, 0)? != 0,
                    }
                }
            };
            Some(Dictionary {
                id: d.i64(0, 0)?,
                index,
            })
        }
    };
    // A dictionary-encoded field stores only its indices (validity and data) in a batch;
    // the value type's children live in the dictionary batch.
    let buffers = if dictionary.is_some() { 2 } else { buffers };
    let children = if dictionary.is_some() {
        Vec::new()
    } else {
        children
    };
    Ok(Node {
        data_type,
        dictionary,
        buffers,
        variadic,
        children,
        type_id,
        list_size,
    })
}

// ---------------------------------------------------------------------------
// Batches
// ---------------------------------------------------------------------------

/// A byte range of the input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub offset: usize,
    pub len: usize,
}

/// One column of one record batch (or the values of one dictionary batch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    /// Rows in this chunk.
    pub len: usize,
    pub null_count: usize,
    /// The validity bitmap (LSB first), absent when there are no nulls.
    pub validity: Option<Span>,
    /// String offsets (int32 or int64) for utf8 columns.
    pub offsets: Option<Span>,
    /// Fixed-width values, dictionary indices, or string bytes.
    pub data: Span,
}

/// The parsed layout of an IPC buffer: offsets into it, no column data.
#[derive(Clone, Debug, Default)]
pub struct Ipc {
    pub fields: Vec<Field>,
    pub num_rows: usize,
    /// `chunks[c]` holds column `c` of every record batch, in order.
    pub chunks: Vec<Vec<Chunk>>,
    /// The chunks of each dictionary, deltas appended in order.
    pub dictionaries: HashMap<i64, Vec<Chunk>>,
    // Per column, the buffers of each record batch of a column `chunks` cannot hold
    // (lists, structs, binary, ...).
    trees: Vec<Vec<Tree>>,
    nodes: Vec<Node>,
}

struct BatchCursor<'a> {
    body: usize,
    body_len: usize,
    version: i16,
    nodes: (usize, usize),
    buffers: (usize, usize),
    variadic: (usize, usize),
    next_node: usize,
    next_buffer: usize,
    next_variadic: usize,
    meta: &'a [u8],
}

impl BatchCursor<'_> {
    fn node(&mut self) -> Result<(usize, usize), Error> {
        if self.next_node >= self.nodes.1 {
            return Err(err("record batch has fewer field nodes than the schema"));
        }
        let p = self.nodes.0 + 16 * self.next_node;
        self.next_node += 1;
        let len = read_i64(self.meta, p)?;
        let nulls = read_i64(self.meta, p + 8)?;
        let len = usize::try_from(len).map_err(|_| err("invalid field node"))?;
        let nulls = usize::try_from(nulls).map_err(|_| err("invalid field node"))?;
        if nulls > len {
            return Err(err("invalid field node"));
        }
        Ok((len, nulls))
    }

    fn buffer(&mut self) -> Result<Span, Error> {
        if self.next_buffer >= self.buffers.1 {
            return Err(err("record batch has fewer buffers than the schema"));
        }
        let p = self.buffers.0 + 16 * self.next_buffer;
        self.next_buffer += 1;
        let offset = read_i64(self.meta, p)?;
        let len = read_i64(self.meta, p + 8)?;
        if offset < 0
            || len < 0
            || (offset as u64).saturating_add(len as u64) > self.body_len as u64
        {
            return Err(err("buffer outside the message body"));
        }
        Ok(Span {
            offset: self.body + offset as usize,
            len: len as usize,
        })
    }

    fn skip(&mut self, node: &Node) -> Result<(), Error> {
        self.tree(node).map(|_| ())
    }

    /// Reads past a field, returning where its buffers and its children's are.
    fn tree(&mut self, node: &Node) -> Result<Tree, Error> {
        let (len, null_count) = self.node()?;
        let mut n = node.buffers;
        if self.version < 4
            && node.dictionary.is_none()
            && matches!(node.data_type, DataType::Other("union"))
        {
            // Arrow metadata V4 still emitted a validity bitmap buffer for union arrays.
            n += 1;
        }
        if node.variadic {
            if self.next_variadic >= self.variadic.1 {
                return Err(err("missing variadic buffer count"));
            }
            let extra = usize::try_from(
                read_i64(self.meta, self.variadic.0 + 8 * self.next_variadic)?.max(0),
            )
            .map_err(|_| err("invalid variadic buffer count"))?;
            n = n
                .checked_add(extra)
                .ok_or_else(|| err("invalid variadic buffer count"))?;
            self.next_variadic += 1;
        }
        let buffers = (0..n).map(|_| self.buffer()).collect::<Result<_, _>>()?;
        let children = node
            .children
            .iter()
            .map(|c| self.tree(c))
            .collect::<Result<_, _>>()?;
        Ok(Tree {
            len,
            null_count,
            buffers,
            children,
        })
    }

    /// Reads the chunk of a readable field, or skips it and returns `None`.
    fn chunk(&mut self, node: &Node) -> Result<Option<Chunk>, Error> {
        let index = node.dictionary.as_ref().map(|d| &d.index);
        let ty = index.unwrap_or(&node.data_type);
        let Some(width) = chunk_width(node) else {
            self.skip(node)?;
            return Ok(None);
        };
        let (len, null_count) = self.node()?;
        let validity = self.buffer()?;
        let validity = (null_count > 0).then_some(validity);
        if let Some(v) = validity {
            if v.len < len.div_ceil(8) {
                return Err(err("validity bitmap shorter than the column"));
            }
        }
        let chunk = if let DataType::Utf8 { large } = ty {
            let offsets = self.buffer()?;
            let data = self.buffer()?;
            let w = if *large { 8 } else { 4 };
            if len > 0 {
                let needed = len
                    .checked_add(1)
                    .and_then(|n| n.checked_mul(w))
                    .ok_or_else(|| err("string offsets shorter than the column"))?;
                if offsets.len < needed {
                    return Err(err("string offsets shorter than the column"));
                }
            }
            Chunk {
                len,
                null_count,
                validity,
                offsets: Some(offsets),
                data,
            }
        } else {
            let data = self.buffer()?;
            let needed = len
                .checked_mul(width)
                .ok_or_else(|| err("data buffer shorter than the column"))?;
            if data.len < needed {
                return Err(err("data buffer shorter than the column"));
            }
            Chunk {
                len,
                null_count,
                validity,
                offsets: None,
                data,
            }
        };
        node.children.iter().try_for_each(|c| self.skip(c))?;
        Ok(Some(chunk))
    }
}

/// Bytes per value of a field [`Chunk`] holds (0 for strings), `None` for others.
fn chunk_width(node: &Node) -> Option<usize> {
    let ty = node
        .dictionary
        .as_ref()
        .map_or(&node.data_type, |d| &d.index);
    match ty {
        DataType::Float { bits: 16 } => None,
        DataType::Utf8 { .. } => Some(0),
        t => t.width(),
    }
}

fn readable(node: &Node) -> bool {
    chunk_width(node).is_some()
}

fn batch_cursor<'a>(
    rb: &Table<'a>,
    body: usize,
    body_len: usize,
    version: i16,
) -> Result<BatchCursor<'a>, Error> {
    if rb.table(3)?.is_some() {
        return Err(err(
            "compressed IPC bodies are not supported; write the data without compression",
        ));
    }
    Ok(BatchCursor {
        body,
        body_len,
        version,
        nodes: rb.vector(1, 16)?.unwrap_or((0, 0)),
        buffers: rb.vector(2, 16)?.unwrap_or((0, 0)),
        variadic: rb.vector(4, 8)?.unwrap_or((0, 0)),
        next_node: 0,
        next_buffer: 0,
        next_variadic: 0,
        meta: rb.buf,
    })
}

/// Parses an Arrow IPC stream or file (detected by the `ARROW1` magic).
pub fn read_ipc(bytes: &[u8]) -> Result<Ipc, Error> {
    let mut pos = 0;
    let mut end = bytes.len();
    if bytes.starts_with(b"ARROW1") {
        if bytes.len() < 18 || !bytes.ends_with(b"ARROW1") {
            return Err(err("truncated Arrow IPC file"));
        }
        let footer = read_u32(bytes, bytes.len() - 10)? as usize;
        end = (bytes.len() - 10)
            .checked_sub(footer)
            .filter(|&e| e >= 8)
            .ok_or_else(|| err("invalid Arrow IPC file footer"))?;
        pos = 8;
    }
    let mut schema: Option<Vec<Node>> = None;
    let mut ipc = Ipc::default();
    let mut batches_seen = false;
    while pos + 4 <= end {
        let mut len = read_u32(bytes, pos)?;
        pos += 4;
        if len == 0xFFFF_FFFF {
            if pos + 4 > end {
                break;
            }
            len = read_u32(bytes, pos)?;
            pos += 4;
        }
        if len == 0 {
            break;
        }
        let meta_end = pos
            .checked_add(len as usize)
            .filter(|&e| e <= end)
            .ok_or_else(|| err("message metadata past the end of the buffer"))?;
        let meta = &bytes[pos..meta_end];
        let message = Table::root(meta)?;
        let version = message.i16(0, 0)?;
        if version < 3 {
            return Err(err(format!(
                "Arrow metadata version V{} is not supported",
                version + 1
            )));
        }
        let header_type = message.u8(1, 0)?;
        let header = message.table(2)?;
        let body_len = message.i64(3, 0)?;
        let body = meta_end;
        let body_end = usize::try_from(body_len)
            .ok()
            .and_then(|l| body.checked_add(l))
            .filter(|&e| e <= end)
            .ok_or_else(|| err("message body past the end of the buffer"))?;
        let body_len = body_end - body;
        match (header_type, header) {
            (1, Some(s)) => {
                if s.i16(0, 0)? != 0 {
                    return Err(err("big-endian Arrow data is not supported"));
                }
                let fields = s.tables(1)?;
                // A Field table takes at least 16 bytes, so this never limits a real schema,
                // but a flatbuffer that lists the same child table many times cannot expand
                // exponentially.
                let mut budget = meta.len() / 8;
                let nodes = fields
                    .iter()
                    .map(|f| parse_node(f, 0, &mut budget))
                    .collect::<Result<Vec<_>, _>>()?;
                ipc.fields = fields
                    .iter()
                    .zip(&nodes)
                    .map(|(f, n)| {
                        Ok(Field {
                            name: f.string(0)?.unwrap_or_default(),
                            data_type: n.data_type.clone(),
                            dictionary: n.dictionary.clone(),
                            metadata: key_values(f, 6)?,
                        })
                    })
                    .collect::<Result<_, Error>>()?;
                ipc.chunks = vec![Vec::new(); nodes.len()];
                ipc.trees = vec![Vec::new(); nodes.len()];
                ipc.nodes = nodes.clone();
                schema = Some(nodes);
            }
            (2, Some(d)) => {
                let nodes = schema
                    .as_ref()
                    .ok_or_else(|| err("dictionary before the schema"))?;
                let id = d.i64(0, 0)?;
                let delta = d.u8(2, 0)? != 0;
                let rb = d
                    .table(1)?
                    .ok_or_else(|| err("dictionary batch without data"))?;
                let mut cursor = batch_cursor(&rb, body, body_len, version)?;
                let value_node = nodes
                    .iter()
                    .find(|n| n.dictionary.as_ref().is_some_and(|x| x.id == id))
                    .map(|n| Node {
                        dictionary: None,
                        buffers: 3,
                        ..n.clone()
                    });
                let chunk = match value_node {
                    Some(n) if matches!(n.data_type, DataType::Utf8 { .. }) => cursor.chunk(&n)?,
                    _ => None,
                };
                let entry = ipc.dictionaries.entry(id).or_default();
                if !delta && !entry.is_empty() {
                    if batches_seen {
                        return Err(err(
                            "dictionary replacement between batches is not supported; \
                             write one dictionary per column or use deltas",
                        ));
                    }
                    entry.clear();
                }
                entry.extend(chunk);
            }
            (3, Some(rb)) => {
                let nodes = schema
                    .as_ref()
                    .ok_or_else(|| err("record batch before the schema"))?;
                let rows =
                    usize::try_from(rb.i64(0, 0)?).map_err(|_| err("negative batch length"))?;
                let mut cursor = batch_cursor(&rb, body, body_len, version)?;
                for (c, node) in nodes.iter().enumerate() {
                    if !readable(node) {
                        let tree = cursor.tree(node)?;
                        if tree.len != rows {
                            return Err(err("column length differs from the batch length"));
                        }
                        ipc.trees[c].push(tree);
                        continue;
                    }
                    match cursor.chunk(node)? {
                        Some(chunk) if chunk.len != rows => {
                            return Err(err("column length differs from the batch length"))
                        }
                        Some(chunk) => ipc.chunks[c].push(chunk),
                        None => {}
                    }
                }
                ipc.num_rows = ipc
                    .num_rows
                    .checked_add(rows)
                    .ok_or_else(|| err("row count overflow"))?;
                batches_seen = true;
            }
            (t, _) => return Err(err(format!("unexpected IPC message type {t}"))),
        }
        // Messages are padded to 8 bytes; the body always ends on a boundary of the input.
        pos = body_end;
    }
    if schema.is_none() {
        return Err(err("no schema message in the Arrow IPC data"));
    }
    Ok(ipc)
}

// ---------------------------------------------------------------------------
// Typed access
// ---------------------------------------------------------------------------

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for i32 {}
}

/// A numeric type a column can be read as: `f32`, `f64` or `i32`. Sealed, because
/// [`Ipc::column`] reinterprets the input's bytes as `Self` and that is only sound for types
/// valid for every bit pattern.
pub trait Element: sealed::Sealed + Copy + Default + 'static {
    /// Converts one little-endian value of `ty`; `None` for a type this cannot hold.
    fn convert(ty: &DataType, bytes: &[u8]) -> Option<Self>;
    /// The value written for null rows.
    const NULL: Self;
    /// The type stored without conversion.
    const NATIVE: DataType;
}

fn le_f64(ty: &DataType, b: &[u8]) -> Option<f64> {
    Some(match *ty {
        DataType::Float { bits: 32 } => f32::from_le_bytes(b.try_into().ok()?) as f64,
        DataType::Float { bits: 64 } => f64::from_le_bytes(b.try_into().ok()?),
        DataType::Int {
            bits: 64,
            signed: false,
        } => u64::from_le_bytes(b.try_into().ok()?) as f64,
        DataType::Int { bits, signed } => le_i64(bits, signed, b)? as f64,
        _ => return None,
    })
}

fn le_i64(bits: u8, signed: bool, b: &[u8]) -> Option<i64> {
    Some(match (bits, signed) {
        (8, true) => b[0] as i8 as i64,
        (8, false) => b[0] as i64,
        (16, true) => i16::from_le_bytes(b.try_into().ok()?) as i64,
        (16, false) => u16::from_le_bytes(b.try_into().ok()?) as i64,
        (32, true) => i32::from_le_bytes(b.try_into().ok()?) as i64,
        (32, false) => u32::from_le_bytes(b.try_into().ok()?) as i64,
        (64, true) => i64::from_le_bytes(b.try_into().ok()?),
        (64, false) => i64::try_from(u64::from_le_bytes(b.try_into().ok()?)).unwrap_or(-1),
        _ => return None,
    })
}

impl Element for f64 {
    fn convert(ty: &DataType, b: &[u8]) -> Option<Self> {
        le_f64(ty, b)
    }
    const NULL: Self = f64::NAN;
    const NATIVE: DataType = DataType::Float { bits: 64 };
}

impl Element for f32 {
    fn convert(ty: &DataType, b: &[u8]) -> Option<Self> {
        match *ty {
            DataType::Int {
                bits: 64,
                signed: false,
            } => Some(u64::from_le_bytes(b.try_into().ok()?) as f32),
            DataType::Int {
                bits: 64,
                signed: true,
            } => Some(i64::from_le_bytes(b.try_into().ok()?) as f32),
            _ => le_f64(ty, b).map(|v| v as f32),
        }
    }
    const NULL: Self = f32::NAN;
    const NATIVE: DataType = DataType::Float { bits: 32 };
}

impl Element for i32 {
    fn convert(ty: &DataType, b: &[u8]) -> Option<Self> {
        match *ty {
            // Codes that do not fit are mapped to -1, which aggregation skips.
            DataType::Int { bits, signed } => {
                Some(le_i64(bits, signed, b)?.try_into().unwrap_or(-1))
            }
            _ => None,
        }
    }
    const NULL: Self = -1;
    const NATIVE: DataType = DataType::Int {
        bits: 32,
        signed: true,
    };
}

/// Category codes with the dictionary's strings, if the column has a dictionary.
pub type Categories<'a> = (Cow<'a, [i32]>, Option<Vec<String>>);

fn is_valid(bytes: &[u8], validity: Option<Span>, i: usize) -> bool {
    validity.is_none_or(|v| bytes[v.offset + i / 8] & (1 << (i % 8)) != 0)
}

impl Ipc {
    /// The index of the column called `name`.
    pub fn position(&self, name: &str) -> Result<usize, Error> {
        self.fields
            .iter()
            .position(|f| f.name == name)
            .ok_or_else(|| err(format!("no column {name:?} in the Arrow data")))
    }

    fn typed<'a, T: Element>(
        &self,
        bytes: &'a [u8],
        c: usize,
        ty: &DataType,
    ) -> Result<Cow<'a, [T]>, Error> {
        let field = &self.fields[c];
        let width = ty
            .width()
            .filter(|_| *ty != DataType::Float { bits: 16 })
            .ok_or_else(|| {
                err(format!(
                    "column {:?} has unsupported type {}",
                    field.name,
                    ty.name()
                ))
            })?;
        let chunks = &self.chunks[c];
        if let [chunk] = chunks.as_slice() {
            if *ty == T::NATIVE && chunk.null_count == 0 {
                let raw = &bytes[chunk.data.offset..chunk.data.offset + chunk.len * width];
                // SAFETY: T is f32, f64 or i32 (Element is sealed), valid for every bit
                // pattern, and the slice is only reinterpreted when it is aligned and the
                // input is little-endian.
                let (head, body, _) = unsafe { raw.align_to::<T>() };
                if head.is_empty() && cfg!(target_endian = "little") && body.len() == chunk.len {
                    return Ok(Cow::Borrowed(body));
                }
            }
        }
        let mut out = Vec::with_capacity(self.num_rows);
        for chunk in chunks {
            let data = &bytes[chunk.data.offset..];
            for i in 0..chunk.len {
                out.push(if is_valid(bytes, chunk.validity, i) {
                    T::convert(ty, &data[i * width..(i + 1) * width])
                        .ok_or_else(|| err(format!("cannot read {} as this type", ty.name())))?
                } else {
                    T::NULL
                });
            }
        }
        Ok(Cow::Owned(out))
    }

    /// Column `name` as `T`, borrowed from `bytes` when it is one aligned chunk of type `T`
    /// without nulls, converted otherwise (nulls become NaN, or -1 for `i32`).
    pub fn column<'a, T: Element>(
        &self,
        bytes: &'a [u8],
        name: &str,
    ) -> Result<Cow<'a, [T]>, Error> {
        let c = self.position(name)?;
        let field = &self.fields[c];
        let ty = field
            .dictionary
            .as_ref()
            .map_or(&field.data_type, |d| &d.index);
        self.typed(bytes, c, ty)
    }

    /// Category codes and names of column `name`: the indices and strings of a
    /// dictionary-encoded column, or an integer column's values with no names. Nulls are -1.
    pub fn codes<'a>(&self, bytes: &'a [u8], name: &str) -> Result<Categories<'a>, Error> {
        let c = self.position(name)?;
        let field = &self.fields[c];
        match &field.dictionary {
            Some(d) => Ok((
                self.typed(bytes, c, &d.index)?,
                Some(self.dictionary(bytes, d.id)?),
            )),
            None if matches!(field.data_type, DataType::Int { .. }) => {
                Ok((self.typed(bytes, c, &field.data_type)?, None))
            }
            None => Err(err(format!(
                "column {name:?} has type {}; categories need integers or a dictionary",
                field.data_type.name()
            ))),
        }
    }

    /// The strings of dictionary `id`, deltas included. Null entries are empty strings.
    pub fn dictionary(&self, bytes: &[u8], id: i64) -> Result<Vec<String>, Error> {
        let field = self
            .fields
            .iter()
            .find(|f| f.dictionary.as_ref().is_some_and(|d| d.id == id))
            .ok_or_else(|| err(format!("no dictionary with id {id}")))?;
        let large = match field.data_type {
            DataType::Utf8 { large } => large,
            ref t => {
                return Err(err(format!(
                    "column {:?} has a dictionary of {}; only string dictionaries are supported",
                    field.name,
                    t.name()
                )))
            }
        };
        let mut out = Vec::new();
        for chunk in self.dictionaries.get(&id).into_iter().flatten() {
            let offsets = chunk
                .offsets
                .ok_or_else(|| err("string column without offsets"))?;
            let at = |i: usize| -> Result<usize, Error> {
                let p = offsets.offset + i * if large { 8 } else { 4 };
                let v = if large {
                    read_i64(bytes, p)?
                } else {
                    read_u32(bytes, p)? as i32 as i64
                };
                usize::try_from(v).map_err(|_| err("negative string offset"))
            };
            for i in 0..chunk.len {
                let (a, b) = (at(i)?, at(i + 1)?);
                if a > b || b > chunk.data.len {
                    return Err(err("string offset outside the data buffer"));
                }
                out.push(if is_valid(bytes, chunk.validity, i) {
                    String::from_utf8_lossy(&bytes[chunk.data.offset + a..chunk.data.offset + b])
                        .into_owned()
                } else {
                    String::new()
                });
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// GeoArrow geometry
// ---------------------------------------------------------------------------

fn f64s(bytes: &[u8], span: Span, start: usize, n: usize) -> Result<&[u8], Error> {
    let a = start
        .checked_mul(8)
        .filter(|&a| a <= span.len)
        .ok_or_else(|| err("coordinates outside their buffer"))?;
    let b = n
        .checked_mul(8)
        .and_then(|b| b.checked_add(a))
        .filter(|&b| b <= span.len)
        .ok_or_else(|| err("coordinates outside their buffer"))?;
    Ok(&bytes[span.offset + a..span.offset + b])
}

/// Borrows little-endian values of `T` when aligned, copies them otherwise.
fn view<T: Copy + Default + 'static>(raw: &[u8], from: fn(&[u8]) -> T) -> Cow<'_, [T]> {
    let size = std::mem::size_of::<T>();
    // SAFETY: only used with f64, i32 and i64, valid for every bit pattern, reinterpreted
    // only when aligned and the target is little-endian.
    let (head, body, tail) = unsafe { raw.align_to::<T>() };
    if head.is_empty() && tail.is_empty() && cfg!(target_endian = "little") {
        return Cow::Borrowed(body);
    }
    Cow::Owned(raw.chunks_exact(size).map(from).collect())
}

fn le_f64s(b: &[u8]) -> f64 {
    f64::from_le_bytes(b.try_into().unwrap())
}

enum Coords<'a> {
    Separate(Cow<'a, [f64]>, Cow<'a, [f64]>),
    // Values with `stride` ordinates per vertex.
    Interleaved(Cow<'a, [f64]>, usize),
}

impl Ipc {
    /// The GeoArrow geometry of column `name` (its field's `ARROW:extension:name` is
    /// `geoarrow.point`, `geoarrow.linestring`, `geoarrow.polygon`, a `multi` form of them, or
    /// `geoarrow.wkb`). Native buffers of a single record batch are borrowed from `bytes`
    /// when aligned; several batches are concatenated, interleaved z or m ordinates dropped
    /// into a copy, and WKB decoded once. Fails for an unsupported CRS (see
    /// [`crate::geoarrow::crs_coordinates`]).
    pub fn geometry<'a>(
        &self,
        bytes: &'a [u8],
        name: &str,
        parallel: bool,
    ) -> Result<crate::geoarrow::GeometryColumn<'a>, Error> {
        use crate::geoarrow::{decode_wkb, extension, Encoding, GeometryColumn};
        let c = self.position(name)?;
        let field = &self.fields[c];
        let ext = field
            .meta("ARROW:extension:name")
            .map(|n| extension(n, field.meta("ARROW:extension:metadata")))
            .transpose()?
            .flatten()
            .ok_or_else(|| err(format!("column {name:?} is not a GeoArrow geometry column")))?;
        let coordinates = ext.coordinates?;
        let node = &self.nodes[c];
        let trees = &self.trees[c];
        let valid = if trees.iter().any(|t| t.null_count > 0) {
            let mut v = Vec::with_capacity(self.num_rows);
            for t in trees {
                let bitmap = t.buffers.first().copied().filter(|_| t.null_count > 0);
                if let Some(b) = bitmap {
                    if b.len < t.len.div_ceil(8) {
                        return Err(err("validity bitmap shorter than the column"));
                    }
                }
                v.extend((0..t.len).map(|i| is_valid(bytes, bitmap, i)));
            }
            Some(v)
        } else {
            None
        };
        let kind = match ext.encoding {
            Encoding::Wkb => {
                let large = match node.type_id {
                    4 => false,
                    19 => true,
                    _ => {
                        return Err(err(format!(
                            "geoarrow.wkb column {name:?} must be binary or large_binary"
                        )))
                    }
                };
                let w = if large { 8 } else { 4 };
                // Row -> (batch, row in batch), and each batch's blobs.
                let mut starts = Vec::with_capacity(trees.len());
                let mut at = 0;
                for t in trees {
                    let (offsets, data) = (t.buffers[1], t.buffers[2]);
                    if t.len > 0 && offsets.len < (t.len + 1) * w {
                        return Err(err("WKB offsets shorter than the column"));
                    }
                    starts.push(at);
                    at += t.len;
                    let _ = data;
                }
                let blob = |i: usize| -> Option<&'a [u8]> {
                    let b = starts.partition_point(|&s| s <= i) - 1;
                    let t = &trees[b];
                    let k = i - starts[b];
                    let bitmap = t.buffers[0];
                    if t.null_count > 0 && !is_valid(bytes, Some(bitmap), k) {
                        return None;
                    }
                    let o = t.buffers[1].offset;
                    let off = |j: usize| -> Option<usize> {
                        let p = o + j * w;
                        let v = if large {
                            i64::from_le_bytes(bytes.get(p..p + 8)?.try_into().ok()?)
                        } else {
                            i32::from_le_bytes(bytes.get(p..p + 4)?.try_into().ok()?) as i64
                        };
                        usize::try_from(v).ok()
                    };
                    let data = t.buffers[2];
                    // A blob with negative or out-of-bounds offsets reads as empty, which
                    // decoding reports as truncated.
                    Some(match (off(k), off(k + 1)) {
                        (Some(a), Some(e)) if a <= e && e <= data.len => {
                            &bytes[data.offset + a..data.offset + e]
                        }
                        _ => &[],
                    })
                };
                let mut buffers = decode_wkb(self.num_rows, blob, parallel)?;
                buffers.valid = valid;
                return Ok(GeometryColumn::from_buffers(buffers, coordinates));
            }
            Encoding::Native(kind) => kind,
        };
        // The list levels, outermost first, down to the coordinates.
        let mut levels = Vec::new();
        let mut coord = node;
        for _ in 0..kind.levels() {
            let large = match coord.type_id {
                12 => false,
                21 => true,
                _ => {
                    return Err(err(format!(
                        "{} column {name:?} needs {} list levels over its coordinates",
                        kind.name(),
                        kind.levels()
                    )))
                }
            };
            levels.push(large);
            coord = coord
                .children
                .first()
                .ok_or_else(|| err("list without a child"))?;
        }
        let f64_child = |n: &Node| n.data_type == DataType::Float { bits: 64 };
        let interleaved = match coord.type_id {
            13 if coord.children.len() >= 2 && coord.children.iter().all(f64_child) => false,
            16 if (2..=4).contains(&coord.list_size)
                && coord.children.len() == 1
                && f64_child(&coord.children[0]) =>
            {
                true
            }
            _ => {
                return Err(err(format!(
                    "column {name:?} has no GeoArrow coordinates: expected a struct of float64 \
                     x and y or a fixed-size list of float64"
                )))
            }
        };
        let stride = if interleaved { coord.list_size } else { 1 };
        // Per batch: offsets per level (outermost first) and the coordinates they index.
        let mut parts: Vec<(Vec<OffsetBuffer<'a>>, Coords<'a>)> = Vec::new();
        for t in trees {
            // An empty batch may have no offsets buffer at all; it adds nothing.
            if t.len == 0 {
                continue;
            }
            let mut offsets = Vec::new();
            let mut node_t = t;
            for &large in &levels {
                let span = *node_t
                    .buffers
                    .get(1)
                    .ok_or_else(|| err("list without offsets"))?;
                let n = node_t.len + 1;
                let w = if large { 8 } else { 4 };
                if span.len < n * w {
                    return Err(err("list offsets shorter than the column"));
                }
                let raw = &bytes[span.offset..span.offset + n * w];
                offsets.push(if large {
                    OffsetBuffer::I64(view(raw, |b| i64::from_le_bytes(b.try_into().unwrap())))
                } else {
                    OffsetBuffer::I32(view(raw, |b| i32::from_le_bytes(b.try_into().unwrap())))
                });
                node_t = node_t
                    .children
                    .first()
                    .ok_or_else(|| err("list without a child"))?;
            }
            let n = node_t.len;
            let coords = if interleaved {
                let child = node_t
                    .children
                    .first()
                    .ok_or_else(|| err("fixed-size list without a child"))?;
                let span = *child.buffers.get(1).ok_or_else(|| err("no coordinates"))?;
                Coords::Interleaved(view(f64s(bytes, span, 0, n * stride)?, le_f64s), stride)
            } else {
                let get = |k: usize| -> Result<Cow<'a, [f64]>, Error> {
                    let child = &node_t.children[k];
                    let span = *child.buffers.get(1).ok_or_else(|| err("no coordinates"))?;
                    Ok(view(f64s(bytes, span, 0, n)?, le_f64s))
                };
                Coords::Separate(get(0)?, get(1)?)
            };
            offsets.reverse();
            let mut below = n;
            for o in &offsets {
                below = o.as_offsets().validate(below)?;
            }
            parts.push((offsets, coords));
        }
        let single = parts.len() == 1;
        let (offsets, x, y, interleaved) = if single {
            let (offsets, coords) = parts.pop().unwrap();
            match coords {
                Coords::Separate(x, y) => (offsets, x, y, false),
                Coords::Interleaved(xy, 2) => (offsets, xy, Cow::Borrowed(&[][..]), true),
                Coords::Interleaved(xy, s) => {
                    let (x, y) = xy.chunks_exact(s).map(|v| (v[0], v[1])).unzip();
                    (offsets, Cow::Owned(x), Cow::Owned(y), false)
                }
            }
        } else {
            concat(kind.levels(), parts)?
        };
        Ok(GeometryColumn {
            geometry_type: kind,
            coordinates,
            x,
            y,
            interleaved,
            offsets,
            valid,
        })
    }
}

type Concatenated<'a> = (Vec<OffsetBuffer<'a>>, Cow<'a, [f64]>, Cow<'a, [f64]>, bool);

/// Batches joined into one column: separate coordinates and int64 offsets, each level
/// rebased onto what the batches before it appended to the level below.
fn concat<'a>(
    levels: usize,
    parts: Vec<(Vec<OffsetBuffer<'a>>, Coords<'a>)>,
) -> Result<Concatenated<'a>, Error> {
    let mut out: Vec<Vec<i64>> = vec![vec![0]; levels];
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for (offsets, coords) in parts {
        let vertices = match &coords {
            Coords::Separate(x, _) => x.len(),
            Coords::Interleaved(xy, s) => xy.len() / s,
        };
        // The entries of each level this batch uses, from the rows inward.
        let mut used = vec![(0usize, 0usize); levels];
        let mut range = None;
        for l in (0..levels).rev() {
            let o = offsets[l].as_offsets();
            let (a, b) = range.unwrap_or((0, offsets[l].len() - 1));
            used[l] = (a, b);
            range = Some((o.at(a), o.at(b)));
        }
        let (v0, v1) = range.unwrap_or((0, vertices));
        if v0 > v1 || v1 > vertices {
            return Err(err("list offsets outside their child"));
        }
        for l in 0..levels {
            let o = offsets[l].as_offsets();
            let (a, b) = used[l];
            let start = o.at(a) as i64;
            let base = *out[l].last().unwrap();
            out[l].extend((a + 1..=b).map(|i| o.at(i) as i64 - start + base));
        }
        match coords {
            Coords::Separate(cx, cy) => {
                x.extend_from_slice(&cx[v0..v1]);
                y.extend_from_slice(&cy[v0..v1]);
            }
            Coords::Interleaved(xy, s) => {
                for v in xy[v0 * s..v1 * s].chunks_exact(s) {
                    x.push(v[0]);
                    y.push(v[1]);
                }
            }
        }
    }
    Ok((
        out.into_iter()
            .map(|o| OffsetBuffer::I64(Cow::Owned(o)))
            .collect(),
        Cow::Owned(x),
        Cow::Owned(y),
        false,
    ))
}
