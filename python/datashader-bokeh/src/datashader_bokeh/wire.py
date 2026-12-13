"""The aggregate wire format a server sends to a ``DatashaderRenderer`` in server mode.

This is format v1 of ``datashader_rs`` (docs/aggregate-wire-format.md in the repository);
datashader-bokeh carries a numpy encoder so that it does not need the Rust wheel, and the
browser decodes with datashader-js.
All integers and floats are little-endian. A 96-byte header:

====== ===== =================================================================
offset type  field
====== ===== =================================================================
0      4s    magic ``b"DSAG"``
4      u16   version (1)
6      u16   header size; readers skip to it, so later versions can append fields
8      u8    reduction: 0 count, 1 sum, 2 min, 3 max, 4 mean, 5 count_cat, 6 entropy,
             7 purity, 8 predominance, 9 entropy_count, 10 color_sum
9      u8    dtype: 0 u32, 1 f32, 2 f64
10     u8    codec: 0 none, 1 deflate (a zlib stream), 2 zstd (RFC 8878 stream)
11     u8    filters: 1 wrapping u32 delta with stride ``max(ncat, 1)``, 2 byte shuffle
12     u32   width
16     u32   height
20     u32   ncat, 0 for a ``(height, width)`` grid, the number of categories for count_cat,
             the summaries and color_sum
24     u64   request id, ``2**64 - 1`` for none
32     f64   x0, x1, y0, y1: the ranges the grid covers, row 0 at y0
64     f64   vmin, vmax over non-empty cells (count_cat: per-pixel totals), NaN if none
80     u64   raw size of the payload
88     u64   size of the payload as sent
====== ===== =================================================================

Encoding applies delta, then shuffle, then the codec; decoding reverses them. Empty cells of
sum, mean, min, max, entropy and purity are NaN. The summaries of a count_cat aggregate
(``datashader_rs.summary``) are ``(planes, height, width)`` u32 arrays: ``predominance`` holds
the totals, the totals minus the largest counts and the dominant categories, ``entropy_count``
the totals and the entropies scaled to 0-4095. ``color_sum`` (`color_sums`) is ``(4, height,
width)`` u32: the totals and the sums of the red, green and blue components of the category
colours, all datashader's default colour mixing needs.
"""

import functools
import struct
import zlib

import numpy as np

MAGIC = b"DSAG"
VERSION = 1
HEADER = struct.Struct("<4sHHBBBBIIIQddddddQQ")
NO_ID = 2**64 - 1
REDUCTIONS = (
    "count",
    "sum",
    "min",
    "max",
    "mean",
    "count_cat",
    "entropy",
    "purity",
    "predominance",
    "entropy_count",
    "color_sum",
)
#: Planes of the summaries.
SUMMARY_PLANES = {"predominance": 3, "entropy_count": 2}
#: Planes of every planar aggregate: the summaries and the colour sums.
PLANES = {**SUMMARY_PLANES, "color_sum": 4}
DTYPES = ("<u4", "<f4", "<f8")
CODECS = ("none", "deflate", "zstd")
DELTA, SHUFFLE = 1, 2


@functools.cache
def _zstd_backend():
    """The zstd implementation to use: ``("datashader_rs", module)`` if an installed datashader-rs
    writes codec 2, else ``("stdlib", compression.zstd)`` on Python 3.14+, else None."""
    try:
        import datashader_rs

        datashader_rs.encode_aggregate(np.zeros((1, 1), np.uint32), "count", (0, 1), (0, 1), codec="zstd")
        return ("datashader_rs", datashader_rs)
    except (ImportError, ValueError):
        pass
    try:
        from compression import zstd

        return ("stdlib", zstd)
    except ImportError:
        return None


def has_zstd():
    """Whether this Python environment can encode and decode codec 2 (zstd) frames."""
    return _zstd_backend() is not None


def _need_zstd():
    backend = _zstd_backend()
    if backend is None:
        raise ValueError("the zstd codec needs datashader-rs or Python 3.14+")
    return backend


def _shuffle(raw, size):
    return np.frombuffer(raw, np.uint8).reshape(-1, size).T.tobytes()


def _unshuffle(raw, size):
    return np.frombuffer(raw, np.uint8).reshape(size, -1).T.tobytes()


def _filtered(arr, filters, ncat):
    """The bytes of ``arr`` after the delta and shuffle filters in ``filters``."""
    flat = arr.reshape(-1)
    if filters & DELTA:
        stride = max(ncat, 1)
        flat = flat.copy()
        flat[stride:] = arr.reshape(-1)[stride:] - arr.reshape(-1)[:-stride]
    body = flat.tobytes()
    return _shuffle(body, arr.itemsize) if filters & SHUFFLE else body


def color_sums(counts, colors):
    """The colour sums of a ``(height, width, ncat)`` count_cat aggregate: a ``(4, height, width)``
    uint32 array of the totals and the sums of ``count * r``, ``count * g`` and ``count * b`` over
    the categories, with ``colors`` one ``(r, g, b)`` (0-255) per category."""
    counts = np.asarray(getattr(counts, "values", counts))
    if counts.ndim != 3:
        raise ValueError("colour sums are made from a (height, width, ncat) count_cat aggregate")
    height, width, ncat = counts.shape
    key = np.asarray(colors, dtype=np.uint32).reshape(-1, 3)
    if len(key) < ncat:
        raise ValueError(f"{len(key)} colours for {ncat} categories")
    flat = np.ascontiguousarray(counts, dtype=np.uint32).reshape(-1, ncat)
    out = np.empty((4, height * width), np.uint32)
    out[0] = flat.sum(axis=1, dtype=np.uint32)
    out[1:] = (flat @ key[:ncat]).T
    return out.reshape(4, height, width)


def sums_need_counts(totals, ncat):
    """Whether colour sums cannot stand in for the counts under datashader's default
    ``color_baseline``, the smallest count of any pixel and category: it is 0, as the sums need,
    only once some pixel holds fewer points than there are categories."""
    totals = np.asarray(totals)
    return ncat > 1 and totals.size > 0 and int(totals.min()) >= ncat


def encode_aggregate(
    data, agg, x_range, y_range, id=None, dtype=None, codec="deflate", level=1, filters=SHUFFLE, ncat=None
):
    """Encodes a ``(height, width)`` or, for count_cat, ``(height, width, ncat)`` aggregate,
    or a ``(planes, height, width)`` summary or colour sums of ``ncat`` categories.

    ``data`` may be a numpy array or an xarray ``DataArray`` from ``ds.Canvas``, row 0 at the
    bottom. Counts are sent as u32; other reductions as f64, or as ``dtype="float32"``.
    ``filters`` is a bitmask of ``DELTA`` (counts only) and ``SHUFFLE``.
    """
    if agg not in REDUCTIONS:
        raise ValueError(f"unknown agg {agg!r}")
    if codec not in CODECS:
        raise ValueError(f"unknown codec {codec!r}")
    if filters & ~(DELTA | SHUFFLE) or (filters & DELTA and agg not in ("count", "count_cat")):
        raise ValueError(f"invalid filters {filters} for agg {agg!r}")
    arr = np.asarray(getattr(data, "values", data))
    if agg in PLANES:
        most = 256 if agg in SUMMARY_PLANES else 2**32 - 1
        if arr.ndim != 3 or arr.shape[0] != PLANES[agg] or not ncat or ncat > most:
            raise ValueError(
                f"a {agg} aggregate must have shape ({PLANES[agg]}, height, width) and 1 to {most} categories (ncat)"
            )
        height, width = arr.shape[1:]
    elif arr.ndim != (3 if agg == "count_cat" else 2):
        raise ValueError(f"a {agg} aggregate must have shape (height, width{', ncat' if agg == 'count_cat' else ''})")
    else:
        height, width = arr.shape[:2]
        ncat = arr.shape[2] if agg == "count_cat" else 0
    counts = agg in ("count", "count_cat", *PLANES)
    code = 0 if counts else 1 if np.dtype(dtype or np.float64) == np.float32 else 2
    arr = np.ascontiguousarray(arr, dtype=DTYPES[code])
    if codec == "zstd":
        kind, mod = _need_zstd()
        if kind == "datashader_rs":
            return mod.encode_aggregate(
                arr,
                agg,
                (float(x_range[0]), float(x_range[1])),
                (float(y_range[0]), float(y_range[1])),
                id=NO_ID if id is None else int(id),
                codec="zstd",
                level=level,
                filters=filters,
                ncat=ncat if agg in PLANES else None,
            )
    if agg in PLANES:
        totals = arr[0]
        nonempty = totals[totals > 0]
    elif counts:
        totals = arr.sum(axis=-1) if ncat else arr
        nonempty = totals[totals > 0]
    else:
        nonempty = arr[~np.isnan(arr)]
    vmin, vmax = (float(nonempty.min()), float(nonempty.max())) if nonempty.size else (np.nan, np.nan)
    body = _filtered(arr, filters, ncat)
    if codec == "deflate":
        body = zlib.compress(body, level)
    elif codec == "zstd":
        body = mod.compress(body, level=level)
    header = HEADER.pack(
        MAGIC,
        VERSION,
        HEADER.size,
        REDUCTIONS.index(agg),
        code,
        CODECS.index(codec),
        filters,
        width,
        height,
        ncat,
        NO_ID if id is None else int(id),
        float(x_range[0]),
        float(x_range[1]),
        float(y_range[0]),
        float(y_range[1]),
        vmin,
        vmax,
        arr.nbytes,
        len(body),
    )
    return header + body


#: Largest payload a decoder accepts once decompressed, as in datashader_rs.
MAX_RAW_BYTES = 2**31


def read_header(buf):
    """The header of an encoded aggregate as a dict, checked as docs/aggregate-wire-format.md's
    Validation section asks: known codes and filters, a dtype that suits the reduction, ``ncat``,
    ``raw_bytes`` matching the shape and at most ``MAX_RAW_BYTES``, and the whole payload present."""
    buf = memoryview(buf).cast("B")
    if len(buf) < HEADER.size:
        raise ValueError("not a datashader aggregate (too short)")
    f = HEADER.unpack_from(buf)
    if f[0] != MAGIC:
        raise ValueError("not a datashader aggregate (bad magic)")
    if f[1] != VERSION:
        raise ValueError(f"aggregate wire format version {f[1]} is not supported (expected {VERSION})")
    header_bytes, reduction, dtype, codec, filters, width, height, ncat = f[2:10]
    if header_bytes < HEADER.size or len(buf) < header_bytes:
        raise ValueError("truncated aggregate header")
    for name, code, names in (("reduction", reduction, REDUCTIONS), ("dtype", dtype, DTYPES), ("codec", codec, CODECS)):
        if code >= len(names):
            raise ValueError(f"unknown {name} code {code}")
    agg = REDUCTIONS[reduction]
    counts = agg in ("count", "count_cat", *PLANES)
    if counts != (dtype == 0):
        raise ValueError(f"{agg} aggregates cannot be {np.dtype(DTYPES[dtype])}")
    if filters & ~(DELTA | SHUFFLE):
        raise ValueError(f"unknown filter bits {filters:#04x}")
    if filters & DELTA and (dtype != 0 or agg in PLANES):
        raise ValueError(f"the delta filter does not apply to {agg} aggregates")
    if (agg == "count_cat" or agg in PLANES) != (ncat > 0):
        raise ValueError("ncat must be positive for count_cat, summaries and colour sums and 0 otherwise")
    if agg in SUMMARY_PLANES and ncat > 256:
        raise ValueError(f"a summary holds at most 256 categories, got {ncat}")
    per_pixel = PLANES.get(agg) or max(ncat, 1)
    expected = width * height * per_pixel * np.dtype(DTYPES[dtype]).itemsize
    if f[17] != expected:
        raise ValueError(f"raw_bytes is {f[17]}, expected {expected} for the shape and dtype")
    if expected > MAX_RAW_BYTES:
        raise ValueError(f"aggregate payload of {expected} bytes exceeds the limit of {MAX_RAW_BYTES}")
    if f[18] > len(buf) - header_bytes:
        raise ValueError("truncated aggregate payload")
    return {
        "header_bytes": header_bytes,
        "agg": agg,
        "dtype": DTYPES[dtype],
        "codec": CODECS[codec],
        "filters": filters,
        "width": width,
        "height": height,
        "ncat": ncat,
        "id": None if f[10] == NO_ID else f[10],
        "x_range": [f[11], f[12]],
        "y_range": [f[13], f[14]],
        "span": [f[15], f[16]],
        "raw_bytes": f[17],
        "payload_bytes": f[18],
    }


def _inflate(body, raw_bytes):
    d = zlib.decompressobj()
    try:
        # One byte past raw_bytes, so an oversized stream is caught without inflating all of it.
        out = d.decompress(body, raw_bytes + 1)
    except zlib.error as e:
        raise ValueError(f"corrupt deflate payload: {e}") from None
    if len(out) > raw_bytes:
        raise ValueError(f"payload decodes to more than {raw_bytes} bytes")
    if not d.eof:
        raise ValueError("corrupt deflate payload: truncated stream")
    if d.unused_data:
        raise ValueError("corrupt deflate payload: bytes after the end of the stream")
    return out


def _unzstd(mod, body, raw_bytes):
    """Decompresses every frame of a zstd stream with ``compression.zstd``, reading at most one
    byte past ``raw_bytes``."""
    if not body:
        raise ValueError("corrupt zstd payload: empty stream")
    limit = raw_bytes + 1
    out = bytearray()
    try:
        while body:
            d = mod.ZstdDecompressor()
            out += d.decompress(body, max_length=limit - len(out))
            while not d.eof:
                if len(out) > raw_bytes:
                    raise ValueError(f"payload decodes to more than {raw_bytes} bytes")
                if d.needs_input:
                    raise ValueError("corrupt zstd payload: truncated stream")
                out += d.decompress(b"", max_length=limit - len(out))
            if len(out) > raw_bytes:
                raise ValueError(f"payload decodes to more than {raw_bytes} bytes")
            body = d.unused_data
    except mod.ZstdError as e:
        raise ValueError(f"corrupt zstd payload: {e}") from None
    return bytes(out)


def _payload(buf, header):
    """The payload of a checked frame, decompressed but still filtered."""
    start = header["header_bytes"]
    body = bytes(memoryview(buf).cast("B")[start : start + header["payload_bytes"]])
    if header["codec"] == "deflate":
        body = _inflate(body, header["raw_bytes"])
    elif header["codec"] == "zstd":
        body = _unzstd(_need_zstd()[1], body, header["raw_bytes"])
    if len(body) != header["raw_bytes"]:
        raise ValueError(f"payload decodes to {len(body)} bytes, expected {header['raw_bytes']}")
    return body


def decode_aggregate(buf):
    """Decodes an encoded aggregate into ``(header, array)``."""
    header = read_header(buf)
    if header["codec"] == "zstd":
        kind, mod = _need_zstd()
        if kind == "datashader_rs":
            return header, mod.decode_aggregate(bytes(buf))[0]
    body = _payload(buf, header)
    dtype = np.dtype(header["dtype"])
    if header["filters"] & SHUFFLE:
        body = _unshuffle(body, dtype.itemsize)
    flat = np.frombuffer(body, dtype).copy()
    if header["filters"] & DELTA:
        stride = max(header["ncat"], 1)
        flat = np.cumsum(flat.reshape(-1, stride), axis=0, dtype=dtype).reshape(-1)
    if header["agg"] in PLANES:
        shape = (PLANES[header["agg"]], header["height"], header["width"])
    else:
        shape = (header["height"], header["width"]) + ((header["ncat"],) if header["ncat"] else ())
    return header, flat.reshape(shape)


def to_deflate(buf, level=1):
    """An encoded aggregate with a zstd payload recompressed with deflate; every other header
    field, the filters included, is kept. Other codecs are returned unchanged."""
    header = read_header(buf)
    if header["codec"] != "zstd":
        return bytes(buf)
    # Decoding and filtering again gives the same payload bytes as before the zstd stage.
    _, arr = decode_aggregate(buf)
    body = _filtered(np.ascontiguousarray(arr, dtype=header["dtype"]), header["filters"], header["ncat"])
    body = zlib.compress(body, level)
    out = bytearray(memoryview(buf).cast("B")[: header["header_bytes"]])
    out[10] = CODECS.index("deflate")
    struct.pack_into("<Q", out, 88, len(body))
    return bytes(out) + body


def with_id(buf, id):
    """An encoded aggregate with its request id replaced; the payload is not touched."""
    out = bytearray(buf)
    struct.pack_into("<Q", out, 24, NO_ID if id is None else int(id))
    return bytes(out)
