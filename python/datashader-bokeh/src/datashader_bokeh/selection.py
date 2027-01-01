"""Selections and nearest-row hover that work the same whether the rows are in the browser or not.

A selection is a bitmask over the rows of the dataset, sent as the selection wire format v1
(``docs/selection-format.md``, ``b"DSEL"``) that datashader-core, datashader-wasm, datashader-js
and ``datashader_rs.Selection`` read and write byte for byte. This module carries a numpy
encoder and decoder so that datashader-bokeh does not need the Rust wheel.

When the points are resident in the browser, a lasso or box runs there on datashader-core's
spatial index (through datashader-wasm). When they are not (server mode), the browser sends
the geometry as ``selection_request`` and the server answers with the same bitmask, computed
by the same core index in ``datashader_rs.AggregationService.select``. Nearest-row hover
works the same way through ``hover_request``.
"""

import math
import struct

import numpy as np

MAGIC = b"DSEL"
VERSION = 1
HEADER = struct.Struct("<4sB3xQ")
CHUNK = 65536
MAX_LEN = 2**32 - 1
#: Most vertices a lasso sent to the server may have.
MAX_VERTICES = 65536
#: Most rows a hover request may ask for.
MAX_HOVER_ROWS = 16

EMPTY, FULL, ARRAY, RUNS, BITMAP = range(5)
#: How a select tool combines its geometry with the current selection, as Bokeh's SelectionMode.
SELECT_MODES = ("replace", "append", "intersect", "subtract", "xor")


def _bools(mask):
    """A selection given as ``datashader_rs.Selection``, bools or row indices, as bools."""
    if hasattr(mask, "to_bools"):
        return np.asarray(mask.to_bools(), dtype=bool)
    arr = np.asarray(mask)
    if arr.dtype != bool:
        raise TypeError(f"a selection mask must be boolean, got {arr.dtype}")
    return arr.ravel()


def encode_selection(mask):
    """The selection wire format v1 of a boolean mask (or a ``datashader_rs.Selection``).

    The containers are chosen as every other implementation chooses them, so the bytes equal
    ``datashader_rs.Selection.encode()`` for the same rows.
    """
    flags = _bools(mask)
    n = len(flags)
    if n > MAX_LEN:
        raise ValueError(f"a selection holds at most {MAX_LEN} rows, got {n}")
    out = [HEADER.pack(MAGIC, VERSION, n)]
    for c0 in range(0, n, CHUNK):
        bits = flags[c0 : c0 + CHUNK]
        rows = len(bits)
        idx = np.flatnonzero(bits)
        count = len(idx)
        if count == 0:
            out.append(bytes([EMPTY]))
            continue
        if count == rows:
            out.append(bytes([FULL]))
            continue
        starts = idx[np.r_[True, np.diff(idx) != 1]]
        ends = idx[np.r_[np.diff(idx) != 1, True]]
        runs, words = len(starts), -(-rows // 64)
        if 4 * runs <= min(2 * count, 8 * words):
            pairs = np.empty(2 * runs, dtype="<u2")
            pairs[0::2], pairs[1::2] = starts, ends - starts
            out.append(bytes([RUNS]) + struct.pack("<H", runs - 1) + pairs.tobytes())
        elif 2 * count <= 8 * words:
            out.append(bytes([ARRAY]) + struct.pack("<H", count - 1) + idx.astype("<u2").tobytes())
        else:
            packed = np.packbits(bits, bitorder="little").tobytes()
            out.append(bytes([BITMAP]) + packed.ljust(8 * words, b"\0"))
    return b"".join(out)


def _selection_rows(data):
    """The row count in the header of selection bytes, or None if they have no valid header."""
    data = bytes(data[: HEADER.size])
    if len(data) < HEADER.size or data[:4] != MAGIC:
        return None
    _, version, n = HEADER.unpack_from(data)
    return n if version == VERSION and data[5:8] == b"\0\0\0" else None


def decode_selection(data, max_len):
    """The boolean mask of selection wire format v1 bytes.

    Raises ``ValueError`` for anything that is not a valid encoding, and, before allocating,
    for a selection of more than ``max_len`` rows: pass the row count of the data it applies
    to, since a few bytes can describe billions of rows.
    """
    data = bytes(data)
    if len(data) < HEADER.size or data[:4] != MAGIC:
        raise ValueError("not an encoded selection")
    _, version, n = HEADER.unpack_from(data)
    if version != VERSION:
        raise ValueError(f"selection format version {version} is not supported (expected {VERSION})")
    if data[5:8] != b"\0\0\0":
        raise ValueError("reserved header bytes are not zero")
    if n > min(max_len, MAX_LEN):
        raise ValueError(f"the selection has {n} rows, more than the {max_len} allowed")
    chunks = -(-n // CHUNK)
    if chunks > len(data) - HEADER.size:
        raise ValueError("truncated selection")
    flags = np.zeros(n, dtype=bool)
    pos = HEADER.size

    def take(k):
        nonlocal pos
        if pos + k > len(data):
            raise ValueError("truncated selection")
        pos += k
        return data[pos - k : pos]

    for c in range(chunks):
        c0 = c * CHUNK
        rows = min(CHUNK, n - c0)
        tag = take(1)[0]
        if tag == EMPTY:
            continue
        if tag == FULL:
            flags[c0 : c0 + rows] = True
        elif tag == ARRAY:
            k = struct.unpack("<H", take(2))[0] + 1
            offs = np.frombuffer(take(2 * k), dtype="<u2").astype(np.int64)
            if offs[-1] >= rows or np.any(np.diff(offs) <= 0):
                raise ValueError("array container offsets out of order or range")
            flags[c0 + offs] = True
        elif tag == RUNS:
            k = struct.unpack("<H", take(2))[0] + 1
            pairs = np.frombuffer(take(4 * k), dtype="<u2").astype(np.int64)
            starts, ends = pairs[0::2], pairs[0::2] + pairs[1::2] + 1
            if ends[-1] > rows or np.any(starts[1:] < ends[:-1]):
                raise ValueError("run container runs out of order or range")
            for s, e in zip(starts, ends, strict=True):
                flags[c0 + s : c0 + e] = True
        elif tag == BITMAP:
            words = -(-rows // 64)
            bits = np.unpackbits(np.frombuffer(take(8 * words), dtype=np.uint8), bitorder="little")
            if bits[rows:].any():
                raise ValueError("bitmap container sets bits past the length")
            flags[c0 : c0 + rows] = bits[:rows].astype(bool)
        else:
            raise ValueError(f"unknown container type {tag}")
    if pos != len(data):
        raise ValueError("trailing bytes after the selection")
    return flags


def _finite(v):
    v = float(v)
    if not math.isfinite(v):
        raise ValueError("not finite")
    return v


def _request_id(rid):
    if not (isinstance(rid, int) and not isinstance(rid, bool) and 0 <= rid < 2**53):
        raise ValueError("invalid id")
    return rid


def _number(value):
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _valid_shape(shape):
    def point(pair):
        return isinstance(pair, (list, tuple)) and len(pair) == 2 and all(map(_number, pair))

    def position(pos):
        # GeoJSON positions may carry elevation (and a measure), which the selection ignores.
        return (
            isinstance(pos, (list, tuple))
            and len(pos) >= 2
            and all(map(_number, pos[:2]))
            and all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) for v in pos[2:])
        )

    if not isinstance(shape, dict):
        return False
    kind, coords = shape.get("type"), shape.get("coordinates")
    if not isinstance(coords, (list, tuple)):
        return False
    if kind == "Box":
        return len(coords) == 2 and all(map(point, coords))
    if kind == "Circle":
        radius = shape.get("radius")
        if not point(coords) or not _number(radius) or radius < 0:
            return False
        # None (JSON null) means the default, as in the browser and AggregationService.
        units, projection = shape.get("units"), shape.get("projection")
        if units == "meters":
            return abs(coords[0]) <= 180 and abs(coords[1]) <= 90 and projection in (None, "lonlat", "mercator")
        return units in (None, "data")
    if kind not in ("Polygon", "MultiPolygon"):
        return False
    # Empty polygons select nothing, as in datashader-rs and the browser's WASM index.
    vertices = 0
    for polygon in [coords] if kind == "Polygon" else coords:
        if not isinstance(polygon, (list, tuple)):
            return False
        for ring in polygon:
            if not isinstance(ring, (list, tuple)) or len(ring) < 3:
                return False
            vertices += len(ring)
            if vertices > MAX_VERTICES or not all(map(position, ring)):
                return False
    return True


def check_selection_request(request):
    """The browser's ``selection_request`` rebuilt from checked fields; raises ``ValueError``.

    Returns ``{"id", "mode", "type": "polygon", "polygon"}`` with an ``(n, 2)`` float64 array
    of vertices (a lasso or polygon tool), or ``{"id", "mode", "type": "box", "x_range",
    "y_range"}`` with ascending ranges (a box tool; a span covers the whole axis it does not
    bound). Programmatic selections can also send Polygon, MultiPolygon or Circle
    shapes with coordinates. ``mode`` is one of ``SELECT_MODES``, "replace" when the request has none.
    """
    try:
        rid = _request_id(request["id"])
        mode = request.get("mode", "replace")
        if mode not in SELECT_MODES:
            raise ValueError(f"unknown mode {mode!r}")
        geom = request["geometry"]
        kind = geom["type"]
        if kind in ("Polygon", "MultiPolygon", "Circle"):
            if not _valid_shape(geom):
                raise ValueError(f"invalid {kind} or too many vertices")
            checked = {"id": rid, "mode": mode, "type": kind, "coordinates": geom["coordinates"]}
            if kind == "Circle":
                checked["radius"] = geom["radius"]
                if geom.get("units") == "meters":
                    checked.update(units="meters", projection=geom.get("projection") or "lonlat")
            return checked
        if kind == "poly":
            xs = [_finite(v) for v in geom["x"]]
            ys = [_finite(v) for v in geom["y"]]
            if not 3 <= len(xs) <= MAX_VERTICES or len(xs) != len(ys):
                raise ValueError("a polygon needs 3 to MAX_VERTICES vertices")
            return {"id": rid, "mode": mode, "type": "polygon", "polygon": np.column_stack([xs, ys])}
        if kind == "rect":
            x0, x1, y0, y1 = (_finite(geom[k]) for k in ("x0", "x1", "y0", "y1"))
            return {
                "id": rid,
                "mode": mode,
                "type": "box",
                "x_range": (min(x0, x1), max(x0, x1)),
                "y_range": (min(y0, y1), max(y0, y1)),
            }
        raise ValueError(f"unsupported geometry {kind!r}")
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"invalid selection request: {e}") from None


def combine_selections(current, new, mode):
    """``new`` (bools) combined with ``current`` (bools or None) as a select tool's ``mode`` does.

    Without a current selection of the same length, "intersect" and "subtract" select nothing
    and the other modes select ``new``.
    """
    new = np.asarray(new, dtype=bool)
    if mode == "replace":
        return new
    if current is None:
        return np.zeros_like(new) if mode in ("intersect", "subtract") else new
    if len(current) != len(new):
        return new
    if mode == "append":
        return current | new
    if mode == "intersect":
        return current & new
    if mode == "subtract":
        return current & ~new
    if mode == "xor":
        return current ^ new
    raise ValueError(f"unknown mode {mode!r}")


def check_hover_request(request, columns):
    """The browser's ``hover_request`` rebuilt from checked fields; raises ``ValueError``.

    Returns ``{"id", "x", "y", "max_dist", "k", "columns"}``: the nearest ``k`` rows within
    ``max_dist`` (data units) of ``(x, y)`` are wanted, with the values of ``columns``, the
    renderer's ``hover_columns``.
    """
    try:
        rid = _request_id(request["id"])
        x, y = _finite(request["x"]), _finite(request["y"])
        max_dist = _finite(request["max_dist"])
        k = request.get("k", 1)
        if max_dist < 0 or not isinstance(k, int) or not 1 <= k <= MAX_HOVER_ROWS:
            raise ValueError("max_dist must be >= 0 and k in 1..MAX_HOVER_ROWS")
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"invalid hover request: {e}") from None
    return {"id": rid, "x": x, "y": y, "max_dist": max_dist, "k": k, "columns": list(columns or [])}


def _parse_ranges(request):
    return [_finite(v) for v in request["x_range"]], [_finite(v) for v in request["y_range"]]


def _validate_range_pairs(x_range, y_range):
    if len(x_range) != 2 or len(y_range) != 2 or x_range[0] == x_range[1] or y_range[0] == y_range[1]:
        raise ValueError("the ranges must be non-empty pairs")


def _check_view(request, max_px):
    """Validate ``id``, ``width``, ``height``, ``x_range`` and ``y_range`` for aggregate/label requests."""
    rid = request["id"]
    width, height = request["width"], request["height"]
    x_range, y_range = _parse_ranges(request)
    _validate_range_pairs(x_range, y_range)
    if not (
        isinstance(rid, int)
        and 0 <= rid < 2**53
        and all(isinstance(n, int) and 0 < n <= max_px for n in (width, height))
    ):
        raise ValueError("invalid view request")
    return {"id": rid, "x_range": x_range, "y_range": y_range, "width": width, "height": height}


def check_cell_request(request, max_px):
    """A DatashaderHoverTool's request for the per-category counts of one pixel of a frame,
    rebuilt from checked fields; raises ``ValueError``. Returns ``{"id", "x_range", "y_range",
    "width", "height", "col", "row"}``."""
    try:
        rid = _request_id(request["id"])
        cell = request["cell"]
        x_range, y_range = _parse_ranges(cell)
        width, height, col, row = (cell[k] for k in ("width", "height", "col", "row"))
        if not all(isinstance(n, int) and not isinstance(n, bool) for n in (width, height, col, row)):
            raise ValueError("width, height, col and row must be integers")
        _validate_range_pairs(x_range, y_range)
        if not (0 < width <= max_px and 0 < height <= max_px and 0 <= col < width and 0 <= row < height):
            raise ValueError("the cell must lie in a frame of at most max_px pixels a side")
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"invalid cell request: {e}") from None
    return {"id": rid, "x_range": x_range, "y_range": y_range, "width": width, "height": height, "col": col, "row": row}


def _plain(v):
    v = v.item() if isinstance(v, np.generic) else v
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def hover_response(rid, result, columns):
    """The ``hover_response`` dict for a callback's result, with only ``columns`` in ``data``.

    ``result`` is ``{"rows": [...], "data": {column: [...]}}`` (or ``"row"`` and scalar
    values for one row); columns not in ``columns`` are dropped, so the renderer never sends
    row-level data it was not told it may.
    """
    allowed = set(columns or [])
    rows = result.get("rows")
    data = result.get("data") or {}
    if rows is None:
        rows = [] if result.get("row") is None else [result["row"]]
        data = {k: [v] for k, v in data.items()}
    rows = [int(r) for r in np.asarray(rows).ravel()]
    data = {k: [_plain(v) for v in np.asarray(vs).ravel()] for k, vs in data.items() if k in allowed}
    for k, vs in data.items():
        if len(vs) != len(rows):
            raise ValueError(f"hover column {k!r} has {len(vs)} values for {len(rows)} rows")
    return {"id": rid, "rows": rows, "data": data}
