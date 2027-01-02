"""DatashaderLayer with a GeoArrow table as `data`: Arrow IPC bytes with a geoarrow.point
column draw the same image as the same points given as columns, with the coordinates the
column's CRS says.

The IPC streams are written here by a minimal writer (struct or interleaved float64 points
and float64 columns), so the test needs no pyarrow.
"""

import json
import struct

import numpy as np
import pytest
from datashader.utils import lnglat_to_meters

import test_deckgl as base
from test_deckgl import make_deck, set_layer

page, backend, deck_bundle, points = base.page, base.backend, base.deck_bundle, base.points


# ------------------------------------------------------------------------------- IPC writer


class FlatBuffer:
    """Writes tables front to back: each table's vtable just before it, and the strings,
    vectors and tables it refers to after it, so every uoffset points forward."""

    def __init__(self):
        self.buf = bytearray(4)

    def align(self, n, extra=0):
        while (len(self.buf) + extra) % n:
            self.buf.append(0)

    def finish(self, root):
        pos = root(self)
        struct.pack_into("<I", self.buf, 0, pos)
        self.align(8)
        return bytes(self.buf)

    def table(self, fields):
        """`fields`: (slot, format, value) with a struct format, or "off" and a writer."""
        nslots = max((slot for slot, _, _ in fields), default=-1) + 1
        layout, size = [], 4
        for slot, fmt, value in fields:
            width = 4 if fmt == "off" else struct.calcsize("<" + fmt)
            size += -size % width
            layout.append((slot, fmt, value, size))
            size += width
        self.align(2)
        vtable = len(self.buf)
        self.buf += b"\0" * (4 + 2 * nslots)
        self.align(8)
        start = len(self.buf)
        struct.pack_into("<HH", self.buf, vtable, 4 + 2 * nslots, size)
        self.buf += b"\0" * size
        struct.pack_into("<i", self.buf, start, start - vtable)
        for slot, fmt, value, at in layout:
            struct.pack_into("<H", self.buf, vtable + 4 + 2 * slot, at)
            if fmt != "off":
                struct.pack_into("<" + fmt, self.buf, start + at, value)
        for _, fmt, value, at in layout:
            if fmt == "off":
                pos = value(self)
                struct.pack_into("<I", self.buf, start + at, pos - (start + at))
        return start

    def string(self, s):
        data = s.encode()
        self.align(4)
        pos = len(self.buf)
        self.buf += struct.pack("<I", len(data)) + data + b"\0"
        return pos

    def tables(self, writers):
        self.align(4)
        pos = len(self.buf)
        self.buf += struct.pack("<I", len(writers)) + b"\0" * (4 * len(writers))
        for k, w in enumerate(writers):
            at = pos + 4 + 4 * k
            struct.pack_into("<I", self.buf, at, w(self) - at)
        return pos

    def structs(self, fmt, items):
        self.align(8, 4)
        pos = len(self.buf)
        self.buf += struct.pack("<I", len(items))
        for item in items:
            self.buf += struct.pack("<" + fmt, *item)
        return pos


FLOAT64 = (3, lambda fb: fb.table([(0, "h", 2)]))


def key_value(key, value):
    return lambda fb: fb.table([(0, "off", lambda fb: fb.string(key)), (1, "off", lambda fb: fb.string(value))])


def field(name, type_, children=(), metadata=None, nullable=True):
    type_id, type_table = type_

    def write(fb):
        slots = [
            (0, "off", lambda fb: fb.string(name)),
            (1, "B", int(nullable)),
            (2, "B", type_id),
            (3, "off", type_table),
            (5, "off", lambda fb: fb.tables(list(children))),
        ]
        if metadata:
            kvs = [key_value(k, v) for k, v in metadata.items()]
            slots.append((6, "off", lambda fb: fb.tables(kvs)))
        return fb.table(slots)

    return write


def message(header_type, header, body_length):
    fb = FlatBuffer()
    meta = fb.finish(
        lambda fb: fb.table([(0, "h", 4), (1, "B", header_type), (2, "off", header), (3, "q", body_length)])
    )
    return struct.pack("<Ii", 0xFFFFFFFF, len(meta)) + meta


def ipc_stream(fields, n, columns):
    """An IPC stream of one record batch: `columns` is a list of (field nodes, buffers), each
    node `(length, null_count)` and each buffer bytes, in schema order."""
    schema = message(1, lambda fb: fb.table([(1, "off", lambda fb: fb.tables(fields))]), 0)
    nodes, buffers, body = [], [], bytearray()
    for col_nodes, col_buffers in columns:
        nodes += col_nodes
        for b in col_buffers:
            buffers.append((len(body), len(b)))
            body += b + b"\0" * (-len(b) % 8)
    batch = message(
        3,
        lambda fb: fb.table(
            [
                (0, "q", n),
                (1, "off", lambda fb: fb.structs("qq", nodes)),
                (2, "off", lambda fb: fb.structs("qq", buffers)),
            ]
        ),
        len(body),
    )
    return schema + batch + bytes(body) + struct.pack("<Ii", 0xFFFFFFFF, 0)


def geoarrow_ipc(x, y, v, crs, interleaved, null_rows):
    """A geoarrow.point column (struct or interleaved) with `null_rows` null, and a column v."""
    n = len(x)
    bits = np.ones(n, dtype=bool)
    bits[null_rows] = False
    validity = np.packbits(bits, bitorder="little").tobytes()
    meta = {"ARROW:extension:name": "geoarrow.point", "ARROW:extension:metadata": json.dumps({"crs": crs})}
    nulls = len(null_rows)
    if interleaved:
        xy = np.stack([x, y], axis=1).astype(np.float64).tobytes()
        fixed = (16, lambda fb: fb.table([(0, "i", 2)]))
        geom = field("geometry", fixed, [field("xy", FLOAT64, nullable=False)], meta)
        geom_col = ([(n, nulls), (2 * n, 0)], [validity, b"", xy])
    else:
        empty = (13, lambda fb: fb.table([]))
        geom = field(
            "geometry", empty, [field("x", FLOAT64, nullable=False), field("y", FLOAT64, nullable=False)], meta
        )
        geom_col = (
            [(n, nulls), (n, 0), (n, 0)],
            [validity, b"", x.astype(np.float64).tobytes(), b"", y.astype(np.float64).tobytes()],
        )
    value_col = ([(n, 0)], [b"", v.astype(np.float64).tobytes()])
    return ipc_stream([geom, field("v", FLOAT64)], n, [geom_col, value_col])


# ------------------------------------------------------------------------------- tests


@pytest.mark.parametrize("layout", ["struct-crs84", "interleaved-3857"])
def test_geoarrow_table_draws_like_columns(page, backend, points, layout):
    """An IPC table with a GeoArrow point column (null rows holding numbers) draws the image of
    the same points as columns, in the coordinates of its CRS; `values` names a table column."""
    lng, lat, v = points["lng"], points["lat"], points["v"]
    null_rows = np.arange(5, len(lng), 997)
    if layout == "struct-crs84":
        x, y, crs, coordinates = lng, lat, "OGC:CRS84", "lnglat"
    else:
        x, y = lnglat_to_meters(lng, lat)
        crs, coordinates = {"type": "ProjectedCRS", "id": {"authority": "EPSG", "code": 3857}}, "mercator"
    ipc = geoarrow_ipc(x, y, v, crs, layout.startswith("interleaved"), null_rows)
    cx, cy = np.array(x, dtype=np.float64), np.array(y, dtype=np.float64)
    cx[null_rows] = np.nan
    cy[null_rows] = np.nan
    page.route("**/_data/geo.arrows", base.serve_bytes(ipc))
    page.route("**/_data/cx.bin", base.serve_bytes(cx.tobytes()))
    page.route("**/_data/cy.bin", base.serve_bytes(cy.tobytes()))
    page.evaluate(
        """async () => {
          D.geo = await (await fetch('/_data/geo.arrows')).arrayBuffer();
          D.cx = await T.fetchArray('/_data/cx.bin');
          D.cy = await T.fetchArray('/_data/cy.bin');
        }"""
    )
    style = "agg: 'mean', values: 'v', cmap: 'fire', how: 'log'"
    make_deck(page, f"{{backend: '{backend}', data: D.geo, {style}}}")
    assert page.evaluate("() => T.layerOf(dk)._coordinates()") == coordinates
    geo = page.evaluate("() => Array.from(T.readFrameImage(dk).data)")
    info = page.evaluate("() => T.frameInfo(dk)")
    set_layer(page, f"{{data: {{x: D.cx, y: D.cy, v: D.v}}, x: 'x', y: 'y', coordinates: '{coordinates}', {style}}}")
    assert page.evaluate("() => T.frameInfo(dk)") == info
    cols = page.evaluate("() => Array.from(T.readFrameImage(dk).data)")
    img = np.asarray(geo).reshape(-1, 4)
    assert (img[:, 3] > 0).sum() > 1000
    np.testing.assert_array_equal(np.asarray(geo), np.asarray(cols))
    assert page.errors == []
