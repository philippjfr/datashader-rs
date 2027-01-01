"""Write the Arrow IPC fixtures and expected.json with pyarrow.

The fixtures are committed, so the readers' tests (Rust core, Python, datashader.js) need no
pyarrow. Regenerate with any pyarrow >= 12: python tests/fixtures/arrow/generate.py
"""

import hashlib
import json
import math
import struct
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc

HERE = Path(__file__).parent
NAMES = ["alpha", "beta", "gamma", "delta", "épsilon"]


def frame(start, n, nulls=False, ndict=4):
    rows = range(start, start + n)
    x = [i * 0.25 - 3.0 for i in rows]
    y = [math.sin(i) * 10.0 for i in rows]
    v = [None if nulls and i % 7 == 3 else (i % 11) * 0.125 for i in rows]
    codes = [None if nulls and i % 5 == 4 else i % ndict for i in rows]
    cat = pa.DictionaryArray.from_arrays(pa.array(codes, pa.int32()), pa.array(NAMES[:ndict]))
    return {
        "x": pa.array(x, pa.float64()),
        "tags": pa.array([[i, i + 1] for i in rows], pa.list_(pa.int32())),
        "y": pa.array(y, pa.float32()),
        "flag": pa.array([i % 2 == 0 for i in rows], pa.bool_()),
        "label": pa.array([f"row{i}" for i in rows], pa.string()),
        "v": pa.array(v, pa.float32()),
        "cat": cat,
        "code8": pa.array([i % 3 for i in rows], pa.int8()),
        "u16": pa.array([i * 3 for i in rows], pa.uint16()),
        "i64": pa.array([None if nulls and i % 6 == 0 else i - 10 for i in rows], pa.int64()),
    }


def table(batches):
    return pa.Table.from_batches([pa.RecordBatch.from_arrays(list(b.values()), names=list(b)) for b in batches])


def write_stream(path, batches, **options):
    tbl = table(batches)
    with ipc.new_stream(path, tbl.schema, options=ipc.IpcWriteOptions(**options)) as w:
        for b in tbl.to_batches():
            w.write_batch(b)
    return path


def write_file(path, batches):
    tbl = table(batches).unify_dictionaries()
    with ipc.new_file(path, tbl.schema) as w:
        w.write_table(tbl)
    return path


def py(v):
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def expected(path):
    """What pyarrow reads back from `path`, so the readers are held to the bytes on disk."""
    data = path.read_bytes()
    tbl = (ipc.open_file if data.startswith(b"ARROW1") else ipc.open_stream)(data).read_all()
    cols = {}
    for name in tbl.column_names:
        col = tbl.column(name)
        if pa.types.is_dictionary(col.type):
            # Deltas only grow the dictionary, so the last chunk's holds every code.
            dictionary = col.chunks[-1].dictionary.to_pylist() if col.num_chunks else []
            cols[name] = {
                "type": "dictionary",
                "codes": [-1 if c is None else c for chunk in col.chunks for c in chunk.indices.to_pylist()],
                "categories": dictionary,
            }
        elif pa.types.is_floating(col.type) or pa.types.is_integer(col.type):
            cols[name] = {"type": str(col.type), "values": [py(v) for v in col.to_pylist()]}
        else:
            cols[name] = {"type": "unsupported"}
    return {"num_rows": tbl.num_rows, "columns": cols}


def time_frame(start, n):
    """Timestamps in every unit (one with a timezone), date32 and date64, with nulls, spanning
    the 1900s to the 2100s so the int64 values cross 2^32 and 2^53."""
    rows = range(start, start + n)
    secs = [None if i % 5 == 2 else (i - 20) * 314_159_265 + i for i in rows]
    ns = [None if s is None else s * 1_000_000_000 + i * 7 for s, i in zip(secs, rows, strict=True)]
    return {
        "x": pa.array([(i % 8) / 8 for i in rows], pa.float64()),
        "y": pa.array([(i // 8) / 8 for i in rows], pa.float32()),
        "ts_s": pa.array(secs, pa.timestamp("s")),
        "ts_ms": pa.array(
            [None if s is None else s * 1000 + i for s, i in zip(secs, rows, strict=True)], pa.timestamp("ms")
        ),
        "ts_us": pa.array(
            [None if s is None else s * 1_000_000 - i for s, i in zip(secs, rows, strict=True)],
            pa.timestamp("us", tz="Europe/Berlin"),
        ),
        "ts_ns": pa.array(ns, pa.timestamp("ns")),
        "d32": pa.array([None if s is None else s // 86400 for s in secs], pa.date32()),
        "d64": pa.array([None if s is None else (s // 86400) * 86_400_000 for s in secs], pa.date64()),
    }


def expected_times(path):
    """The int64 epoch counts pyarrow reads back (as strings, nulls as None) and their unit."""
    data = path.read_bytes()
    tbl = ipc.open_stream(data).read_all()
    units = {"ts_s": "s", "ts_ms": "ms", "ts_us": "us", "ts_ns": "ns", "d32": "s", "d64": "ms"}
    cols = {}
    for name in units:
        col = tbl.column(name)
        if pa.types.is_date32(col.type):
            col = col.cast(pa.int32()).cast(pa.int64())
            values = [None if v is None else str(v * 86400) for v in col.to_pylist()]
        else:
            values = [None if v is None else str(v) for v in col.cast(pa.int64()).to_pylist()]
        cols[name] = {"unit": units[name], "values": values}
    return {"num_rows": tbl.num_rows, "columns": cols}


def nested_schema(path, depth, fanout):
    """A schema-only stream of float16 fields nested `depth` deep, each listing its child
    `fanout` times (one table, so the file stays small). pyarrow never shares tables, so it
    cannot write these."""
    u32 = struct.Struct("<I").pack
    meta = bytearray(u32(0))
    field_vt = len(meta)  # name, nullable, type_type at +4, type, dictionary, children at +8
    meta += struct.pack("<8H", 16, 12, 0, 0, 4, 0, 0, 8)
    msg_vt = len(meta)  # version at +4, header_type at +6, header at +8
    meta += struct.pack("<6H", 10, 12, 4, 6, 8, 0)
    schema_vt = len(meta)  # fields at +4
    meta += struct.pack("<4H", 8, 8, 0, 4)

    def link(slot, target):
        struct.pack_into("<I", meta, slot, target - slot)

    msg = len(meta)
    link(0, msg)
    meta += struct.pack("<ihBx", msg - msg_vt, 4, 1) + u32(0)
    schema = len(meta)
    link(msg + 8, schema)
    meta += struct.pack("<i", schema - schema_vt) + u32(0)
    link(schema + 4, len(meta))
    meta += u32(1) + u32(0)
    slots = [len(meta) - 4]
    for level in range(depth):
        field = len(meta)
        for slot in slots:
            link(slot, field)
        meta += struct.pack("<iB3x", field - field_vt, 3) + u32(0)
        link(field + 8, len(meta))
        n = fanout if level < depth - 1 else 0
        meta += u32(n) + u32(0) * n
        slots = [len(meta) - 4 * (n - k) for k in range(n)]
    meta += bytes(-len(meta) % 8)
    path.write_bytes(u32(0xFFFFFFFF) + u32(len(meta)) + meta + u32(0xFFFFFFFF) + u32(0))


def main():
    cases = {}
    cases["single.arrows"] = expected(write_stream(HERE / "single.arrows", [frame(0, 40)]))
    cases["single.arrow"] = expected(write_file(HERE / "single.arrow", [frame(0, 40)]))
    # The dictionary grows from batch to batch, written as deltas in the stream.
    chunked = [
        frame(0, 17, nulls=True, ndict=3),
        frame(17, 23, nulls=True, ndict=4),
        frame(40, 9, nulls=True, ndict=5),
    ]
    cases["chunked.arrows"] = expected(write_stream(HERE / "chunked.arrows", chunked, emit_dictionary_deltas=True))
    cases["chunked.arrow"] = expected(write_file(HERE / "chunked.arrow", chunked))
    cases["empty.arrows"] = expected(write_stream(HERE / "empty.arrows", [frame(0, 0)]))
    small = frame(0, 30, ndict=5)
    small["cat"] = pa.DictionaryArray.from_arrays(
        pa.array([i % 5 for i in range(30)], pa.int8()), pa.array(NAMES, pa.large_string())
    )
    cases["int8_index.arrows"] = expected(write_stream(HERE / "int8_index.arrows", [small]))

    # Metadata-V4 unions include a validity buffer that V5 omits; cover both top-level and nested
    # sparse/dense unions before a readable float64 column.
    sparse = pa.UnionArray.from_sparse(pa.array([0, 0], pa.int8()), [pa.array([1, 2], pa.int64())])
    dense = pa.UnionArray.from_dense(
        pa.array([0, 0], pa.int8()), pa.array([0, 1], pa.int32()), [pa.array([10, 20], pa.int64())]
    )
    for kind, union in [("sparse", sparse), ("dense", dense)]:
        batch = {
            "u": union,
            "nested": pa.StructArray.from_arrays([union], ["inner"]),
            "x": pa.array([1.5, 2.5], pa.float64()),
        }
        for ver_name, ver in [("v4", ipc.MetadataVersion.V4), ("v5", ipc.MetadataVersion.V5)]:
            fname = f"union_{kind}_{ver_name}.arrows"
            cases[fname] = expected(write_stream(HERE / fname, [batch], metadata_version=ver))

    errors = {}
    write_stream(HERE / "lz4.arrows", [frame(0, 40)], compression="lz4")
    errors["lz4.arrows"] = "compress"
    # Batches whose dictionaries differ and are not deltas: a replacement mid-stream.
    a = frame(0, 10)
    b = frame(10, 10)
    b["cat"] = pa.DictionaryArray.from_arrays(pa.array([0] * 10, pa.int32()), pa.array(["zeta"]))
    write_stream(HERE / "replacement.arrows", [a, b])
    errors["replacement.arrows"] = "replacement"
    # 100 levels of list<list<...>>: the readers stop at 64 instead of recursing on.
    deep_type = pa.int32()
    for _ in range(100):
        deep_type = pa.list_(deep_type)
    deep = pa.schema([("x", pa.float64()), ("deep", deep_type)])
    with ipc.new_stream(HERE / "deep_schema.arrows", deep) as w:
        w.write_table(deep.empty_table())
    errors["deep_schema.arrows"] = "nested deeper"
    # 40 tables, each listed twice as its parent's children: 2^40 paths unless the field
    # budget stops the walk.
    nested_schema(HERE / "shared_children.arrows", 40, 2)
    errors["shared_children.arrows"] = "more fields than its metadata"
    data = (HERE / "single.arrows").read_bytes()
    (HERE / "truncated.arrows").write_bytes(data[: len(data) // 2])
    errors["truncated.arrows"] = "past the end"

    # Timestamp and date columns, read as int64 epoch counts by datashader.js (ArrowTable.times).
    times = {
        "times.arrows": expected_times(write_stream(HERE / "times.arrows", [time_frame(0, 24), time_frame(24, 17)]))
    }

    files = sorted(list(cases) + list(errors) + list(times))
    sha = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files}
    out = {"pyarrow": pa.__version__, "cases": cases, "errors": errors, "times": times, "sha256": sha}
    (HERE / "expected.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
