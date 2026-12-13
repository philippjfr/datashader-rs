"""Writes tests/fixtures/aggregate-wire: small aggregates encoded with datashader_rs and a
manifest with their decoded values, read by the Rust, Python and JS round-trip tests.

Run with `pixi run -e rust python scripts/gen_aggregate_wire_fixtures.py` after changing
the format; the encoder is deterministic, so unchanged code rewrites identical files.

Cases with `frames` in the manifest hold a zstd payload split into that many independently
compressed frames, as the parallel encoder writes for large payloads; the re-encode tests
skip their byte comparison, since a small payload re-encodes as one frame.

`zstd-frames.json` holds hand-built zstd frames that every decoder must accept or reject
alike: frames whose declared content size or checksum disagrees with their content (in the
first or a later frame), and valid controls with a checksum or without a content size.
"""

import json
import math
import struct
from pathlib import Path

import numpy as np
from datashader_rs import color_sum, encode_aggregate, summary

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "aggregate-wire"
NAN = float("nan")


def cases():
    rng = np.random.default_rng(7)
    counts = rng.poisson(2.0, (4, 5)).astype(np.uint32)
    counts[0, :2] = 0
    yield "count", counts, "count", {}
    cat = rng.poisson(1.0, (3, 4, 3)).astype(np.uint32)
    yield "count_cat", cat, "count_cat", {}
    yield "count_cat_delta", cat, "count_cat", {"filters": 1}
    wrap = np.array([[0, 4294967295, 1], [4294967294, 0, 7]], dtype=np.uint32)
    yield "count_wrapping_delta", wrap, "count", {"level": 9, "filters": 3}
    mean = np.round(rng.normal(size=(4, 5)), 6)
    mean[mean < -0.5] = NAN
    yield "mean_f64", mean, "mean", {}
    s = np.array([[0.5, -1.25, NAN], [3.0, NAN, 1e30]], dtype=np.float32)
    yield "sum_f32_raw", s, "sum", {"codec": "none", "filters": 0}
    yield "max_empty_shuffle_raw", np.full((2, 2), NAN), "max", {"codec": "none", "filters": 2}
    mn = np.array([[-0.0, 2.5, -3.75]], dtype=np.float64)
    yield "min_f64_no_filters", mn, "min", {"filters": 0, "level": 6}
    yield "predominance", summary(cat, "predominance"), "predominance", {"ncat": 3}
    yield "entropy_count", summary(cat, "entropy"), "entropy_count", {"ncat": 3}
    key = [(228, 26, 28), (55, 126, 184), (77, 175, 74)]
    yield "color_sum", color_sum(cat, key), "color_sum", {"ncat": 3}
    yield "count_zstd", counts, "count", {"codec": "zstd"}
    yield "count_cat_zstd", cat, "count_cat", {"codec": "zstd"}
    yield "count_wrapping_delta_zstd", wrap, "count", {"codec": "zstd", "level": 3, "filters": 3}
    yield "mean_f64_zstd", mean, "mean", {"codec": "zstd"}
    yield "min_f64_zstd_no_filters", mn, "min", {"codec": "zstd", "filters": 0}
    yield "color_sum_zstd", color_sum(cat, key), "color_sum", {"codec": "zstd", "ncat": 3}
    yield "count_cat_zstd_frames", cat, "count_cat", {"codec": "zstd"}


#: Cases whose zstd payload is written as several frames.
FRAMES = {"count_cat_zstd_frames": 3}


def split_frames(data, agg, reduction, x_range, y_range, opts, frames):
    """`data` with its zstd payload recompressed as `frames` concatenated frames."""
    raw_opts = {**opts, "codec": "none"}
    raw = encode_aggregate(agg, reduction, x_range, y_range, **raw_opts)[96:]
    step = -(-len(raw) // frames // 4) * 4
    payload = b"".join(
        encode_aggregate(
            np.frombuffer(raw[i : i + step], "<u4").reshape(1, -1), "count", (0, 1), (0, 1), codec="zstd", filters=0
        )[96:]
        for i in range(0, len(raw), step)
    )
    return data[:88] + struct.pack("<Q", len(payload)) + payload


def xxh64(data, seed=0):
    """XXH64 of up to 31 bytes, all a frame checksum below needs."""
    assert len(data) < 32
    m = 2**64 - 1
    p1, p2, p3, p4, p5 = (
        11400714785074694791,
        14029467366897019727,
        1609587929392839161,
        9650029242287828579,
        2870177450012600261,
    )

    def rotl(x, r):
        return ((x << r) | (x >> (64 - r))) & m

    h = (seed + p5 + len(data)) & m
    i = 0
    while i + 8 <= len(data):
        k = rotl(int.from_bytes(data[i : i + 8], "little") * p2 & m, 31) * p1 & m
        h = (rotl(h ^ k, 27) * p1 + p4) & m
        i += 8
    if i + 4 <= len(data):
        h = (rotl(h ^ (int.from_bytes(data[i : i + 4], "little") * p1 & m), 23) * p2 + p3) & m
        i += 4
    for b in data[i:]:
        h = rotl(h ^ (b * p5 & m), 11) * p1 & m
    h = (h ^ (h >> 33)) * p2 & m
    h = (h ^ (h >> 29)) * p3 & m
    return h ^ (h >> 32)


def zstd_frame(data, content_size="exact", checksum=None):
    """A zstd frame holding `data` in one raw block. `content_size` is "exact", None (absent)
    or a declared size; `checksum` is None (absent), "exact" or a 32-bit value."""
    if content_size is None:
        # No single-segment flag and no content size: a window descriptor (1 KiB) instead.
        descriptor, extra = 0x00, b"\x00"
    else:
        size = len(data) if content_size == "exact" else content_size
        assert size < 256
        descriptor, extra = 0x20, bytes([size])
    if checksum is not None:
        descriptor |= 0x04
    block = ((len(data) << 3) | 1).to_bytes(3, "little")
    out = (0xFD2FB528).to_bytes(4, "little") + bytes([descriptor]) + extra + block + data
    if checksum is not None:
        value = xxh64(data) & 0xFFFFFFFF if checksum == "exact" else checksum
        out += value.to_bytes(4, "little")
    return out


def zstd_frame_cases():
    """Unfiltered u32 count frames of [1] or [1, 2] with hand-built zstd payloads."""
    one, two = (1).to_bytes(4, "little"), (2).to_bytes(4, "little")
    good = zstd_frame(one, checksum="exact")
    bad_sum = (xxh64(two) & 0xFFFFFFFF) ^ 1
    cases = [
        ("checksum", [zstd_frame(one, checksum="exact")], [1], True),
        ("no_content_size", [zstd_frame(one, content_size=None)], [1], True),
        ("two_checksummed", [good, zstd_frame(two, checksum="exact")], [1, 2], True),
        ("content_size_too_large", [zstd_frame(one, content_size=5)], [1], False),
        ("content_size_zero", [zstd_frame(one, content_size=0)], [1], False),
        ("bad_checksum", [zstd_frame(one, checksum=0)], [1], False),
        ("later_content_size_too_small", [good, zstd_frame(two, content_size=3)], [1, 2], False),
        ("later_bad_checksum", [good, zstd_frame(two, checksum=bad_sum)], [1, 2], False),
    ]
    for name, frames, values, valid in cases:
        payload = b"".join(frames)
        arr = np.array([values], dtype=np.uint32)
        header = bytearray(encode_aggregate(arr, "count", (0, 1), (0, 1), id=1, codec="none", filters=0)[:96])
        header[10] = 2
        header[88:96] = struct.pack("<Q", len(payload))
        yield {"name": name, "valid": valid, "values": values, "frame": (bytes(header) + payload).hex()}


def jsonable(v):
    return None if isinstance(v, float) and math.isnan(v) else v


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, (name, agg, reduction, opts) in enumerate(cases()):
        x_range, y_range = (-1.5 * (i + 1), 2.25), (10.0, 10.0 + i + 0.5)
        data = encode_aggregate(agg, reduction, x_range, y_range, id=1000 + i, **opts)
        if name in FRAMES:
            data = split_frames(data, agg, reduction, x_range, y_range, opts, FRAMES[name])
        (OUT / f"{name}.dsag").write_bytes(data)
        flat = agg.ravel()
        if reduction in ("predominance", "entropy_count", "color_sum"):
            totals = agg[0]
            nonempty = totals[totals > 0].astype(np.float64)
        elif agg.dtype == np.uint32:
            totals = agg.reshape(agg.shape[0], agg.shape[1], -1).sum(axis=2, dtype=np.uint64)
            nonempty = totals[totals > 0].astype(np.float64)
        else:
            nonempty = flat[~np.isnan(flat)].astype(np.float64)
        span = [float(nonempty.min()), float(nonempty.max())] if nonempty.size else [NAN, NAN]
        manifest.append(
            {
                "name": name,
                "file": f"{name}.dsag",
                "reduction": reduction,
                "dtype": str(agg.dtype),
                "shape": list(agg.shape),
                "id": 1000 + i,
                "x_range": list(x_range),
                "y_range": list(y_range),
                "values": [jsonable(v) for v in flat.tolist()],
                # -0.0 does not survive JSON in every reader; its bit pattern is checked too.
                "signbit": [bool(b) for b in np.signbit(flat)] if agg.dtype != np.uint32 else None,
                "span": [jsonable(v) for v in span],
                "options": opts,
                **({"frames": FRAMES[name]} if name in FRAMES else {}),
            }
        )
    lines = ",\n".join(" " + json.dumps(entry) for entry in manifest)
    (OUT / "manifest.json").write_text("[\n" + lines + "\n]\n")
    lines = ",\n".join(" " + json.dumps(entry) for entry in zstd_frame_cases())
    (OUT / "zstd-frames.json").write_text("[\n" + lines + "\n]\n")


if __name__ == "__main__":
    main()
