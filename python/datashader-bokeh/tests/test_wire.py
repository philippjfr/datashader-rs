"""The aggregate wire format and DatashaderRenderer's request handling, without a browser."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from datashader_bokeh import DatashaderRenderer
from datashader_bokeh.wire import (
    DELTA,
    HEADER,
    MAGIC,
    SHUFFLE,
    decode_aggregate,
    encode_aggregate,
    has_zstd,
    read_header,
    to_deflate,
    with_id,
)


@pytest.mark.parametrize("filters", [0, SHUFFLE, DELTA | SHUFFLE])
@pytest.mark.parametrize("codec", ["none", "deflate", "zstd"])
@pytest.mark.parametrize(
    "agg,shape,dtype,size",
    [
        ("count", (3, 5), None, 4),
        ("mean", (4, 2), None, 8),
        ("max", (4, 2), "float32", 4),
        ("count_cat", (2, 3, 4), None, 4),
    ],
)
def test_round_trip(agg, shape, dtype, size, codec, filters):
    if codec == "zstd" and not has_zstd():
        pytest.skip("zstd encoder not available")
    if filters & DELTA and not agg.startswith("count"):
        filters = SHUFFLE
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 100, shape).astype(np.uint32 if agg.startswith("count") else np.float64)
    if not agg.startswith("count"):
        arr[0, 0] = np.nan
    else:
        # Wrapping deltas: a count below the one before it.
        arr.flat[-1] = 0
        arr.flat[-2] = 2**32 - 1
    buf = encode_aggregate(arr, agg, (0, 1), (-2, 3.5), id=7, dtype=dtype, codec=codec, filters=filters)
    assert buf[:4] == MAGIC and len(buf) >= HEADER.size == 96
    header, out = decode_aggregate(buf)
    assert header["id"] == 7 and header["agg"] == agg and header["codec"] == codec and header["filters"] == filters
    assert (header["height"], header["width"], header["ncat"]) == (
        shape[0],
        shape[1],
        shape[2] if len(shape) > 2 else 0,
    )
    assert header["x_range"] == [0, 1] and header["y_range"] == [-2, 3.5]
    assert header["raw_bytes"] == arr.size * size
    assert header["payload_bytes"] == len(buf) - 96
    np.testing.assert_array_equal(out, arr.astype(out.dtype))
    totals = arr.sum(axis=-1) if agg == "count_cat" else arr
    assert header["span"] == [np.nanmin(totals[totals > 0] if agg.startswith("count") else totals), np.nanmax(totals)]


def test_with_id_keeps_payload():
    buf = encode_aggregate(np.arange(6, dtype=np.uint32).reshape(2, 3), "count", (0, 1), (0, 1))
    assert read_header(buf)["id"] is None
    again = with_id(buf, 42)
    header, arr = decode_aggregate(again)
    assert header["id"] == 42 and again[96:] == buf[96:]
    np.testing.assert_array_equal(arr, np.arange(6).reshape(2, 3))


def test_rejects_bad_input():
    with pytest.raises(ValueError, match="magic"):
        read_header(b"XXXX" + bytes(100))
    buf = bytearray(encode_aggregate(np.zeros((1, 1), np.uint32), "count", (0, 1), (0, 1)))
    buf[4] = 9
    with pytest.raises(ValueError, match="version 9"):
        read_header(bytes(buf))
    with pytest.raises(ValueError, match="shape"):
        encode_aggregate(np.zeros(3), "count", (0, 1), (0, 1))


def test_renderer_answers_requests():
    r = DatashaderRenderer(x="x", y="y", aggregation="server")
    seen = []

    def callback(request):
        seen.append(request)
        return np.full((request["height"], request["width"]), 3, np.uint32)

    r.on_aggregate_request(callback)
    request = {"id": 4, "x_range": [0, 1], "y_range": [0, 2], "width": 3, "height": 2, "agg": "count"}
    # The browser sets the request; Python sees it as a property change.
    r.set_from_json("aggregate_request", request)
    header, arr = decode_aggregate(r.aggregate_response)
    assert header["id"] == 4 and arr.shape == (2, 3) and (arr == 3).all()
    # Pre-encoded responses get the request's id.
    r.on_aggregate_request(lambda req: encode_aggregate(np.ones((2, 3), np.uint32), "count", (0, 1), (0, 2), id=0))
    r.refresh()
    assert decode_aggregate(r.aggregate_response)[0]["id"] == 4
    assert len(seen) == 1


def test_renderer_codec_negotiation():
    if not has_zstd():
        pytest.skip("zstd encoder not available")
    base = {"id": 1, "x_range": [0, 1], "y_range": [0, 2], "width": 3, "height": 2, "agg": "count"}
    # Renderer opting in to zstd uses it only when the request lists "zstd".
    seen = []

    def answer(req):
        seen.append((req.get("codec"), req["codecs"]))
        return np.full((req["height"], req["width"]), 5, np.uint32)

    r = DatashaderRenderer(x="x", y="y", aggregation="server", server_codec="zstd")
    r.on_aggregate_request(answer)
    r.set_from_json("aggregate_request", {**base, "codecs": ["zstd", "deflate"]})
    assert read_header(r.aggregate_response)["codec"] == "zstd"
    # Client without zstd (or legacy client omitting codecs) gets deflate.
    r.set_from_json("aggregate_request", {**base, "id": 2, "codecs": ["deflate"]})
    assert read_header(r.aggregate_response)["codec"] == "deflate"
    r.set_from_json("aggregate_request", {**base, "id": 3})
    assert read_header(r.aggregate_response)["codec"] == "deflate"
    # Renderer set to deflate always sends deflate even if the client advertises zstd.
    r_def = DatashaderRenderer(x="x", y="y", aggregation="server", server_codec="deflate")
    r_def.on_aggregate_request(answer)
    r_def.set_from_json("aggregate_request", {**base, "codecs": ["zstd", "deflate"]})
    assert read_header(r_def.aggregate_response)["codec"] == "deflate"
    # The callback sees "codec" only when the renderer picked zstd, and "zstd" in "codecs" only
    # then, so an AggregationService behind it keeps its own codec otherwise.
    assert seen == [("zstd", ["zstd", "deflate"]), (None, ["deflate"]), (None, ["deflate"]), (None, ["deflate"])]


def test_renderer_leaves_service_codec_alone():
    pytest.importorskip("datashader_rs")
    from datashader_rs import AggregationService

    rng = np.random.default_rng(0)
    x, y = rng.random(1000), rng.random(1000)
    base = {"id": 1, "x_range": [0, 1], "y_range": [0, 1], "width": 3, "height": 2, "agg": "count"}
    for svc_codec, renderer_codec, expected in [
        ("none", "deflate", "none"),
        ("zstd", "deflate", "deflate"),
        ("deflate", "zstd", "zstd"),
    ]:
        svc = AggregationService(x, y, codec=svc_codec)
        r = DatashaderRenderer(x="x", y="y", aggregation="server", server_codec=renderer_codec)
        r.on_aggregate_request(svc.handle)
        r.set_from_json("aggregate_request", {**base, "codecs": ["zstd", "deflate"]})
        assert read_header(r.aggregate_response)["codec"] == expected, (svc_codec, renderer_codec)


FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "aggregate-wire"
MANIFEST = json.loads((FIXTURES / "manifest.json").read_text()) if FIXTURES.exists() else []


@pytest.mark.parametrize("case", MANIFEST, ids=[c["name"] for c in MANIFEST])
def test_shared_fixtures(case):
    """The numpy decoder reads datashader_rs's fixtures, and re-encoding them round-trips."""
    if case["options"].get("codec") == "zstd" and not has_zstd():
        pytest.skip("zstd decoder not available")
    buf = (FIXTURES / case["file"]).read_bytes()
    header, arr = decode_aggregate(buf)
    assert header["id"] == case["id"] and header["agg"] == case["reduction"]
    assert list(arr.shape) == case["shape"]
    assert header["x_range"] == case["x_range"] and header["y_range"] == case["y_range"]
    expected = np.array([np.nan if v is None else v for v in case["values"]], dtype=arr.dtype).reshape(arr.shape)
    np.testing.assert_array_equal(arr, expected)
    if case["signbit"] is not None:
        assert np.signbit(arr).reshape(-1).tolist() == case["signbit"]
    assert header["span"] == [np.nan if v is None else v for v in case["span"]] or case["span"] == [None, None]
    again = encode_aggregate(
        arr,
        header["agg"],
        header["x_range"],
        header["y_range"],
        id=header["id"],
        dtype=arr.dtype,
        codec=header["codec"],
        filters=header["filters"],
        ncat=header["ncat"] if header["agg"] in ("predominance", "entropy_count", "color_sum") else None,
    )
    assert again[:96] == buf[:80] + again[80:96] and np.array_equal(decode_aggregate(again)[1], arr, equal_nan=True)


ZSTD_CASES = [c for c in MANIFEST if c["options"].get("codec") == "zstd"]


@pytest.mark.parametrize("case", ZSTD_CASES, ids=[c["name"] for c in ZSTD_CASES])
def test_shared_zstd_fixtures_stdlib(case, monkeypatch):
    """Python 3.14's compression.zstd, the fallback without datashader-rs, reads every zstd
    fixture (multi-frame ones included) and its frames decode back to the same values."""
    stdlib_zstd = pytest.importorskip("compression.zstd", reason="compression.zstd needs Python 3.14+")
    import datashader_bokeh.wire as wire

    monkeypatch.setattr(wire, "_zstd_backend", lambda: ("stdlib", stdlib_zstd))
    test_shared_fixtures(case)


def _backends():
    out = []
    try:
        import datashader_rs

        out.append(pytest.param(("datashader_rs", datashader_rs), id="datashader_rs"))
    except ImportError:
        out.append(pytest.param(None, id="datashader_rs", marks=pytest.mark.skip("datashader-rs not installed")))
    try:
        from compression import zstd

        out.append(pytest.param(("stdlib", zstd), id="stdlib"))
    except ImportError:
        out.append(pytest.param(None, id="stdlib", marks=pytest.mark.skip("compression.zstd needs Python 3.14+")))
    return out


@pytest.fixture(params=_backends())
def zstd_backend(request, monkeypatch):
    """Forces one zstd backend in datashader_bokeh.wire."""
    import datashader_bokeh.wire as wire

    monkeypatch.setattr(wire, "_zstd_backend", lambda: request.param)
    return request.param[0]


ZSTD_FRAMES = json.loads((FIXTURES / "zstd-frames.json").read_text()) if FIXTURES.exists() else []


@pytest.mark.parametrize("case", ZSTD_FRAMES, ids=[c["name"] for c in ZSTD_FRAMES])
def test_zstd_frames(case, zstd_backend):
    """Wrong content sizes and checksums, in the first or a later frame, are rejected."""
    buf = bytes.fromhex(case["frame"])
    if case["valid"]:
        assert decode_aggregate(buf)[1].reshape(-1).tolist() == case["values"]
    else:
        with pytest.raises(ValueError):
            decode_aggregate(buf)


def _patched(buf, offset, fmt, value):
    out = bytearray(buf)
    struct.pack_into(fmt, out, offset, value)
    return bytes(out)


@pytest.mark.parametrize("codec", ["none", "deflate", "zstd"])
def test_rejects_invalid_frames(codec, zstd_backend):
    """The checks of docs/aggregate-wire-format.md's Validation section, for each codec and
    zstd backend: the pure-numpy decoder rejects what datashader_rs rejects."""
    import zlib

    counts = np.arange(1, 7, dtype=np.uint32).reshape(2, 3)
    buf = encode_aggregate(counts, "count", (0, 1), (0, 1), codec=codec)
    assert decode_aggregate(buf)[1].tolist() == counts.tolist()
    payload = len(buf) - 96
    bad = {
        "payload_bytes past the end": _patched(buf, 88, "<Q", payload + 1),
        "unknown filter bit": _patched(buf, 11, "<B", SHUFFLE | 128),
        "float32 counts": _patched(buf, 9, "<B", 1),
        "unknown dtype": _patched(buf, 9, "<B", 3),
        "unknown codec": _patched(buf, 10, "<B", 3),
        "unknown reduction": _patched(buf, 8, "<B", 11),
        "delta on a mean": _patched(
            _patched(_patched(_patched(buf, 8, "<B", 4), 9, "<B", 2), 11, "<B", 3), 80, "<Q", 48
        ),
        "ncat on a count": _patched(buf, 20, "<I", 2),
        "raw_bytes off the shape": _patched(buf, 80, "<Q", 4 * 6 + 4),
        "header_bytes short": _patched(buf, 6, "<H", 90),
        "over the size cap": _patched(
            _patched(_patched(buf, 12, "<I", 2**16), 16, "<I", 2**15 + 1), 80, "<Q", 4 * 2**16 * (2**15 + 1)
        ),
        "truncated": buf[:-1],
    }
    for name, frame in bad.items():
        with pytest.raises(ValueError):
            decode_aggregate(frame)
            pytest.fail(name)
    if codec == "none":
        return
    # A payload that decodes to more than raw_bytes, or stops short of it.
    big = encode_aggregate(np.ones((4, 3), np.uint32), "count", (0, 1), (0, 1), codec=codec)
    small = encode_aggregate(np.ones((1, 3), np.uint32), "count", (0, 1), (0, 1), codec=codec)
    for other in (big, small):
        frame = buf[:80] + struct.pack("<QQ", 24, len(other) - 96) + other[96:]
        with pytest.raises(ValueError, match="decodes to|more than|expected"):
            decode_aggregate(frame)
    # A bomb: 64 MiB of zeros behind a 24-byte header is rejected without inflating all of it.
    zeros = bytes(1 << 26)
    if codec == "deflate":
        bomb = zlib.compress(zeros, 9)
    else:
        bomb = encode_aggregate(np.zeros((1 << 12, 1 << 12), np.uint32), "count", (0, 1), (0, 1), codec="zstd")[96:]
    frame = buf[:80] + struct.pack("<QQ", 24, len(bomb)) + bomb
    with pytest.raises(ValueError, match="more than"):
        decode_aggregate(frame)
    # Bytes after the last zstd frame or the deflate stream.
    trailing = buf[:88] + struct.pack("<Q", payload + 4) + buf[96:] + b"\x00\x00\x00\x00"
    with pytest.raises(ValueError):
        decode_aggregate(trailing)


def test_to_deflate_keeps_metadata(zstd_backend):
    for name in ("count_cat_zstd_frames", "count_wrapping_delta_zstd", "color_sum_zstd", "mean_f64_zstd"):
        buf = (FIXTURES / f"{name}.dsag").read_bytes()
        out = to_deflate(buf)
        header, arr = decode_aggregate(out)
        assert header["codec"] == "deflate"
        assert out[:10] == buf[:10] and out[11:88] == buf[11:88], name
        np.testing.assert_array_equal(arr, decode_aggregate(buf)[1])
    plain = (FIXTURES / "count.dsag").read_bytes()
    assert to_deflate(plain) == plain


@pytest.mark.parametrize("site", ["answer", "preview"])
@pytest.mark.parametrize(
    "server_codec,codecs,expected",
    [
        ("deflate", None, "deflate"),
        ("zstd", None, "deflate"),
        ("zstd", ["deflate"], "deflate"),
        ("deflate", ["zstd", "deflate"], "deflate"),
        ("zstd", ["zstd", "deflate"], "zstd"),
    ],
)
def test_renderer_recompresses_unnegotiated_zstd_bytes(site, server_codec, codecs, expected):
    """Pre-encoded zstd bytes (from a cache, say) go out as zstd only to a browser that
    negotiated it; others get the same aggregate as deflate. none and deflate bytes pass."""
    if not has_zstd():
        pytest.skip("zstd decoder not available")
    zbuf = (FIXTURES / "count_zstd.dsag").read_bytes()
    header, values = decode_aggregate(zbuf)
    request = {"id": 9, "x_range": [0, 1], "y_range": [0, 2], "width": 5, "height": 4, "agg": "count"}
    if codecs is not None:
        request["codecs"] = codecs
    sent = []
    for buf in (zbuf, (FIXTURES / "count.dsag").read_bytes(), (FIXTURES / "sum_f32_raw.dsag").read_bytes()):
        r = DatashaderRenderer(x="x", y="y", aggregation="server", server_codec=server_codec)
        if site == "answer":
            r.on_aggregate_request(lambda req, buf=buf: buf)
        else:
            r.on_aggregate_request(lambda req: None, preview=lambda req, buf=buf: buf)
        r.set_from_json("aggregate_request", request)
        sent.append(r.aggregate_response)
    got, arr = decode_aggregate(sent[0])
    assert got["codec"] == expected and got["id"] == 9
    assert {k: v for k, v in got.items() if k not in ("codec", "id", "payload_bytes")} == {
        k: v for k, v in header.items() if k not in ("codec", "id", "payload_bytes")
    }
    np.testing.assert_array_equal(arr, values)
    assert read_header(sent[1])["codec"] == "deflate" and read_header(sent[2])["codec"] == "none"


@pytest.mark.parametrize("site", ["answer", "preview"])
def test_renderer_zstd_bytes_without_a_decoder(site, monkeypatch):
    """Without a zstd decoder in Python, unnegotiated zstd bytes are not sent: an answer raises a
    clear error and a preview is skipped."""
    import datashader_bokeh.wire as wire

    monkeypatch.setattr(wire, "_zstd_backend", lambda: None)
    zbuf = (FIXTURES / "count_zstd.dsag").read_bytes()
    r = DatashaderRenderer(x="x", y="y", aggregation="server")
    request = {"id": 9, "x_range": [0, 1], "y_range": [0, 2], "width": 5, "height": 4, "agg": "count"}
    if site == "answer":
        r.on_aggregate_request(lambda req: zbuf)
        with pytest.raises(ValueError, match="did not negotiate"):
            r._answer(request)
    else:
        r.on_aggregate_request(lambda req: None, preview=lambda req: zbuf)
        r._answer(request)
        assert r.aggregate_response is None and r.stage_counts["previews"] == 0
