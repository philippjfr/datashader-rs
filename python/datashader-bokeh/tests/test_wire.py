"""The aggregate wire format and DatashaderRenderer's request handling, without a browser."""

import json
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
