"""The aggregate wire format and DatashaderRenderer's request handling, without a browser."""

import numpy as np
import pytest

from datashader_bokeh import DatashaderRenderer
from datashader_bokeh.wire import HEADER, MAGIC, decode_aggregate, encode_aggregate, read_header, with_id


@pytest.mark.parametrize("compression", ["none", "deflate"])
@pytest.mark.parametrize(
    "agg,shape,dtype,size",
    [
        ("count", (3, 5), None, 4),
        ("mean", (4, 2), None, 8),
        ("max", (4, 2), "float32", 4),
        ("count_cat", (2, 3, 4), None, 4),
    ],
)
def test_round_trip(agg, shape, dtype, size, compression):
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 100, shape).astype(np.uint32 if agg.startswith("count") else np.float64)
    if not agg.startswith("count"):
        arr[0, 0] = np.nan
    else:
        # Wrapping deltas: a count below the one before it.
        arr.flat[-1] = 0
        arr.flat[-2] = 2**32 - 1
    buf = encode_aggregate(arr, agg, (0, 1), (-2, 3.5), id=7, dtype=dtype, compression=compression)
    assert buf[:4] == MAGIC and len(buf) >= HEADER.size == 96
    header, out = decode_aggregate(buf)
    assert header["id"] == 7 and header["agg"] == agg and header["compression"] == compression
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
