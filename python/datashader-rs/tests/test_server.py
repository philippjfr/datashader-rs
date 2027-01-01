import json
import threading
import time
from pathlib import Path

import datashader as ds
import numpy as np
import pandas as pd
import pytest
from datashader_rs import (
    AggregationService,
    RowOrder,
    Selection,
    color_sum,
    decode_aggregate,
    encode_aggregate,
    mixing,
    server,
    summary,
)

from test_index import even_odd
from test_quant import browser_cells

FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "aggregate-wire"
WIDTH, HEIGHT = 41, 27
X_RANGE, Y_RANGE = (-2.5, 3.0), (1.0, 4.25)


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(3)
    n = 30_000
    x = rng.uniform(X_RANGE[0] - 0.5, X_RANGE[1] + 0.5, n)
    y = rng.uniform(Y_RANGE[0] - 0.5, Y_RANGE[1] + 0.5, n)
    v = rng.normal(size=n)
    for arr in (x, y, v):
        arr[rng.choice(n, n // 25, replace=False)] = np.nan
    cat = pd.Categorical.from_codes(rng.integers(-1, 5, n), list("abcde"))
    return pd.DataFrame({"x": x, "y": y, "v": v, "cat": cat})


def canvas():
    return ds.Canvas(plot_width=WIDTH, plot_height=HEIGHT, x_range=X_RANGE, y_range=Y_RANGE)


def request(reduction, column=None, id=7):
    return {
        "id": id,
        "x_range": list(X_RANGE),
        "y_range": list(Y_RANGE),
        "width": WIDTH,
        "height": HEIGHT,
        "reduction": reduction,
        "column": column,
    }


def assert_matches(got, expected, exact):
    assert got.shape == expected.shape
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    if exact:
        np.testing.assert_array_equal(got, expected)
    else:
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("reduction", ["count", "sum", "min", "max", "mean"])
def test_service_matches_datashader(df, reduction):
    svc = AggregationService(df["x"], df["y"], {"v": df["v"], "cat": df["cat"]})
    column = None if reduction == "count" else "v"
    payload = svc.handle(request(reduction, column))
    agg, header = decode_aggregate(payload)
    agg_fn = getattr(ds, reduction)
    expected = canvas().points(df, "x", "y", agg_fn() if column is None else agg_fn("v")).values
    if reduction == "count":
        assert agg.dtype == np.uint32
        np.testing.assert_array_equal(agg, expected)
    else:
        assert_matches(agg, expected, exact=reduction in ("min", "max"))
    assert header["id"] == 7
    assert header["reduction"] == reduction
    assert header["x_range"] == X_RANGE and header["y_range"] == Y_RANGE
    nonempty = agg[agg > 0] if reduction == "count" else agg[~np.isnan(agg)]
    assert header["span"] == (nonempty.min(), nonempty.max())


def test_service_count_cat_matches_datashader(df):
    svc = AggregationService(df["x"], df["y"], {"cat": df["cat"]})
    agg, header = decode_aggregate(svc.handle(request("count_cat", "cat")))
    # Datashader counts missing categories (code -1) in the last category; the core skips them.
    expected = canvas().points(df[df["cat"].notna()], "x", "y", ds.by("cat", ds.count())).values
    assert agg.shape == (HEIGHT, WIDTH, 5) and header["ncat"] == 5
    np.testing.assert_array_equal(agg, expected)
    totals = agg.sum(axis=2)
    assert header["span"] == (totals[totals > 0].min(), totals.max())


@pytest.mark.parametrize(("kind", "wire"), [("predominance", "predominance"), ("entropy", "entropy_count")])
def test_service_summary(df, kind, wire):
    svc = AggregationService(df["x"], df["y"], {"v": df["v"], "cat": df["cat"]})
    counts = svc.aggregate(request("count_cat", "cat"))
    expected = summary(counts, kind)
    agg, header = decode_aggregate(svc.handle({**request("count_cat", "cat"), "summary": kind}))
    assert header["reduction"] == wire and header["ncat"] == 5 and header["id"] == 7
    assert agg.shape == expected.shape == (len(expected), HEIGHT, WIDTH)
    np.testing.assert_array_equal(agg, expected)
    np.testing.assert_array_equal(agg[0], counts.sum(axis=2))
    assert header["span"] == (agg[0][agg[0] > 0].min(), agg[0].max())
    mask = np.arange(len(df)) % 3 == 0
    masked = svc.aggregate({**request("count_cat", "cat"), "summary": kind}, mask=mask)
    np.testing.assert_array_equal(masked.data, summary(svc.aggregate(request("count_cat", "cat"), mask=mask), kind))
    # Only count_cat requests are summarized, and unknown summaries are ignored.
    agg, header = decode_aggregate(svc.handle({**request("count", None), "summary": kind}))
    assert header["reduction"] == "count" and agg.shape == (HEIGHT, WIDTH)
    agg, header = decode_aggregate(svc.handle({**request("count_cat", "cat"), "summary": "mix"}))
    assert header["reduction"] == "count_cat"
    # Pyramid previews are summarized on the way out too.
    svc.pyramid("count_cat", "cat")
    req = {**request("count_cat", "cat"), "summary": kind}
    full, _ = decode_aggregate(svc.preview(request("count_cat", "cat"), min_rows=0))
    agg, header = decode_aggregate(svc.preview(req, min_rows=0))
    assert header["reduction"] == wire
    np.testing.assert_array_equal(agg, summary(full, kind))


KEY = [[228, 26, 28], [55, 126, 184], [77, 175, 74], [152, 78, 163], [255, 127, 0]]


def sums_request(width=400, height=270, **kw):
    return {
        **request("count_cat", "cat"),
        "width": width,
        "height": height,
        "summary": "color_sum",
        "color_key": KEY,
        **kw,
    }


@pytest.mark.parametrize("origin", [None, "min"])
@pytest.mark.parametrize("backend", ["cpu", "counts"])
def test_service_color_sums(df, origin, backend):
    # "counts" stands for a backend without its own colour sums: they are made from its count_cat.
    server.register_backend("counts", server.server_aggregate)
    svc = AggregationService(df["x"], df["y"], {"cat": df["cat"]}, origin=origin, backend=backend)
    req = sums_request()
    counts = svc.aggregate({**req, "summary": None})
    expected = color_sum(counts, KEY)
    agg, header = decode_aggregate(svc.handle(req))
    assert header["reduction"] == "color_sum" and header["ncat"] == 5 and header["id"] == 7
    assert agg.shape == (4, 270, 400)
    np.testing.assert_array_equal(agg, expected)
    np.testing.assert_array_equal(agg[0], counts.sum(axis=2))
    assert header["span"] == (agg[0][agg[0] > 0].min(), agg[0].max())
    mask = np.arange(len(df)) % 3 == 0
    masked = svc.aggregate(req, mask=mask)
    np.testing.assert_array_equal(masked.data, color_sum(svc.aggregate({**req, "summary": None}, mask=mask), KEY))
    # Where every pixel holds every category the default color_baseline may not be 0: counts.
    dense, header = decode_aggregate(svc.handle(sums_request(4, 3)))
    assert header["reduction"] == "count_cat" and dense.shape == (3, 4, 5)
    # Without a colour per category, or on other reductions, the request gets the counts.
    _, header = decode_aggregate(svc.handle(sums_request(color_key=KEY[:3])))
    assert header["reduction"] == "count_cat"
    _, header = decode_aggregate(svc.handle({**sums_request(), "reduction": "count", "column": None}))
    assert header["reduction"] == "count"
    # Pyramid previews are turned into sums on the way out.
    svc.pyramid("count_cat", "cat")
    full, _ = decode_aggregate(svc.preview({**req, "summary": None}, min_rows=0))
    agg, header = decode_aggregate(svc.preview(req, min_rows=0))
    assert header["reduction"] == "color_sum"
    np.testing.assert_array_equal(agg, color_sum(full, KEY))


def test_color_sums_count_four_cells_a_pixel(df):
    # 400x270 colour sums take 432,000 cells; their counts would take 540,000.
    svc = AggregationService(df["x"], df["y"], {"cat": df["cat"]}, max_cells=500_000)
    _, header = decode_aggregate(svc.handle(sums_request()))
    assert header["reduction"] == "color_sum"
    with pytest.raises(ValueError, match="max_cells"):
        svc.handle({**sums_request(), "summary": None})
    server.register_backend("counts", server.server_aggregate)
    svc.backend = "counts"
    with pytest.raises(ValueError, match="max_cells"):
        svc.handle(sums_request())


@pytest.mark.parametrize("origin", [None, "min"])
def test_cell_counts_match_the_aggregate(df, origin):
    svc = AggregationService(df["x"], df["y"], {"cat": df["cat"]}, origin=origin)
    req = sums_request(width=97, height=61)
    counts = svc.aggregate({**req, "summary": None})
    cells = [(0, 0), (96, 60), (48, 30)] + [tuple(c) for c in np.argwhere(counts.sum(-1) > 0)[:20][:, ::-1]]
    for scanned in (True, False):
        if not scanned:
            svc.index  # noqa: B018  (now only the rows around the pixel are read)
        for col, row in cells:
            got = svc.cell_counts({**req, "col": int(col), "row": int(row)})
            assert got == counts[row, col].tolist(), (scanned, col, row)
    with pytest.raises(ValueError, match="categorical column"):
        svc.cell_counts({**req, "column": "x", "col": 0, "row": 0})


def test_cell_counts_zero_dimensions(df):
    svc = AggregationService(df["x"], df["y"], {"cat": df["cat"]})
    base = {"x_range": [0, 3], "y_range": [0, 3], "column": "cat", "col": 0, "row": 0}
    for dims in ({"width": 0, "height": 2}, {"width": 2, "height": 0}):
        with pytest.raises(ValueError, match="number of bins must be positive"):
            svc.cell_counts({**base, **dims})
    svc.index  # noqa: B018
    for dims in ({"width": 0, "height": 2}, {"width": 2, "height": 0}):
        with pytest.raises(ZeroDivisionError):
            svc.cell_counts({**base, **dims})


@pytest.mark.parametrize("kind", ["predominance", "entropy"])
def test_index_rows_are_summarized(kind):
    rng = np.random.default_rng(5)
    n = 200_000
    x, y = rng.normal(0, 10, n), rng.normal(0, 10, n)
    cat = pd.Categorical.from_codes(rng.integers(0, 4, n), list("abcd"))
    svc = AggregationService(x, y, {"cat": cat}, index_share=0.2)
    req = {
        "id": 3,
        "x_range": [-2.0, 2.0],
        "y_range": [-1.5, 1.5],
        "width": 64,
        "height": 48,
        "reduction": "count_cat",
        "column": "cat",
    }
    svc.index  # noqa: B018
    got, _ = decode_aggregate(svc.handle({**req, "summary": kind}))
    np.testing.assert_array_equal(got, summary(svc.aggregate(req), kind))


@pytest.mark.parametrize("value_dtype", ["float64", "float32"])
@pytest.mark.parametrize("measure", ["entropy", "purity"])
def test_service_entropy_and_purity(df, measure, value_dtype):
    svc = AggregationService(df["x"], df["y"], {"cat": df["cat"]}, value_dtype=value_dtype)
    agg, header = decode_aggregate(svc.handle(request(measure, "cat")))
    counts = svc.aggregate(request("count_cat", "cat"))
    expected = mixing(counts, measure).astype(value_dtype)
    assert header["reduction"] == measure and header["ncat"] == 0
    assert agg.dtype == np.dtype(value_dtype) and agg.shape == (HEIGHT, WIDTH)
    np.testing.assert_array_equal(agg, expected)
    assert np.isnan(agg[counts.sum(-1) == 0]).all()
    with pytest.raises(ValueError, match="categorical column"):
        svc.handle(request(measure, None))


def test_float32_columns_match_float64_mapping(df):
    x32, y32 = df["x"].to_numpy(np.float32), df["y"].to_numpy(np.float32)
    got = server.aggregate(x32, y32, x_range=X_RANGE, y_range=Y_RANGE, width=WIDTH, height=HEIGHT)
    f32 = pd.DataFrame({"x": x32, "y": y32})
    np.testing.assert_array_equal(got, canvas().points(f32, "x", "y", ds.count()).values)


@pytest.mark.parametrize("origin", [None, "min"])
@pytest.mark.parametrize("reduction,column", [("count", None), ("count_cat", "cat"), ("mean", "v")])
def test_overlay_intersects_resident_predicates(df, origin, reduction, column):
    ids = np.arange(len(df), dtype=np.int64) % 4 + 900_000_000
    svc = AggregationService(df.x, df.y, {"v": df.v, "cat": df.cat}, origin=origin, predicate_columns={"id": ids})
    predicates = [
        dict(field="lng", op="range", values=[-1, 2]),
        dict(field="lat", op="range", values=[1, 3]),
        dict(field="v", op="range", values=[0, None], closed="neither"),
        dict(field="cat", op="in", values=["b", "d"]),
        dict(field="id", op="in", values=[900_000_001]),
    ]
    req = dict(request(reduction, column), predicates=predicates, x="lng", y="lat")
    mask = df.x.between(-1, 2) & df.y.between(1, 3) & (df.v > 0) & df.cat.isin(["b", "d"]) & (ids == 900_000_001)
    expected = svc.aggregate(req, mask=mask)
    overlay, meta = decode_aggregate(svc.handle_overlay(req))
    assert meta["id"] == req["id"]
    np.testing.assert_allclose(overlay, expected, equal_nan=True)


def test_range_predicate_uses_original_precision_on_float32_plot():
    x = np.arange(2, dtype=np.float32)
    columns = {"speed": np.array([1.0, 1.0 + 1e-9])}
    svc = AggregationService(x, x, columns, predicate_columns=columns)
    speed = dict(field="speed", op="range", values=[None, 1.0])
    assert svc.select_predicates([speed]).to_indices().tolist() == [0]


def test_within_excludes_polygon_edges_and_respects_other_ranges():
    svc = AggregationService([0, 1, 2, 1, 1], [1, 1, 1, 0, 2])
    shape = {"type": "Polygon", "coordinates": [[[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]]}
    within = dict(field="x", y="y", op="within", values=[shape])
    assert svc.select_predicates([within]).to_indices().tolist() == [1]
    left = dict(field="x", op="range", values=[0, 1], closed="left")
    assert svc.select_predicates([left, within]).none()
    assert svc.select_predicates([left]).to_indices().tolist() == [0]
    multi = dict(type="MultiPolygon", coordinates=[shape["coordinates"], [[[10, 10], [10, 12], [12, 12], [10, 10]]]])
    assert svc.select_predicates([dict(within, values=[multi])]).to_indices().tolist() == [1]
    assert svc.select_predicates([dict(field="x", op="in", values=[])]).none()
    right = dict(field="x", op="range", values=[0, 2], closed="right")
    assert svc.select_predicates([left, right]).none()


@pytest.mark.parametrize("index", ["grid", "hilbert"])
@pytest.mark.parametrize(
    "shape, expected",
    [
        (dict(type="Box", coordinates=[[1, 0], [2, 1]]), [1, 2, 3, 5]),
        (dict(type="Circle", coordinates=[1, 1], radius=1), [0, 1, 2, 3, 4]),
    ],
)
def test_within_includes_box_and_circle_edges(index, shape, expected):
    # Include enough points outside both shapes to exercise multiple Hilbert cells.
    x = np.array([0, 1, 2, 1, 1, 2] + [3] * 16, dtype=float)
    y = np.array([1, 1, 1, 0, 2, 0] + [3] * 16, dtype=float)
    rows = np.arange(len(x))
    if index == "hilbert":
        rows = RowOrder.hilbert(x, y).apply(rows)
    svc = AggregationService(x[rows], y[rows], spatial_index=index)
    within = dict(field="x", y="y", op="within", values=[shape])
    assert sorted(rows[svc.select_predicates([within]).to_indices()]) == expected


def test_mask_restricts_rows(df):
    mask = df["v"].to_numpy() > 0
    got = server.aggregate(
        df["x"],
        df["y"],
        x_range=X_RANGE,
        y_range=Y_RANGE,
        width=WIDTH,
        height=HEIGHT,
        mask=mask,
    )
    expected = canvas().points(df[mask], "x", "y", ds.count()).values
    np.testing.assert_array_equal(got, expected)


def test_arrow_columns(df):
    pa = pytest.importorskip("pyarrow")
    svc = AggregationService(
        pa.array(df["x"]),
        pa.chunked_array([pa.array(df["y"])]),
        {"cat": pa.DictionaryArray.from_pandas(df["cat"])},
    )
    agg, _ = decode_aggregate(svc.handle(request("count_cat", "cat")))
    expected = canvas().points(df[df["cat"].notna()], "x", "y", ds.by("cat", ds.count())).values
    np.testing.assert_array_equal(agg, expected)


def test_backend_hook(df):
    calls = []

    def fake(x, y, **kw):
        calls.append(kw)
        return np.zeros((kw["height"], kw["width"]), np.uint32)

    server.register_backend("fake", fake)
    try:
        svc = AggregationService(df["x"], df["y"], backend="fake")
        agg, _ = decode_aggregate(svc.handle(request("count")))
        assert agg.sum() == 0 and calls[0]["reduction"] == "count"
        assert "fake" in server.backends()
    finally:
        server._BACKENDS.pop("fake")
    with pytest.raises(ValueError, match="unknown backend"):
        AggregationService(df["x"], df["y"], backend="nope").aggregate(request("count"))


def test_service_rejects_bad_requests(df):
    svc = AggregationService(df["x"], df["y"], {"v": df["v"]}, max_cells=1000)
    with pytest.raises(ValueError, match="max_cells"):
        svc.aggregate(request("count"))
    svc = AggregationService(df["x"], df["y"], {"v": df["v"]})
    for req, match in [
        (request("mean"), "needs a values column"),
        (request("mean", "w"), "unknown values column"),
        (request("count_cat", "v"), "categorical"),
        (request("median", "v"), "unknown reduction"),
    ]:
        with pytest.raises(ValueError, match=match):
            svc.aggregate(req)


@pytest.mark.parametrize("dtype", [np.uint32, np.float32, np.float64])
@pytest.mark.parametrize(
    "codec,filters",
    [("deflate", None), ("zstd", None), ("none", 0), ("deflate", 2), ("zstd", 0)],
)
def test_encode_round_trip(dtype, codec, filters):
    rng = np.random.default_rng(0)
    reduction = "count" if dtype == np.uint32 else "mean"
    agg = rng.integers(0, 50, (13, 17)).astype(dtype)
    if dtype != np.uint32:
        agg[agg < 10] = np.nan
    data = encode_aggregate(agg, reduction, (0, 1), (2, 3), id=2**40, codec=codec, filters=filters)
    got, header = decode_aggregate(data)
    assert got.dtype == dtype and header["id"] == 2**40 and header["codec"] == codec
    np.testing.assert_array_equal(got.view(np.uint8), agg.view(np.uint8))


def test_service_zstd_and_codec_negotiation(df):
    both = ["zstd", "deflate"]
    svc = AggregationService(df["x"], df["y"], {"v": df["v"]}, codec="zstd")
    agg, header = decode_aggregate(svc.handle({**request("mean", "v"), "codecs": both}))
    assert header["codec"] == "zstd"
    # A client that doesn't list zstd, or predates negotiation and sends no codecs, gets deflate.
    for extra in ({"codecs": ["deflate"]}, {}, {"codec": "zstd"}):
        agg2, header2 = decode_aggregate(svc.handle({**request("mean", "v"), **extra}))
        assert header2["codec"] == "deflate"
        np.testing.assert_array_equal(agg, agg2)
    # A negotiated zstd request gets zstd from a deflate service; no other request codec is honoured.
    svc_def = AggregationService(df["x"], df["y"], {"v": df["v"]})
    cases = [
        ({"codec": "zstd", "codecs": both}, "zstd"),
        ({"codec": "zstd"}, "deflate"),
        ({"codec": "zstd", "codecs": ["deflate"]}, "deflate"),
        ({"codec": "none"}, "deflate"),
        ({"codec": "none", "codecs": ["none"]}, "deflate"),
    ]
    for extra, expected in cases:
        agg3, header3 = decode_aggregate(svc_def.handle({**request("mean", "v"), **extra}))
        assert header3["codec"] == expected, extra
        np.testing.assert_array_equal(agg, agg3)
    svc_none = AggregationService(df["x"], df["y"], {"v": df["v"]}, codec="none")
    _, header4 = decode_aggregate(svc_none.handle({**request("mean", "v"), "codecs": ["deflate"]}))
    assert header4["codec"] == "none"
    with pytest.raises(ValueError, match="unknown codec"):
        AggregationService(df["x"], df["y"], codec="brotli")


def test_service_level_applies_to_its_own_codec(df, monkeypatch):
    levels = []
    real = server.encode_aggregate

    def spy(*args, codec, level, **kwargs):
        levels.append((codec, level))
        return real(*args, codec=codec, level=level, **kwargs)

    monkeypatch.setattr(server, "encode_aggregate", spy)
    svc = AggregationService(df["x"], df["y"], {"v": df["v"]}, codec="zstd", level=19)
    svc.handle({**request("mean", "v"), "codecs": ["zstd", "deflate"]})
    svc.handle(request("mean", "v"))
    assert levels == [("zstd", 19), ("deflate", None)]


def test_encode_rejects_mismatches():
    with pytest.raises(ValueError, match="cannot be float64"):
        encode_aggregate(np.zeros((2, 2)), "count", (0, 1), (0, 1))
    with pytest.raises(ValueError, match="ncat"):
        encode_aggregate(np.zeros((2, 2, 3), np.uint32), "count", (0, 1), (0, 1))
    with pytest.raises(ValueError, match="C-contiguous"):
        encode_aggregate(np.zeros((4, 4), np.uint32)[:, ::2], "count", (0, 1), (0, 1))
    # Fortran order is contiguous too, but its memory is column by column.
    for f in [np.asfortranarray(np.arange(12.0).reshape(3, 4)), np.arange(12.0).reshape(4, 3).T]:
        with pytest.raises(ValueError, match="C-contiguous"):
            encode_aggregate(f, "mean", (0, 1), (0, 1))
    with pytest.raises(ValueError, match="DSAG"):
        decode_aggregate(b"nope" * 30)


FIXTURE_CASES = json.loads((FIXTURES / "manifest.json").read_text())


@pytest.mark.parametrize("case", FIXTURE_CASES, ids=lambda c: c["name"])
def test_shared_fixtures(case):
    data = (FIXTURES / case["file"]).read_bytes()
    agg, header = decode_aggregate(data)
    expected = np.array([np.nan if v is None else v for v in case["values"]], dtype=case["dtype"]).reshape(
        case["shape"]
    )
    assert agg.dtype == expected.dtype and header["id"] == case["id"]
    np.testing.assert_array_equal(agg.view(np.uint8), expected.view(np.uint8))
    span = tuple(np.nan if v is None else v for v in case["span"])
    np.testing.assert_array_equal(header["span"], span)
    again = encode_aggregate(
        agg,
        case["reduction"],
        tuple(case["x_range"]),
        tuple(case["y_range"]),
        id=case["id"],
        **case["options"],
    )
    if "frames" in case:
        # Several frames written by hand; a small payload re-encodes as one frame.
        assert again[:88] == data[:88]
        np.testing.assert_array_equal(decode_aggregate(again)[0], agg)
    else:
        assert again == data


ZSTD_FRAMES = json.loads((FIXTURES / "zstd-frames.json").read_text())


@pytest.mark.parametrize("case", ZSTD_FRAMES, ids=lambda c: c["name"])
def test_shared_zstd_frames(case):
    """Hand-built zstd frames with wrong content sizes or checksums are rejected, as by the
    WASM decoder and datashader-bokeh's numpy decoder."""
    data = bytes.fromhex(case["frame"])
    if case["valid"]:
        assert decode_aggregate(data)[0].reshape(-1).tolist() == case["values"]
    else:
        with pytest.raises(ValueError, match="zstd"):
            decode_aggregate(data)


def test_request_aliases_and_float32_payload(df):
    svc = AggregationService(df["x"], df["y"], {"v": df["v"]}, value_dtype="float32")
    req = request("mean", "v")
    alias = {**req, "agg": req.pop("reduction"), "values": req.pop("column"), "category": None}
    got, header = decode_aggregate(svc.handle(alias))
    assert header["dtype"] == "float32" and header["reduction"] == "mean"
    expected = canvas().points(df, "x", "y", ds.mean("v")).values.astype(np.float32)
    np.testing.assert_array_equal(got, expected)


def js_aggregate(x, y, v, codes, ncat, origin, x_range, y_range, w, h, reduction):
    """datashader.js's CPU loop in numpy: float32 offsets from `origin`, float32 pixel math."""
    px, py = (x - origin[0]).astype(np.float32), (y - origin[1]).astype(np.float32)
    ok, cell = browser_cells(px, py, origin[0], origin[1], x_range, y_range, w, h)
    if reduction == "count_cat":
        c = codes[ok]
        valid = (c >= 0) & (c < ncat)
        idx = cell[valid] * ncat + c[valid]
        return np.bincount(idx, minlength=w * h * ncat).astype(np.uint32).reshape(h, w, ncat)
    if v is not None:
        vals = v[ok]
        valid = ~np.isnan(vals)
        cell, vals = cell[valid], vals[valid].astype(np.float64)
    if reduction == "count":
        return np.bincount(cell, minlength=w * h).astype(np.uint32).reshape(h, w)
    cnt = np.bincount(cell, minlength=w * h)
    if reduction in ("sum", "mean"):
        out = np.bincount(cell, weights=vals, minlength=w * h)
        out = out / np.maximum(cnt, 1) if reduction == "mean" else out
    else:
        out = np.full(w * h, np.inf if reduction == "min" else -np.inf)
        (np.minimum if reduction == "min" else np.maximum).at(out, cell, vals)
    out[cnt == 0] = np.nan
    return out.reshape(h, w)


@pytest.fixture(scope="module")
def edges():
    """Points on and next to every pixel edge of a view far from zero, with NaNs."""
    rng = np.random.default_rng(17)
    x0, x1, y0, y1 = 1e6 - 0.5, 1e6 + 2.5, -0.4, 2.1
    xe = x0 + np.arange(WIDTH + 1) * ((x1 - x0) / WIDTH)
    ye = y0 + np.arange(HEIGHT + 1) * ((y1 - y0) / HEIGHT)
    step = float(np.spacing(np.float32(4.0)))
    near = lambda e: np.concatenate([e + k * step for k in (-2, -1, 0, 1, 2)])  # noqa: E731
    xn, yn = near(xe), near(ye)
    x = np.concatenate([xn, rng.uniform(x0, x1, yn.size), rng.normal(1e6, 1, 5000)])
    y = np.concatenate([rng.uniform(y0, y1, xn.size), yn, rng.normal(0.5, 1, 5000)])
    v = rng.normal(size=x.size).astype(np.float32)
    v[rng.random(x.size) < 0.05] = np.nan
    x[rng.random(x.size) < 0.02] = np.nan
    codes = rng.integers(-1, 4, x.size).astype(np.int32)
    return x, y, v, codes, ((x0, x1), (y0, y1))


@pytest.mark.parametrize("reduction", ["count", "sum", "mean", "min", "max", "count_cat"])
def test_origin_bins_like_datashader_js(edges, reduction):
    x, y, v, codes, (xr, yr) = edges
    origin = server.data_origin(x, y)
    want = js_aggregate(x, y, v, codes, 3, origin, xr, yr, WIDTH, HEIGHT, reduction)
    kw = dict(x_range=xr, y_range=yr, width=WIDTH, height=HEIGHT, reduction=reduction)
    kw |= dict(codes=codes, ncat=3) if reduction == "count_cat" else dict(values=v)
    got = server.aggregate(x, y, origin="min", **kw)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got, want)
    # The float64 rule puts some of these points in the neighbouring pixel.
    if reduction in ("count", "count_cat"):
        assert (server.aggregate(x, y, **kw) != want).any()


def test_service_with_origin(edges):
    x, y, v, codes, (xr, yr) = edges
    cat = pd.Categorical.from_codes(np.where(codes < 3, codes, -1), list("abc"))
    svc = AggregationService(x, y, {"v": v, "cat": cat}, origin="min")
    assert svc.origin == (np.nanmin(x), np.nanmin(y))
    # Spatial queries read the absolute coordinates; only the binned copies are offsets.
    np.testing.assert_array_equal(svc.x, x)
    req = {"id": 4, "x_range": xr, "y_range": yr, "width": WIDTH, "height": HEIGHT, "column": "v"}
    for reduction in ("count", "mean", "count_cat"):
        r = {**req, "reduction": reduction, "column": "cat" if reduction == "count_cat" else "v"}
        agg, meta = decode_aggregate(svc.handle(r))
        want = js_aggregate(x, y, v, codes, 3, svc.origin, xr, yr, WIDTH, HEIGHT, reduction)
        # Float aggregates go out as float32, as the browser holds them.
        np.testing.assert_array_equal(agg, want.astype(np.float32) if want.dtype.kind == "f" else want)
        assert meta["id"] == 4
    mask = np.arange(x.size) % 3 == 0
    np.testing.assert_array_equal(
        svc.aggregate({**req, "reduction": "count"}, mask=mask),
        js_aggregate(x[mask], y[mask], v[mask], None, 0, svc.origin, xr, yr, WIDTH, HEIGHT, "count"),
    )
    explicit = AggregationService(x, y, origin=(1e6 - 7, -9))
    assert explicit.origin == (1e6 - 7, -9)
    assert AggregationService(x, y).origin is None


def test_data_origin():
    nan, inf = np.nan, np.inf
    assert server.data_origin([3.0, nan, 1.5], [nan, 2.0, -1.0]) == (1.5, -1.0)
    assert server.data_origin([nan], []) == (0.0, 0.0)
    assert server.data_origin([-inf, 1.0], [1.0, inf]) == (1.0, 1.0)
    assert server.data_origin([-inf, nan], [inf]) == (0.0, 0.0)


def test_default_origin_skips_infinite_coordinates():
    """One -inf coordinate leaves the default origin at the finite minimum, as in
    datashader.js, rather than at 0 where float32 offsets lose the pixel."""
    n = 2000
    x = np.append(1e7 + np.arange(n) / n, -np.inf)
    y = np.full(n + 1, 0.5)
    svc = AggregationService(x, y, origin="min")
    assert svc.origin == (1e7, 0.5)
    req = {"id": 1, "reduction": "count", "x_range": (1e7, 1e7 + 1), "y_range": (0, 1), "width": 7, "height": 1}
    # datashader.js's bins for the same upload (cpu.test.mjs).
    np.testing.assert_array_equal(decode_aggregate(svc.handle(req))[0], [[286, 286, 286, 285, 286, 286, 285]])


def test_bad_origins():
    x = np.zeros(3)
    kw = dict(x_range=(0, 1), y_range=(0, 1), width=2, height=2)
    for origin in ["max", (0.0, np.nan), (np.inf, 0.0)]:
        with pytest.raises(ValueError, match="origin"):
            server.aggregate(x, x, origin=origin, **kw)
    with pytest.raises(ValueError, match="float32 offsets"):
        server.server_aggregate(x, x, (0, 1), (0, 1), 2, 2, "count", origin=(0.0, 0.0))


def test_backend_without_origin_support(edges):
    x, y, *_ = edges
    server.register_backend("no_origin", lambda x, y, **kw: None)
    server.register_backend(
        "plain",
        lambda x, y, *, x_range, y_range, width, height, reduction, values, codes, ncat: "ok",
    )
    try:
        kw = dict(x_range=(0, 1), y_range=(0, 1), width=2, height=2)
        with pytest.raises(ValueError, match="cannot bin with an origin"):
            server.aggregate(x, y, origin="min", backend="plain", **kw)
        assert server.aggregate(x, y, backend="plain", **kw) == "ok"
        assert server.aggregate(x, y, origin="min", backend="no_origin", **kw) is None
    finally:
        server._BACKENDS.pop("no_origin")
        server._BACKENDS.pop("plain")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_service_select_matches_brute_force(dtype):
    rng = np.random.default_rng(11)
    x = rng.normal(0, 1, 50_000).astype(dtype)
    y = rng.normal(0, 1, 50_000).astype(dtype)
    svc = AggregationService(x, y)
    lasso = [(-2.0, -1.5), (1.5, 1.0), (-0.5, 2.0), (0.2, -1.0), (2.0, 0.2), (-1.8, 0.8)]
    sel = svc.select({"type": "polygon", "polygon": np.array(lasso)})
    assert isinstance(sel, Selection) and len(sel) == len(x)
    expected = even_odd(x.astype(np.float64), y.astype(np.float64), [lasso])
    assert np.array_equal(sel.to_bools(), expected) and expected.sum() > 1000
    box = svc.select({"type": "box", "x_range": (-0.5, 1.0), "y_range": (0.0, 2.0)})
    xs, ys = x.astype(np.float64), y.astype(np.float64)
    assert np.array_equal(box.to_bools(), (-0.5 <= xs) & (xs <= 1.0) & (0 <= ys) & (ys <= 2))
    with pytest.raises(ValueError):
        svc.select({"type": "circle"})


def test_select_spatial_shapes_and_within():
    svc = AggregationService(np.array([0.0, 1.0, 2.0, 3.0, 10.0]), np.full(5, 60.0))
    shell = [[-1, 59], [4, 59], [4, 61], [-1, 61], [-1, 59]]
    hole = [[0.5, 59.5], [2.5, 59.5], [2.5, 60.5], [0.5, 60.5], [0.5, 59.5]]
    island = [[9, 59], [11, 59], [11, 61], [9, 61], [9, 59]]
    multi = [[shell, hole], [island]]
    polygon = dict(type="Polygon", coordinates=[shell, hole])
    for shape, rows in [
        (dict(type="Circle", coordinates=[1, 60], radius=1), [0, 1, 2]),
        (dict(type="radius", center=[0, 60], radius=60000, units="meters"), [0, 1]),
        (dict(type="polygon", polygon=multi), [0, 3, 4]),
        (dict(type="MultiPolygon", coordinates=multi), [0, 3, 4]),
        (dict(type="Feature", geometry=polygon), [0, 3]),
        (polygon, [0, 3]),
    ]:
        assert svc.select(shape).to_indices().tolist() == rows
        predicate = dict(field="x", y="y", op="within", values=[shape])
        assert svc.select_predicates([predicate]).to_indices().tolist() == rows
    # None (JSON null) units and projection mean the defaults, as in the browser.
    assert svc.select(dict(type="Circle", coordinates=[1, 60], radius=1, units=None)).to_indices().tolist() == [0, 1, 2]
    meters = dict(type="Circle", coordinates=[0, 60], radius=60000, units="meters", projection=None)
    assert svc.select(meters).to_indices().tolist() == [0, 1]
    for circle in (
        dict(type="Circle", coordinates=[True, False], radius=True),
        dict(type="Circle", coordinates=[1, 60], radius=True),
        dict(type="Circle", coordinates=[False, 60], radius=60000, units="meters"),
    ):
        with pytest.raises(ValueError, match="circle"):
            svc.select(circle)


def test_service_nearest_rows():
    x = np.array([0.0, 1.0, 2.0, 1.0])
    y = np.array([0.0, 0.0, 0.0, 0.0])
    svc = AggregationService(
        x,
        y,
        {
            "v": np.array([1.0, 2.0, 3.0, 4.0]),
            "cat": pd.Categorical.from_codes([0, 1, 1, 0], ["a", "b"]),
        },
    )
    out = svc.nearest_rows({"x": 0.9, "y": 0.1, "k": 2, "max_dist": 1.5, "columns": ["v", "cat", "x", "secret"]})
    assert out == {"rows": [1, 3], "data": {"v": [2.0, 4.0], "cat": [1, 0], "x": [1.0, 1.0]}}
    assert svc.nearest_rows({"x": 10, "y": 10, "max_dist": 1.0}) == {"rows": [], "data": {}}


@pytest.mark.parametrize("spatial_index", ["grid", "hilbert"])
@pytest.mark.parametrize("origin", [None, "min"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_narrow_views_aggregate_the_index_rows(origin, dtype, spatial_index):
    # Far from zero, so float32 offsets round by more than a pixel of the narrowest view.
    rng = np.random.default_rng(11)
    n = 200_000
    x = (-8.2e6 + rng.normal(0, 2e4, n)).astype(dtype)
    y = (4.97e6 + rng.normal(0, 2e4, n)).astype(dtype)
    v = rng.normal(size=n)
    cat = pd.Categorical.from_codes(rng.integers(0, 3, n), list("abc"))
    if spatial_index == "hilbert":
        order = RowOrder.hilbert(x, y)
        x, y, v = order.apply(x), order.apply(y), order.apply(v)
        cat = pd.Categorical.from_codes(order.apply(cat.codes), cat.categories)
    svc = AggregationService(x, y, {"v": v, "cat": cat}, origin=origin, index_share=0.2, spatial_index=spatial_index)
    kinds = {"grid": "SpatialIndex", "hilbert": "HilbertIndex"}
    assert type(svc.index).__name__ == kinds[spatial_index]
    full = AggregationService(x, y, {"v": v, "cat": cat}, origin=origin, index_share=0)
    calls = []
    server.register_backend("spy", lambda *a, **kw: calls.append(kw) or server._BACKENDS["cpu"](*a, **kw))
    try:
        svc.backend = "spy"
        svc.index  # noqa: B018
        cx, cy = float(np.median(x)), float(np.median(y))
        for span, column, reduction in [
            (2e3, "v", "sum"),
            (2e3, "v", "mean"),
            (37.0, None, "count"),
            (2.5, "cat", "count_cat"),
            (8e4, None, "count"),
        ]:
            req = {
                "id": 1,
                "x_range": [cx - span / 2, cx + span / 2],
                "y_range": [cy - span / 3, cy + span / 3],
                "width": 301,
                "height": 199,
                "reduction": reduction,
                "column": column,
            }
            calls.clear()
            got, expected = svc.aggregate(req), full.aggregate(req)
            assert_matches(got, expected, exact=reduction in ("count", "count_cat"))
            # The widest view holds more than index_share of the rows and goes to the backend.
            assert bool(calls) == (span == 8e4)
    finally:
        server._BACKENDS.pop("spy")
    with pytest.raises(ValueError, match="index_share"):
        AggregationService(x, y, index_share=1.5)


@pytest.mark.parametrize("origin", [None, "min"])
@pytest.mark.parametrize(("reduction", "column"), [("count", None), ("mean", "v"), ("count_cat", "cat")])
def test_preview_is_the_pyramid_aggregate_on_its_own_grid(df, origin, reduction, column):
    svc = AggregationService(df["x"], df["y"], {"v": df["v"], "cat": df["cat"]}, origin=origin)
    req = request(reduction, column, id=11)
    # Nothing is built while answering: the first preview starts a background build.
    assert svc.preview(req) is None
    p = svc.pyramid(reduction, column)
    assert p is not None and p.nbytes <= svc.pyramid_budget
    agg, header = decode_aggregate(svc.preview(req, min_rows=0))
    assert header["id"] == 11
    (x0, x1), (y0, y1) = header["x_range"], header["y_range"]
    assert x0 <= X_RANGE[0] and x1 >= X_RANGE[1] and y0 <= Y_RANGE[0] and y1 >= Y_RANGE[1]
    h, w = agg.shape[:2]
    # Cells no smaller than a pixel, at most twice its size.
    pixel = max((X_RANGE[1] - X_RANGE[0]) / WIDTH, (Y_RANGE[1] - Y_RANGE[0]) / HEIGHT)
    assert pixel <= (x1 - x0) / w < 2 * pixel
    # The cells hold every point of the view, binned on their own grid.
    exact = AggregationService(df["x"], df["y"], {"v": df["v"], "cat": df["cat"]}, origin=origin).aggregate(
        {**req, "x_range": [x0, x1], "y_range": [y0, y1], "width": w, "height": h}
    )
    if reduction == "mean":
        both = np.isfinite(agg) & np.isfinite(exact)
        assert both.mean() > 0.9
        np.testing.assert_allclose(agg[both], exact[both], rtol=1e-3, atol=1e-3)
    else:
        assert agg.sum() == exact.sum()
        assert np.abs(agg.astype(np.int64) - exact).sum() <= 0.01 * exact.sum()


def test_preview_skips_cheap_views_and_disabled_pyramids(df):
    svc = AggregationService(df["x"], df["y"])
    svc.pyramid("count")
    svc.index  # noqa: B018 -- built, so the preview counts the view's rows
    assert svc.preview(request("count")) is None
    assert svc.preview(request("count"), min_rows=10) is not None
    off = AggregationService(df["x"], df["y"], pyramid_budget=0)
    assert off.pyramid("count") is None and off.preview(request("count"), min_rows=0) is None


def test_preview_does_not_wait_for_a_running_build(df, monkeypatch):
    started, release = threading.Event(), threading.Event()

    pyramid = server.Pyramid

    class Slow:
        nbytes_for = staticmethod(pyramid.nbytes_for)

        def __new__(cls, *args, **kwargs):
            started.set()
            release.wait(5)
            return pyramid(*args, **kwargs)

    svc = AggregationService(df["x"], df["y"])
    monkeypatch.setattr(server, "Pyramid", Slow)
    svc._build_in_background("count", None)
    assert started.wait(5)
    t = time.perf_counter()
    assert svc.preview(request("count"), min_rows=0) is None
    assert svc.preview(request("count"), min_rows=0) is None
    assert time.perf_counter() - t < 0.5
    release.set()
    assert svc.pyramid("count") is not None
    assert svc.preview(request("count"), min_rows=0) is not None


def test_a_build_waits_for_a_running_build_rather_than_keep_a_coarse_pyramid(df, monkeypatch):
    budget = 3 << 20
    started, release = threading.Event(), threading.Event()
    pyramid = server.Pyramid

    class Slow:
        nbytes_for = staticmethod(pyramid.nbytes_for)

        def __new__(cls, *args, **kwargs):
            if args[2] == "sum":
                started.set()
                release.wait(5)
            return pyramid(*args, **kwargs)

    svc = AggregationService(df["x"], df["y"], {"v": df["v"]}, pyramid_budget=budget)
    monkeypatch.setattr(server, "Pyramid", Slow)
    svc._build_in_background("sum", "v")
    assert started.wait(5)
    # count and sum each fit the budget, together they don't: count's build must not take
    # what sum leaves over and keep that pyramid for good.
    count = []
    t = threading.Thread(target=lambda: count.append(svc.pyramid("count")))
    t.start()
    t.join(0.5)
    release.set()
    t.join(10)
    assert count[0].nbytes == pyramid.nbytes_for("count", budget)
    assert svc.pyramid("count", build=False) is count[0]


def test_a_waiter_gets_the_pyramid_it_waited_for(df, monkeypatch):
    """A caller that waits for another's build of the same pyramid gets it, even when a
    build of another reduction evicts it before the caller wakes."""
    budget = 3 << 20
    sum_started, release, count_started = threading.Event(), threading.Event(), threading.Event()
    pyramid = server.Pyramid

    class Slow:
        nbytes_for = staticmethod(pyramid.nbytes_for)

        def __new__(cls, *args, **kwargs):
            if args[2] == "sum":
                sum_started.set()
                release.wait(5)
            else:
                count_started.set()
            return pyramid(*args, **kwargs)

    svc = AggregationService(df["x"], df["y"], {"v": df["v"]}, pyramid_budget=budget)
    monkeypatch.setattr(server, "Pyramid", Slow)
    build = svc._build_pyramid

    def build_then_wait(key):
        p = build(key)
        if key == ("sum", "v"):
            # count and sum don't fit together: count's build evicts sum before its waiters wake.
            assert count_started.wait(5)
        return p

    monkeypatch.setattr(svc, "_build_pyramid", build_then_wait)
    first, second, count = [], [], []
    threads = [threading.Thread(target=lambda: first.append(svc.pyramid("sum", "v")))]
    threads[0].start()
    assert sum_started.wait(5)
    threads.append(threading.Thread(target=lambda: count.append(svc.pyramid("count"))))
    threads.append(threading.Thread(target=lambda: second.append(svc.pyramid("sum", "v"))))
    for t in threads[1:]:
        t.start()
        t.join(0.3)
    release.set()
    for t in threads:
        t.join(10)
    assert first[0] is not None and second[0] is first[0]
    assert count[0].nbytes == pyramid.nbytes_for("count", budget)
    assert svc.pyramid("sum", "v", build=False) is None


def test_pyramids_share_the_budget(df):
    budget = 3 << 20
    svc = AggregationService(df["x"], df["y"], {"v": df["v"]}, pyramid_budget=budget)
    held = lambda: sum(p.nbytes for p in svc._pyramids.values() if p is not None)  # noqa: E731
    count = svc.pyramid("count")
    assert count.nbytes == server.Pyramid.nbytes_for("count", budget)
    # count and sum each fit, together they don't: the least recently used one goes.
    svc.pyramid("sum", "v")
    assert held() <= budget and svc.pyramid("count", build=False) is None
    svc.pyramid("count")
    assert held() <= budget and svc.pyramid("sum", "v", build=False) is None
    assert svc.pyramid("mean", "nope") is None
    assert svc.preview(request("mean", "nope"), min_rows=0) is None


def test_preview_works_after_column_added_later(df):
    svc = AggregationService(df["x"], df["y"])
    req = request("sum", "v")
    assert svc.pyramid("sum", "v") is None
    assert svc.preview(req, min_rows=0) is None
    svc.add_columns({"v": df["v"]})
    assert svc.pyramid("sum", "v") is not None
    assert svc.preview(req, min_rows=0) is not None


def test_budget_failure_stays_cached(df, monkeypatch):
    tiny = AggregationService(df["x"], df["y"], {"v": df["v"]}, pyramid_budget=4)
    calls = 0
    orig_tiny = tiny._new_pyramid

    def counting_new_pyramid(*args):
        nonlocal calls
        calls += 1
        return orig_tiny(*args)

    monkeypatch.setattr(tiny, "_new_pyramid", counting_new_pyramid)
    assert tiny.pyramid("sum", "v") is None
    assert tiny.pyramid("sum", "v") is None
    assert calls == 1
    assert tiny._pyramids[("sum", "v")] is None


@pytest.mark.parametrize(
    "codes",
    [
        np.array([2**32, 1], dtype=np.int64),
        np.array([-(2**32) + 1, 1], dtype=np.int64),
        np.array([2**31, 1], dtype=np.uint32),
        np.array([2**32, 1], dtype=np.uint64),
        np.array([2**32, 1.0], dtype=np.float64),
        np.array([1.5, 1.0], dtype=np.float64),
        np.array([np.nan, 1.0], dtype=np.float64),
        np.array([2**31, 1.0], dtype=np.float32),
    ],
)
def test_aggregate_normalizes_wide_category_codes_without_wrapping(codes):
    x = np.array([0.5, 0.5], dtype=np.float64)
    y = np.array([0.5, 0.5], dtype=np.float64)
    got = server.aggregate(
        x,
        y,
        x_range=(0.0, 1.0),
        y_range=(0.0, 1.0),
        width=1,
        height=1,
        reduction="count_cat",
        codes=codes,
        ncat=2,
    )
    assert got.tolist() == [[[0, 1]]]


def test_pyramids_do_not_populate_binned_values_cache():
    x = np.linspace(0.0, 1.0, 10_000, dtype=np.float64)
    cols = {f"v{i}": np.linspace(float(i), float(i + 1), len(x), dtype=np.float64) for i in range(5)}
    svc = AggregationService(x, x, cols, origin="min", pyramid_budget=16_384)
    for name in cols:
        p = svc.pyramid("mean", name)
        assert p is not None and p.nbytes <= 16_384
    assert svc.pyramid("unknown", "v0") is None
    assert svc._binned_values == {}
    # Exact aggregate populates the cache only for the requested column.
    svc.aggregate(
        {
            "id": 1,
            "x_range": [0.0, 1.0],
            "y_range": [0.0, 1.0],
            "width": 4,
            "height": 4,
            "reduction": "mean",
            "column": "v0",
        }
    )
    assert list(svc._binned_values) == ["v0"]
    cached = svc._binned_values["v0"]
    assert cached.dtype == np.float32
    # Subsequent pyramid build reuses the cached conversion without adding others.
    assert svc.pyramid("sum", "v0") is not None
    assert svc._binned_values["v0"] is cached
    assert list(svc._binned_values) == ["v0"]


def test_service_add_columns_normalizes_wide_category_codes():
    class _WideCat:
        def __init__(self, codes, categories):
            self.codes = codes
            self.categories = categories

    x = np.array([0.5, 0.5], dtype=np.float64)
    y = np.array([0.5, 0.5], dtype=np.float64)
    svc = AggregationService(x, y, {"cat": _WideCat(np.array([2**32, 1], dtype=np.int64), ["a", "b"])})
    codes, ncat = svc.category_codes("cat")
    assert ncat == 2
    assert codes.dtype == np.int32
    assert codes.tolist() == [-1, 1]
