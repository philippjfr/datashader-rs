import json

import numpy as np
import pandas as pd
import pytest
from datashader_rs import (
    AggregationService,
    ParquetPoints,
    Pyramid,
    Selection,
    SpatialIndex,
    decode_aggregate,
    read_ipc,
    read_parquet,
    write_parquet,
)
from datashader_rs._native import PyramidBuilder, _parquet_layout
from datashader_rs.parquet import ParquetAggregationService, ParquetColumn

N = 200_000
GROUP = 2048


def census_like(n, seed=7):
    """Clustered points (towns of different sizes) with a few NaN coordinates, a value column
    and five categories with missing codes."""
    rng = np.random.default_rng(seed)
    centres = rng.uniform(-1e6, 1e6, (40, 2))
    sizes = rng.dirichlet(np.ones(40) * 0.5)
    town = rng.choice(40, n, p=sizes)
    spread = rng.uniform(1e3, 8e4, 40)[town]
    x = (centres[town, 0] + rng.normal(0, 1, n) * spread).astype(np.float32)
    y = (centres[town, 1] + rng.normal(0, 1, n) * spread).astype(np.float32)
    x[rng.choice(n, 50, replace=False)] = np.nan
    v = rng.normal(size=n)
    v[rng.choice(n, n // 30, replace=False)] = np.nan
    codes = (town + rng.integers(0, 2, n)) % 6 - 1
    cat = pd.Categorical.from_codes(codes, ["w", "b", "a", "h", "o"])
    return x, y, v, cat


@pytest.fixture(scope="module")
def data():
    return census_like(N)


@pytest.fixture(scope="module")
def path(data, tmp_path_factory):
    x, y, v, cat = data
    p = tmp_path_factory.mktemp("parquet") / "points.parquet"
    write_parquet(p, x, y, {"v": v, "cat": cat, "k": np.arange(N, dtype=np.int16)}, row_group_rows=GROUP)
    return p


def zooms(data, levels=8):
    """Views from the whole extent down to a few hundred metres, centred on a busy town."""
    x, y, _, _ = data
    cx, cy = float(np.nanmedian(x[:1000])), float(np.nanmedian(y[:1000]))
    half = 1.2e6
    for _ in range(levels):
        yield (cx - half, cx + half), (cy - half * 0.6, cy + half * 0.6)
        half /= 4


def test_round_trip(data, path):
    x, y, v, cat = data
    p = read_parquet(path)
    assert isinstance(p, ParquetPoints)
    assert len(p) == N and p.row_groups >= -(-N // GROUP)
    assert p.group_rows.max() <= GROUP
    assert p.names == ["x", "y", "v", "cat", "k", "row"]
    assert [p.dtype(n) for n in p.names] == [
        "float32",
        "float32",
        "float64",
        "dictionary",
        "int32",
        "uint32",
    ]
    assert p.categories("cat") == ["w", "b", "a", "h", "o"]
    assert p.metadata["order"] == "hilbert"
    row = p.read("row")
    assert sorted(row) == list(range(N))
    order = np.argsort(row)
    np.testing.assert_array_equal(p.read("x")[order], x)
    np.testing.assert_array_equal(p.read("v")[order], v)
    np.testing.assert_array_equal(p.read("cat")[order], cat.codes)
    np.testing.assert_array_equal(p.read("k")[order], np.arange(N, dtype=np.int16))
    # The non-finite points go last, in a row group of their own.
    assert np.isnan(p.read("x", [p.row_groups - 1])).all() and p.group_rows[-1] == 50
    assert np.isfinite(p.bounds[:-1]).all() and np.isnan(p.bounds[-1, :2]).all()


def test_row_groups_are_views_on_the_map(path):
    p = read_parquet(path)
    layout = _parquet_layout(p._buf)
    for f in layout["fields"]:
        if f["type"] != "dictionary":
            assert (f["values"] % 64 == 0).all()
    one = p.read("x", [3])
    assert not one.flags.writeable and not one.flags.owndata
    assert np.shares_memory(one, p._buf)


def test_bounds_hold_their_points(path):
    p = read_parquet(path)
    x, y = p.read("x"), p.read("y")
    for g in range(p.row_groups - 1):
        s, n = p.group_start[g], p.group_rows[g]
        xs, ys = x[s : s + n], y[s : s + n]
        assert (p.bounds[g] == [xs.min(), xs.max(), ys.min(), ys.max()]).all()


def test_hilbert_groups_are_compact(path):
    # Each row group's box is a small share of the extent: a view meets few of them.
    p = read_parquet(path)
    x0, x1, y0, y1 = p.extent
    b = p.bounds[np.isfinite(p.bounds).all(axis=1)]
    share = (b[:, 1] - b[:, 0]) * (b[:, 3] - b[:, 2]) / ((x1 - x0) * (y1 - y0))
    assert np.median(share) < 0.01


@pytest.mark.parametrize("origin", [None, "min"])
@pytest.mark.parametrize("memory_budget", [1 << 30, 1 << 20])
@pytest.mark.parametrize(
    "reduction, column",
    [
        ("count", None),
        ("count", "v"),
        ("count_cat", "cat"),
        ("sum", "v"),
        ("mean", "v"),
        ("min", "v"),
        ("max", "v"),
        ("entropy", "cat"),
    ],
)
def test_aggregates_equal_the_in_memory_service(data, path, origin, memory_budget, reduction, column):
    x, y, v, cat = data
    mem = AggregationService(x, y, {"v": v, "cat": cat}, origin=origin)
    pq = AggregationService.from_parquet(path, origin=origin, memory_budget=memory_budget)
    assert isinstance(pq, ParquetAggregationService)
    assert pq.origin == mem.origin
    for x_range, y_range in zooms(data):
        req = {"x_range": x_range, "y_range": y_range, "width": 120, "height": 80}
        req |= {"reduction": reduction, "column": column}
        a, b = mem.aggregate(req), pq.aggregate(req)
        if reduction in ("count", "count_cat", "min", "max"):
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("memory_budget", [1 << 30, 1 << 20])
@pytest.mark.parametrize("kind", ["predominance", "entropy", "color_sum"])
def test_summaries_encode_like_the_in_memory_service(data, path, memory_budget, kind):
    x, y, v, cat = data
    mem = AggregationService(x, y, {"cat": cat}, origin="min")
    pq = AggregationService.from_parquet(path, origin="min", memory_budget=memory_budget)
    key = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [9, 9, 9], [200, 100, 0]]
    for i, (x_range, y_range) in enumerate(zooms(data, 5)):
        req = {"id": i, "x_range": x_range, "y_range": y_range, "width": 90, "height": 60}
        req |= {"reduction": "count_cat", "column": "cat", "summary": kind, "color_key": key}
        assert mem.handle(req) == pq.handle(req)


def test_wide_views_go_in_batches_and_narrow_ones_prune(data, path):
    p = read_parquet(path)
    pq = AggregationService.from_parquet(p, origin="min", memory_budget=1 << 20)
    x0, x1, y0, y1 = p.extent
    views = [((x0, x1), (y0, y1)), *zooms(data)]
    read = []
    for x_range, y_range in views:
        before = p.groups_read
        pq.aggregate({"x_range": x_range, "y_range": y_range, "width": 100, "height": 60})
        read.append(p.groups_read - before)
    # x and y of every group with a finite point at full extent (in batches of about 1 MB), a
    # handful at the deepest zoom.
    assert read[0] == 2 * (p.row_groups - 1)
    assert read == sorted(read, reverse=True)
    assert read[-1] <= 8


def test_mask_is_over_file_rows(data, path):
    x, y, v, cat = data
    p = read_parquet(path)
    keep = p.read("row") % 3 == 0
    mem = AggregationService(x, y)
    pq = AggregationService.from_parquet(p, memory_budget=1 << 20)
    req = {"x_range": (-1.2e6, 1.2e6), "y_range": (-1.2e6, 1.2e6), "width": 64, "height": 64}
    np.testing.assert_array_equal(mem.aggregate(req, mask=np.arange(N) % 3 == 0), pq.aggregate(req, mask=keep))
    with pytest.raises(ValueError, match="mask"):
        pq.aggregate(req, mask=keep[:-1])


@pytest.mark.parametrize("origin", [None, "min"])
@pytest.mark.parametrize("reduction, column", [("count", None), ("count_cat", "cat"), ("max", "v")])
def test_pyramid_and_preview_equal_the_in_memory_ones(data, path, origin, reduction, column):
    x, y, v, cat = data
    mem = AggregationService(x, y, {"v": v, "cat": cat}, origin=origin, pyramid_budget=4 << 20)
    pq = AggregationService.from_parquet(path, origin=origin, pyramid_budget=4 << 20, memory_budget=1 << 20)
    a, b = mem.pyramid(reduction, column), pq.pyramid(reduction, column)
    assert (a.square, a.bits, a.nbytes) == (b.square, b.bits, b.nbytes)
    for x_range, y_range in zooms(data, 4):
        req = {"x_range": x_range, "y_range": y_range, "width": 100, "height": 60}
        req |= {"reduction": reduction, "column": column}
        assert mem.preview(req, min_rows=0) == pq.preview(req, min_rows=0)


@pytest.mark.parametrize("origin", [None, "min"])
def test_points_with_one_coordinate_not_finite(tmp_path, origin):
    """Rows with an infinite or NaN coordinate neither widen the extent nor stop the pyramid."""
    x, y, v, cat = census_like(20_000, seed=3)
    x[[5, 9]], y[[6, 7]], x[8] = np.inf, np.nan, -np.inf
    x[6], y[5] = -5e6, 5e6
    write_parquet(tmp_path / "p.parquet", x, y, {"cat": cat}, row_group_rows=512)
    p = read_parquet(tmp_path / "p.parquet")
    assert np.isfinite(p.bounds[: p.group_of([p.metadata["finite_rows"]])[0]]).all()
    mem = AggregationService(x, y, {"cat": cat}, origin=origin, pyramid_budget=1 << 20)
    pq = AggregationService.from_parquet(p, origin=origin, pyramid_budget=1 << 20)
    assert mem.origin == pq.origin
    for reduction, column in [("count", None), ("count_cat", "cat")]:
        a, b = mem.pyramid(reduction, column), pq.pyramid(reduction, column)
        assert b is not None and (a.square, a.bits) == (b.square, b.bits)
        req = {"x_range": (-1.2e6, 1.2e6), "y_range": (-1e6, 1e6), "width": 80, "height": 60}
        req |= {"reduction": reduction, "column": column}
        assert mem.preview(req, min_rows=0) == pq.preview(req, min_rows=0)
        np.testing.assert_array_equal(mem.aggregate(req), pq.aggregate(req))


def test_row_groups_without_statistics(data, path, monkeypatch):
    """Row groups whose coordinates have no statistics get their bounds from their points
    rather than being skipped by every view."""
    with_stats = read_parquet(path)

    def no_stats(buf):
        layout = _parquet_layout(buf)
        for f in layout["fields"]:
            if f["name"] in ("x", "y"):
                f["min"][:] = np.nan
                f["max"][:] = np.nan
        return layout

    monkeypatch.setattr("datashader_rs.parquet._parquet_layout", no_stats)
    p = read_parquet(path)
    np.testing.assert_array_equal(p.bounds, with_stats.bounds)
    assert p.extent == with_stats.extent and p.bytes_read == 0
    x, y, v, cat = data
    mem = AggregationService(x, y, {"cat": cat})
    pq = AggregationService.from_parquet(p)
    for x_range, y_range in zooms(data, 3):
        req = {"x_range": x_range, "y_range": y_range, "width": 60, "height": 40}
        req |= {"reduction": "count_cat", "column": "cat"}
        np.testing.assert_array_equal(mem.aggregate(req), pq.aggregate(req))


def test_pyramid_builder_checks_its_input():
    b = PyramidBuilder("count_cat", (0.0, 0.0, 1.0), bits=3, ncat=2)
    with pytest.raises(ValueError):
        b.add(np.zeros(3), np.zeros(2), codes=np.zeros(3, np.int32))
    b.add(np.array([0.1, 0.9]), np.array([0.1, 0.9]), codes=np.array([0, 1], np.int32))
    p = b.finish()
    assert isinstance(p, Pyramid) and p.bits == 3
    with pytest.raises(ValueError, match="finished"):
        b.finish()
    with pytest.raises(ValueError):
        PyramidBuilder("count_cat", (0.0, 0.0, 1.0), bits=3)


def boxes(data):
    for x_range, y_range in zooms(data, 6):
        yield {"type": "box", "x_range": x_range, "y_range": y_range}


def test_selections_return_input_rows(data, path):
    x, y, v, cat = data
    mem = AggregationService(x, y)
    pq = AggregationService.from_parquet(path)
    for req in boxes(data):
        a, b = mem.select(req), pq.select(req)
        assert isinstance(b, Selection)
        np.testing.assert_array_equal(np.asarray(a.to_indices()), np.asarray(b.to_indices()))
    cx, cy = float(np.nanmedian(x[:1000])), float(np.nanmedian(y[:1000]))
    t = np.linspace(0, 2 * np.pi, 9)[:-1]
    star = np.column_stack([cx + 2e5 * np.cos(t) * (1 + (np.arange(8) % 2)), cy + 2e5 * np.sin(t)])
    for polygon in (star, [star, star + 6e5]):
        req = {"type": "polygon", "polygon": polygon}
        a, b = mem.select(req), pq.select(req)
        assert len(b.to_indices()) > 0
        np.testing.assert_array_equal(np.asarray(a.to_indices()), np.asarray(b.to_indices()))
    holed = [star.tolist(), ([cx, cy] + 0.4 * (star - [cx, cy])).tolist()]
    lon, lat = np.degrees(cx / 6378137), np.degrees(np.arctan(np.sinh(cy / 6378137)))
    for req in (
        {"type": "Polygon", "coordinates": holed},
        {"type": "Feature", "geometry": {"type": "MultiPolygon", "coordinates": [holed, [(star + 6e5).tolist()]]}},
        {"type": "Circle", "coordinates": [cx, cy], "radius": 2e5},
        {"type": "Circle", "coordinates": [lon, lat], "radius": 2e5, "units": "meters", "projection": "mercator"},
        {"type": "box", "coordinates": [[cx + 3e5, cy + 3e5], [cx - 3e5, cy - 3e5]]},
    ):
        a, b = mem.select(req), pq.select(req)
        assert len(b.to_indices()) > 0, req["type"]
        np.testing.assert_array_equal(np.asarray(a.to_indices()), np.asarray(b.to_indices()))


def test_selections_of_empty_or_invalid_shapes(path):
    p = read_parquet(path)
    pq = AggregationService.from_parquet(p)
    before = p.groups_read
    for req in ({"type": "MultiPolygon", "coordinates": []}, {"type": "polygon", "polygon": []}):
        assert pq.select(req).count() == 0
    assert p.groups_read == before
    x0, x1, y0, y1 = p.extent
    far = [x1 + 10 * (x1 - x0), y1 + 10 * (y1 - y0)]
    for center, radius in [(far, -5.0), (far, float("nan")), ([float("inf"), 0.0], 1.0)]:
        with pytest.raises(ValueError, match="radius"):
            pq.select({"type": "Circle", "coordinates": center, "radius": radius})


def test_index_answers_like_the_spatial_index(data, path):
    x, y, _, _ = data
    p = read_parquet(path)
    pq = AggregationService.from_parquet(p)
    xs, ys = p.read("x"), p.read("y")
    ref = SpatialIndex(xs, ys)
    for req in boxes(data):
        box = (req["x_range"], req["y_range"])
        exact = ref.count_box(*box)
        assert pq.index.count_box(*box) == exact
        assert pq.index.count_box(*box, limit=10) >= min(exact, 11)
        rows = pq.index.rows_box(*box)
        expected = np.flatnonzero(Selection.from_words(N, ref.select_box(*box)).to_bools())
        np.testing.assert_array_equal(rows, expected)
        np.testing.assert_array_equal(pq.index.select_box(*box), ref.select_box(*box))
        cover = pq.index.cover_box(*box)
        assert all(any(a <= r < b for a, b in cover) for r in rows[:: max(1, len(rows) // 50)])


def test_nearest_rows_are_input_rows(data, path):
    x, y, v, cat = data
    mem = AggregationService(x, y, {"v": v, "cat": cat})
    pq = AggregationService.from_parquet(path)
    rng = np.random.default_rng(1)
    for i in rng.choice(np.flatnonzero(np.isfinite(x)), 20, replace=False):
        req = {
            "x": float(x[i]) + 10.0,
            "y": float(y[i]) - 7.0,
            "k": 5,
            "columns": ["x", "v", "cat", "nope"],
        }
        # As JSON, where NaN equals NaN.
        assert json.dumps(pq.nearest_rows(req)) == json.dumps(mem.nearest_rows(req))
        req["max_dist"] = 50.0
        assert json.dumps(pq.nearest_rows(req)) == json.dumps(mem.nearest_rows(req))
    assert pq.nearest_rows({"x": 1e9, "y": 1e9, "max_dist": 1.0}) == {"rows": [], "data": {}}


def test_cell_counts_equal_the_in_memory_service(data, path):
    x, y, v, cat = data
    mem = AggregationService(x, y, {"cat": cat}, origin="min")
    pq = AggregationService.from_parquet(path, origin="min")
    for x_range, y_range in zooms(data, 6):
        for col, row in [(10, 10), (50, 30), (0, 0)]:
            req = {"x_range": x_range, "y_range": y_range, "width": 60, "height": 40}
            req |= {"col": col, "row": row, "column": "cat"}
            assert pq.cell_counts(req) == mem.cell_counts(req)


def test_columns_read_only_the_rows_asked_for(path):
    p = read_parquet(path)
    col = ParquetColumn(p, "cat", np.int8)
    assert len(col) == N and col.dtype == np.int8
    rows = np.array([5, 70_000, 70_001, N - 1])
    before = p.groups_read
    out = col[rows]
    assert out.dtype == np.int8 and p.groups_read - before == 3
    np.testing.assert_array_equal(out, p.read("cat")[rows])
    np.testing.assert_array_equal(p.original_rows(rows), p.read("row")[rows])
    np.testing.assert_array_equal(np.asarray(col), p.read("cat").astype(np.int8))
    with pytest.raises(IndexError):
        p.take("x", [N])


def test_sources_and_options(tmp_path):
    rng = np.random.default_rng(0)
    x, y = rng.random(1000), rng.random(1000)
    codes = rng.integers(0, 3, 1000)
    write_parquet(
        tmp_path / "a.parquet",
        x,
        y,
        {"c": (codes, ["p", "q", "r"]), "big": np.arange(1000, dtype=np.int64)},
        names=("lon", "lat"),
        row_ids=None,
        row_group_rows=100,
    )
    p = read_parquet(tmp_path / "a.parquet")
    assert p.names == ["lon", "lat", "c", "big"] and p.row_ids is None
    assert p.dtype("lon") == "float64" and p.dtype("big") == "int64"
    np.testing.assert_array_equal(p.original_rows([3, 4]), [3, 4])
    svc = AggregationService.from_parquet(p)
    out = svc.nearest_rows({"x": 0.5, "y": 0.5, "columns": ["x", "lon", "c"]})
    assert set(out["data"]) == {"x", "lon", "c"} and out["data"]["x"] == out["data"]["lon"]
    with pytest.raises(ValueError, match="unique"):
        write_parquet(tmp_path / "b.parquet", x, y, {"row": x})
    with pytest.raises(ValueError, match="rows"):
        write_parquet(tmp_path / "b.parquet", x, y, {"v": x[:5]})
    with pytest.raises(ValueError, match="from its file"):
        svc.add_columns({"v": x})
    with pytest.raises(ValueError, match="categorical"):
        svc.aggregate(
            {
                "x_range": (0, 1),
                "y_range": (0, 1),
                "width": 4,
                "height": 4,
                "reduction": "count_cat",
            }
        )


def test_memory_mapped_sources(tmp_path, data):
    # Columns larger than memory come in as maps; they are gathered a row group at a time.
    x, y, v, _ = data
    np.save(tmp_path / "v.npy", v)
    vm = np.load(tmp_path / "v.npy", mmap_mode="r")
    write_parquet(tmp_path / "m.parquet", x, y, {"v": vm}, row_group_rows=GROUP)
    p = read_parquet(tmp_path / "m.parquet")
    np.testing.assert_array_equal(p.read("v")[np.argsort(p.read("row"))], v)


def test_arrow_ipc_columns(tmp_path):
    pa = pytest.importorskip("pyarrow")
    t = pa.table(
        {
            "x": [0.0, 1.0, 2.0],
            "y": [0.0, 1.0, 2.0],
            "c": pa.array(["a", "b", "a"]).dictionary_encode(),
        }
    )
    with pa.ipc.new_file(tmp_path / "t.arrow", t.schema) as w:
        w.write_table(t)
    ipc = read_ipc(tmp_path / "t.arrow")
    write_parquet(tmp_path / "t.parquet", ipc["x"], ipc["y"], {"c": (ipc.codes("c"), ipc.categories("c"))})
    assert read_parquet(tmp_path / "t.parquet").categories("c") == ["a", "b"]


def test_empty_and_unreadable_files(tmp_path):
    write_parquet(tmp_path / "e.parquet", np.empty(0), np.empty(0))
    p = read_parquet(tmp_path / "e.parquet")
    assert len(p) == 0 and p.row_groups == 0 and p.extent is None
    svc = AggregationService.from_parquet(p)
    agg = svc.aggregate({"x_range": (0, 1), "y_range": (0, 1), "width": 4, "height": 3})
    assert agg.shape == (3, 4) and agg.sum() == 0
    assert svc.pyramid("count") is None
    (tmp_path / "bad.parquet").write_bytes(b"PAR1 not really PAR1")
    with pytest.raises(ValueError):
        read_parquet(tmp_path / "bad.parquet")
    (tmp_path / "zero.parquet").write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        read_parquet(tmp_path / "zero.parquet")


def test_pyarrow_reads_the_files(path):
    pq = pytest.importorskip("pyarrow.parquet")
    t = pq.read_table(path)
    assert t.num_rows == N
    f = pq.ParquetFile(path)
    stats = f.metadata.row_group(0).column(0).statistics
    assert stats.has_min_max


def test_files_written_by_other_tools(tmp_path):
    """The reader accepts uncompressed v1 data pages without nulls and rejects compressed files."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rng = np.random.default_rng(0)
    n = 5000
    t = pa.table(
        {
            "lon": rng.random(n).astype(np.float32),
            "lat": rng.random(n).astype(np.float32),
            "c": pa.array(rng.choice(["a", "b"], n)).dictionary_encode(),
        }
    )
    pq.write_table(
        t,
        tmp_path / "plain.parquet",
        compression="none",
        use_dictionary=["c"],
        row_group_size=1000,
        data_page_version="1.0",
    )
    p = read_parquet(tmp_path / "plain.parquet", x="lon", y="lat")
    np.testing.assert_array_equal(p.read("lon"), t["lon"].to_numpy())
    np.testing.assert_array_equal(np.asarray(p.categories("c"))[p.read("c")], t["c"].to_pylist())
    svc = AggregationService.from_parquet(p)
    agg = svc.aggregate({"x_range": (0, 1), "y_range": (0, 1), "width": 8, "height": 8})
    assert agg.sum() == n
    pq.write_table(t, tmp_path / "snappy.parquet", data_page_version="1.0")
    with pytest.raises(ValueError, match="compressed"):
        read_parquet(tmp_path / "snappy.parquet", x="lon", y="lat")
    with pytest.raises(ValueError, match="x="):
        read_parquet(tmp_path / "plain.parquet")
    required = pa.schema([pa.field(c, t[c].type, nullable=False) for c in ("lon", "lat")])
    pq.write_table(
        t.select(["lon", "lat"]).cast(required),
        tmp_path / "nostats.parquet",
        compression="none",
        use_dictionary=False,
        write_statistics=False,
        row_group_size=1000,
        data_page_version="1.0",
    )
    p = read_parquet(tmp_path / "nostats.parquet", x="lon", y="lat")
    agg = AggregationService.from_parquet(p).aggregate({"x_range": (0, 1), "y_range": (0, 1), "width": 8, "height": 8})
    assert agg.sum() == n


def test_parquet_service_zstd_codec(path):
    svc = ParquetAggregationService(path, codec="zstd")
    x0, x1, y0, y1 = svc.points.extent
    req = {"id": 5, "x_range": (x0, x1), "y_range": (y0, y1), "width": 32, "height": 24, "reduction": "count"}
    agg, header = decode_aggregate(svc.handle({**req, "codecs": ["zstd", "deflate"]}))
    assert header["codec"] == "zstd" and header["id"] == 5
    assert agg.sum() > 0
    for other in ({**req, "codecs": ["deflate"]}, req):
        agg2, header2 = decode_aggregate(svc.handle(other))
        assert header2["codec"] == "deflate"
        np.testing.assert_array_equal(agg, agg2)


def test_parquet_codes_checks_chunk_columns():
    from datashader_rs._native import _parquet_codes

    data = np.zeros(16, np.uint8)
    out = np.zeros(0, np.int32)
    with pytest.raises(ValueError, match="chunks do not match"):
        _parquet_codes(data, np.zeros((1, 3), np.int64), out)
    with pytest.raises(ValueError, match="chunks do not match"):
        _parquet_codes(data, np.zeros((1, 5), np.int64), out)
    with pytest.raises(ValueError, match="chunks do not match"):
        _parquet_codes(data, np.array([[0, 0, -1, -1]], np.int64), out)


def test_nearest_k_zero_returns_empty(data, path):
    x, y, v, cat = data
    pq = ParquetAggregationService(path)
    mem = AggregationService(x, y, {"v": v, "cat": cat})
    x0, x1, y0, y1 = pq.points.extent
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

    assert len(pq._index.nearest(cx, cy, k=0)) == 0
    assert len(mem.index.nearest(cx, cy, k=0)) == 0
    for req in (
        {"x": cx, "y": cy, "k": 0},
        {"x": cx, "y": cy, "k": 0, "columns": ["x", "v"]},
    ):
        assert pq.nearest_rows(req) == mem.nearest_rows(req)
        assert pq.nearest_rows(req)["rows"] == []

    for svc, idx in ((pq, pq._index), (mem, mem.index)):
        with pytest.raises(OverflowError):
            idx.nearest(cx, cy, k=-1)
        with pytest.raises(OverflowError):
            svc.nearest_rows({"x": cx, "y": cy, "k": -1, "columns": ["x", "v"]})


def test_min_origin_skips_infinite_coordinates(tmp_path):
    """An -inf coordinate hides its row group's finite minimum from the statistics, so that
    group is read; the origin and the bins match the in-memory service and datashader.js."""
    n = 2000
    x = np.append(1e7 + np.arange(n) / n, [-np.inf, 1e7 - 3])
    y = np.append(np.full(n, 0.5), [0.5, np.nan])
    write_parquet(tmp_path / "p.parquet", x, y, row_group_rows=512)
    p = read_parquet(tmp_path / "p.parquet")
    pq = AggregationService.from_parquet(p, origin="min")
    mem = AggregationService(x, y, origin="min")
    assert pq.origin == mem.origin == (1e7 - 3, 0.5)
    assert p.groups_read == 1
    req = {"x_range": (1e7, 1e7 + 1), "y_range": (0, 1), "width": 7, "height": 1}
    np.testing.assert_array_equal(pq.aggregate(req), mem.aggregate(req))
    np.testing.assert_array_equal(pq.aggregate(req), [[286, 286, 286, 285, 286, 286, 285]])


class _ReaderWithoutFiniteMin:
    """A stand-in reader with the interface `ParquetPoints` documented before `finite_min`."""

    def __init__(self, points):
        self._points = points

    def __len__(self):
        return len(self._points)

    def __getattr__(self, name):
        if name == "finite_min":
            raise AttributeError(name)
        return getattr(self._points, name)


@pytest.mark.parametrize("hidden", [False, True], ids=["finite", "inf-hides-min"])
def test_min_origin_of_a_reader_without_finite_min(tmp_path, hidden):
    """A reader without `finite_min` gets the finite minimum by reading its row groups."""
    n = 2000
    x, y = 1e7 + np.arange(n) / n, np.full(n, 0.5)
    if hidden:
        x, y = np.append(x, [-np.inf, 1e7 - 3]), np.append(y, [0.5, np.nan])
    write_parquet(tmp_path / "p.parquet", x, y, row_group_rows=512)
    reader = _ReaderWithoutFiniteMin(read_parquet(tmp_path / "p.parquet"))
    pq = AggregationService.from_parquet(reader, origin="min")
    mem = AggregationService(x, y, origin="min")
    assert pq.origin == mem.origin == ((1e7 - 3, 0.5) if hidden else (1e7, 0.5))
    req = {"x_range": (1e7, 1e7 + 1), "y_range": (0, 1), "width": 7, "height": 1}
    np.testing.assert_array_equal(pq.aggregate(req), mem.aggregate(req))
    np.testing.assert_array_equal(pq.aggregate(req), [[286, 286, 286, 285, 286, 286, 285]])


def test_finite_min_skips_groups_of_positive_infinity(tmp_path):
    """A row group whose minimum is +inf has no finite value, so it is not read."""
    x = np.append(np.arange(4.0), np.full(4, np.inf))
    write_parquet(tmp_path / "p.parquet", x, np.zeros(8), row_group_rows=4)
    p = read_parquet(tmp_path / "p.parquet")
    assert p.row_groups == 2
    before = p.groups_read
    assert p.finite_min("x") == 0.0
    assert p.groups_read == before
