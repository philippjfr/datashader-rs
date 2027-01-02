"""GeoArrow and GeoParquet input: the shared fixtures, files written by GeoPandas and pyarrow
at test time, CRS handling, row-group pruning and parity with the x/y column path."""

import json
from pathlib import Path

import numpy as np
import pytest
from datashader_rs import (
    AggregationService,
    Geometry,
    GeoParquetFile,
    from_arrow,
    lines_aggregate,
    points_aggregate,
    polygons_aggregate,
    read_geoparquet,
    read_ipc,
    read_parquet,
    write_geoparquet,
    write_parquet,
)
from datashader_rs._native import _crs_coordinates, _geo_metadata
from datashader_rs.geoparquet import GeoParquetGlyphService, GeoParquetPoints, is_geoparquet
from datashader_rs.parquet import ParquetAggregationService

FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "geoarrow"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())
WKB = json.loads((FIXTURES / "wkb.json").read_text())["cases"]
CRS = json.loads((FIXTURES / "crs.json").read_text())["cases"]


def _floats(values):
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def _check(geom: Geometry, want):
    assert geom.type == want["type"]
    x, y = geom.xy()
    np.testing.assert_array_equal(np.asarray(x, float), _floats(want["x"]))
    np.testing.assert_array_equal(np.asarray(y, float), _floats(want["y"]))
    assert len(geom.offsets) == len(want["offsets"])
    for got, expected in zip(geom.offsets, want["offsets"], strict=True):
        np.testing.assert_array_equal(np.asarray(got, np.int64), expected)
    if want["valid"] is None:
        assert geom.valid is None or np.all(geom.valid)
    else:
        np.testing.assert_array_equal(np.asarray(geom.valid, bool), want["valid"])


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(EXPECTED["files"]))
def test_ipc_fixture(name):
    want = EXPECTED["files"][name]
    table = read_ipc((FIXTURES / name).read_bytes())
    if "error" in want:
        with pytest.raises(ValueError, match=want["error"]):
            table.geometry(want["column"])
        return
    assert want["column"] in table.geometry_columns
    geom = table.geometry(want["column"])
    assert geom.coordinates == want["coordinates"]
    _check(geom, want)


@pytest.mark.parametrize("name", sorted(EXPECTED["files"]))
def test_ipc_fixture_through_pyarrow(name):
    pa = pytest.importorskip("pyarrow")
    want = EXPECTED["files"][name]
    with pa.ipc.open_stream((FIXTURES / name).read_bytes()) as reader:
        table = reader.read_all()
    if "error" in want:
        with pytest.raises(ValueError, match=want["error"]):
            from_arrow(table, want["column"])
        return
    geom = from_arrow(table, want["column"])
    assert geom.coordinates == want["coordinates"]
    _check(geom, want)


def test_native_single_chunk_is_a_view():
    data = (FIXTURES / "point_struct.arrows").read_bytes()
    table = read_ipc(data)
    geom = table.geometry("geometry")
    assert not geom.x.flags.owndata and not geom.x.flags.writeable


@pytest.mark.parametrize("case", WKB, ids=[c["name"] for c in WKB])
@pytest.mark.parametrize("parallel", [False, True])
def test_wkb_cases(case, parallel):
    pa = pytest.importorskip("pyarrow")
    blobs = [None if h is None else bytes.fromhex(h) for h in case["wkb"]]
    field = pa.field("geometry", pa.binary(), metadata={b"ARROW:extension:name": b"geoarrow.wkb"})
    table = pa.table([pa.array(blobs, pa.binary())], schema=pa.schema([field]))
    want = case["expected"]
    if "error" in want:
        with pytest.raises(ValueError, match=want["error"]):
            from_arrow(table, "geometry", parallel=parallel)
        return
    _check(from_arrow(table, "geometry", parallel=parallel), want)


@pytest.mark.parametrize("case", CRS, ids=range(len(CRS)))
def test_crs_cases(case):
    want = case["expected"]
    if case["source"] == "geoparquet":
        column = {"encoding": "WKB", "geometry_types": ["Point"]}
        if "crs" in case:
            column["crs"] = case["crs"]
        meta = {"version": "1.1.0", "primary_column": "geometry", "columns": {"geometry": column}}
        got = _geo_metadata(json.dumps(meta))["columns"]["geometry"]
        if isinstance(want, dict):
            assert want["error"] in got["crs_error"]
        else:
            assert got["crs_error"] is None and got["coordinates"] == want
        return
    crs = case.get("crs")
    crs = None if crs is None else json.dumps(crs)
    if isinstance(want, dict):
        with pytest.raises(ValueError, match=want["error"]):
            _crs_coordinates(crs, case.get("crs_type"))
    else:
        assert _crs_coordinates(crs, case.get("crs_type")) == want


# ---------------------------------------------------------------------------
# GeoParquet written by GeoPandas and pyarrow
# ---------------------------------------------------------------------------


def _shapes(kind, n=400, seed=3):
    """Rows of ``kind`` around Europe in degrees, with a null and an empty row."""
    shapely = pytest.importorskip("shapely", minversion="2")
    rng = np.random.default_rng(seed)
    cx, cy = rng.uniform(-10, 30, n), rng.uniform(35, 60, n)
    if kind == "point":
        geoms = shapely.points(cx, cy)
    elif kind == "multipoint":
        geoms = [shapely.MultiPoint([(x, y), (x + 0.2, y + 0.1)]) for x, y in zip(cx, cy, strict=True)]
    elif kind == "linestring":
        geoms = [
            shapely.LineString([(x, y), (x + 0.4, y + 0.3), (x + 0.6, y - 0.2)]) for x, y in zip(cx, cy, strict=True)
        ]
    elif kind == "multilinestring":
        geoms = [
            shapely.MultiLineString([[(x, y), (x + 0.4, y + 0.3)], [(x, y - 0.5), (x + 0.5, y - 0.5)]])
            for x, y in zip(cx, cy, strict=True)
        ]
    elif kind == "polygon":
        geoms = shapely.buffer(shapely.points(cx, cy), rng.uniform(0.1, 0.4, n), quad_segs=2)
    else:
        geoms = [
            shapely.MultiPolygon([shapely.box(x, y, x + 0.3, y + 0.2), shapely.box(x + 0.5, y, x + 0.7, y + 0.3)])
            for x, y in zip(cx, cy, strict=True)
        ]
    geoms = list(geoms)
    empty = {
        "point": shapely.Point(),
        "multipoint": shapely.MultiPoint(),
        "linestring": shapely.LineString(),
        "multilinestring": shapely.MultiLineString(),
        "polygon": shapely.Polygon(),
        "multipolygon": shapely.MultiPolygon(),
    }[kind]
    geoms[5] = None
    geoms[7] = empty
    return geoms, rng.normal(size=n), np.array(["a", "b", "c"])[rng.integers(0, 3, n)]


def _frame(kind, crs="EPSG:4326", **kw):
    gpd = pytest.importorskip("geopandas")
    pd = pytest.importorskip("pandas")
    geoms, v, c = _shapes(kind, **kw)
    return gpd.GeoDataFrame({"v": v, "c": pd.Categorical(c)}, geometry=geoms, crs=crs)


VIEW = {"x_range": (-5e5, 2.5e6), "y_range": (4.5e6, 8e6), "width": 90, "height": 70}

WRITERS = {
    "wkb": {"geometry_encoding": "WKB"},
    "wkb-covering": {"geometry_encoding": "WKB", "write_covering_bbox": True},
    "geoarrow": {"geometry_encoding": "geoarrow"},
    "geoarrow-plain": {"geometry_encoding": "geoarrow", "compression": None, "use_dictionary": False},
}

KINDS = ["point", "multipoint", "linestring", "multilinestring", "polygon", "multipolygon"]


def _reference(gdf, reduction="count", values=None):
    """The aggregate of the in-memory GeoSeries through `from_arrow` (GeoPandas' GeoArrow)."""
    geom = from_arrow(gdf.geometry)
    return geom.aggregate(reduction=reduction, values=values, **VIEW)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("writer", sorted(WRITERS))
def test_geopandas_files(tmp_path, kind, writer):
    gdf = _frame(kind)
    path = tmp_path / f"{kind}.parquet"
    gdf.to_parquet(path, row_group_size=100, **WRITERS[writer])
    assert is_geoparquet(path)
    f = read_geoparquet(path)
    assert f.type == kind and f.coordinates == "lnglat" and f.row_groups == 4
    assert f.engine == ("native" if writer == "geoarrow-plain" else "pyarrow")
    geom = f.geometry()
    assert len(geom) == len(gdf)
    assert not geom.valid[5]
    np.testing.assert_array_equal(geom.aggregate(**VIEW), _reference(gdf))
    np.testing.assert_allclose(f.read("v"), gdf.v.to_numpy())
    codes = f.read("c")
    assert [f.categories("c")[i] for i in codes] == list(gdf.c.astype(str))


def test_mixed_single_and_multi_wkb_promotes(tmp_path):
    gpd = pytest.importorskip("geopandas")
    shapely = pytest.importorskip("shapely", minversion="2")
    geoms = [shapely.box(0, 0, 1, 1), shapely.MultiPolygon([shapely.box(2, 2, 3, 3), shapely.box(4, 4, 5, 5)])]
    gdf = gpd.GeoDataFrame({"v": [1.0, 2.0]}, geometry=geoms, crs="EPSG:3857")
    path = tmp_path / "mixed.parquet"
    gdf.to_parquet(path)
    f = read_geoparquet(path)
    assert f.type == "multipolygon" and f.coordinates == "mercator"
    geom = f.geometry()
    np.testing.assert_array_equal(geom.offsets[-1], [0, 1, 3])
    want = polygons_aggregate(gdf.geometry, (0, 5), (0, 5), 5, 5)
    np.testing.assert_array_equal(geom.aggregate((0, 5), (0, 5), 5, 5), want)


def test_mixed_geometry_kinds_raise(tmp_path):
    gpd = pytest.importorskip("geopandas")
    shapely = pytest.importorskip("shapely", minversion="2")
    gdf = gpd.GeoDataFrame(geometry=[shapely.Point(0, 0), shapely.box(0, 0, 1, 1)], crs="EPSG:3857")
    path = tmp_path / "mixed.parquet"
    gdf.to_parquet(path)
    with pytest.raises(ValueError, match="mixed geometry types"):
        read_geoparquet(path).geometry()


@pytest.mark.parametrize(
    ("crs", "coordinates"),
    [("EPSG:4326", "lnglat"), ("OGC:CRS84", "lnglat"), ("EPSG:3857", "mercator"), (None, "cartesian")],
)
def test_geoparquet_crs(tmp_path, crs, coordinates):
    gdf = _frame("point", crs=crs)
    path = tmp_path / "points.parquet"
    gdf.to_parquet(path)
    assert read_geoparquet(path).coordinates == coordinates


def test_unsupported_crs_names_it(tmp_path):
    gdf = _frame("polygon", crs="EPSG:27700")
    path = tmp_path / "bng.parquet"
    gdf.to_parquet(path)
    with pytest.raises(ValueError, match="unsupported CRS EPSG:27700"):
        read_geoparquet(path)
    with pytest.raises(ValueError, match="unsupported CRS EPSG:27700"):
        ParquetAggregationService(path)
    with pytest.raises(ValueError, match="unsupported CRS EPSG:27700"):
        from_arrow(gdf)


def test_from_geopandas_and_capsule():
    gdf = _frame("polygon")
    a = from_arrow(gdf)
    b = from_arrow(gdf.to_arrow(geometry_encoding="geoarrow"))
    c = from_arrow(gdf.to_arrow(geometry_encoding="WKB"))
    assert a.coordinates == b.coordinates == c.coordinates == "lnglat"
    want = a.aggregate(**VIEW)
    np.testing.assert_array_equal(b.aggregate(**VIEW), want)
    np.testing.assert_array_equal(c.aggregate(**VIEW), want)
    np.testing.assert_array_equal(want, polygons_aggregate(gdf.to_crs("EPSG:3857").geometry, **_positional()))


def _positional():
    return {k: VIEW[k] for k in ("x_range", "y_range", "width", "height")}


# ---------------------------------------------------------------------------
# write_geoparquet
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_write_geoparquet_round_trip(tmp_path, kind):
    gpd = pytest.importorskip("geopandas")
    gdf = _frame(kind)
    path = tmp_path / f"{kind}.parquet"
    write_geoparquet(path, from_arrow(gdf), {"v": gdf.v.to_numpy(), "c": gdf.c}, row_group_rows=64)
    f = read_geoparquet(path)
    assert f.engine == "native" and f.type == kind and f.coordinates == "lnglat"
    assert f.row_groups == -(-len(gdf) // 64) or f.row_groups > 1
    back = gpd.read_parquet(path)
    assert back.crs.to_string() == "OGC:CRS84"

    # Hilbert order reorders rows; the shapes and their attributes survive, null rows as empty.
    def rows(frame):
        return sorted(
            (round(v, 12), g is None or g.is_empty, None if g is None or g.is_empty else g.wkb)
            for g, v in zip(frame.geometry, frame.v, strict=True)
        )

    assert rows(back) == rows(gdf)
    np.testing.assert_array_equal(f.geometry().aggregate(**VIEW), _reference(gdf))


def test_write_geoparquet_is_read_in_place(tmp_path):
    gdf = _frame("point", n=4000)
    path = tmp_path / "points.parquet"
    write_geoparquet(path, from_arrow(gdf), order="none")
    geom = read_geoparquet(path).geometry([0])
    assert not geom.x.flags.writeable


# ---------------------------------------------------------------------------
# Services: dispatch, pruning and parity with the x/y path
# ---------------------------------------------------------------------------


def _clustered_points(n=60_000, seed=5):
    rng = np.random.default_rng(seed)
    # Ten 4-degree longitude strips of n / 10 points each, in random row order.
    lon = -10 + 4 * np.repeat(np.arange(10), n // 10) + rng.uniform(0, 4, n)
    lon = lon[rng.permutation(n)]
    lat = rng.uniform(35, 60, n)
    v = rng.normal(size=n)
    c = np.array(["a", "b", "c"])[rng.integers(0, 3, n)]
    return lon, lat, v, c


@pytest.fixture(scope="module")
def point_files(tmp_path_factory):
    gpd = pytest.importorskip("geopandas")
    pd = pytest.importorskip("pandas")
    tmp = tmp_path_factory.mktemp("geoparquet")
    lon, lat, v, c = _clustered_points()
    order = np.lexsort((lat, np.floor((lon + 10) / 4)))
    lon, lat, v, c = lon[order], lat[order], v[order], c[order]
    cat = pd.Categorical(c, categories=["a", "b", "c"])
    gdf = gpd.GeoDataFrame({"v": v, "c": cat}, geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
    paths = {
        "xy": tmp / "xy.parquet",
        "wkb": tmp / "wkb.parquet",
        "geoarrow": tmp / "geoarrow.parquet",
        "native": tmp / "native.parquet",
    }
    write_parquet(paths["xy"], lon, lat, {"v": v, "c": cat}, row_group_rows=6000, order="none")
    gdf.to_parquet(paths["wkb"], row_group_size=6000, write_covering_bbox=True)
    gdf.to_parquet(paths["geoarrow"], row_group_size=6000, geometry_encoding="geoarrow")
    write_geoparquet(paths["native"], from_arrow(gdf), {"v": v, "c": cat}, row_group_rows=6000, order="none")
    return paths, (lon, lat, v, cat)


@pytest.mark.parametrize("source", ["wkb", "geoarrow", "native"])
def test_point_service_matches_xy_path(point_files, source):
    paths, (lon, lat, v, cat) = point_files
    svc = ParquetAggregationService(paths[source])
    assert type(svc) is ParquetAggregationService and isinstance(svc.points, GeoParquetPoints)
    assert svc.coordinates == "lnglat"
    ref = ParquetAggregationService(read_parquet(paths["xy"], coordinates="lnglat"))
    for req in [
        {"reduction": "count"},
        {"reduction": "mean", "column": "v"},
        {"reduction": "max", "column": "v"},
        {"reduction": "count_cat", "column": "c"},
        {"reduction": "entropy", "column": "c"},
    ]:
        req = {**req, **VIEW}
        np.testing.assert_array_equal(svc.aggregate(req), ref.aggregate(req))
    tile = {"tile": [3, 4, 2], "reduction": "count", "width": 64, "height": 64}
    np.testing.assert_array_equal(svc.aggregate(tile), ref.aggregate(tile))
    box = {"type": "box", "x_range": [1e6, 1.2e6], "y_range": [6e6, 6.3e6]}
    np.testing.assert_array_equal(svc.select(box).to_indices(), ref.select(box).to_indices())
    # And with the in-memory service.
    mem = AggregationService(lon, lat, coordinates="lnglat")
    np.testing.assert_array_equal(
        svc.aggregate({"reduction": "count", **VIEW}), mem.aggregate({"reduction": "count", **VIEW})
    )


@pytest.mark.parametrize("source", ["wkb", "native"])
def test_point_service_prunes_row_groups(point_files, source):
    paths, _ = point_files
    svc = ParquetAggregationService(paths[source])
    ref = ParquetAggregationService(read_parquet(paths["xy"], coordinates="lnglat"))
    p = svc.points
    assert p.row_groups == 10
    # Each row group is one longitude strip.
    x0, x1 = p.bounds[5, :2]
    x_range = [x0 + 0.45 * (x1 - x0), x0 + 0.55 * (x1 - x0)]
    req = {"x_range": x_range, "y_range": [4.5e6, 8e6], "width": 32, "height": 32, "reduction": "count"}
    assert list(p.groups_box(req["x_range"], req["y_range"])) == [5]
    box = {"type": "box", "x_range": x_range, "y_range": [5e6, 7e6]}
    tile = {"tile": [4, 8, 5], "reduction": "count", "width": 32, "height": 32}
    reads = []
    for request in (req, box, tile):
        p.groups_read = ref.points.groups_read = 0
        if "type" in request:
            assert svc.select(request).count() == ref.select(request).count() > 0
        else:
            np.testing.assert_array_equal(svc.aggregate(request), ref.aggregate(request))
        # Both coordinates of the row groups that meet the request, as the x/y path reads
        # (which also reads its row ids for a selection).
        assert 0 < p.groups_read <= ref.points.groups_read < 2 * p.row_groups
        reads.append(p.groups_read)
    # The view and the box meet only row group 5.
    assert reads[:2] == [2, 2]


def test_read_parquet_and_from_parquet_dispatch(point_files):
    paths, _ = point_files
    assert isinstance(read_parquet(paths["wkb"]), GeoParquetPoints)
    assert type(read_parquet(paths["xy"])).__name__ == "ParquetPoints"
    assert isinstance(AggregationService.from_parquet(paths["wkb"]).points, GeoParquetPoints)
    with pytest.raises(ValueError, match="lnglat"):
        read_parquet(paths["wkb"], coordinates="cartesian")
    assert not is_geoparquet(paths["xy"])


@pytest.mark.parametrize("kind", ["multipoint", "multilinestring", "polygon", "multipolygon"])
@pytest.mark.parametrize("writer", ["wkb-covering", "native"])
def test_glyph_service(tmp_path, kind, writer):
    gdf = _frame(kind, n=2000)
    gdf = gdf.iloc[np.argsort(np.floor(gdf.geometry.bounds.minx.fillna(0).to_numpy() / 4), kind="stable")]
    path = tmp_path / f"{kind}.parquet"
    if writer == "native":
        write_geoparquet(path, from_arrow(gdf), {"v": gdf.v.to_numpy(), "c": gdf.c}, row_group_rows=200, order="none")
    else:
        gdf.to_parquet(path, row_group_size=200, **WRITERS[writer])
    svc = AggregationService.from_parquet(path)
    assert isinstance(svc, GeoParquetGlyphService) and svc.kind == {"multipoint": "points"}.get(
        kind, "lines" if "line" in kind else "polygons"
    )
    geom = from_arrow(gdf)
    np.testing.assert_array_equal(svc.aggregate({"reduction": "count", **VIEW}), geom.aggregate(**VIEW))
    values = gdf.v.to_numpy()
    for reduction in ("sum", "max"):
        np.testing.assert_allclose(
            svc.aggregate({"reduction": reduction, "column": "v", **VIEW}),
            geom.aggregate(reduction=reduction, values=values, **VIEW),
            equal_nan=True,
        )
    codes = gdf.c.cat.codes.to_numpy()
    got = svc.aggregate({"reduction": "count_cat", "column": "c", **VIEW})
    want = geom.count_cat(codes, 3, **VIEW)
    order = [svc.file.categories("c").index(c) for c in gdf.c.cat.categories]
    np.testing.assert_array_equal(got[..., order], want)
    # Batches of row groups add up to the whole.
    small = AggregationService.from_parquet(path, memory_budget=64 * 500)
    np.testing.assert_array_equal(small.aggregate({"reduction": "count", **VIEW}), geom.aggregate(**VIEW))
    # A narrow view reads only the row groups that meet it.
    x1 = 4 * 6378137 * np.pi / 180
    narrow = {"reduction": "count", "x_range": [1.0, x1 - 1.0], "y_range": [4.5e6, 8e6], "width": 16, "height": 16}
    svc.file.groups_read = 0
    np.testing.assert_array_equal(svc.aggregate(narrow), geom.aggregate(**{k: narrow[k] for k in _positional()}))
    assert 0 < svc.file.groups_read < svc.file.row_groups
    assert svc.handle({"reduction": "count", **VIEW})


def test_glyph_service_parity_with_xy_lines():
    """Lines drawn from GeoArrow offsets match the NaN-separated x/y path."""
    gdf = _frame("linestring", crs="EPSG:3857", n=300)
    gdf = gdf[~(gdf.geometry.is_empty | gdf.geometry.isna())]
    geom = from_arrow(gdf)
    xs, ys = [], []
    for g in gdf.geometry:
        c = np.asarray(g.coords)
        xs += [*c[:, 0], np.nan]
        ys += [*c[:, 1], np.nan]
    x_range, y_range = (-10, 30), (35, 60)
    want = lines_aggregate(np.array(xs), np.array(ys), x_range, y_range, 80, 60)
    np.testing.assert_array_equal(geom.aggregate(x_range, y_range, 80, 60), want)


def test_point_geometry_parity_with_points_aggregate():
    gdf = _frame("point", crs="EPSG:3857", n=3000)
    geom = from_arrow(gdf)
    x, y = geom.xy()
    want = points_aggregate(np.ascontiguousarray(x), np.ascontiguousarray(y), (-10, 30), (35, 60), 40, 30, "count")
    np.testing.assert_array_equal(geom.aggregate((-10, 30), (35, 60), 40, 30), want)


def test_geoparquet_file_repr_and_extent(point_files):
    paths, (lon, lat, *_) = point_files
    f = GeoParquetFile(paths["native"])
    assert "point" in repr(f)
    x0, x1, y0, y1 = f.extent
    assert x0 < 0 < x1 and y0 > 4e6


@pytest.mark.parametrize("pyproj", [True, False])
@pytest.mark.parametrize(("crs", "coordinates"), [("EPSG:4326", "lnglat"), ("EPSG:3857", "mercator")])
def test_write_geoparquet_crs_reads_in_geopandas(tmp_path, monkeypatch, pyproj, crs, coordinates):
    gpd = pytest.importorskip("geopandas")
    if not pyproj:
        monkeypatch.setitem(__import__("sys").modules, "pyproj", None)
    path = tmp_path / "points.parquet"
    geom = Geometry("point", np.array([1.0, 2.0]), np.array([3.0, 4.0]), [], None, coordinates)
    write_geoparquet(path, geom, crs=crs)
    monkeypatch.undo()
    assert read_geoparquet(path).coordinates == coordinates
    assert gpd.read_parquet(path).crs.to_string() == crs


# ---------------------------------------------------------------------------
# Edge cases: empty views, footers, types, batches
# ---------------------------------------------------------------------------

AWAY = {"x_range": [1.5e7, 1.6e7], "y_range": [-1e6, 0.0], "width": 8, "height": 6}


@pytest.mark.parametrize("kind", ["point", "polygon", "multilinestring"])
@pytest.mark.parametrize("writer", ["geoarrow", "native"])
def test_views_away_from_the_data(tmp_path, kind, writer):
    """A view no row group meets reads none and aggregates to nothing, on both engines."""
    gdf = _frame(kind)
    path = tmp_path / f"{kind}.parquet"
    if writer == "native":
        write_geoparquet(path, from_arrow(gdf), {"v": gdf.v.to_numpy(), "c": gdf.c}, row_group_rows=100)
    else:
        gdf.to_parquet(path, row_group_size=100, geometry_encoding="geoarrow")
    svc = AggregationService.from_parquet(path)
    f = svc.file if isinstance(svc, GeoParquetGlyphService) else svc.points.file
    assert f.engine == ("native" if writer == "native" else "pyarrow")
    assert len(f.groups_box(AWAY["x_range"], AWAY["y_range"])) == 0
    for req in ({"reduction": "count"}, {"reduction": "sum", "column": "v"}, {"reduction": "mean", "column": "v"}):
        out = svc.aggregate({**req, **AWAY})
        assert out.shape == (6, 8) and not np.nansum(out)
    assert not svc.aggregate({"reduction": "count_cat", "column": "c", **AWAY}).sum()
    assert len(f.geometry([])) == 0 and f.geometry([]).type == kind
    assert f.read("v", []).shape == (0,) and f.read("c", []).shape == (0,)
    if kind == "point":
        assert svc.points.take("v", []).shape == (0,)


def test_column_named_geo_is_not_geoparquet(tmp_path):
    path = tmp_path / "xy.parquet"
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 1, 100), rng.uniform(0, 1, 100)
    write_parquet(path, x, y, {"geo": rng.normal(size=100)})
    assert not is_geoparquet(path)
    p = read_parquet(path)
    assert type(p).__name__ == "ParquetPoints" and "geo" in p.names
    assert type(ParquetAggregationService(path).points).__name__ == "ParquetPoints"


def test_point_batches_are_not_kept_between_requests(point_files):
    paths, _ = point_files
    svc = ParquetAggregationService(paths["wkb"])
    p = svc.points
    req = {"reduction": "count", **VIEW}
    first = svc.aggregate(req)
    assert p._cached is None
    p.groups_read = 0
    np.testing.assert_array_equal(svc.aggregate(req), first)
    assert p.groups_read > 0 and p._cached is None


def _untyped(tmp_path, geoms, row_group_size, plain=False):
    """WKB GeoParquet whose metadata lists no geometry_types (the type is unknown)."""
    pq = pytest.importorskip("pyarrow.parquet")
    gpd = pytest.importorskip("geopandas")
    gdf = gpd.GeoDataFrame({"v": np.arange(len(geoms), dtype=float)}, geometry=geoms, crs="EPSG:3857")
    path = tmp_path / "untyped.parquet"
    gdf.to_parquet(path)
    table = pq.read_table(path)
    meta = json.loads(table.schema.metadata[b"geo"])
    meta["columns"]["geometry"]["geometry_types"] = []
    table = table.replace_schema_metadata({**table.schema.metadata, b"geo": json.dumps(meta).encode()})
    kw = {"compression": "none", "use_dictionary": False, "data_page_version": "1.0"} if plain else {}
    pq.write_table(table, path, row_group_size=row_group_size, **kw)
    return path


@pytest.mark.parametrize("plain", [False, True])
def test_wkb_without_geometry_types(tmp_path, plain):
    shapely = pytest.importorskip("shapely", minversion="2")
    # The smallest row group (the last) holds only nulls; the others polygons.
    polys = [shapely.box(i, 0, i + 1, 1) for i in range(5)] + [None]
    path = _untyped(tmp_path, polys, 5, plain)
    f = read_geoparquet(path)
    assert f.engine == ("native" if plain else "pyarrow")
    assert f.type == "polygon" and f.row_groups == 2
    nulls = f.geometry([1])
    assert nulls.type == "polygon" and len(nulls) == 1 and not nulls.valid.any()
    assert len(f.geometry()) == 6
    # The smallest row group holds points, a larger one multipoints: all read as multipoints.
    pts = [shapely.MultiPoint([(i, 0), (i, 1)]) for i in range(4)] + [shapely.Point(9, 9)]
    path = _untyped(tmp_path, pts, 4, plain)
    f = read_geoparquet(path)
    assert f.type == "multipoint"
    single = f.geometry([1])
    assert single.type == "multipoint" and list(single.offsets[0]) == [0, 1]
    svc = AggregationService.from_parquet(path)
    assert isinstance(svc, GeoParquetGlyphService)
    assert (
        svc.aggregate({"reduction": "count", "x_range": [-1, 10], "y_range": [-1, 10], "width": 11, "height": 11}).sum()
        == 9
    )


def test_ipc_empty_batches():
    pa = pytest.importorskip("pyarrow")
    import io

    t = pa.list_(pa.struct([("x", pa.float64()), ("y", pa.float64())]))
    meta = {b"ARROW:extension:name": b"geoarrow.linestring", b"ARROW:extension:metadata": b"{}"}
    schema = pa.schema([pa.field("geometry", t, metadata=meta)])
    empty = pa.record_batch([pa.array([], type=t)], schema=schema)
    line = pa.record_batch([pa.array([[{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}]], type=t)], schema=schema)
    for batches, rows in (([empty, line, empty], 1), ([empty], 0)):
        sink = io.BytesIO()
        with pa.ipc.new_stream(sink, schema) as w:
            for b in batches:
                w.write_batch(b)
        g = read_ipc(sink.getvalue()).geometry("geometry")
        assert g.type == "linestring" and len(g) == rows
        assert list(g.xy()[0]) == [0.0, 1.0][: 2 * rows]


def test_negative_wkb_offsets_are_corrupt():
    from datashader_rs._native import _decode_wkb

    blob = np.frombuffer(bytes.fromhex("0101000000000000000000f03f0000000000000040"), np.uint8)
    with pytest.raises(ValueError, match="truncated WKB"):
        _decode_wkb(np.array([0, -1], np.int32), blob, None, False)


@pytest.mark.parametrize(
    ("coordinates", "crs", "want"),
    [
        ("cartesian", "auto", "cartesian"),
        ("mercator", "auto", "mercator"),
        ("lnglat", "auto", "lnglat"),
        ("cartesian", "OGC:CRS84", "lnglat"),
        ("lnglat", None, "cartesian"),
    ],
)
def test_write_geoparquet_explicit_crs(tmp_path, coordinates, crs, want):
    path = tmp_path / "points.parquet"
    geom = Geometry("point", np.array([1.0, 2.0]), np.array([3.0, 4.0]), [], None, coordinates)
    write_geoparquet(path, geom, crs=crs)
    assert read_geoparquet(path).coordinates == want


def test_glyph_service_skips_missing_values(tmp_path):
    """mean and count of a column skip its NaNs, as Geometry.aggregate does, across batches."""
    square_x, square_y = [0.0, 1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0, 0.0]
    n = 4
    geom = Geometry(
        "polygon",
        np.tile(square_x, n),
        np.tile(square_y, n),
        [np.arange(0, 5 * n + 1, 5, dtype=np.int64), np.arange(n + 1, dtype=np.int64)],
    )
    v = np.array([10.0, np.nan, 20.0, np.nan])
    path = tmp_path / "squares.parquet"
    write_geoparquet(path, geom, {"v": v}, row_group_rows=1, order="none")
    view = {"x_range": (-0.5, 1.5), "y_range": (-0.5, 1.5), "width": 4, "height": 4}
    for budget in (1 << 30, 64):
        svc = AggregationService.from_parquet(path, memory_budget=budget)
        assert isinstance(svc, GeoParquetGlyphService)
        mean = svc.aggregate({"reduction": "mean", "column": "v", **view})
        np.testing.assert_allclose(mean, geom.aggregate(reduction="mean", values=v, **view), equal_nan=True)
        assert np.nanmax(mean) == 15.0
        count = svc.aggregate({"reduction": "count", "column": "v", **view})
        np.testing.assert_array_equal(count, geom.aggregate(reduction="count", values=v, **view))
        assert count.max() == 2
        assert svc.aggregate({"reduction": "count", **view}).max() == n


def test_bounds_skip_null_rows():
    """A null row's coordinates (Arrow lets its offsets span vertices) are not in the bounds."""
    lines = read_ipc((FIXTURES / "linestring.arrows").read_bytes()).geometry("geometry")
    assert list(lines.valid) == [True, False, True]
    assert lines.bounds() == (0.0, 6.0, 0.0, 6.0)
    points = Geometry("point", np.array([1.0, 999.0, 2.0]), np.array([3.0, 999.0, 4.0]), [], np.array([1, 0, 1], bool))
    assert points.bounds() == (1.0, 2.0, 3.0, 4.0)
    polygons = Geometry(
        "polygon",
        np.array([0.0, 1.0, 0.0, 50.0, 60.0, 50.0, 2.0, 3.0, 2.0]),
        np.array([0.0, 0.0, 1.0, 50.0, 50.0, 60.0, 2.0, 2.0, 3.0]),
        [np.array([0, 3, 6, 9]), np.array([0, 1, 2, 3])],
        np.array([True, False, True]),
    )
    assert polygons.bounds() == (0.0, 3.0, 0.0, 3.0)
    assert Geometry("point", np.array([5.0]), np.array([5.0]), [], np.array([False])).bounds() is None
