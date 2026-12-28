"""Polygon and multipoint aggregation against the shared fixtures, from every geometry input."""

import json
from pathlib import Path

import datashader_rs
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "parity"
POLYGONS = json.loads((ROOT / "polygons.json").read_text())
MULTIPOINTS = {c["kind"]: c for c in json.loads((ROOT / "multipoints.json").read_text())}
NCAT = 3


def _floats(case, key, dtype=np.float64):
    return np.array([np.nan if v is None else v for v in case[key]], dtype=dtype)


def _rows(case):
    """Per row: None for a null, else a list of parts of (n, 2) rings (polygons) or one
    (n, 2) array of vertices (multipoints)."""
    xy = _floats(case, "xy").reshape(-1, 2)
    nulls = set(case["nulls"])
    if "rings" in case:
        rings = [xy[a:b] for a, b in zip(case["rings"][:-1], case["rings"][1:], strict=True)]
        parts = [rings[a:b] for a, b in zip(case["polygons"][:-1], case["polygons"][1:], strict=True)]
        offsets = case["multipolygons"]
        groups = [parts[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
    else:
        offsets = case["offsets"]
        groups = [xy[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
    return [None if i in nulls else g for i, g in enumerate(groups)]


def _points(case):
    """One vertex per row, NaN for nulls."""
    points = np.full((case["rows"], 2), np.nan)
    for i, pts in enumerate(_rows(case)):
        if pts is not None:
            points[i] = pts[0]
    return points


def _check(case, run, label=None):
    """`run(canvas, reduction, values)` or `run(canvas, codes)` for every expected grid."""
    v = _floats(case, "v")
    codes = np.array(case["codes"], np.int32)
    for xr, yr, w, h, name in case["canvases"]:
        if label is not None and name != label:
            continue
        canvas = (tuple(xr), tuple(yr), w, h)
        for reduction, want in case["expected"][name].items():
            if reduction == "count_cat":
                got = run(canvas, None, codes)
                shape = (h, w, NCAT)
            else:
                values = None if reduction == "count" else v
                got = run(canvas, "count" if reduction == "count_v" else reduction, values)
                shape = (h, w)
            assert got.shape == shape
            want = np.array([np.nan if x is None else x for x in want], dtype=float)
            np.testing.assert_array_equal(got.ravel(), want, err_msg=f"{name} {reduction}")


def _runner(kind, geometry, **kw):
    aggregate = getattr(datashader_rs, f"{kind}s_aggregate")
    count_cat = getattr(datashader_rs, f"{kind}s_count_cat")

    def run(canvas, reduction, values):
        if reduction is None:
            return count_cat(geometry, values, NCAT, *canvas, **kw)
        return aggregate(geometry, *canvas, reduction, values, **kw)

    return run


def _offsets(case, keys, dtype):
    return [np.array(case[k], dtype) for k in keys]


POLYGON_LEVELS = ["rings", "polygons", "multipolygons"]


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("layout", ["interleaved", "separate"])
def test_polygons(parallel, dtype, layout):
    xy = _floats(POLYGONS, "xy", dtype).reshape(-1, 2)
    coords = xy if layout == "interleaved" else (xy[:, 0].copy(), xy[:, 1].copy())
    offsets = _offsets(POLYGONS, POLYGON_LEVELS, np.int32 if layout == "separate" else np.int64)
    _check(POLYGONS, _runner("polygon", (coords, offsets), parallel=parallel))


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("kind", ["multipoint", "point"])
def test_multipoints(parallel, kind):
    case = MULTIPOINTS[kind]
    xy = _floats(case, "xy").reshape(-1, 2)
    _check(case, _runner("multipoint", (xy, _offsets(case, ["offsets"], np.int64)), parallel=parallel))
    if kind == "point":
        _check(case, _runner("multipoint", (_points(case), []), parallel=parallel))


def _arrow(xy, offsets, coords, large=False):
    pa = pytest.importorskip("pyarrow")
    if coords == "fixed":
        a = pa.FixedSizeListArray.from_arrays(pa.array(xy.ravel()), 2)
    else:
        a = pa.StructArray.from_arrays([pa.array(xy[:, 0]), pa.array(xy[:, 1])], names=["x", "y"])
    cls, typ = (pa.LargeListArray, pa.int64()) if large else (pa.ListArray, pa.int32())
    for o in offsets:
        a = cls.from_arrays(pa.array(o, typ), a)
    return a


@pytest.mark.parametrize("coords", ["fixed", "struct"])
@pytest.mark.parametrize("large", [False, True])
def test_polygons_geoarrow(coords, large):
    xy = _floats(POLYGONS, "xy").reshape(-1, 2)
    array = _arrow(xy, [POLYGONS[k] for k in POLYGON_LEVELS], coords, large)
    x, _, _, _ = datashader_rs.geometry._buffers(array, "polygon")
    child = array.values.values.values
    assert np.shares_memory(x, (child.values if coords == "fixed" else child.field("x")).to_numpy())
    _check(POLYGONS, _runner("polygon", array, parallel=True))


@pytest.mark.parametrize("coords", ["fixed", "struct"])
def test_multipoints_geoarrow(coords):
    for kind, case in MULTIPOINTS.items():
        if kind == "point":
            array = _arrow(_points(case), [], coords)
        else:
            array = _arrow(_floats(case, "xy").reshape(-1, 2), [case["offsets"]], coords)
        _check(case, _runner("multipoint", array))


def test_geoarrow_slices():
    """Sliced arrays keep their offsets into the unsliced children."""
    pa = pytest.importorskip("pyarrow")
    square = [[[0.0, 0.0], [3.0, 0.0], [3.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]
    corner = [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
    polygons = pa.array([square, corner], type=pa.list_(pa.list_(pa.list_(pa.float64(), 2)))).slice(1)
    got = datashader_rs.polygons_aggregate(polygons, (0, 3), (0, 2), 3, 2)
    np.testing.assert_array_equal(got, [[1, 0, 0], [0, 0, 0]])
    struct = pa.struct([("x", pa.float64()), ("y", pa.float64())])
    points = pa.array([{"x": 0.5, "y": 0.5}, {"x": 2.5, "y": 1.5}], type=struct).slice(1)
    got = datashader_rs.multipoints_aggregate(points, (0, 3), (0, 2), 3, 2)
    np.testing.assert_array_equal(got, [[0, 0, 0], [0, 0, 1]])


@pytest.mark.parametrize("level", ["geometry", "ring", "vertex", "coordinate", "field"])
def test_geoarrow_nulls(level):
    pa = pytest.importorskip("pyarrow")
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    mask = pa.array([True])
    if level == "field":
        x = pa.array([0.0, 1.0, None, 0.0])
        vertices = pa.StructArray.from_arrays([x, pa.array(xy[:, 1])], names=["x", "y"])
    elif level == "coordinate":
        vertices = pa.FixedSizeListArray.from_arrays(pa.array([0.0, 0.0, 1.0, None, 1.0, 1.0, 0.0, 0.0]), 2)
    else:
        vertices = pa.FixedSizeListArray.from_arrays(pa.array(xy.ravel()), 2)
        if level == "vertex":
            vertices = pa.FixedSizeListArray.from_arrays(
                pa.array(xy.ravel()), 2, mask=pa.array([False, True, False, False])
            )
    rings = pa.ListArray.from_arrays(pa.array([0, 4]), vertices, mask=mask if level == "ring" else None)
    polygons = pa.ListArray.from_arrays(pa.array([0, 1]), rings, mask=mask if level == "geometry" else None)
    with pytest.raises(ValueError, match="null"):
        datashader_rs.polygons_aggregate(polygons, (0, 1), (0, 1), 2, 2)


def test_geoarrow_from_geopandas():
    gpd = pytest.importorskip("geopandas")
    pa = pytest.importorskip("pyarrow")
    shapely = pytest.importorskip("shapely", minversion="2")
    geoms = gpd.GeoSeries(
        [shapely.Polygon([(0.3, 0.2), (2.6, 0.4), (1.2, 1.8)]), shapely.Polygon([(1.6, 0.6), (2.8, 1.7), (1.7, 1.9)])]
    )
    want = datashader_rs.polygons_aggregate(geoms, (0, 3), (0, 2), 3, 2)
    for interleaved in (True, False):
        array = pa.array(geoms.to_arrow(geometry_encoding="geoarrow", interleaved=interleaved))
        np.testing.assert_array_equal(datashader_rs.polygons_aggregate(array, (0, 3), (0, 2), 3, 2), want)


def test_polygons_spatialpandas():
    pytest.importorskip("spatialpandas")
    from spatialpandas.geometry import MultiPolygonArray

    rows = _rows(POLYGONS)
    array = MultiPolygonArray([None if r is None else [[ring.ravel() for ring in p] for p in r] for r in rows])
    assert array.isna().any()
    _check(POLYGONS, _runner("polygon", array, parallel=True))
    # A selection combines with the null mask.
    selection = datashader_rs.Selection.full(len(rows))
    got = datashader_rs.polygons_aggregate(array, (0, 12), (0, 10), 12, 10, selection=selection)
    want = np.array(POLYGONS["expected"]["12x10"]["count"]).reshape(10, 12)
    np.testing.assert_array_equal(got, want)


def test_polygons_geopandas():
    gpd = pytest.importorskip("geopandas")
    shapely = pytest.importorskip("shapely", minversion="2")
    rows = _rows(POLYGONS)
    geoms = gpd.GeoSeries(
        [None if r is None else shapely.MultiPolygon([shapely.Polygon(p[0], p[1:]) for p in r]) for r in rows]
    )
    _check(POLYGONS, _runner("polygon", geoms, parallel=True))


def test_single_polygons_match_multipolygons():
    """The polygon layout (no multipolygon level) and spatialpandas PolygonArray."""
    gpd = pytest.importorskip("geopandas")
    shapely = pytest.importorskip("shapely", minversion="2")
    rows = [r for r in _rows(POLYGONS) if r is not None and len(r) == 1]
    single = gpd.GeoSeries([shapely.Polygon(r[0][0], r[0][1:]) for r in rows])
    multi = gpd.GeoSeries([shapely.MultiPolygon([shapely.Polygon(r[0][0], r[0][1:])]) for r in rows])
    canvas = ((-1.7, 13.1), (-0.9, 11.3), 17, 13)
    want = datashader_rs.polygons_aggregate(multi, *canvas)
    np.testing.assert_array_equal(datashader_rs.polygons_aggregate(single, *canvas), want)
    pytest.importorskip("spatialpandas")
    from spatialpandas.geometry import PolygonArray

    # Built from the rings as they are: converting from GeoPandas would reorient them.
    array = PolygonArray([[ring.ravel() for ring in r[0]] for r in rows])
    np.testing.assert_array_equal(datashader_rs.polygons_aggregate(array, *canvas), want)


@pytest.mark.parametrize("kind", ["multipoint", "point"])
def test_multipoints_spatialpandas_and_geopandas(kind):
    gpd = pytest.importorskip("geopandas")
    shapely = pytest.importorskip("shapely", minversion="2")
    pytest.importorskip("spatialpandas")
    from spatialpandas.geometry import MultiPointArray, PointArray

    case = MULTIPOINTS[kind]
    rows = _rows(case)
    if kind == "point":
        sp = PointArray([None if r is None else r[0] for r in rows])
        geoms = [None if r is None else shapely.Point(r[0]) for r in rows]
    else:
        sp = MultiPointArray([None if r is None else r.ravel() for r in rows])
        geoms = [None if r is None else shapely.MultiPoint(r) for r in rows]
    _check(case, _runner("multipoint", sp))
    _check(case, _runner("multipoint", gpd.GeoSeries(geoms)))


def test_partly_nan_multipoint_draws_finite_vertices():
    sp = pytest.importorskip("spatialpandas")
    import datashader as ds

    array = sp.geometry.MultiPointArray([[np.nan, 0.5, 1.5, np.nan, 2.5, 1.5]])
    df = sp.GeoDataFrame(dict(g=array))
    want = ds.Canvas(3, 2, (0, 3), (0, 2)).points(df, geometry="g", agg=ds.count()).values
    got = datashader_rs.multipoints_aggregate(array, (0, 3), (0, 2), 3, 2)
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(got, [[0, 0, 0], [0, 0, 1]])


def test_mixing_and_selection():
    xy = _floats(POLYGONS, "xy").reshape(-1, 2)
    geometry = (xy, _offsets(POLYGONS, POLYGON_LEVELS, np.int64))
    codes = np.array(POLYGONS["codes"], np.int32)
    canvas = ((0, 12), (0, 10), 12, 10)
    counts = datashader_rs.polygons_count_cat(geometry, codes, NCAT, *canvas)
    np.testing.assert_array_equal(
        datashader_rs.polygons_mixing(geometry, codes, NCAT, *canvas, "purity"), datashader_rs.mixing(counts, "purity")
    )
    rows = POLYGONS["rows"]
    keep = np.zeros(rows, bool)
    keep[::2] = True
    sel = datashader_rs.Selection.from_bools(keep)
    got = datashader_rs.polygons_aggregate(geometry, *canvas, selection=sel)
    multi = POLYGONS["multipolygons"]
    want = sum(
        datashader_rs.polygons_aggregate(
            (xy, [np.array(POLYGONS["rings"]), np.array(POLYGONS["polygons"]), np.array(multi[i : i + 2])]), *canvas
        )
        for i in range(0, rows, 2)
    )
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize(
    ("geometry", "match"),
    [
        ((np.zeros((3, 2)), [np.array([0, 3])]), "offset arrays"),
        ((np.zeros((3, 3)), [np.array([0, 3]), np.array([0, 1])]), r"\(n, 2\)"),
        ((np.zeros((3, 2)), [np.array([0, 4]), np.array([0, 1])]), "offsets"),
        ((np.zeros((3, 2)), [np.array([0, 3]), np.array([0, 2])]), "offsets"),
        ((np.zeros((3, 2)), [np.array([0.0, 3.0]), np.array([0, 1])]), "int32 or int64"),
    ],
)
def test_invalid_polygon_buffers(geometry, match):
    with pytest.raises(ValueError, match=match):
        datashader_rs.polygons_aggregate(geometry, (0, 1), (0, 1), 2, 2)


def test_wrong_geometry_type():
    shapely = pytest.importorskip("shapely", minversion="2")
    with pytest.raises(ValueError, match="POLYGON"):
        datashader_rs.polygons_aggregate([shapely.Point(0, 0)], (0, 1), (0, 1), 2, 2)
    with pytest.raises(ValueError, match="POINT"):
        datashader_rs.multipoints_aggregate([shapely.box(0, 0, 1, 1)], (0, 1), (0, 1), 2, 2)


def _extension(name, storage):
    """A GeoArrow-named extension array of a class defined outside PyArrow, as
    geoarrow-pyarrow's are."""
    pa = pytest.importorskip("pyarrow")

    class GeoArrowArray(pa.ExtensionArray):
        pass

    class GeoArrowType(pa.ExtensionType):
        def __init__(self, storage_type):
            super().__init__(storage_type, name)

        def __arrow_ext_serialize__(self):
            return b""

        @classmethod
        def __arrow_ext_deserialize__(cls, storage_type, serialized):
            return cls(storage_type)

        def __arrow_ext_class__(self):
            return GeoArrowArray

    array = pa.ExtensionArray.from_storage(GeoArrowType(storage.type), storage)
    assert type(array) is GeoArrowArray
    return array


def _geoarrow_cases():
    yield "polygon", "geoarrow.multipolygon", POLYGONS, _floats(POLYGONS, "xy").reshape(-1, 2), POLYGON_LEVELS
    for kind, case in MULTIPOINTS.items():
        if kind == "point":
            yield "multipoint", "geoarrow.point", case, _points(case), []
        else:
            yield "multipoint", "geoarrow.multipoint", case, _floats(case, "xy").reshape(-1, 2), ["offsets"]


@pytest.mark.parametrize("coords", ["fixed", "struct"])
def test_geoarrow_extension_arrays(coords):
    pa = pytest.importorskip("pyarrow")
    for kind, name, case, xy, levels in _geoarrow_cases():
        storage = _arrow(xy, [case[k] for k in levels], coords)
        array = _extension(name, storage)
        _check(case, _runner(kind, array, parallel=True))
        child = storage
        while hasattr(child.type, "value_type") and not pa.types.is_fixed_size_list(child.type):
            child = child.values
        x, _, _, _ = datashader_rs.geometry._buffers(pa.chunked_array([array]), kind)
        assert np.shares_memory(x, (child.values if coords == "fixed" else child.field("x")).to_numpy())
        # Several chunks are concatenated.
        rows = len(array)
        chunked = pa.chunked_array([array.slice(0, rows // 2), array.slice(rows // 2)])
        _check(case, _runner(kind, chunked))
        other = "geoarrow.linestring" if kind == "multipoint" else "geoarrow.point"
        with pytest.raises(ValueError, match=other):
            _runner(kind, _extension(other, storage))(case["canvases"][0][:4], "count", None)


def test_geoarrow_extension_nulls():
    pa = pytest.importorskip("pyarrow")
    vertices = pa.FixedSizeListArray.from_arrays(pa.array([0.5, 0.5, None, 1.5]), 2)
    points = pa.ListArray.from_arrays(pa.array([0, 1, 2]), vertices)
    with pytest.raises(ValueError, match="null"):
        datashader_rs.multipoints_aggregate(_extension("geoarrow.multipoint", points), (0, 2), (0, 2), 2, 2)
    got = datashader_rs.multipoints_aggregate(
        _extension("geoarrow.multipoint", points.slice(0, 1)), (0, 2), (0, 2), 2, 2
    )
    np.testing.assert_array_equal(got, [[1, 0], [0, 0]])


@pytest.mark.parametrize("coords", ["fixed", "struct"])
def test_geoarrow_slices_check_only_reachable_nulls(coords):
    """Nulls in the backing children outside a slice's rows are never read."""
    pa = pytest.importorskip("pyarrow")
    if coords == "fixed":
        vertex = pa.list_(pa.float64(), 2)
        rows = [[None], [[0.4, 0.4]], [[1.4, 1.4]]]
    else:
        vertex = pa.struct([("x", pa.float64()), ("y", pa.float64())])
        rows = [[{"x": None, "y": 0.4}], [{"x": 0.4, "y": 0.4}], [{"x": 1.4, "y": 1.4}]]
    array = pa.array(rows, type=pa.list_(vertex))
    got = datashader_rs.multipoints_aggregate(array.slice(1), (0, 2), (0, 2), 2, 2)
    np.testing.assert_array_equal(got, [[1, 0], [0, 1]])
    with pytest.raises(ValueError, match="null"):
        datashader_rs.multipoints_aggregate(array.slice(0, 2), (0, 2), (0, 2), 2, 2)
    # A null polygon or ring outside the slice.
    ring = [[0.2, 0.2], [1.8, 0.2], [1.8, 1.8], [0.2, 0.2]]
    polygons = pa.array([None, [ring], [None]], type=pa.list_(pa.list_(pa.list_(pa.float64(), 2))))
    got = datashader_rs.polygons_aggregate(polygons.slice(1, 1), (0, 2), (0, 2), 2, 2)
    np.testing.assert_array_equal(got, [[1, 1], [0, 1]])
    with pytest.raises(ValueError, match="null"):
        datashader_rs.polygons_aggregate(polygons.slice(1), (0, 2), (0, 2), 2, 2)


@pytest.mark.parametrize("kind", ["polygon", "multipoint"])
@pytest.mark.parametrize("rows", [0, 3])
def test_geopandas_without_geometries(kind, rows):
    """Empty and all-missing batches keep their rows and draw nothing."""
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("shapely", minversion="2")
    geoms = gpd.GeoSeries([None] * rows)
    canvas = ((0, 3), (0, 2), 3, 2)
    run = _runner(kind, geoms)
    np.testing.assert_array_equal(run(canvas, "count", None), np.zeros((2, 3)))
    assert np.isnan(run(canvas, "sum", np.ones(rows))).all()
    np.testing.assert_array_equal(run(canvas, None, np.zeros(rows, np.int32)), np.zeros((2, 3, NCAT)))


def test_geopandas_empty_and_multi_points():
    """An empty point in a batch promoted to multipoints contributes nothing."""
    gpd = pytest.importorskip("geopandas")
    shapely = pytest.importorskip("shapely", minversion="2")
    geoms = gpd.GeoSeries(
        [shapely.Point(), shapely.MultiPoint([(1.5, 0.5), (0.5, 1.5)]), None, shapely.Point(2.5, 0.5)]
    )
    canvas = ((0, 3), (0, 2), 3, 2)
    run = _runner("multipoint", geoms)
    got = run(canvas, "sum", np.array([100.0, 2.0, 30.0, 4.0]))
    np.testing.assert_array_equal(got, [[np.nan, 2, 4], [2, np.nan, np.nan]])
    counts = run(canvas, None, np.array([0, 1, 2, 0], np.int32))
    np.testing.assert_array_equal(counts.sum(axis=(0, 1)), [1, 2, 0])


def test_wrong_spatialpandas_type():
    sp = pytest.importorskip("spatialpandas")
    lines = sp.geometry.LineArray([[0.5, 0.5, 1.5, 1.5]])
    with pytest.raises(ValueError, match="PointArray"):
        datashader_rs.multipoints_aggregate(lines, (0, 2), (0, 2), 2, 2)
    multilines = sp.geometry.MultiLineArray([[[0.5, 0.5, 1.5, 1.5, 0.5, 1.5]]])
    with pytest.raises(ValueError, match="PolygonArray"):
        datashader_rs.polygons_aggregate(multilines, (0, 2), (0, 2), 2, 2)


def test_count_cat_requires_codes():
    geometry = (np.array([[0.5, 0.5]]), [])
    with pytest.raises(ValueError, match="code"):
        datashader_rs.multipoints_count_cat(geometry, None, 2, (0, 2), (0, 2), 2, 2)


def test_parallel_sums_can_round_differently():
    """Serial sums add in row order like datashader; parallel ones add per-worker partial sums,
    so a cancellation across workers can round away a small value."""
    n = 1 << 17
    xy = np.full((n, 2), 0.5)
    v = np.zeros(n)
    v[0], v[n // 2], v[n // 2 + 1] = 1e16, -1e16, 1.0
    geometry = (xy, [np.arange(n + 1, dtype=np.int64)])
    serial = datashader_rs.multipoints_aggregate(geometry, (0, 1), (0, 1), 1, 1, "sum", v)
    assert serial.item() == 1.0
    parallel = datashader_rs.multipoints_aggregate(geometry, (0, 1), (0, 1), 1, 1, "sum", v, parallel=True)
    assert parallel.item() in (0.0, 1.0)
    mean = datashader_rs.multipoints_aggregate(geometry, (0, 1), (0, 1), 1, 1, "mean", v)
    assert mean.item() == 1.0 / n


SHELL = np.array([(1.1, 1.2), (8.9, 1.1), (8.8, 8.9), (1.2, 8.8), (1.1, 1.2)])
HOLE = np.array([(3.1, 3.2), (6.9, 3.1), (6.8, 6.9), (3.2, 6.8), (3.1, 3.2)])
SQUARE = (0, 10), (0, 10), 10, 10


def _framed():
    """The count grid of SHELL with HOLE cut out."""
    want = np.zeros((10, 10))
    want[1:9, 1:9] = 1
    want[3:7, 3:7] = 0
    return want


def _windings():
    """(shell, hole) pairs: every combination of the two orientations (SHELL and HOLE are
    counterclockwise)."""
    return [(s, h) for s in (SHELL, SHELL[::-1]) for h in (HOLE, HOLE[::-1])]


def test_holes_cut_out_whichever_way_rings_wind():
    """datashader fills a hole wound like its shell (holoviz/datashader#1580); every input
    path here leaves it empty, as the fixture rows in `datashader_differs` do."""
    assert POLYGONS["datashader_differs"] == [n for n in POLYGONS["names"] if "hole same winding" in n]
    want = _framed()
    for shell, hole in _windings():
        offsets = [np.array([0, 5, 10]), np.array([0, 2])]
        got = datashader_rs.polygons_aggregate((np.vstack([shell, hole]), offsets), *SQUARE)
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("case", POLYGONS["pixel_centre_ties"], ids=lambda c: c["name"])
@pytest.mark.parametrize("parallel", [False, True])
def test_pixel_centre_ties_do_not_depend_on_winding(case, parallel):
    """datashader counts a pixel centre on an edge only for an edge pointing up, so a
    clockwise ring loses those pixels; the fill gives datashader's result on the oriented
    ring either way."""
    xy = np.array(case["xy"]).reshape(-1, 2)
    offsets = [np.array(case["rings"]), np.array([0, len(case["rings"]) - 1])]
    got = datashader_rs.polygons_aggregate(
        (xy, offsets), tuple(case["x_range"]), tuple(case["y_range"]), case["width"], case["height"], parallel=parallel
    )
    np.testing.assert_array_equal(got, np.array(case["expected"]))
    if case["name"].startswith("clockwise"):
        assert np.sum(case["datashader"]) < np.sum(case["expected"])


def test_holes_cut_out_from_every_input():
    gpd = pytest.importorskip("geopandas")
    pa = pytest.importorskip("pyarrow")
    shapely = pytest.importorskip("shapely", minversion="2")
    pytest.importorskip("spatialpandas")
    from spatialpandas.geometry import MultiPolygonArray, PolygonArray

    want = _framed()
    for shell, hole in _windings():
        polygon = shapely.Polygon(shell, [hole])
        series = gpd.GeoSeries([polygon, shapely.MultiPolygon([polygon])])
        inputs = [
            series,
            pa.array(series.to_arrow(geometry_encoding="geoarrow")),
            PolygonArray.from_geopandas(series[:1], orient=False),
            PolygonArray([[shell.ravel(), hole.ravel()]] * 2),
            MultiPolygonArray([[[shell.ravel(), hole.ravel()]]] * 2),
        ]
        for geometry in inputs:
            got = datashader_rs.polygons_aggregate(geometry, *SQUARE)
            np.testing.assert_array_equal(got, want * len(geometry))


@pytest.mark.parametrize("coords", ["fixed", "struct"])
def test_geoarrow_without_values_buffer(coords):
    """A zero-length float child may have no values buffer at all."""
    pa = pytest.importorskip("pyarrow")
    x = pa.Array.from_buffers(pa.float64(), 0, [None, None])
    if coords == "fixed":
        vertices = pa.FixedSizeListArray.from_arrays(x, 2)
    else:
        vertices = pa.StructArray.from_arrays([x, x], names=["x", "y"])
    path = pa.ListArray.from_arrays([0, 0], vertices)
    path.validate(full=True)
    empty = np.zeros((1, 1))
    np.testing.assert_array_equal(datashader_rs.lines_aggregate(path, None, (0, 1), (0, 1), 1, 1), empty)
    np.testing.assert_array_equal(datashader_rs.multipoints_aggregate(path, (0, 1), (0, 1), 1, 1), empty)
    polygons = pa.ListArray.from_arrays([0, 0], path)
    np.testing.assert_array_equal(datashader_rs.polygons_aggregate(polygons, (0, 1), (0, 1), 1, 1), empty)


def test_shapely_z_and_m_are_dropped():
    shapely = pytest.importorskip("shapely", minversion="2")
    square = [(0.5, 0.5), (3.5, 0.5), (3.5, 3.5), (0.5, 3.5)]
    xy = [shapely.Polygon(square), shapely.MultiPoint([(1.5, 1.5), (2.5, 2.5)])]
    z = [shapely.Polygon([(x, y, 3.0) for x, y in square]), shapely.MultiPoint([(1.5, 1.5, 3.0), (2.5, 2.5, 3.0)])]
    cases = [z]
    if hasattr(shapely, "has_m"):
        cases.append([shapely.from_wkt(g.wkt.replace(" Z ", " M ")) for g in z])
        assert shapely.has_m(cases[-1]).all()
    for (polygon, multipoint), (p, m) in [(xy, c) for c in cases]:
        args = (0, 4), (0, 4), 4, 4
        np.testing.assert_array_equal(
            datashader_rs.polygons_aggregate([p], *args), datashader_rs.polygons_aggregate([polygon], *args)
        )
        np.testing.assert_array_equal(
            datashader_rs.multipoints_aggregate([m], *args), datashader_rs.multipoints_aggregate([multipoint], *args)
        )
