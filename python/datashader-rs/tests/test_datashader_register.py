"""`datashader_rs.datashader.register()`: ds.Canvas.points, ds.Canvas.line and ds.Canvas.polygons with and without
the Rust kernels."""

import threading

import datashader as ds
import datashader_rs.datashader as dsr
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from datashader.core import bypixel

# Summation order differs between datashader's serial loop and the parallel kernels.
INEXACT = ("sum", "mean")
DATASHADER_PIPELINE = bypixel.pipeline._lookup[pd.DataFrame]


@pytest.fixture(autouse=True)
def registered(calls, always_accelerate):
    dsr.register()


def _reference(fn):
    """`fn()` on datashader's own pipeline, whatever the registration."""
    lookup = bypixel.pipeline._lookup
    current = lookup[pd.DataFrame]
    lookup[pd.DataFrame] = DATASHADER_PIPELINE
    try:
        return fn()
    finally:
        lookup[pd.DataFrame] = current


def _frame(n=20_000, seed=0, dtype=np.float64, nans=True, lo=-3.0, hi=5.0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(lo - 1, hi + 1, n)
    y = rng.uniform(lo - 1, hi + 1, n)
    v = rng.normal(size=n)
    if nans:
        for a in (x, y, v):
            a[rng.choice(n, n // 20, replace=False)] = np.nan
    cats = rng.choice(["a", "b", "c", "d"], n).astype(object)
    if nans:
        cats[rng.choice(n, n // 20, replace=False)] = None
    return pd.DataFrame(
        {
            "x": x.astype(dtype),
            "y": y.astype(dtype),
            "v": v.astype(dtype),
            "c": pd.Categorical(cats, categories=["a", "b", "c", "d"]),
        }
    )


def _edges(width, height, x_range, y_range, n=5_000, seed=1):
    """Points on every bin edge, on both range ends and just outside them."""
    rng = np.random.default_rng(seed)
    xe = np.linspace(*x_range, width + 1)
    ye = np.linspace(*y_range, height + 1)
    x = np.concatenate([rng.choice(xe, n), [x_range[1], x_range[1], x_range[0]]])
    y = np.concatenate([rng.choice(ye, n), [y_range[1], y_range[0], y_range[1]]])
    x = np.append(x, [np.nextafter(x_range[1], np.inf), x_range[0], np.nan])
    y = np.append(y, [y_range[0], np.nextafter(y_range[0], -np.inf), y_range[0]])
    v = rng.normal(size=len(x))
    c = pd.Categorical(rng.choice(["p", "q"], len(x)))
    return pd.DataFrame({"x": x, "y": y, "v": v, "c": c})


REDUCTIONS = {
    "count": lambda: ds.count(),
    "count_v": lambda: ds.count("v"),
    "any": lambda: ds.any(),
    "any_v": lambda: ds.any("v"),
    "sum": lambda: ds.sum("v"),
    "min": lambda: ds.min("v"),
    "max": lambda: ds.max("v"),
    "mean": lambda: ds.mean("v"),
    "by": lambda: ds.by("c", ds.count()),
    "count_cat": lambda: ds.count_cat("c"),
}


def _assert_same(got, want, name):
    assert got.dtype == want.dtype
    if name in INEXACT:
        np.testing.assert_array_equal(np.isnan(got.values), np.isnan(want.values))
        xr.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
        xr.testing.assert_identical(got.copy(data=want.values), want)
    else:
        xr.testing.assert_identical(got, want)


def _check(calls, canvas, df, name, x="x", y="y"):
    want = _reference(lambda: canvas.points(df, x, y, REDUCTIONS[name]()))
    before = dict(calls)
    got = canvas.points(df, x, y, REDUCTIONS[name]())
    assert calls["rust"] == before["rust"] + 1, "not accelerated"
    assert calls["original"] == before["original"]
    _assert_same(got, want, name)
    return got


@pytest.mark.parametrize("name", REDUCTIONS)
@pytest.mark.parametrize(
    "ranges",
    [((-3.0, 5.0), (-3.0, 5.0)), ((-1.3, 2.7), (0.5, 4.5)), (None, None), ((-2.0, 3.0), None)],
    ids=["full", "zoomed", "auto", "x-only"],
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["f8", "f4"])
def test_matches_datashader(calls, name, ranges, dtype):
    canvas = ds.Canvas(57, 31, x_range=ranges[0], y_range=ranges[1])
    _check(calls, canvas, _frame(dtype=dtype), name)


@pytest.mark.parametrize("name", REDUCTIONS)
def test_bin_edges_and_upper_bound(calls, name):
    x_range, y_range = (-3.3, 7.1), (10.0, 12.5)
    canvas = ds.Canvas(37, 23, x_range=x_range, y_range=y_range)
    _check(calls, canvas, _edges(37, 23, x_range, y_range), name)


@pytest.mark.parametrize("name", ["count", "sum", "mean", "max", "by"])
def test_large_frame_parallel(calls, name):
    df = _frame(n=400_000, seed=3)
    _check(calls, ds.Canvas(800, 600, x_range=(-3, 5), y_range=(-3, 5)), df, name)


@pytest.mark.parametrize("name", ["count", "sum", "min", "mean", "any_v"])
def test_integer_and_mixed_columns(calls, name):
    rng = np.random.default_rng(4)
    n = 10_000
    df = pd.DataFrame(
        {
            "x": rng.integers(-50, 50, n),
            "y": rng.integers(0, 30, n).astype(np.int32),
            "v": rng.integers(-1000, 1000, n).astype(np.int16),
        }
    )
    _check(calls, ds.Canvas(40, 20), df, name)
    mixed = _frame(n=10_000, seed=5)
    mixed["x"] = mixed["x"].astype(np.float32)
    mixed["v"] = mixed["v"].astype(np.float32)
    _check(calls, ds.Canvas(40, 20, x_range=(-3, 5), y_range=(-3, 5)), mixed, name)


@pytest.mark.parametrize("name", REDUCTIONS)
@pytest.mark.parametrize("ranges", [((0, 1), (0, 1)), (None, None)], ids=["explicit", "auto"])
def test_empty_frame(calls, name, ranges):
    df = _frame(n=10).iloc[:0]
    canvas = ds.Canvas(9, 7, x_range=ranges[0], y_range=ranges[1])
    want = _reference(lambda: canvas.points(df, "x", "y", REDUCTIONS[name]()))
    got = canvas.points(df, "x", "y", REDUCTIONS[name]())
    _assert_same(got, want, name)


def test_all_nan_coordinates(calls):
    df = pd.DataFrame({"x": [np.nan, 1.0], "y": [0.5, np.nan], "v": [1.0, 2.0]})
    canvas = ds.Canvas(4, 4, x_range=(0, 2), y_range=(0, 2))
    for name in ("count", "sum", "mean"):
        _check(calls, canvas, df, name)


def test_missing_category_counts_like_datashader(calls):
    # datashader counts rows with a missing category (code -1) in the last category.
    df = pd.DataFrame(
        {
            "x": [0.1, 0.1, 0.9, 0.9],
            "y": [0.1, 0.1, 0.9, 0.9],
            "c": pd.Categorical(["a", None, "b", None], categories=["a", "b", "z"]),
        }
    )
    got = _check(calls, ds.Canvas(2, 2, x_range=(0, 1), y_range=(0, 1)), df, "by")
    assert list(got.coords["c"].values) == ["a", "b", "z"]
    assert got.sel(c="z").values.sum() == 2


def test_extra_columns_and_non_default_names(calls):
    df = _frame(n=5_000)
    df = df.rename(columns={"x": "lon", "y": "lat"}).assign(extra=1)
    for name in ("count", "by"):
        got = _check(calls, ds.Canvas(30, 20), df, name, x="lon", y="lat")
        assert got.dims[:2] == ("lat", "lon")


def _check_line(calls, df, **kwargs):
    canvas = ds.Canvas(31, 23)
    dsr.unregister()
    want = canvas.line(df, **kwargs)
    dsr.register()
    before = dict(calls)
    got = canvas.line(df, **kwargs)
    assert calls == {"original": before["original"], "rust": before["rust"] + 1}
    _assert_same(got, want, type(kwargs.get("agg")).__name__)


@pytest.mark.parametrize("name", REDUCTIONS)
def test_line_reductions(calls, name):
    n = 140_000 if name in INEXACT else 600
    _check_line(calls, _frame(n=n), x="x", y="y", agg=REDUCTIONS[name]())


@pytest.mark.parametrize(
    ("axis", "x", "y"),
    [
        (0, "x", ["y", "v"]),
        (0, ["v", "x"], ["x", "y"]),
        (1, ["x", "v"], ["v", "y"]),
        (1, np.array([0.0, 1.0, 2.0]), ["x", "v", "y"]),
        (1, ["v", "x"], np.array([3.0, 1.0])),
    ],
)
def test_line_layouts(calls, axis, x, y):
    _check_line(calls, _frame(n=100, dtype=np.float32), x=x, y=y, axis=axis)


@pytest.mark.parametrize("name", ["min", "max", "sum", "mean"])
@pytest.mark.parametrize("values", [[np.inf, -np.inf, 3.0], [0.0, -0.0, 0.0], [-0.0, 0.0, -0.0]])
def test_line_edge_values_match_points(calls, name, values):
    """Coincident segments contribute once each, with the point kernels' rules for infinities and zeros."""
    df = pd.DataFrame(dict(x=0.25, y=0.25, v=[*values, 0.0]))
    canvas = ds.Canvas(1, 1, (0, 1), (0, 1))
    want = canvas.points(df.iloc[:-1], "x", "y", REDUCTIONS[name]()).item()
    got = canvas.line(df, "x", "y", REDUCTIONS[name]()).item()
    assert calls == {"original": 0, "rust": 2}
    np.testing.assert_equal(got, want)


def test_line_ragged(calls):
    from datashader.datatypes import RaggedArray

    df = pd.DataFrame(
        dict(
            x=RaggedArray([[0.0, 2.0], [], [1.0, 2.0, 3.0]]),
            y=RaggedArray([[1.0, 2.0], [], [3.0, 2.0, 1.0]]),
            v=[2.0, 0.0, 4.0],
        )
    )
    _check_line(calls, df, x="x", y="y", axis=1, agg=ds.mean("v"))


@pytest.mark.parametrize("transpose", [True, False])
def test_line_xarray(calls, transpose):
    data = xr.Dataset(
        dict(y=(("r", "x"), [[0.125, 2.25, 1.0], [2.25, 2.0, 0.75]]), v=("r", [0.5, 2.0])),
        coords={"x": [0.25, 1.25, 2.25], "r": [0, 1]},
    )
    _check_line(calls, data.transpose() if transpose else data, x="x", y="y", agg=ds.sum("v"))


def test_line_geometry(calls):
    sp = pytest.importorskip("spatialpandas")
    g = sp.geometry.MultiLineArray([[[0.0, 0.0, 1.0, 2.0], [1.0, 1.0, 2.0, 3.0]], [[2.0, 2.0, 0.0, 0.0]]])
    _check_line(calls, sp.GeoDataFrame(dict(g=g, v=[2.0, 4.0])), geometry="g", agg=ds.sum("v"))


@pytest.mark.parametrize("kind", ["LineArray", "MultiLineArray", "RingArray"])
def test_line_masked_geometry(calls, kind):
    """A null list can still own vertices. Its row must not contribute to the grid."""
    pa = pytest.importorskip("pyarrow")
    sp = pytest.importorskip("spatialpandas")
    mask = pa.array([False, True])
    values = pa.array([0.25, 0.25, 4.25, 4.25, 0.25, 2.25, 4.25, 2.25])
    offsets = [0, 4, 8]
    if kind == "MultiLineArray":
        values = pa.ListArray.from_arrays(offsets, values)
        offsets = [0, 1, 2]
    geometry = getattr(sp.geometry, kind)(pa.ListArray.from_arrays(offsets, values, mask=mask))
    df = sp.GeoDataFrame(dict(g=geometry, v=[1.0, 10.0]))
    canvas = ds.Canvas(5, 5, (0, 5), (0, 5))
    want = _reference(lambda: canvas.line(df, geometry="g", agg=ds.sum("v")))
    got = canvas.line(df, geometry="g", agg=ds.sum("v"))
    xr.testing.assert_identical(got, want)
    assert calls == {"original": 1, "rust": 0}


def test_line_geopandas(calls):
    gp = pytest.importorskip("geopandas")
    shapely = pytest.importorskip("shapely", minversion="2")
    g = [shapely.LineString([(0, 0), (1, 2)]), shapely.LineString([(2, 2), (0, 0)])]
    _check_line(calls, gp.GeoDataFrame(geometry=g), geometry="geometry", agg=ds.count())


def _geometry_frame(rows, source, seed):
    """A GeoPandas or spatialpandas GeoDataFrame of the rows, with value and category columns."""
    gp = pytest.importorskip("geopandas")
    rng = np.random.default_rng(seed)
    cols = dict(v=rng.normal(size=len(rows)), c=pd.Categorical(rng.choice(["a", "b", "c"], len(rows))))
    gdf = gp.GeoDataFrame(cols, geometry=rows)
    if source == "geopandas":
        return gdf
    sp = pytest.importorskip("spatialpandas")
    return sp.GeoDataFrame(dict(cols, geometry=sp.GeoSeries(gdf.geometry)))


def _area(ring):
    return np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1])


def _random_polygons(n, seed, holes=True, lo=-3.0, hi=5.0):
    shapely = pytest.importorskip("shapely", minversion="2")
    rng = np.random.default_rng(seed)

    def star(cx, cy, r):
        k = rng.integers(3, 9)
        a = np.sort(rng.uniform(0, 2 * np.pi, k))
        rr = r * rng.uniform(0.4, 1.0, k)
        return np.column_stack([cx + rr * np.cos(a), cy + rr * np.sin(a)])

    rows = []
    for i in range(n):
        if i % 17 == 5:
            rows.append(None)
            continue
        parts = []
        for _ in range(1 if rng.random() < 0.8 else 2):
            cx, cy = rng.uniform(lo - 1, hi + 1, 2)
            r = rng.uniform(0.05, 1.5)
            shell = star(cx, cy, r)
            inner = [star(cx, cy, 0.3 * r)[::-1]] if holes and rng.random() < 0.3 else []
            # datashader fills a hole wound like its shell (see test_holes_wound_like_their_shell).
            # Signed areas decide, as in spatialpandas: shapely's is_ccw can disagree for
            # self-intersecting rings.
            inner = [h[::-1] if _area(h) * _area(shell) > 0 else h for h in inner]
            parts.append(shapely.Polygon(shell, inner))
        rows.append(parts[0] if len(parts) == 1 and i % 2 else shapely.MultiPolygon(parts))
    return rows


def _check_glyph(calls, draw, df, name, rust=True):
    want = _reference(lambda: draw(df, REDUCTIONS[name]()))
    before = dict(calls)
    got = draw(df, REDUCTIONS[name]())
    assert calls == {"original": before["original"] + (not rust), "rust": before["rust"] + rust}
    _assert_same(got, want, name)


@pytest.mark.parametrize("name", REDUCTIONS)
@pytest.mark.parametrize("ranges", [((-3.0, 5.0), (-3.0, 5.0)), ((-1.3, 2.7), (0.5, 4.5)), (None, None)])
@pytest.mark.parametrize("source", ["geopandas", "spatialpandas"])
def test_polygons(calls, name, ranges, source):
    rows = _random_polygons(3_000 if name in INEXACT else 400, seed=1)
    df = _geometry_frame(rows, source, seed=2)
    canvas = ds.Canvas(57, 31, x_range=ranges[0], y_range=ranges[1])
    _check_glyph(calls, lambda df, agg: canvas.polygons(df, "geometry", agg), df, name)


@pytest.mark.parametrize("name", ["count", "sum", "max", "by"])
@pytest.mark.parametrize("source", ["geopandas", "spatialpandas"])
def test_points_geometry(calls, name, source):
    shapely = pytest.importorskip("shapely", minversion="2")
    rng = np.random.default_rng(3)
    xy = rng.uniform(-4, 6, (5_000, 2))
    # The upper bounds, which geometry points move into the previous pixel.
    xy[:3] = [(5.0, 1.0), (1.0, 5.0), (5.0, 5.0)]
    points = [shapely.Point(p) for p in xy]
    points[7] = None
    if source == "geopandas":
        points[8] = shapely.Point()
    multi = [shapely.MultiPoint(xy[i : i + 3]) for i in range(0, len(xy), 3)]
    multi[4] = None
    canvas = ds.Canvas(57, 31, x_range=(-3.0, 5.0), y_range=(-3.0, 5.0))
    for rows in (points, multi):
        df = _geometry_frame(rows, source, seed=4)
        _check_glyph(calls, lambda df, agg: canvas.points(df, geometry="geometry", agg=agg), df, name)


def test_masked_spatialpandas_polygons(calls):
    """A null polygon can still own vertices; its row must not contribute to the grid."""
    pa = pytest.importorskip("pyarrow")
    sp = pytest.importorskip("spatialpandas")
    ring = [0.25, 0.25, 4.75, 0.25, 4.75, 4.75, 0.25, 4.75, 0.25, 0.25]
    rings = pa.ListArray.from_arrays([0, 10, 20], pa.array(ring + ring))
    geometry = sp.geometry.PolygonArray(pa.ListArray.from_arrays([0, 1, 2], rings, mask=pa.array([False, True])))
    df = sp.GeoDataFrame(dict(geometry=geometry, v=[1.0, 10.0]))
    canvas = ds.Canvas(5, 5, (0, 5), (0, 5))
    _check_glyph(calls, lambda df, agg: canvas.polygons(df, "geometry", agg), df, "sum")


def _hidden_nan_polygons(multi, masked):
    """A square covering a 4x4 canvas with a hole wound like it, then a polygon whose ten
    vertices are NaN, as a spatialpandas array with that row null or not."""
    pa = pytest.importorskip("pyarrow")
    sp = pytest.importorskip("spatialpandas")
    shell = [0.0, 0.0, 4.0, 0.0, 4.0, 4.0, 0.0, 4.0, 0.0, 0.0]
    hole = [1.0, 1.0, 3.0, 1.0, 3.0, 3.0, 1.0, 3.0, 1.0, 1.0]
    rings = pa.ListArray.from_arrays([0, 10, 20, 30], pa.array(shell + hole + [np.nan] * 10))
    mask = pa.array([False, masked])
    if multi:
        polygons = pa.ListArray.from_arrays([0, 2, 3], rings)
        return sp.geometry.MultiPolygonArray(pa.ListArray.from_arrays([0, 1, 2], polygons, mask=mask))
    return sp.geometry.PolygonArray(pa.ListArray.from_arrays([0, 2, 3], rings, mask=mask))


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("subset", ["null row", "slice"])
def test_hidden_non_finite_vertices_stay_accelerated(calls, multi, subset):
    """Non-finite vertices behind a null row or outside a slice are never drawn, so they do
    not send the call to datashader, which would fill the hole."""
    sp = pytest.importorskip("spatialpandas")
    geometry = _hidden_nan_polygons(multi, masked=subset == "null row")
    if subset == "slice":
        geometry = geometry[:1]
    df = sp.GeoDataFrame(dict(geometry=geometry))
    got = ds.Canvas(4, 4, (0, 4), (0, 4)).polygons(df, "geometry", ds.count())
    assert calls == {"original": 0, "rust": 1}
    assert got.values.sum() == 12 and (got.values[1:3, 1:3] == 0).all()


@pytest.mark.parametrize("multi", [False, True])
def test_visible_non_finite_vertices_fall_back(calls, multi):
    sp = pytest.importorskip("spatialpandas")
    df = sp.GeoDataFrame(dict(geometry=_hidden_nan_polygons(multi, masked=False)))
    canvas = ds.Canvas(4, 4, (0, 4), (0, 4))
    want = _reference(lambda: canvas.polygons(df, "geometry", ds.count()))
    xr.testing.assert_identical(canvas.polygons(df, "geometry", ds.count()), want)
    assert calls == {"original": 1, "rust": 0}


@pytest.mark.parametrize("glyph", ["polygon", "multipoint"])
@pytest.mark.parametrize("name", ["sum", "mean"])
def test_registered_geometry_sums_can_cancel_differently(calls, glyph, name):
    """The contract for sums and means: datashader and the serial direct functions add in row
    order, registered calls add per-worker partial sums like points and lines do. Large
    values of opposite sign in one pixel can then cancel differently (here 1e16 and -1e16
    fall to different workers and swallow the 1)."""
    from datashader_rs import multipoints_aggregate, polygons_aggregate

    sp = pytest.importorskip("spatialpandas")
    n = 1 << 17
    v = np.zeros(n)
    v[0], v[n // 2], v[n // 2 + 1] = 1e16, -1e16, 1.0
    if glyph == "polygon":
        ring = np.array([-1.0, -1.0, 2.0, -1.0, 2.0, 2.0, -1.0, 2.0, -1.0, -1.0])
        geometry = sp.geometry.PolygonArray([[ring]] * n)
        direct = polygons_aggregate
        draw = lambda df: ds.Canvas(1, 1, (0, 1), (0, 1)).polygons(df, "geometry", REDUCTIONS[name]())  # noqa: E731
    else:
        geometry = sp.geometry.MultiPointArray([np.array([0.5, 0.5])] * n)
        direct = multipoints_aggregate
        draw = lambda df: ds.Canvas(1, 1, (0, 1), (0, 1)).points(df, geometry="geometry", agg=REDUCTIONS[name]())  # noqa: E731
    df = sp.GeoDataFrame(dict(geometry=geometry, v=v))
    exact = 1.0 if name == "sum" else 1.0 / n
    assert _reference(lambda: draw(df)).item() == exact
    serial = direct(geometry, (0, 1), (0, 1), 1, 1, name, values=v, parallel=False)
    assert serial.item() == exact
    got = draw(df)
    assert calls == {"original": 0, "rust": 1}
    assert got.item() in (0.0, exact)


def test_datashader_without_geopandas_glyphs(calls, monkeypatch):
    """Older datashader releases have no GeoPandas polygon or multipoint glyphs; points and
    spatialpandas geometry are still accelerated."""
    from datashader.glyphs import points, polygon

    monkeypatch.delattr(polygon, "GeopandasPolygonGeom")
    monkeypatch.delattr(points, "MultiPointGeoPandas")
    canvas = ds.Canvas(2, 1, (0.0, 1.0), (0.0, 1.0))
    got = canvas.points(pd.DataFrame({"x": [0.25, 0.75], "y": [0.5, 0.5]}), "x", "y")
    assert got.values.tolist() == [[1, 1]]
    assert calls == {"original": 0, "rust": 1}
    sp = pytest.importorskip("spatialpandas")
    ring = np.array([0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9, 0.1, 0.1])
    df = sp.GeoDataFrame(dict(geometry=sp.geometry.PolygonArray([[ring]])))
    assert canvas.polygons(df, "geometry").values.tolist() == [[1, 1]]
    assert calls == {"original": 0, "rust": 2}


@pytest.mark.parametrize("glyph", ["polygon", "multipoint"])
@pytest.mark.parametrize("dims", ["z", "m"])
def test_geopandas_z_and_m_fall_back(calls, glyph, dims):
    """datashader reads the third coordinate of XYZ and XYM GeoPandas geometry as a vertex."""
    gp = pytest.importorskip("geopandas")
    shapely = pytest.importorskip("shapely", minversion="2")
    if dims == "m" and not hasattr(shapely, "has_m"):
        pytest.skip("shapely without m coordinates")
    wkt = (
        "POLYGON {d} ((0.5 0.5 3, 3.5 0.5 3, 3.5 3.5 3, 0.5 0.5 3))"
        if glyph == "polygon"
        else "MULTIPOINT {d} ((1 1 3), (2 2 3))"
    )
    df = gp.GeoDataFrame(dict(v=[1.0]), geometry=[shapely.from_wkt(wkt.format(d=dims.upper()))])
    canvas = ds.Canvas(4, 4, (0, 4), (0, 4))
    if glyph == "polygon":
        draw = lambda: canvas.polygons(df, "geometry", ds.count())  # noqa: E731
    else:
        draw = lambda: canvas.points(df, geometry="geometry", agg=ds.count())  # noqa: E731
    xr.testing.assert_identical(draw(), _reference(draw))
    assert calls == {"original": 1, "rust": 0}


@pytest.mark.parametrize("source", ["geopandas", "spatialpandas"])
@pytest.mark.parametrize("name", ["count", "sum", "by"])
def test_holes_wound_like_their_shell(calls, source, name):
    """datashader fills a hole wound like its shell (holoviz/datashader#1580); registered
    calls stay accelerated and leave it empty, which is datashader's result once the hole is
    reversed."""
    shapely = pytest.importorskip("shapely", minversion="2")
    shell = [(0.6, 0.7), (4.4, 0.6), (4.3, 4.4), (0.7, 4.3)]
    hole = [(1.6, 1.7), (3.4, 1.6), (3.3, 3.4), (1.7, 3.3)]
    same = [shapely.Polygon(shell, [hole]), shapely.MultiPolygon([shapely.Polygon(shell[::-1], [hole[::-1]])])]
    opposite = [shapely.Polygon(shell, [hole[::-1]]), shapely.MultiPolygon([shapely.Polygon(shell[::-1], [hole])])]
    canvas = ds.Canvas(10, 10, (0, 5), (0, 5))
    draw = lambda df: canvas.polygons(df, "geometry", REDUCTIONS[name]())  # noqa: E731
    if source == "geopandas":
        df = _geometry_frame(same, source, seed=5)
    else:
        sp = pytest.importorskip("spatialpandas")
        gdf = _geometry_frame(same, "geopandas", seed=5)
        geometry = sp.geometry.MultiPolygonArray.from_geopandas(gdf.geometry, orient=False)
        df = sp.GeoDataFrame(dict(gdf.drop(columns="geometry"), geometry=geometry))
    want = _reference(lambda: draw(_geometry_frame(opposite, "geopandas", seed=5)))
    filled = _reference(lambda: draw(df))
    got = draw(df)
    assert calls == {"original": 0, "rust": 1}
    _assert_same(got, want, name)

    def empty(agg):
        hole = agg.values[4:6, 4:6]
        return (np.isnan(hole) | (hole == 0)).all()

    assert empty(want) and not empty(filled)


def _polygon_fallback(case):
    gp = pytest.importorskip("geopandas")
    sp = pytest.importorskip("spatialpandas")
    shapely = pytest.importorskip("shapely", minversion="2")
    tri = shapely.Polygon([(0.2, 0.3), (3.6, 0.8), (1.4, 3.7)])
    canvas = ds.Canvas(8, 6, (0, 4), (0, 4))
    agg = ds.first("v") if case == "first" else ds.count()
    if case == "log axis":
        canvas = ds.Canvas(8, 6, (1, 4), (1, 4), x_axis_type="log")
    rows = {
        "nan vertex": [tri, shapely.Polygon([(1, 1), (np.nan, 2), (2, 1)])],
        "3d": [shapely.Polygon([(0.2, 0.3, 1), (3.6, 0.8, 1), (1.4, 3.7, 1)])],
        "mixed types": [tri, shapely.Point(1, 1)],
    }
    if case == "empty spatialpandas polygon":
        df = sp.GeoDataFrame(dict(geometry=sp.geometry.PolygonArray([[[0.2, 0.3, 3.6, 0.8, 1.4, 3.7, 0.2, 0.3]], []])))
    else:
        geometry = rows.get(case, [tri])
        df = gp.GeoDataFrame(dict(v=np.ones(len(geometry))), geometry=geometry)
    return lambda: canvas.polygons(df, "geometry", agg)


@pytest.mark.parametrize(
    "case", ["nan vertex", "3d", "mixed types", "empty spatialpandas polygon", "first", "log axis"]
)
def test_polygon_fallbacks(calls, case):
    draw = _polygon_fallback(case)
    try:
        want = _reference(draw)
    except ValueError as e:
        with pytest.raises(ValueError, match=str(e)[:30]):
            draw()
    else:
        xr.testing.assert_identical(draw(), want)
    assert calls == {"original": 1, "rust": 0}


@pytest.mark.parametrize("glyph", ["polygon", "multipoint"])
@pytest.mark.parametrize("source", ["geopandas", "spatialpandas"])
@pytest.mark.parametrize("name", ["min", "max", "sum", "mean"])
@pytest.mark.parametrize(
    "values",
    [
        [np.inf, -np.inf, 5.0],
        [np.inf, np.inf, 5.0],
        [1e308, 1e308, -np.inf, 5.0],
        [-1e308, -1e308, np.inf, 5.0],
        [0.0, -0.0, 0.0],
        [-0.0, 0.0, 0.0],
        [-0.0, -0.0, 1.0],
    ],
)
def test_geometry_edge_values_match_points(calls, glyph, source, name, values):
    """Infinities and zeros follow the point kernels' rules, as registered points do: a pixel
    with both infinities (given or from overflow) has a NaN sum, where datashader's loop
    restarts it at the next value, and min and max rank -0.0 below 0.0, where datashader
    keeps whichever zero came first."""
    shapely = pytest.importorskip("shapely", minversion="2")
    geometry = shapely.box(-1, -1, 2, 2) if glyph == "polygon" else shapely.MultiPoint([(0.5, 0.5)])
    df = _geometry_frame([geometry] * len(values), source, seed=0).assign(v=values)
    canvas = ds.Canvas(1, 1, (0, 1), (0, 1))
    if glyph == "polygon":
        got = canvas.polygons(df, "geometry", REDUCTIONS[name]())
    else:
        got = canvas.points(df, geometry="geometry", agg=REDUCTIONS[name]())
    want = canvas.points(pd.DataFrame(dict(x=0.5, y=0.5, v=values)), "x", "y", REDUCTIONS[name]())
    assert calls == {"original": 0, "rust": 2}
    np.testing.assert_equal(got.values, want.values)
    np.testing.assert_array_equal(np.signbit(got.values), np.signbit(want.values))


@pytest.mark.parametrize("source", ["geopandas", "spatialpandas"])
@pytest.mark.parametrize(("name", "values"), [("min", [2.0, 0.0, -0.0]), ("sum", [2.0, np.inf, -np.inf])])
def test_edge_values_elsewhere_keep_holes_empty(calls, source, name, values):
    """Values in other polygons never send the frame to datashader, which would fill a hole
    wound like its shell."""
    shapely = pytest.importorskip("shapely", minversion="2")
    shell = [(0, 0), (4, 0), (4, 4), (0, 4)]
    hole = [(1, 1), (3, 1), (3, 3), (1, 3)]
    rows = [shapely.Polygon(shell, [hole]), shapely.box(0.1, 0.1, 0.9, 0.9), shapely.box(0.2, 0.2, 0.8, 0.8)]
    if source == "geopandas":
        df = _geometry_frame(rows, source, seed=0)
    else:
        sp = pytest.importorskip("spatialpandas")
        gdf = _geometry_frame(rows, "geopandas", seed=0)
        geometry = sp.geometry.PolygonArray.from_geopandas(gdf.geometry, orient=False)
        df = sp.GeoDataFrame(dict(gdf.drop(columns="geometry"), geometry=geometry))
    df = df.assign(v=values)
    got = ds.Canvas(4, 4, (0, 4), (0, 4)).polygons(df, "geometry", REDUCTIONS[name]())
    assert calls == {"original": 0, "rust": 1}
    assert np.isnan(got.values[1:3, 1:3]).all()
    assert got.values[0, 1] == 2.0


@pytest.mark.parametrize("glyph", ["polygon", "multipoint"])
@pytest.mark.parametrize("rows", [0, 2])
def test_geopandas_without_geometries_falls_back(calls, glyph, rows):
    """datashader rejects a GeoPandas column with no geometry; the error is its own."""
    gp = pytest.importorskip("geopandas")
    pytest.importorskip("shapely", minversion="2")
    df = gp.GeoDataFrame(dict(v=np.ones(rows)), geometry=gp.GeoSeries([None] * rows))
    canvas = ds.Canvas(4, 4, (0, 1), (0, 1))
    if glyph == "polygon":
        draw = lambda: canvas.polygons(df, "geometry", ds.sum("v"))  # noqa: E731
    else:
        draw = lambda: canvas.points(df, geometry="geometry", agg=ds.sum("v"))  # noqa: E731
    with pytest.raises(ValueError) as want:
        _reference(draw)
    with pytest.raises(ValueError) as got:
        draw()
    assert str(got.value) == str(want.value)
    assert calls == {"original": 1, "rust": 0}


INELIGIBLE = {
    "line-log": lambda cv, df: ds.Canvas(20, 20, x_axis_type="log").line(df.assign(x=df.x.abs() + 1), "x", "y"),
    "line-first": lambda cv, df: cv.line(df, "x", "y", ds.first("v")),
    "area": lambda cv, df: cv.area(df, "x", "y", ds.count()),
    "line-antialiased": lambda cv, df: cv.line(df, "x", "y", ds.count(), line_width=2),
    "log-axis": lambda cv, df: ds.Canvas(20, 20, x_axis_type="log").points(
        df.assign(x=df.x.abs() + 1), "x", "y", ds.count()
    ),
    "first": lambda cv, df: cv.points(df, "x", "y", ds.first("v")),
    "last": lambda cv, df: cv.points(df, "x", "y", ds.last("v")),
    "std": lambda cv, df: cv.points(df, "x", "y", ds.std("v")),
    "var": lambda cv, df: cv.points(df, "x", "y", ds.var("v")),
    "max_n": lambda cv, df: cv.points(df, "x", "y", ds.max_n("v", 3)),
    "where": lambda cv, df: cv.points(df, "x", "y", ds.where(ds.max("v"))),
    "summary": lambda cv, df: cv.points(df, "x", "y", ds.summary(n=ds.count(), m=ds.mean("v"))),
    "by-sum": lambda cv, df: cv.points(df, "x", "y", ds.by("c", ds.sum("v"))),
    "by-count-col": lambda cv, df: cv.points(df, "x", "y", ds.by("c", ds.count("v"))),
    "by-binning": lambda cv, df: cv.points(df, "x", "y", ds.by(ds.category_binning("v", -2, 2, 4), ds.count())),
}


@pytest.mark.parametrize(
    ("name", "rows", "rust"),
    [
        ("by", 10_000, False),
        ("count_cat", 10_000, False),
        ("sum", 1_100, False),
        ("any", 1_100, False),
        ("any_v", 1_100, False),
        ("sum", 1_300, True),
        ("any", 1_300, True),
        ("count", 100, True),
        ("mean", 100, True),
    ],
)
def test_small_calls_that_datashader_answers_as_fast_stay_there(
    monkeypatch, calls, always_accelerate, name, rows, rust
):
    for attr, default in always_accelerate.items():
        monkeypatch.setattr(dsr, attr, default)
    df = _frame(n=rows, seed=7)
    canvas = ds.Canvas(20, 20, x_range=(-3, 5), y_range=(-3, 5))
    want = _reference(lambda: canvas.points(df, "x", "y", REDUCTIONS[name]()))
    got = canvas.points(df, "x", "y", REDUCTIONS[name]())
    assert calls == ({"original": 0, "rust": 1} if rust else {"original": 1, "rust": 0})
    _assert_same(got, want, name)


@pytest.mark.parametrize("case", INELIGIBLE)
def test_ineligible_calls_fall_through(calls, case):
    df = _frame(n=2_000, seed=6, nans=False)
    canvas = ds.Canvas(20, 20)
    want = _reference(lambda: INELIGIBLE[case](canvas, df))
    got = INELIGIBLE[case](canvas, df)
    assert calls == {"original": 1, "rust": 0}
    xr.testing.assert_identical(got, want)


@pytest.mark.parametrize("agg_cls", [ds.count, ds.any, ds.sum, ds.min, ds.max, ds.mean])
def test_virtual_row_index_falls_through(calls, agg_cls):
    from datashader.reductions import SpecialColumn

    df = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "y": [0.0, 1.0, 2.0, 3.0]})
    canvas = ds.Canvas(plot_width=1, plot_height=1)
    agg = agg_cls(SpecialColumn.RowIndex)
    want = _reference(lambda: canvas.points(df, "x", "y", agg))
    got = canvas.points(df, "x", "y", agg)
    assert calls == {"original": 1, "rust": 0}
    xr.testing.assert_identical(got, want)


def test_register_and_unregister_restore_the_pipeline():
    dsr.unregister()
    lookup = bypixel.pipeline._lookup
    original = lookup[pd.DataFrame]
    assert not dsr.is_registered()
    dsr.register()
    installed = lookup[pd.DataFrame]
    assert isinstance(installed, dsr._Pipeline)
    dsr.register()
    assert lookup[pd.DataFrame] is installed
    dsr.unregister()
    assert lookup[pd.DataFrame] is original
    assert not dsr.is_registered()
    dsr.unregister()
    assert lookup[pd.DataFrame] is original


def test_unregister_under_another_wrapper_keeps_falling_through():
    df = _frame(n=1_000, seed=8, nans=False)
    canvas = ds.Canvas(10, 10)
    want = _reference(lambda: canvas.points(df, "x", "y", ds.first("v")))
    lookup = bypixel.pipeline._lookup
    outer = lookup[pd.DataFrame]
    lookup[pd.DataFrame] = lambda *args, **kwargs: outer(*args, **kwargs)
    try:
        dsr.unregister()
        xr.testing.assert_identical(canvas.points(df, "x", "y", ds.first("v")), want)
    finally:
        lookup[pd.DataFrame] = outer


def test_accelerated_context_manager_nests():
    dsr.unregister()
    original = bypixel.pipeline._lookup[pd.DataFrame]
    with dsr.accelerated():
        assert dsr.is_registered()
        with dsr.accelerated():
            assert dsr.is_registered()
        assert dsr.is_registered()
    assert bypixel.pipeline._lookup[pd.DataFrame] is original
    dsr.register()
    with dsr.accelerated():
        pass
    assert dsr.is_registered()


def test_register_and_accelerated_under_another_wrapper_do_not_recurse():
    df = _frame(n=1_000, seed=9, nans=False)
    canvas = ds.Canvas(10, 10)
    want_first = _reference(lambda: canvas.points(df, "x", "y", ds.first("v")))
    want_count = _reference(lambda: canvas.points(df, "x", "y", ds.count()))
    lookup = bypixel.pipeline._lookup
    outer = lookup[pd.DataFrame]
    wrapper_calls = 0

    def wrapper(*args, **kwargs):
        nonlocal wrapper_calls
        wrapper_calls += 1
        return outer(*args, **kwargs)

    lookup[pd.DataFrame] = wrapper
    try:
        # Re-registering while another wrapper sits on top of _pipeline must not create a cycle.
        dsr.register()
        xr.testing.assert_identical(canvas.points(df, "x", "y", ds.first("v")), want_first)
        assert wrapper_calls == 1
        xr.testing.assert_identical(canvas.points(df, "x", "y", ds.count()), want_count)
        dsr.unregister()
        assert lookup[pd.DataFrame] is wrapper

        # unregister() leaves wrapper on top, then accelerated() wraps again and restores wrapper.
        dsr.unregister()
        with dsr.accelerated():
            xr.testing.assert_identical(canvas.points(df, "x", "y", ds.first("v")), want_first)
        assert wrapper_calls == 2
        assert lookup[pd.DataFrame] is wrapper
    finally:
        lookup[pd.DataFrame] = outer


def test_unregister_and_reregister_do_not_break_in_flight_fallback(monkeypatch):
    dsr.unregister()
    df = _frame(n=1_000, seed=10, nans=False)
    canvas = ds.Canvas(10, 10)
    want = _reference(lambda: canvas.points(df, "x", "y", ds.first("v")))
    lookup = bypixel.pipeline._lookup
    base = lookup[pd.DataFrame]

    entered = threading.Event()
    release = threading.Event()
    real_plan = dsr._plan

    def blocking_plan(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=10), "worker timed out waiting for main thread"
        return real_plan(*args, **kwargs)

    monkeypatch.setattr(dsr, "_plan", blocking_plan)

    result = {}
    decoy_calls = 0

    def decoy(*args, **kwargs):
        nonlocal decoy_calls
        decoy_calls += 1
        return base(*args, **kwargs)

    def worker():
        try:
            result["grid"] = canvas.points(df, "x", "y", ds.first("v"))
        except BaseException as exc:
            result["error"] = exc

    thread = None
    try:
        with dsr.accelerated():
            thread = threading.Thread(target=worker)
            thread.start()
            assert entered.wait(timeout=10), "worker never reached _plan"
        # Exited accelerated() while worker is still paused inside _plan.
        assert not dsr.is_registered()
        # Even a later registration over another wrapper must not hijack the in-flight fallback.
        lookup[pd.DataFrame] = decoy
        dsr.register()
        release.set()
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert "error" not in result, result.get("error")
        xr.testing.assert_identical(result["grid"], want)
        assert decoy_calls == 0
    finally:
        release.set()
        if thread is not None:
            thread.join(timeout=10)
        lookup[pd.DataFrame] = base
