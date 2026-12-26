"""Parity of the wgpu host (datashader_rs.gpu) with the Rust core and datashader.

The GPU maps pixels in float32 relative to the view, so a point within float32 rounding of
a bin edge may land one bin away. The parity data keeps every point at least 0.05 bins from
an edge so grids must match exactly; `test_random_points_close_to_core` bounds the
difference on unfiltered data.

With DATASHADER_RS_TEST_GPU=1 (set on CI, which runs on lavapipe) a missing adapter fails
instead of skipping.
"""

import os

import datashader as ds
import datashader_rs
import numpy as np
import pandas as pd
import pytest

dg = pytest.importorskip("datashader_rs.gpu", exc_type=ImportError)


def _skip_reason():
    forced = os.environ.get("DATASHADER_RS_TEST_GPU") == "1"
    if not dg.is_available():
        if forced:
            raise RuntimeError("DATASHADER_RS_TEST_GPU=1 but no wgpu adapter is available")
        return "no wgpu adapter"
    # GitHub's macOS runners expose an "Apple Paravirtual device" that is not a real GPU.
    if "Paravirtual" in dg.device_info()["name"] and not forced:
        return "paravirtual GPU"
    return None


_SKIP = _skip_reason()
pytestmark = pytest.mark.skipif(_SKIP is not None, reason=_SKIP or "")

W, H = 157, 93
X_RANGE = (-1250.0, 3750.0)
Y_RANGE = (1e4, 1.2e4)
REDUCTIONS = ["count", "sum", "min", "max", "mean"]


def _away_from_edges(rng, n, lo, hi, bins):
    """Coordinates spanning 5% beyond [lo, hi] on each side, at least 0.05 bins from an edge."""
    width = (hi - lo) / bins
    cell = rng.integers(-bins // 20, bins + bins // 20, n)
    return lo + (cell + rng.uniform(0.05, 0.95, n)) * width


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(11)
    n = 300_000
    x = _away_from_edges(rng, n, *X_RANGE, W)
    y = _away_from_edges(rng, n, *Y_RANGE, H)
    x[::97] = np.nan
    y[5::211] = np.inf
    # float32-exact values so sums and means match core to float64 rounding.
    v = rng.uniform(-50, 100, n).astype(np.float32).astype(np.float64)
    v[::31] = np.nan
    codes = rng.integers(-1, 9, n).astype(np.int32)
    return x, y, v, codes


@pytest.fixture(scope="module")
def points(data):
    x, y, v, codes = data
    return dg.Points(x, y, values=v, codes=codes)


def _assert_matches(got, want, reduction):
    assert got.shape == want.shape and got.dtype == want.dtype
    if reduction in ("sum", "mean"):
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9, equal_nan=True)
    else:
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_resident_points_match_core(data, points, reduction):
    x, y, v, _ = data
    want = datashader_rs.points_aggregate(x, y, X_RANGE, Y_RANGE, W, H, reduction, values=v)
    got = points.aggregate(X_RANGE, Y_RANGE, W, H, reduction)
    _assert_matches(got, want, reduction)


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_one_shot_matches_datashader(data, reduction, dtype):
    x, y, v = (a.astype(dtype) for a in data[:3])
    df = pd.DataFrame({"x": x, "y": y, "v": v})
    cvs = ds.Canvas(plot_width=W, plot_height=H, x_range=X_RANGE, y_range=Y_RANGE)
    agg = ds.count() if reduction == "count" else getattr(ds, reduction)("v")
    want = cvs.points(df, "x", "y", agg).values
    values = None if reduction == "count" else v
    got = dg.points_aggregate(x, y, X_RANGE, Y_RANGE, W, H, reduction, values=values)
    assert got.shape == want.shape
    if reduction == "count":
        np.testing.assert_array_equal(got, want)
    elif reduction in ("min", "max"):
        np.testing.assert_array_equal(got, want.astype(np.float64))
    else:
        np.testing.assert_allclose(got, want, rtol=1e-5, equal_nan=True)


def test_count_cat_matches_core(data, points):
    x, y, _, codes = data
    want = datashader_rs.points_count_cat(x, y, codes, 8, X_RANGE, Y_RANGE, W, H)
    np.testing.assert_array_equal(points.count_cat(8, X_RANGE, Y_RANGE, W, H), want)
    got = dg.points_count_cat(x, y, codes, 8, X_RANGE, Y_RANGE, W, H)
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("unselected", [False, True])
def test_selection_aggregates_match_core(data, points, reduction, unselected):
    x, y, v, _ = data
    sel = datashader_rs.select(v, "gt", 20.0)
    rows = ~sel if unselected else sel
    args = (X_RANGE, Y_RANGE, W, H)
    got = points.aggregate(*args, reduction, selection=sel, unselected=unselected)
    want = datashader_rs.points_aggregate(x, y, *args, reduction, values=v, selection=rows)
    _assert_matches(got, want, reduction)


@pytest.mark.parametrize("measure", ["entropy", "purity"])
@pytest.mark.parametrize("unselected", [False, True])
def test_selection_mixing_matches_core(data, points, measure, unselected):
    x, y, v, codes = data
    # A sparse selection leaves empty pixels (NaN) on the selected side.
    sel = datashader_rs.select(v, "lt", -40.0)
    rows = ~sel if unselected else sel
    args = (X_RANGE, Y_RANGE, W, H)
    want = datashader_rs.mixing(datashader_rs.points_count_cat(x, y, codes, 9, *args, selection=rows), measure)
    core = datashader_rs.points_mixing(x, y, codes, 9, *args, measure, selection=rows)
    np.testing.assert_array_equal(core, want)
    got = points.mixing(9, *args, measure, selection=sel, unselected=unselected)
    assert got.dtype == np.float64 and got.shape == (H, W)
    assert np.isfinite(want).any() and (unselected or np.isnan(want).any())
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-6)


def test_selection_count_cat_and_split_match_core(data, points):
    x, y, v, codes = data
    sel = datashader_rs.select(v, "lt", 0.0)
    args = (X_RANGE, Y_RANGE, W, H)
    for unselected, rows in [(False, sel), (True, ~sel)]:
        got = points.count_cat(9, *args, selection=sel, unselected=unselected)
        np.testing.assert_array_equal(got, datashader_rs.points_count_cat(x, y, codes, 9, *args, selection=rows))
    split = points.count_split(sel, *args)
    np.testing.assert_array_equal(split, datashader_rs.points_count_split(x, y, sel, *args))
    assert split.shape == (H, W, 2)
    # The two sides add up to the unfiltered count, and a new selection of the same length
    # reuses the resident mask.
    total = datashader_rs.points_aggregate(x, y, *args, "count")
    np.testing.assert_array_equal(split.sum(axis=2), total)
    other = points.count_split(~sel, *args)
    np.testing.assert_array_equal(other, split[..., ::-1])
    with pytest.raises(ValueError):
        points.aggregate(*args, "count", selection=datashader_rs.Selection(len(x) + 1))


def test_assign_label_matches_core(data):
    x, y, v, codes = data
    # Its own points: the shared fixture's codes must stay as uploaded.
    pts = dg.Points(x, y, codes=codes)
    labels = codes.copy()
    args = (X_RANGE, Y_RANGE, W, H)
    edits = [
        (datashader_rs.select(v, "lt", 0.0), 9),
        (datashader_rs.select(v, "isnan"), -1),
        (datashader_rs.Selection.full(len(x)), 0),
        (datashader_rs.Selection.from_indices(len(x), np.arange(0, len(x), 7)), 3),
        (datashader_rs.Selection(len(x)), 5),
    ]
    for sel, label in edits:
        assert pts.assign_label(sel, label) >= 0
        datashader_rs.assign_label(labels, sel, label)
        np.testing.assert_array_equal(pts.read_codes(), labels)
        np.testing.assert_array_equal(pts.count_cat(10, *args), datashader_rs.points_count_cat(x, y, labels, 10, *args))
    assert set(np.unique(labels)) == {0, 3}
    with pytest.raises(ValueError):
        pts.assign_label(datashader_rs.Selection(len(x) + 1), 1)
    with pytest.raises(ValueError, match="codes"):
        dg.Points(x, y).assign_label(datashader_rs.Selection(len(x)), 1)
    assert dg.Points(x, y).read_codes() is None


def test_resident_points_serve_many_views(data, points):
    """Zooming and panning reuse the upload; each view matches core on its own canvas. The
    points have values, so count counts the non-NaN ones, as core does."""
    x, y, v, _ = data
    rng = np.random.default_rng(3)
    for _ in range(6):
        x0, x1 = np.sort(rng.uniform(*X_RANGE, 2))
        y0, y1 = np.sort(rng.uniform(*Y_RANGE, 2))
        w, h = (int(a) for a in rng.integers(1, 300, 2))
        view = ((x0, x1), (y0, y1), w, h)
        want = datashader_rs.points_aggregate(x, y, *view, "count", values=v)
        got = points.aggregate(*view, "count")
        # These views have arbitrary edges, so allow the points within float32 rounding of
        # one to move; totals stay exact.
        assert got.sum() == pytest.approx(want.sum(), abs=4)
        assert np.abs(got.astype(np.int64) - want).sum() <= 2e-5 * len(x) + 4


def test_random_points_close_to_core():
    rng = np.random.default_rng(5)
    n = 500_000
    x = rng.normal(0.3, 0.2, n)
    y = rng.uniform(-1, 1, n)
    want = datashader_rs.points_aggregate(x, y, (0.0, 1.0), (-1.0, 1.0), 640, 480, "count")
    got = dg.points_aggregate(x, y, (0.0, 1.0), (-1.0, 1.0), 640, 480, "count")
    diff = np.abs(got.astype(np.int64) - want).sum()
    # Each misplaced point changes two cells; about 1 in 4e4 lies within float32 rounding of
    # an edge at this scale.
    assert got.sum() == want.sum()
    assert diff <= 1e-4 * n, diff


def test_deep_zoom_far_from_origin():
    """2e5 points over x 500000..500001 plus one at x = 0, the data minimum and so the
    float32 origin, binned into 800 columns over the narrow window. With plain float32 offsets
    the window has about 33 representable values; the residuals restore every bin."""
    n, bins = 200_000, 800
    i = np.arange(n)
    x = np.concatenate([500_000.0 + ((i % bins) + 0.5) / bins, [0.0]])
    y = np.concatenate([(i % 7 + 0.5) / 7, [0.5]])
    view = ((500_000.0, 500_001.0), (0.0, 1.0), bins, 7)
    want = datashader_rs.points_aggregate(x, y, *view, "count")
    got = dg.points_aggregate(x, y, *view, "count")
    assert np.count_nonzero(want.sum(axis=0)) == bins
    np.testing.assert_array_equal(got, want)


def test_float32_inputs_and_timings(data):
    x, y, v = (a.astype(np.float32) for a in data[:3])
    pts = dg.Points(x, y, values=v)
    assert len(pts) == len(x) and pts.has_values and not pts.has_codes
    assert pts.upload_seconds > 0
    grid, t = pts.aggregate(X_RANGE, Y_RANGE, W, H, "max", timings=True)
    assert grid.shape == (H, W)
    assert {"aggregate", "readback", "kernel"} <= set(t)
    _, t = dg.points_aggregate(x, y, X_RANGE, Y_RANGE, 8, 8, "count", timings=True)
    assert set(t) >= {"upload", "aggregate", "readback"}


def test_errors(data, points):
    x, y, v, codes = data
    with pytest.raises(TypeError):
        dg.Points(np.arange(len(x)), y)
    with pytest.raises(TypeError):
        dg.Points(x, y.astype(np.float32))
    with pytest.raises(ValueError):
        dg.Points(x, y[:-1])
    with pytest.raises(ValueError):
        dg.Points(x, y).aggregate(X_RANGE, Y_RANGE, 8, 8, "mean")
    with pytest.raises(ValueError):
        dg.Points(x, y).count_cat(4, X_RANGE, Y_RANGE, 8, 8)
    with pytest.raises(ValueError):
        points.aggregate(X_RANGE, Y_RANGE, 8, 8, "median")
    with pytest.raises(ValueError):
        points.aggregate((1.0, 0.0), Y_RANGE, 8, 8)
    with pytest.raises(ValueError):
        points.count_cat(dg.MAX_CATEGORIES + 1, X_RANGE, Y_RANGE, 8, 8)


def test_empty_points():
    e = np.empty(0)
    got = dg.points_aggregate(e, e, (0, 1), (0, 1), 4, 3, "mean", values=e)
    assert got.shape == (3, 4) and np.isnan(got).all()
    assert dg.points_aggregate(e, e, (0, 1), (0, 1), 4, 3, "count").sum() == 0


def test_memory_limit_refuses_before_allocating(data):
    x, y, _, _ = data
    old = dg.memory_limit()
    before = dg.device_info()["allocated"]
    try:
        assert dg.memory_limit(1 << 10) == 1 << 10
        assert dg.device_info()["memory_limit"] == 1 << 10
        with pytest.raises(ValueError, match="limit"):
            dg.Points(x, y)
        assert dg.device_info()["allocated"] == before
    finally:
        dg.memory_limit(old)
    assert dg.memory_limit() == old


def test_server_backend_keeps_columns_resident(data):
    from datashader_rs import server

    x, y, v, codes = data
    assert "gpu" in server.backends()
    cat = pd.Categorical.from_codes(np.where(codes < 0, -1, codes % 8), categories=list("abcdefgh"))
    cols = {"v": v, "cat": cat}
    gpu = server.AggregationService(x, y, cols, backend="gpu")
    cpu = server.AggregationService(x, y, cols)
    view = {"x_range": X_RANGE, "y_range": Y_RANGE, "width": W, "height": H}
    for reduction, column in [("count", None), ("mean", "v"), ("max", "v"), ("count_cat", "cat")]:
        req = {**view, "reduction": reduction, "column": column}
        _assert_matches(gpu.aggregate(req), cpu.aggregate(req), reduction)
    before = len(dg._resident_cache)
    resident = dg._resident(gpu.x, gpu.y, values=gpu._values["v"])
    gpu.aggregate({**view, "reduction": "sum", "column": "v"})
    assert dg._resident(gpu.x, gpu.y, values=gpu._values["v"]) is resident
    assert len(dg._resident_cache) == before
    mask = np.arange(len(x)) % 3 == 0
    req = {**view, "reduction": "count"}
    np.testing.assert_array_equal(gpu.aggregate(req, mask=mask), cpu.aggregate(req, mask=mask))


@pytest.mark.parametrize("kind", ["predominance", "entropy"])
def test_server_backend_summaries_on_the_device(data, kind):
    from datashader_rs import server, summary

    x, y, _, codes = data
    cat = pd.Categorical.from_codes(np.where(codes < 0, -1, codes % 8), categories=list("abcdefgh"))
    gpu = server.AggregationService(x, y, {"cat": cat}, backend="gpu")
    cpu = server.AggregationService(x, y, {"cat": cat})
    req = {
        "x_range": X_RANGE,
        "y_range": Y_RANGE,
        "width": W,
        "height": H,
        "reduction": "count_cat",
        "column": "cat",
        "summary": kind,
    }
    got, want = gpu.aggregate(req), cpu.aggregate(req)
    assert isinstance(got, server.CategorySummary) and got.ncat == want.ncat == 8
    assert got.reduction == want.reduction
    expected = summary(cpu.aggregate({**req, "summary": None}), kind)
    np.testing.assert_array_equal(want.data, expected)
    if kind == "predominance":
        np.testing.assert_array_equal(got.data, expected)
    else:
        np.testing.assert_array_equal(got.data[0], expected[0])
        diff = np.abs(got.data[1].astype(np.int64) - expected[1].astype(np.int64))
        assert diff.max() <= 1
    # A mask goes through the count_cat kernel and is summarized on the CPU.
    mask = np.arange(len(x)) % 3 == 0
    np.testing.assert_array_equal(gpu.aggregate(req, mask=mask).data, cpu.aggregate(req, mask=mask).data)


def test_server_backend_evicts_before_hitting_the_memory_limit():
    """Each value column is its own resident upload; once those fill the memory limit, a new
    column evicts older uploads instead of failing."""
    from datashader_rs import server

    rng = np.random.default_rng(2)
    n = 200_000
    x, y = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    cols = {f"v{i}": rng.uniform(0, 1, n).astype(np.float32).astype(np.float64) for i in range(6)}
    gpu = server.AggregationService(x, y, cols, backend="gpu")
    cpu = server.AggregationService(x, y, cols)
    view = {"x_range": (0, 1), "y_range": (0, 1), "width": 32, "height": 32}
    old = dg.memory_limit()
    dg._resident_cache.clear()
    try:
        gpu.aggregate({**view, "reduction": "sum", "column": "v0"})
        # Room for about two uploads: the cache must evict, not just trim after uploading.
        dg.memory_limit(int(dg.device_info()["allocated"] * 2.5))
        for name in cols:
            req = {**view, "reduction": "sum", "column": name}
            _assert_matches(gpu.aggregate(req), cpu.aggregate(req), "sum")
    finally:
        dg._resident_cache.clear()
        dg.memory_limit(old)


def test_server_backend_with_origin(data):
    """With an origin the gpu backend bins the float32 offsets like the cpu backend, which
    follows datashader.js."""
    from datashader_rs import server

    x, y, v, codes = data
    cat = pd.Categorical.from_codes(np.where(codes < 0, -1, codes % 8), categories=list("abcdefgh"))
    cols = {"v": v, "cat": cat}
    for origin in ["min", (X_RANGE[0] - 7.25, Y_RANGE[0] + 3.5)]:
        gpu = server.AggregationService(x, y, cols, backend="gpu", origin=origin)
        cpu = server.AggregationService(x, y, cols, origin=origin)
        view = {"x_range": X_RANGE, "y_range": Y_RANGE, "width": W, "height": H}
        for reduction, column in [
            ("count", None),
            ("mean", "v"),
            ("min", "v"),
            ("count_cat", "cat"),
        ]:
            req = {**view, "reduction": reduction, "column": column}
            _assert_matches(gpu.aggregate(req), cpu.aggregate(req), reduction)
    explicit = dg.Points(x.astype(np.float32), y.astype(np.float32), origin=(1.0, 2.0))
    assert explicit.origin == (1.0, 2.0)
    with pytest.raises(ValueError, match="not finite"):
        dg.Points(x, y, origin=(np.nan, 0.0))


def test_resident_cache_evicts_entry_when_source_arrays_are_freed(monkeypatch):
    import gc

    class StubPoints:
        def __init__(self, x, y, values=None, codes=None, origin=None):
            self.nbytes = x.nbytes + y.nbytes

    monkeypatch.setattr(dg, "Points", StubPoints)
    dg._resident_cache.clear()
    try:
        keep_x = np.arange(100, dtype=np.float32)
        keep_y = np.arange(100, dtype=np.float32)
        live = dg._resident(keep_x, keep_y, origin=(0.0, 0.0))

        def upload_transient():
            tx = np.arange(100, dtype=np.float32)
            ty = np.arange(100, dtype=np.float32)
            dg._resident(tx, ty, origin=(0.0, 0.0))

        for _ in range(3):
            upload_transient()
        gc.collect()
        assert len(dg._resident_cache) == 1
        assert dg._resident(keep_x, keep_y, origin=(0.0, 0.0)) is live

        del keep_x, keep_y, live
        gc.collect()
        assert len(dg._resident_cache) == 0
    finally:
        dg._resident_cache.clear()
