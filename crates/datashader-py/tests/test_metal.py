"""Compare the Metal kernels against datashader.

The GPU maps pixels in float32 while datashader uses float64, so a point that lies within
float32 rounding of a bin edge or range bound may land elsewhere. `ambiguous` finds exactly
those points. Tests assert that count grids differ by at most two cells per ambiguous point
(one point moving changes two cells), and exactly when there are none.
"""

import os

import datashader as ds
import numpy as np
import pandas as pd
import pytest

dm = pytest.importorskip("datashader_rs.metal", exc_type=ImportError)


def _metal_skip_reason():
    if not dm.is_available():
        return "no Metal device"
    # Virtualised macOS (GitHub's macOS runners) exposes an "Apple Paravirtual device" that
    # cannot be relied on for these kernels; DATASHADER_RS_TEST_METAL=1 runs the tests anyway.
    forced = os.environ.get("DATASHADER_RS_TEST_METAL") == "1"
    if "Paravirtual" in dm.device_info()["name"] and not forced:
        return "paravirtual Metal device"
    return None


_SKIP = _metal_skip_reason()
pytestmark = pytest.mark.skipif(_SKIP is not None, reason=_SKIP or "")

WIDTH, HEIGHT = 37, 23
X_RANGE = (-3.3, 7.1)
Y_RANGE = (10.0, 12.5)
REDUCTIONS = ["count", "sum", "min", "max", "mean"]
STRATEGIES = ["global", "tg", "private", "tiled", "global:groups=1", "tiled:groups=3"]


def reference(x, y, v, reduction, width=WIDTH, height=HEIGHT, x_range=X_RANGE, y_range=Y_RANGE):
    df = pd.DataFrame({"x": x, "y": y, "v": v})
    agg = {
        "count": ds.count(),
        "count_values": ds.count("v"),
        "sum": ds.sum("v"),
        "min": ds.min("v"),
        "max": ds.max("v"),
        "mean": ds.mean("v"),
    }[reduction]
    cvs = ds.Canvas(width, height, x_range=x_range, y_range=y_range)
    return cvs.points(df, "x", "y", agg=agg).values


def ambiguous(x, y, width=WIDTH, height=HEIGHT, x_range=X_RANGE, y_range=Y_RANGE):
    """Points whose float64 pixel position is within float32 rounding of a bin edge or bound."""
    amb = np.zeros(len(x), dtype=bool)
    for v, (lo, hi), n in ((x, x_range, width), (y, y_range, height)):
        s = n / (hi - lo)
        with np.errstate(invalid="ignore"):
            f = (v - lo) * s
            # Covers f32 rounding of v, of v - lo, and of the scaled product (8x margin).
            tol = 2.0**-21 * (np.abs(v) * s + np.abs(v - lo) * s + n)
            near_edge = np.abs(f - np.round(f)) < tol
            # Points exactly on a bound are safe: equal bounds compare equal after rounding and
            # the clamp folds the upper bound into the last bin.
            amb |= near_edge & (v != lo) & (v != hi)
    return amb


def make_random(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(X_RANGE[0] - 1, X_RANGE[1] + 1, n)
    y = rng.uniform(Y_RANGE[0] - 1, Y_RANGE[1] + 1, n)
    v = rng.normal(size=n)
    for arr in (x, y, v):
        arr[rng.choice(n, n // 20, replace=False)] = np.nan
    return x, y, v


def make_centers(n=20_000, seed=3):
    """Points jittered around bin centers, so none is near an edge."""
    rng = np.random.default_rng(seed)
    px, py = rng.integers(0, WIDTH, n), rng.integers(0, HEIGHT, n)
    x = X_RANGE[0] + (px + rng.uniform(0.2, 0.8, n)) * (X_RANGE[1] - X_RANGE[0]) / WIDTH
    y = Y_RANGE[0] + (py + rng.uniform(0.2, 0.8, n)) * (Y_RANGE[1] - Y_RANGE[0]) / HEIGHT
    v = rng.normal(size=n)
    v[rng.choice(n, n // 20, replace=False)] = np.nan
    return x, y, v


def make_bounds(n=1000, seed=4):
    """Points on both bounds and clearly outside (a tenth of the range away)."""
    rng = np.random.default_rng(seed)
    wx, wy = X_RANGE[1] - X_RANGE[0], Y_RANGE[1] - Y_RANGE[0]
    x = np.concatenate(
        [
            np.full(n, X_RANGE[1]),
            np.full(n, X_RANGE[0]),
            rng.uniform(*X_RANGE, 2 * n),
            [X_RANGE[1] + 0.1 * wx, X_RANGE[0] - 0.1 * wx, X_RANGE[1], X_RANGE[0]],
            rng.uniform(*X_RANGE, 4),
        ]
    )
    y = np.concatenate(
        [
            rng.uniform(*Y_RANGE, 2 * n),
            np.full(n, Y_RANGE[1]),
            np.full(n, Y_RANGE[0]),
            [Y_RANGE[0] + 0.5, Y_RANGE[0] + 0.5, Y_RANGE[1], Y_RANGE[0]],
            [Y_RANGE[1] + 0.1 * wy, Y_RANGE[0] - 0.1 * wy, Y_RANGE[1] + 0.2, Y_RANGE[0] - 0.2],
        ]
    )
    v = rng.integers(-5, 6, len(x)).astype("float64")
    return x, y, v


def make_outside(n=100, seed=2):
    rng = np.random.default_rng(seed)
    return rng.uniform(100, 200, n), rng.uniform(100, 200, n), rng.normal(size=n)


def make_empty():
    e = np.empty(0)
    return e, e.copy(), e.copy()


def run(x, y, v, reduction, **kw):
    kw.setdefault("strategy", "global")
    return dm.points_aggregate(
        x,
        y,
        X_RANGE,
        Y_RANGE,
        kw.pop("width", WIDTH),
        kw.pop("height", HEIGHT),
        reduction,
        None if reduction == "count" else v,
        **kw,
    )


def check_values(got, want, reduction, x, y, v):
    """Count exactly, min and max exactly up to float32 rounding, sum and mean to a tolerance."""
    assert got.shape == want.shape
    assert np.array_equal(np.isnan(got), np.isnan(want))
    if reduction == "count":
        assert np.array_equal(got, want)
        return
    ok = ~np.isnan(want)
    if reduction in ("min", "max"):
        # The inputs are rounded to float32 once, so the extremum is the rounded extremum.
        assert np.array_equal(got[ok], want[ok].astype(np.float32).astype(np.float64))
        return
    # Cancellation makes a plain relative error meaningless, so scale by the cell's sum of |v|.
    scale = reference(x, y, np.abs(v), "sum")
    if reduction == "mean":
        scale = scale / reference(x, y, v, "count_values").clip(1)
    assert np.all(np.abs(got[ok] - want[ok]) <= 2e-6 * scale[ok] + 1e-30)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("data", [make_random, make_centers, make_bounds])
def test_count_within_edge_tolerance(data, strategy):
    x, y, v = data()
    want = reference(x, y, v, "count")
    got = run(x, y, v, "count", strategy=strategy)
    assert got.dtype == np.uint32 and got.shape == (HEIGHT, WIDTH)
    allowed = 2 * int(ambiguous(x, y).sum())
    diff = int(np.abs(got.astype(np.int64) - want.astype(np.int64)).sum())
    assert diff <= allowed, (diff, allowed)
    if data is make_centers:
        assert allowed == 0
        assert diff == 0


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("strategy", ["global", "tg"])
@pytest.mark.parametrize("data", [make_random, make_centers, make_bounds])
def test_reductions_match_datashader(data, strategy, reduction):
    x, y, v = data()
    keep = ~ambiguous(x, y)
    x, y, v = x[keep], y[keep], v[keep]
    got = run(x, y, v, reduction, strategy=strategy)
    check_values(got, reference(x, y, v, reduction), reduction, x, y, v)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_count_with_values_skips_nan(strategy):
    x, y, v = make_centers()
    got = dm.points_aggregate(x, y, X_RANGE, Y_RANGE, WIDTH, HEIGHT, "count", v, strategy=strategy)
    assert np.array_equal(got, reference(x, y, v, "count_values"))
    assert got.sum() == np.isfinite(v).sum()


def test_upper_bound_folds_into_last_bin():
    x = np.array([X_RANGE[1], X_RANGE[1], X_RANGE[0], X_RANGE[1] + 1.0])
    y = np.array([Y_RANGE[1], Y_RANGE[0], Y_RANGE[1], Y_RANGE[0]])
    for mapping in ("offset", "gpu_offset", "f32"):
        got = dm.points_aggregate(x, y, X_RANGE, Y_RANGE, WIDTH, HEIGHT, "count", mapping=mapping)
        assert got[HEIGHT - 1, WIDTH - 1] == 1
        assert got[0, WIDTH - 1] == 1
        assert got[HEIGHT - 1, 0] == 1
        assert got.sum() == 3


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("data", [make_outside, make_empty])
def test_no_points_in_range(data, reduction):
    x, y, v = data()
    got = run(x, y, v, reduction)
    want = reference(x, y, v, reduction) if len(x) else None
    if reduction == "count":
        assert got.dtype == np.uint32
        assert not got.any()
    else:
        assert got.dtype == np.float64
        assert np.isnan(got).all()
    if want is not None:
        assert np.array_equal(got, want, equal_nan=True)
    assert got.shape == (HEIGHT, WIDTH)


@pytest.mark.parametrize("mapping", ["offset", "gpu_offset", "f32"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mappings_and_input_dtypes(dtype, mapping):
    x, y, v = make_random()
    x, y, v = (a.astype(dtype) for a in (x, y, v))
    # Compare against datashader on the same (possibly float32-rounded) numbers.
    xd, yd, vd = (a.astype(np.float64) for a in (x, y, v))
    got = run(x, y, v, "count", mapping=mapping)
    diff = int(np.abs(got.astype(np.int64) - reference(xd, yd, vd, "count").astype(np.int64)).sum())
    assert diff <= 2 * int(ambiguous(xd, yd).sum())
    keep = ~ambiguous(xd, yd)
    got = run(x[keep], y[keep], v[keep], "mean", mapping=mapping)
    check_values(
        got, reference(xd[keep], yd[keep], vd[keep], "mean"), "mean", xd[keep], yd[keep], vd[keep]
    )


@pytest.mark.parametrize(
    ("width", "height"),
    [(1, 1), (1, 5000), (5000, 1), (129, 65), (100, 100), (64, 128), (1000, 700)],
)
def test_strategies_agree_exactly(width, height):
    """Every strategy bins with the same float32 arithmetic, so counts match exactly."""
    rng = np.random.default_rng(width * 7 + height)
    n = 300_000
    # Blobs plus a hot cell and a uniform background.
    x = np.concatenate(
        [rng.normal(2, 0.3, n // 2), np.full(n // 4, 1.0), rng.uniform(-3, 7, n // 4)]
    )
    y = np.concatenate(
        [rng.normal(11, 0.2, n // 2), np.full(n // 4, 11.0), rng.uniform(10, 12.5, n // 4)]
    )
    base = dm.points_aggregate(x, y, X_RANGE, Y_RANGE, width, height, "count", strategy="global")
    assert base.sum() > 0
    for strategy in ("tg", "tiled", "private", "tiled:groups=7", "global:groups=5"):
        got = dm.points_aggregate(x, y, X_RANGE, Y_RANGE, width, height, "count", strategy=strategy)
        assert np.array_equal(got, base), strategy


def test_float32_inputs_match_float64_conversion():
    x, y, v = make_random()
    a = dm.points_aggregate(x, y, X_RANGE, Y_RANGE, WIDTH, HEIGHT, "sum", v, mapping="f32")
    b = dm.points_aggregate(
        x.astype(np.float32), y.astype(np.float32), X_RANGE, Y_RANGE, WIDTH, HEIGHT, "sum",
        v.astype(np.float32), mapping="f32",
    )  # fmt: skip
    # Same float32 inputs, but atomic float adds run in a different order each time.
    ok = ~np.isnan(a)
    assert np.array_equal(ok, ~np.isnan(b))
    assert np.allclose(a[ok], b[ok], rtol=0, atol=1e-3)


def test_zero_copy_aligned_arrays():
    n = 100_001
    rng = np.random.default_rng(5)
    arrays = []
    for _ in range(3):
        a = dm.aligned_empty(n, np.float32)
        a[:] = rng.random(n, dtype=np.float32)
        arrays.append(a)
    x, y, v = arrays
    assert x.ctypes.data % dm.PAGE == 0
    r = ((0.0, 1.0), (0.0, 1.0), 64, 64)
    got, t = dm.points_aggregate(x, y, *r[:2], *r[2:], "count", mapping="f32", timings=True)
    assert t["inputs"] == ["zero_copy", "zero_copy"]
    want, t2 = dm.points_aggregate(
        x.copy(), y.copy(), *r[:2], *r[2:], "count", mapping="f32", timings=True
    )
    assert t2["inputs"] == ["copied", "copied"]
    assert np.array_equal(got, want)
    # Offset mapping shifts the data, so it cannot use the arrays in place.
    _, t3 = dm.points_aggregate(x, y, *r[:2], *r[2:], "count", mapping="offset", timings=True)
    assert t3["inputs"] == ["copied", "copied"]
    got = dm.points_aggregate(x, y, *r[:2], *r[2:], "mean", v, mapping="gpu_offset")
    assert np.isfinite(got).all()
    # A view into the middle is not page aligned and is copied.
    _, t4 = dm.points_aggregate(x[1:], y[1:], *r[:2], *r[2:], "count", mapping="f32", timings=True)
    assert t4["inputs"] == ["copied", "copied"]


@pytest.mark.parametrize("mapping", ["offset", "gpu_offset", "f32"])
def test_gpu_points_repeated_views(mapping):
    """One upload serves many views; data sits far from the origin, which stresses float32."""
    rng = np.random.default_rng(6)
    n = 200_000
    x = rng.normal(500.0, 3.0, n)
    y = rng.normal(-20.0, 1.0, n)
    v = rng.random(n)
    views = [
        ((490.0, 510.0), (-25.0, -15.0), 200, 100),
        ((497.0, 503.0), (-22.0, -18.0), 600, 600),
        ((499.0, 501.0), (-21.0, -19.0), 64, 64),
    ]
    # Drop what is ambiguous in any view so the comparison can be exact for counts.
    keep = np.ones(n, dtype=bool)
    for xr, yr, w, h in views:
        keep &= ~ambiguous(x, y, w, h, xr, yr)
    x, y, v = x[keep], y[keep], v[keep]
    assert keep.mean() > 0.9

    pts = dm.GpuPoints(x, y, v, mapping=mapping)
    assert len(pts) == len(x)
    for xr, yr, w, h in views:
        for red in REDUCTIONS:
            got, t = pts.aggregate(xr, yr, w, h, red, timings=True)
            assert t["upload"] == 0
            want = reference(x, y, v, red, w, h, xr, yr)
            assert got.shape == want.shape
            assert np.array_equal(np.isnan(got), np.isnan(want))
            ok = ~np.isnan(want)
            if red == "count":
                assert np.array_equal(got, want)
            elif red in ("min", "max"):
                assert np.array_equal(got[ok], want[ok].astype(np.float32).astype(np.float64))
            else:
                # Positive values: a plain relative tolerance is meaningful.
                assert np.allclose(got[ok], want[ok], rtol=1e-5, atol=0)


def test_errors():
    x = np.zeros(4)
    with pytest.raises(ValueError, match="unknown reduction"):
        dm.points_aggregate(x, x, (0, 1), (0, 1), 4, 4, "median")
    with pytest.raises(RuntimeError, match="requires values"):
        dm.points_aggregate(x, x, (0, 1), (0, 1), 4, 4, "mean")
    with pytest.raises(ValueError, match="length"):
        dm.points_aggregate(x, x[:2], (0, 1), (0, 1), 4, 4, "count")
    with pytest.raises(RuntimeError, match="invalid range"):
        dm.points_aggregate(x, x, (1, 1), (0, 1), 4, 4, "count")
    with pytest.raises(ValueError, match="unknown strategy"):
        dm.points_aggregate(x, x, (0, 1), (0, 1), 4, 4, "count", strategy="fast")
    with pytest.raises(TypeError):
        dm.points_aggregate(x.astype(np.int64), x, (0, 1), (0, 1), 4, 4, "count")


def test_memory_guard_raises_value_error():
    x = np.random.default_rng(0).random(1_000_000)
    old = dm.memory_limit()
    try:
        dm.memory_limit(1 << 20)
        with pytest.raises(ValueError, match="memory limit"):
            dm.points_aggregate(x, x, (0, 1), (0, 1), 10, 10, "count")
        with pytest.raises(ValueError, match="memory limit"):
            dm.GpuPoints(x, x)
        # The canvas alone can exceed the limit.
        dm.memory_limit(1 << 12)
        with pytest.raises(ValueError, match="memory limit"):
            dm.points_aggregate(x[:10], x[:10], (0, 1), (0, 1), 100, 100, "count")
    finally:
        dm.memory_limit(old)
    assert dm.points_aggregate(x[:10], x[:10], (0, 1), (0, 1), 10, 10, "count").sum() == 10


@pytest.mark.parametrize("strategy", ["global", "tg", "tiled", "private"])
@pytest.mark.parametrize("reduction", ["count", "mean", "min"])
def test_chunked_submissions_match_single(strategy, reduction):
    """Splitting into several command buffers must not change the result."""
    x, y, v = make_centers(50_000)
    wh = (60, 60) if strategy == "private" else (300, 200)
    args = (x, y, X_RANGE, Y_RANGE, *wh, reduction, None if reduction == "count" else v)
    old = dm.chunk_points()
    try:
        dm.chunk_points(2**25)
        whole = dm.points_aggregate(*args, strategy=strategy)
        dm.chunk_points(7_001)
        parts = dm.points_aggregate(*args, strategy=strategy)
    finally:
        dm.chunk_points(old)
    if reduction == "mean":
        # Signed values cancel, so compare absolutely against the value scale (|v| ~ 1).
        assert np.allclose(parts, whole, rtol=0, atol=1e-5, equal_nan=True)
    else:
        assert np.array_equal(parts, whole, equal_nan=True)
