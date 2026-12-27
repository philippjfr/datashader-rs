"""Parity, edge-case and HoloViews integration tests for 1D downsampling."""

import importlib
import os
import sys

import datashader_rs as dsr
import datashader_rs.holoviews as dshv
import numpy as np
import pandas as pd
import pytest


def _reference(module: str):
    """Import a reference implementation; CI sets DATASHADER_RS_REQUIRE_REFERENCES so they never skip."""
    if os.environ.get("DATASHADER_RS_REQUIRE_REFERENCES"):
        return importlib.import_module(module)
    return pytest.importorskip(module)


def _call_real_hv_numpy_lttb(monkeypatch, x, y, n_out):
    """Invoke HoloViews' actual pure-numpy `_lttb` path with `tsdownsample` disabled."""
    hv_ds = _reference("holoviews.operation.downsample")
    monkeypatch.setitem(sys.modules, "tsdownsample", None)
    return hv_ds._lttb(x, y, n_out)


DTYPE_PAIRS = [
    (np.float64, np.float64),
    (np.float32, np.float32),
    (np.float32, np.float64),
    (np.float64, np.float32),
]


@pytest.mark.parametrize(("x_dtype", "y_dtype"), DTYPE_PAIRS)
@pytest.mark.parametrize("n_out", [3, 10, 50, 200])
def test_lttb_matches_holoviews_numpy(monkeypatch, x_dtype, y_dtype, n_out):
    rng = np.random.default_rng(42)
    n = 10_000
    # Offset x so float32 bucket means and areas round differently from float64.
    x = (1e6 + np.cumsum(rng.exponential(size=n))).astype(x_dtype)
    y = rng.normal(size=n).astype(y_dtype)

    got = dsr.lttb(x, y, n_out)
    want = _call_real_hv_numpy_lttb(monkeypatch, x, y, n_out)
    assert got.dtype == np.int64
    np.testing.assert_array_equal(got, want)

    # Implicit x matches HoloViews with a float64 arange.
    got_imp = dsr.lttb(None, y, n_out)
    want_imp = _call_real_hv_numpy_lttb(monkeypatch, np.arange(n, dtype=np.float64), y, n_out)
    np.testing.assert_array_equal(got_imp, want_imp)


LTTB_PRECISION_CASES = [
    (np.arange(10.0), np.arange(10.0) * 0.1, 4, [0, 4, 6, 9]),
    (
        (1e7 + np.arange(6)).astype(np.float32),
        np.sin(np.arange(6)).astype(np.float32),
        4,
        [0, 2, 3, 5],
    ),
    (
        np.float32([22000004, 22000004, 22000004, 22000008, 22000012, 22000012, 22000012, 22000016, 22000018]),
        np.float32([-0.537, 0.581, 0.365, 0.294, 0.028, 0.547, -0.736, -0.163, -0.482]),
        5,
        [0, 1, 3, 6, 8],
    ),
    (
        np.float32([4000001, 4000003, 4000006, 4000009, 4000012, 4000014, 4000017, 4000018, 4000021, 4000023]),
        np.array([0.438, 0.199, -0.675, -1.392, -0.226, -0.875, 1.001, 0.144, 0.782, 0.135]),
        5,
        [0, 2, 3, 6, 9],
    ),
    (
        np.arange(4000002.0, 4000008.0),
        np.float32([-1.436, -1.777, -1.621, -0.551, 1.03, 0.174]),
        5,
        [0, 1, 2, 3, 5],
    ),
    (np.arange(10.0), np.array([0.0, 0, 0, 0, 0, 1e16, 1, -1e16, 1, 0]), 4, [0, 4, 5, 9]),
    (np.arange(10.0), np.sin(np.arange(10.0)), 8, [0, 1, 2, 3, 5, 6, 7, 9]),
]


@pytest.mark.parametrize(("x", "y", "n_out", "expected"), LTTB_PRECISION_CASES)
def test_lttb_precision_goldens(monkeypatch, x, y, n_out, expected):
    # The same fixtures are goldens in datashader-core and the JS and WASM Node tests.
    np.testing.assert_array_equal(dsr.lttb(x, y, n_out), expected)
    np.testing.assert_array_equal(_call_real_hv_numpy_lttb(monkeypatch, x, y, n_out), expected)


def test_mixed_precision_bins_follow_x_dtype():
    tsd = _reference("tsdownsample")
    # Same fixture as the JS and WASM suites: promoting x to float64 would give [0, 1, 2, 4].
    x = np.float32([1, 1.1, 1.2, 1.3, 1.4])
    y = np.arange(5.0)
    np.testing.assert_array_equal(dsr.minmax(x, y, 4), [0, 2, 3, 4])
    np.testing.assert_array_equal(tsd.MinMaxDownsampler().downsample(x, y, n_out=4), [0, 2, 3, 4])
    np.testing.assert_array_equal(dsr.PreparedX(x).downsample(y, 4, algorithm="minmax"), [0, 2, 3, 4])


@pytest.mark.parametrize("algorithm", ["lttb", "minmax", "m4", "minmax-lttb"])
def test_tight_gap_budget_keeps_drawable_segments(algorithm):
    x = np.arange(1200.0)
    y = np.sin(x)
    y[99::100] = np.nan
    for n_out in (3, 5, 20, 40, 100):
        idx = dsr.downsample(x, y, n_out, algorithm=algorithm)
        assert len(idx) <= n_out
        finite = ~np.isnan(y[idx])
        pairs = np.flatnonzero(finite[:-1] & finite[1:])
        for p in pairs:
            assert not np.isnan(y[idx[p] : idx[p + 1] + 1]).any(), "segment bridges a gap"
        assert len(pairs) >= min((n_out + 1) // 3, 12)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("parallel", [False, True])
def test_minmax_m4_minmax_lttb_match_tsdownsample(dtype, parallel):
    tsd = _reference("tsdownsample")
    rng = np.random.default_rng(123)
    n = 80_000
    # Skewed x so x-based binning differs from equal-index binning.
    x = np.cumsum(rng.exponential(size=n) ** 2).astype(dtype)
    y = rng.normal(size=n).astype(dtype)

    for n_out in [20, 100, 400]:
        got_mm = dsr.minmax(x, y, n_out, parallel=parallel)
        want_mm = tsd.MinMaxDownsampler().downsample(x, y, n_out=n_out, parallel=parallel)
        assert got_mm.dtype == np.int64
        np.testing.assert_array_equal(got_mm, want_mm)

        got_mm_imp = dsr.minmax(None, y, n_out, parallel=parallel)
        want_mm_imp = tsd.MinMaxDownsampler().downsample(y, n_out=n_out, parallel=parallel)
        np.testing.assert_array_equal(got_mm_imp, want_mm_imp)

        got_m4 = dsr.m4(x, y, n_out, parallel=parallel)
        want_m4 = tsd.M4Downsampler().downsample(x, y, n_out=n_out, parallel=parallel)
        np.testing.assert_array_equal(got_m4, want_m4)

        got_m4_imp = dsr.m4(None, y, n_out, parallel=parallel)
        want_m4_imp = tsd.M4Downsampler().downsample(y, n_out=n_out, parallel=parallel)
        np.testing.assert_array_equal(got_m4_imp, want_m4_imp)

        for ratio in [2, 4]:
            got_mml = dsr.minmax_lttb(x, y, n_out, minmax_ratio=ratio, parallel=parallel)
            want_mml = tsd.MinMaxLTTBDownsampler().downsample(x, y, n_out=n_out, minmax_ratio=ratio, parallel=parallel)
            np.testing.assert_array_equal(got_mml, want_mml)

            got_mml_imp = dsr.minmax_lttb(None, y, n_out, minmax_ratio=ratio, parallel=parallel)
            want_mml_imp = tsd.MinMaxLTTBDownsampler().downsample(y, n_out=n_out, minmax_ratio=ratio, parallel=parallel)
            np.testing.assert_array_equal(got_mml_imp, want_mml_imp)


def _offset_series(n, f):
    i = np.arange(float(n))
    return 1.7e12 + i, f(i)


OFFSET_GOLDENS = [
    # tsdownsample 0.1.5.1 MinMaxLTTBDownsampler, minmax_ratio=4. Epoch-scale x and offset y,
    # where an expanded triangle area cancels and picks other rows.
    (13, lambda i: 1e5 + np.sin(i), 4, [0, 5, 8, 12]),
    (
        400,
        lambda i: 1e5 + np.sin(0.37 * i) + 0.5 * np.sin(0.051 * i),
        20,
        [0, 4, 38, 47, 72, 98, 123, 131, 157, 183, 208, 233, 242, 267, 293, 318, 329, 369, 378, 399],
    ),
]


@pytest.mark.parametrize(("n", "f", "n_out", "expected"), OFFSET_GOLDENS)
@pytest.mark.parametrize("parallel", [False, True])
def test_minmax_lttb_offset_goldens(n, f, n_out, expected, parallel):
    x, y = _offset_series(n, f)
    np.testing.assert_array_equal(dsr.minmax_lttb(x, y, n_out, minmax_ratio=4, parallel=parallel), expected)
    np.testing.assert_array_equal(dsr.minmax_lttb(None, y, n_out, minmax_ratio=4, parallel=parallel), expected)
    np.testing.assert_array_equal(
        dsr.PreparedX(x).downsample(y, n_out, algorithm="minmax-lttb", minmax_ratio=4), expected
    )


def test_minmax_lttb_matches_tsdownsample_on_offset_data():
    tsd = _reference("tsdownsample")
    rng = np.random.default_rng(5)
    n = 10_000
    x = 1.7e12 + np.cumsum(rng.uniform(0.5, 1.5, n))
    y = 1e5 + np.cumsum(rng.normal(size=n))
    for n_out in (20, 100):
        want = tsd.MinMaxLTTBDownsampler().downsample(x, y, n_out=n_out)
        np.testing.assert_array_equal(dsr.minmax_lttb(x, y, n_out), want)


def test_serial_parallel_agreement():
    rng = np.random.default_rng(7)
    n = 150_000
    x = np.cumsum(rng.exponential(size=n))
    y = rng.normal(size=n)
    for fn in (dsr.minmax, dsr.m4, dsr.minmax_lttb):
        np.testing.assert_array_equal(fn(x, y, 400, parallel=False), fn(x, y, 400, parallel=True))
        np.testing.assert_array_equal(fn(None, y, 400, parallel=False), fn(None, y, 400, parallel=True))


@pytest.mark.parametrize("algorithm", ["lttb", "minmax", "m4", "minmax-lttb"])
def test_edge_cases_and_gaps(algorithm):
    x = np.arange(100, dtype=np.float64)
    y = np.sin(x * 0.1)

    # Empty
    assert len(dsr.downsample(np.empty(0), np.empty(0), 10, algorithm=algorithm)) == 0
    assert len(dsr.downsample(None, np.empty(0), 10, algorithm=algorithm)) == 0

    # n_out >= n
    np.testing.assert_array_equal(dsr.downsample(x[:10], y[:10], 10, algorithm=algorithm), np.arange(10))
    np.testing.assert_array_equal(dsr.downsample(x[:10], y[:10], 50, algorithm=algorithm), np.arange(10))

    # n_out < 3
    np.testing.assert_array_equal(dsr.downsample(x, y, 1, algorithm=algorithm), [0])
    idx2 = dsr.downsample(x, y, 2, algorithm=algorithm)
    assert len(idx2) == 2 and idx2[0] <= idx2[1]

    # All NaN
    assert len(dsr.downsample(x, np.full(100, np.nan), 20, algorithm=algorithm)) == 0

    # Interior gaps: one NaN kept per interior gap, proportional budget split across runs.
    yg = y.copy()
    yg[:4] = np.nan
    yg[30:45] = np.nan
    yg[70:75] = np.nan
    yg[96:] = np.nan
    idx = dsr.downsample(x, yg, 30, algorithm=algorithm)
    assert 0 < len(idx) <= 30
    assert np.all(np.diff(idx) >= 0)
    nan_pos = idx[np.isnan(yg[idx])]
    np.testing.assert_array_equal(nan_pos, [30, 70])

    # Errors: unsorted x, NaN x, mismatched lengths, n_out <= 0.
    with pytest.raises(ValueError, match="sorted"):
        dsr.downsample(np.array([0.0, 2.0, 1.0, 3.0]), np.ones(4), 3, algorithm=algorithm)
    with pytest.raises(ValueError, match="sorted"):
        dsr.downsample(np.array([0.0, np.nan, 2.0, 3.0]), np.ones(4), 3, algorithm=algorithm)
    with pytest.raises(ValueError):
        dsr.downsample(x[:5], y[:6], 3, algorithm=algorithm)
    with pytest.raises(ValueError):
        dsr.downsample(x, y, 0, algorithm=algorithm)


def test_x_range_and_datetime_x():
    n = 1000
    x = np.arange(n, dtype=np.float64) * 2.0
    y = np.sin(x * 0.05)

    # Visible window [201, 599] covers x=202..598 (indices 101..299); with neighbors: 100..301.
    idx = dsr.lttb(x, y, 20, x_range=(201.0, 599.0), neighbors=True)
    assert idx[0] == 100 and idx[-1] == 300
    idx_no = dsr.lttb(x, y, 20, x_range=(201.0, 599.0), neighbors=False)
    assert idx_no[0] == 101 and idx_no[-1] == 299

    # Datetime64 x keeps precision and matches shifted float64.
    t0 = np.datetime64("2025-01-01T00:00:00", "ns")
    ts = t0 + np.arange(n, dtype=np.int64) * np.timedelta64(1_000_000, "ns")
    got = dsr.lttb(ts, y, 25)
    want = dsr.lttb(np.arange(n, dtype=np.float64), y, 25)
    np.testing.assert_array_equal(got, want)

    got_r = dsr.lttb(ts, y, 20, x_range=(ts[100], ts[300]), neighbors=True)
    assert got_r[0] == 99 and got_r[-1] == 301


def test_holoviews_downsample1d_register():
    hv = _reference("holoviews")
    from holoviews.operation.downsample import downsample1d

    rng = np.random.default_rng(0)
    n = 5000
    t = pd.date_range("2025-01-01", periods=n, freq="s")
    df = pd.DataFrame({"t": t, "y": rng.normal(size=n), "meta": np.arange(n)})
    curve = hv.Curve(df, "t", ["y", "meta"])

    assert not dshv.is_registered()
    try:
        # Compare LTTB before vs after register().
        want_lttb = downsample1d(curve, algorithm="lttb", width=100, dynamic=False)
        with dshv.accelerated():
            assert dshv.is_registered()
            got_lttb = downsample1d(curve, algorithm="lttb", width=100, dynamic=False)
            np.testing.assert_array_equal(got_lttb.dimension_values("meta"), want_lttb.dimension_values("meta"))

            for alg in ("minmax", "m4", "minmax-lttb"):
                out = downsample1d(curve, algorithm=alg, width=100, dynamic=False)
                assert 0 < len(out) <= 100
                # Extra column follows selected indices.
                meta = out.dimension_values("meta").astype(np.int64)
                np.testing.assert_array_equal(out.dimension_values("y"), df["y"].to_numpy()[meta])

            # Unsorted x falls back cleanly without crashing LTTB.
            unsorted = hv.Curve(([0.0, 2.0, 1.0, 3.0, 4.0, 5.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
            fb = downsample1d(unsorted, algorithm="lttb", width=4, dynamic=False)
            assert len(fb) == 4
        assert not dshv.is_registered()
    finally:
        dshv.unregister()


def test_rounded_tail_nan_infinities_and_ranged_unsorted():
    # Finding 3: rounded-tail interior NaN must not be missed.
    y = np.arange(17.0)
    y[15] = np.nan
    idx = dsr.lttb(None, y, 13)
    assert 15 in idx
    assert np.all(np.diff(idx) > 0)

    # Finding 3: inf + (-inf) in LTTB must not panic.
    y_inf = np.array([0.0, 1.0, 2.0, np.inf, -np.inf, 0.0])
    np.testing.assert_array_equal(dsr.lttb(None, y_inf, 4), [0, 1, 3, 5])
    for alg in ("minmax", "m4", "minmax-lttb"):
        out = dsr.downsample(None, y_inf, 4, algorithm=alg)
        assert 0 < len(out) <= 4 and np.all(np.diff(out) >= 0)

    # Finding 7: ranged call validates full x, catching out-of-window inversions.
    x = np.arange(20.0)
    x[2] = 15.0
    for alg in ("lttb", "minmax", "m4", "minmax-lttb"):
        with pytest.raises(ValueError, match="sorted"):
            dsr.downsample(x, x, 10, algorithm=alg, x_range=(14.0, 16.0))
    with pytest.raises(ValueError, match="sorted"):
        dsr.PreparedX(x)

    # Finding 14: passthrough retains NaNs verbatim; downsampling strips/collapses; tight budget caps.
    yg = np.array([np.nan, 1.0, np.nan, np.nan, 2.0, np.nan])
    np.testing.assert_array_equal(dsr.lttb(None, yg, 6), [0, 1, 2, 3, 4, 5])
    np.testing.assert_array_equal(dsr.lttb(None, yg, 5), [1, 2, 4])
    y_alt = np.array([1.0, np.nan, 2.0, np.nan, 3.0, np.nan, 4.0])
    np.testing.assert_array_equal(dsr.lttb(None, y_alt, 4), [0, 1, 6])


def test_boundary_parity_and_documented_exceptions(monkeypatch):
    tsd = _reference("tsdownsample")
    # Finding 6: MinMaxLTTB equality cutoff n == n_out * (ratio + 1) matches tsdownsample.
    x40 = np.arange(40.0)
    y40 = np.sin(x40)
    np.testing.assert_array_equal(
        dsr.minmax_lttb(x40, y40, 8, minmax_ratio=4),
        tsd.MinMaxLTTBDownsampler().downsample(x40, y40, n_out=8, minmax_ratio=4),
    )
    # Collinear LTTB matches real HoloViews numpy `_lttb` (with tsdownsample disabled).
    x8 = np.arange(8.0)
    y8 = x8 * 0.1
    want_hv8 = _call_real_hv_numpy_lttb(monkeypatch, x8, y8, 4)
    np.testing.assert_array_equal(dsr.lttb(x8, y8, 4), want_hv8)
    np.testing.assert_array_equal(dsr.lttb(x8, y8, 4), [0, 3, 4, 7])

    # Finding 11: float32 x binning matches tsdownsample directly (no f64 promotion).
    i9 = np.arange(9.0)
    x9_f32 = (i9 * 0.1).astype(np.float32)
    y9 = np.sin(i9)
    np.testing.assert_array_equal(
        dsr.minmax(x9_f32, y9, 8),
        tsd.MinMaxDownsampler().downsample(x9_f32, y9, n_out=8),
    )
    i17 = np.arange(17.0)
    x17_f32 = (i17 * 0.1).astype(np.float32)
    y17 = np.sin(i17)
    np.testing.assert_array_equal(
        dsr.m4(x17_f32, y17, 16),
        tsd.M4Downsampler().downsample(x17_f32, y17, n_out=16),
    )

    # Documented intentional exceptions vs tsdownsample 0.1.5.1 quirks:
    # 1. Implicit-x MinMax clamps last bin end to len (keeps final index 30).
    y31 = np.sin(np.arange(31.0))
    assert dsr.minmax(None, y31, 22)[-1] == 30
    # 2. Implicit-x M4 emits all unique points in bins of size <= 4 (matching explicit-x M4).
    np.testing.assert_array_equal(dsr.m4(None, y9, 8), [0, 2, 4, 4, 5, 6, 7, 8])
    # 3. Explicit-x bins end at the last row; tsdownsample's last search value
    # `x0 + step * h + step * h + 1e-12` can round below x_max and drop the trailing rows (here
    # row 39 from the MinMaxLTTB pre-selection).
    i41 = np.arange(41.0)
    x41 = i41**4
    y41 = np.sin(i41)
    np.testing.assert_array_equal(dsr.minmax_lttb(x41, y41, 8), [0, 20, 23, 27, 30, 33, 36, 40])


def _tsd_keeps_last_row(x, nb_bins):
    """Whether tsdownsample's sequential x bins reach the final row (see `x_bins` in core)."""
    T = x.dtype.type
    n = len(x)
    x0, x1 = float(x[0]), float(x[-1])
    step = x1 / nb_bins - x0 / nb_bins
    idx = 0
    for b in range(nb_bins):
        half = (b + 1) / 2.0
        sv = T(x0 + step * half + step * half + 1e-12)
        if idx >= n or x[idx] >= sv:
            continue
        lb = idx + int(np.searchsorted(x[idx : n - 1], sv, side="left"))
        idx = lb + 1 if x[lb] <= sv else lb
    return idx == n


def test_x_bins_match_tsdownsample_edges_and_ties():
    tsd = _reference("tsdownsample")
    i16 = np.arange(16.0)
    np.testing.assert_array_equal(dsr.minmax(i16 * 0.1, np.sin(i16 * 1.7), 10), [1, 3, 5, 6, 7, 8, 10, 12, 14, 15])
    x_tie = np.array([0, 1, 1, 2, 2, 3, 3, 4, 4, 5], dtype=np.float32)
    y_tie = np.array([3.0, -1, 2, 0, 5, -2, 1, 4, -3, 0.5])
    np.testing.assert_array_equal(dsr.minmax(x_tie, y_tie, 8), [0, 1, 3, 4, 5, 6, 7, 8])
    x_m4 = np.array([0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6], dtype=np.float32)
    np.testing.assert_array_equal(
        dsr.m4(x_m4, np.sin(np.arange(17.0) * 1.3), 12), [0, 1, 4, 4, 5, 6, 8, 10, 11, 11, 13, 16]
    )

    rng = np.random.default_rng(7)
    checked = 0
    for _ in range(150):
        n = int(rng.integers(10, 300))
        i = np.arange(n, dtype=np.float64)
        y = rng.normal(size=n)
        for x in (
            i * 0.1,
            (i * 0.1).astype(np.float32),
            5.0 + i * 1e-3,
            1e9 + i,
            np.sort(rng.integers(0, n // 2, size=n)).astype(np.float64),
            np.cumsum(rng.exponential(size=n)).astype(np.float32),
        ):
            for alg, tsd_cls, q in (
                ("minmax", tsd.MinMaxDownsampler, 2),
                ("m4", tsd.M4Downsampler, 4),
            ):
                n_out = int(rng.integers(2, max(3, n // q))) * q
                if n_out >= n or not _tsd_keeps_last_row(x, n_out // q):
                    continue
                for parallel in (False, True):
                    got = getattr(dsr, alg)(x, y, n_out, parallel=parallel)
                    np.testing.assert_array_equal(got, tsd_cls().downsample(x, y, n_out=n_out))
                checked += 1
    assert checked > 1000


def test_integer_precision_temporal_fractional_bounds_and_validation():
    tsd = _reference("tsdownsample")

    # Finding 10: exact integer x search when full span > 2**53 (raw and PreparedX).
    x_wide = np.array([0, 2**53, 2**53 + 1, 2**53 + 2], dtype=np.int64)
    y_wide = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    np.testing.assert_array_equal(
        dsr.lttb(x_wide, y_wide, 4, x_range=(int(x_wide[2]), int(x_wide[2])), neighbors=False),
        [2],
    )
    px_wide = dsr.PreparedX(x_wide)
    np.testing.assert_array_equal(
        px_wide.downsample(y_wide, 4, x_range=(int(x_wide[2]), int(x_wide[2])), neighbors=False),
        [2],
    )
    np.testing.assert_array_equal(
        px_wide.downsample(y_wide, 4, x_range=(int(x_wide[1]), int(x_wide[3])), neighbors=False),
        [1, 2, 3],
    )

    # Finding 10: shifted 64-bit integer y preserves differences (matching tsdownsample).
    y_big_i8 = 10**18 + np.array([3, 5, 0, 1], dtype=np.int64)
    want_big = tsd.MinMaxDownsampler().downsample(y_big_i8, n_out=2)
    np.testing.assert_array_equal(dsr.minmax(None, y_big_i8, 2), want_big)
    np.testing.assert_array_equal(dsr.minmax(None, y_big_i8, 2), [1, 2])
    px_none = dsr.PreparedX(None)
    np.testing.assert_array_equal(px_none.downsample(y_big_i8, 2, algorithm="minmax"), [1, 2])

    # Finding 10: 64-bit integer y with span > 2**53 rejects rather than silently losing extrema.
    y_unrep = np.array([0, 2**53, 2**53 + 1, 2**53 + 2], dtype=np.int64)
    with pytest.raises(ValueError, match="precision"):
        dsr.minmax(None, y_unrep, 2)
    with pytest.raises(ValueError, match="precision"):
        px_none.downsample(y_unrep, 2, algorithm="minmax")

    # Finding 13: PreparedX.downsample slices y before conversion, so out-of-window unrepresentable
    # int64 y values do not break a zoomed-in window whose local span fits in float64.
    x_seq = np.arange(8, dtype=np.int64)
    y_local_ok = np.array([0, 2**53 + 10, 10**18 + 3, 10**18 + 5, 10**18 + 0, 10**18 + 1, 0, 0], dtype=np.int64)
    px_seq = dsr.PreparedX(x_seq)
    np.testing.assert_array_equal(
        px_seq.downsample(y_local_ok, 2, algorithm="minmax", x_range=(2, 5), neighbors=False),
        [3, 4],
    )

    # Finding 9: datetime64[s] fractional bounds do not truncate to seconds.
    ts_s = np.arange(0, 5, dtype="datetime64[s]")
    ys_s = np.arange(5, dtype=np.float64)
    lo_ms = np.datetime64(1500, "ms")
    hi_ms = np.datetime64(2500, "ms")
    np.testing.assert_array_equal(dsr.lttb(ts_s, ys_s, 5, x_range=(lo_ms, hi_ms), neighbors=False), [2])
    np.testing.assert_array_equal(dsr.lttb(ts_s, ys_s, 5, x_range=(1.5, 2.5), neighbors=False), [2])
    pt_s = dsr.PreparedX(ts_s)
    np.testing.assert_array_equal(pt_s.downsample(ys_s, 5, x_range=(lo_ms, hi_ms), neighbors=False), [2])

    # Finding 12: strict integer validation for n_out and minmax_ratio across all algorithms.
    xf = np.arange(10.0)
    yf = np.sin(xf)
    pxf = dsr.PreparedX(xf)
    for bad in (3.7, True, False):
        with pytest.raises(TypeError):
            dsr.downsample(xf, yf, bad)
        with pytest.raises(TypeError):
            pxf.downsample(yf, bad)
    for alg in ("lttb", "minmax", "m4", "minmax-lttb"):
        with pytest.raises(TypeError):
            dsr.downsample(xf, yf, 4, algorithm=alg, minmax_ratio=1.5)
        with pytest.raises(ValueError):
            dsr.downsample(xf, yf, 4, algorithm=alg, minmax_ratio=0)
        with pytest.raises(TypeError):
            pxf.downsample(yf, 4, algorithm=alg, minmax_ratio=1.5)
        with pytest.raises(ValueError):
            pxf.downsample(yf, 4, algorithm=alg, minmax_ratio=0)


def test_large_int_bounds_and_prepared_x():
    # Finding 12: large int64 bounds subtract origin in integer space before float conversion.
    x = 10**18 + np.arange(12, dtype=np.int64)
    y = np.sin(np.arange(12, dtype=np.float64))
    idx = dsr.lttb(x, y, 10, x_range=(x[3], x[6]), neighbors=False)
    np.testing.assert_array_equal(idx, [3, 4, 5, 6])
    idx_py_int = dsr.lttb(x, y, 10, x_range=(int(x[3]), int(x[6])), neighbors=False)
    np.testing.assert_array_equal(idx_py_int, [3, 4, 5, 6])

    # Unsorted int64 / uint64 / NaT datetime64 are rejected.
    with pytest.raises(ValueError, match="sorted"):
        dsr.lttb(np.array([10, 5], dtype=np.uint64), np.ones(2), 2)
    with pytest.raises(ValueError, match="sorted"):
        dsr.lttb(np.array([10**18 + 2, 10**18 + 1], dtype=np.int64), np.ones(2), 2)
    nat_x = np.array(["2025-01-01", "NaT", "2025-01-03"], dtype="datetime64[ns]")
    with pytest.raises(ValueError, match="sorted"):
        dsr.lttb(nat_x, np.ones(3), 2)

    # PreparedX validates and shifts once, matching raw downsample across repeated zooms.
    px = dsr.PreparedX(x)
    np.testing.assert_array_equal(
        px.downsample(y, 10, x_range=(x[3], x[6]), neighbors=False),
        [3, 4, 5, 6],
    )
    t0 = np.datetime64("2025-01-01T00:00:00", "ns")
    ts = t0 + np.arange(1000, dtype=np.int64) * np.timedelta64(1_000_000, "ns")
    ys = np.sin(np.arange(1000, dtype=np.float64))
    pt = dsr.PreparedX(ts)
    np.testing.assert_array_equal(
        pt.downsample(ys, 20, x_range=(ts[100], ts[300]), neighbors=True),
        dsr.lttb(ts, ys, 20, x_range=(ts[100], ts[300]), neighbors=True),
    )


def test_parquet_take_batched_bounds_peak_rows(tmp_path):
    # Finding 13: batched take and original_rows keep peak rows per read <= batch_rows.
    n = 10_240
    x = np.arange(n, dtype=np.float64)
    y = np.sin(x)
    extra = np.arange(n, dtype=np.int64) * 3
    cats = pd.Categorical.from_codes(np.arange(n) % 4, ["a", "b", "c", "d"])
    path = tmp_path / "batched_take.parquet"
    dsr.write_parquet(
        path,
        x,
        y,
        columns={"extra": extra, "cat": cats},
        row_group_rows=1024,
        order="none",
    )
    pts = dsr.read_parquet(path)
    # Pick 2 rows from every row group so all 10 groups are touched.
    sel = np.concatenate([np.array([g * 1024 + 5, g * 1024 + 500]) for g in range(pts.row_groups)])

    orig_read = pts.read
    max_rows_seen = 0

    def tracked_read(name, groups=None):
        nonlocal max_rows_seen
        if groups is not None and len(groups) > 0:
            rows_in_call = int(pts.group_rows[np.asarray(groups, np.int64)].sum())
            max_rows_seen = max(max_rows_seen, rows_in_call)
        return orig_read(name, groups)

    pts.read = tracked_read
    got_extra = pts.take("extra", sel, batch_rows=2048)
    got_cat = pts.take("cat", sel, batch_rows=2048)
    got_orig = pts.original_rows(sel, batch_rows=2048)

    np.testing.assert_array_equal(got_extra, extra[sel])
    np.testing.assert_array_equal(got_cat, np.arange(n)[sel] % 4)
    np.testing.assert_array_equal(got_orig, sel)
    assert max_rows_seen <= 2048


@pytest.mark.parametrize("algorithm", ["lttb", "minmax", "m4", "minmax-lttb"])
def test_prepared_and_raw_rebase_integer_windows_alike(algorithm):
    b = 2**52
    x = np.r_[0, b + np.arange(7)].astype(np.int64)
    y = np.arange(8.0)
    xr = (b + 1, b + 5)
    raw = dsr.downsample(x, y, 4, algorithm=algorithm, x_range=xr)
    np.testing.assert_array_equal(dsr.PreparedX(x).downsample(y, 4, algorithm=algorithm, x_range=xr), raw)
    if algorithm == "minmax":
        np.testing.assert_array_equal(raw, [1, 4, 5, 7])

    # Nanosecond axis far from its start: the window is rebased to its own first tick.
    t0 = np.datetime64("2025-01-01", "ns")
    ts = np.r_[t0, t0 + np.timedelta64(b, "ns") + np.arange(4000) * np.timedelta64(3, "ns")]
    ys = np.sin(np.arange(len(ts), dtype=np.float64))
    xr_t = (ts[100], ts[3000])
    np.testing.assert_array_equal(
        dsr.PreparedX(ts).downsample(ys, 50, algorithm=algorithm, x_range=xr_t),
        dsr.downsample(ts, ys, 50, algorithm=algorithm, x_range=xr_t),
    )


def test_pandas_bounds_keep_nanoseconds():
    x = np.datetime64("2025-01-01", "ns") + np.arange(6)
    y = np.arange(6.0)
    for t in (pd.Timestamp(x[3]), x[3]):
        np.testing.assert_array_equal(dsr.lttb(x, y, 4, x_range=(t, t), neighbors=False), [3])
        np.testing.assert_array_equal(dsr.PreparedX(x).downsample(y, 4, x_range=(t, t), neighbors=False), [3])
    d = x - x[0]
    for t in (pd.Timedelta(d[3]), d[3]):
        np.testing.assert_array_equal(dsr.lttb(d, y, 4, x_range=(t, t), neighbors=False), [3])
        np.testing.assert_array_equal(dsr.PreparedX(d).downsample(y, 4, x_range=(t, t), neighbors=False), [3])


@pytest.mark.parametrize("algorithm", ["lttb", "minmax", "m4", "minmax-lttb"])
@pytest.mark.parametrize("dtype", ["i8", "u8", "f4", "f8", "M8[s]", "m8[ms]"])
def test_non_native_byte_order_matches_native(algorithm, dtype):
    swapped = (">" if sys.byteorder == "little" else "<") + dtype
    rng = np.random.default_rng(3)
    ticks = np.cumsum(rng.integers(1, 5, 1024)) + 1_000
    vals = rng.integers(0, 10_000, 1024)
    x, y = ticks.astype(dtype), vals.astype(dtype)
    xs, ys = x.astype(swapped), y.astype(swapped)
    assert not xs.dtype.isnative
    lo, hi = x[100], x[900]
    for xa, ya in ((xs, y), (x, ys), (xs, ys), (None, ys)):
        xn = None if xa is None else x
        want = dsr.downsample(xn, y, 50, algorithm=algorithm)
        np.testing.assert_array_equal(dsr.downsample(xa, ya, 50, algorithm=algorithm), want)
        np.testing.assert_array_equal(dsr.PreparedX(xa).downsample(ya, 50, algorithm=algorithm), want)
        if xa is not None:
            want_r = dsr.downsample(xn, y, 50, algorithm=algorithm, x_range=(lo, hi))
            np.testing.assert_array_equal(dsr.downsample(xa, ya, 50, algorithm=algorithm, x_range=(lo, hi)), want_r)
            np.testing.assert_array_equal(
                dsr.PreparedX(xa).downsample(ya, 50, algorithm=algorithm, x_range=(lo, hi)), want_r
            )


def test_downsample_validation_order_and_prepared_api():
    x = np.arange(4, dtype=np.int64)
    px = dsr.PreparedX(x)
    assert px.origin == 0
    y = np.arange(4, dtype=np.float64)
    np.testing.assert_array_equal(px.downsample(y, 2, _y_prepared=True), px.downsample(y, 2))
    assert len(dsr.PreparedX(None).downsample([], 2, algorithm="lttb")) == 0
    with pytest.raises(ValueError, match="unknown downsampling algorithm"):
        dsr.PreparedX(None).downsample([], 2, algorithm="BAD")
    with pytest.raises(TypeError):
        dsr.downsample(x, x, 2, algorithm=None)
    with pytest.raises(ValueError, match='"BAD"'):
        dsr.downsample(x, x, 2, algorithm="BAD")
    with pytest.raises(ValueError, match="y has length 1, expected 2"):
        dsr.downsample([1, 0], [1], 1)


def test_prepared_x_rejects_unknown_algorithm_on_empty_window():
    x = y = np.arange(10.0)
    with pytest.raises(ValueError, match="unknown downsampling algorithm"):
        dsr.PreparedX(x).downsample(y, 3, algorithm="bogus", x_range=(100.0, 200.0))
