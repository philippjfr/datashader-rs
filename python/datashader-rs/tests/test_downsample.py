"""Parity, edge-case and HoloViews integration tests for 1D downsampling."""

import datashader_rs as dsr
import datashader_rs.holoviews as dshv
import numpy as np
import pandas as pd
import pytest


def _hv_numpy_lttb(x, y, n_out):
    """HoloViews' pure-numpy LTTB reference implementation."""
    n = len(y)
    block_size = (n - 2) / (n_out - 2)
    offset = np.arange(start=1, stop=n, step=block_size).astype(np.int64)
    out = np.empty(n_out, dtype=np.int64)
    out[0] = 0
    out[-1] = n - 1
    a = 0
    for i in range(n_out - 3):
        o0, o1, o2 = offset[i], offset[i + 1], offset[i + 2]
        avg_x = x[o1:o2].mean()
        avg_y = y[o1:o2].mean()
        px, py = x[a], y[a]
        area = np.abs(x[o0:o1] * (py - avg_y) + y[o0:o1] * (avg_x - px) + (px * avg_y - avg_x * py))
        a = int(area.argmax()) + o0
        out[i + 1] = a
    o0, o1 = offset[-2], offset[-1]
    px, py = x[a], y[a]
    area = np.abs(x[o0:o1] * (py - y[-1]) + y[o0:o1] * (x[-1] - px) + (px * y[-1] - x[-1] * py))
    out[-2] = int(area.argmax()) + o0
    return out


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("n_out", [3, 10, 50, 200])
def test_lttb_matches_holoviews_numpy(dtype, n_out):
    rng = np.random.default_rng(42)
    n = 10_000
    x = np.cumsum(rng.exponential(size=n)).astype(dtype)
    y = rng.normal(size=n).astype(dtype)

    got = dsr.lttb(x, y, n_out)
    want = _hv_numpy_lttb(x.astype(np.float64), y.astype(np.float64), n_out)
    assert got.dtype == np.int64
    np.testing.assert_array_equal(got, want)

    # Implicit x matches explicit 0..n.
    got_imp = dsr.lttb(None, y, n_out)
    want_imp = _hv_numpy_lttb(np.arange(n, dtype=np.float64), y.astype(np.float64), n_out)
    np.testing.assert_array_equal(got_imp, want_imp)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("parallel", [False, True])
def test_minmax_m4_minmax_lttb_match_tsdownsample(dtype, parallel):
    tsd = pytest.importorskip("tsdownsample")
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
    hv = pytest.importorskip("holoviews")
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
