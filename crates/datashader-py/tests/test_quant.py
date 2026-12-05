"""Quantized coordinates: exact on the dequantized points, close to the originals, and the
tiles a client refines cover every point of a deep-zoom view."""

import numpy as np
import pytest

import datashader_rs as dsr


def data(n=50_000, seed=3):
    rng = np.random.default_rng(seed)
    k = np.arange(n) % 5
    x = 3.0e5 + k * 7.0 + rng.random(n) * 4.0
    y = -40.0 + k * 2.0 + (rng.random(n) - 0.5) * 4.0
    v = (rng.random(n) * 100 - 20).astype(np.float32)
    x[7] = np.nan
    y[11] = np.inf
    return x, y, v


def browser_cells(xo, yo, ox, oy, x_range, y_range, w, h):
    """Rows on the view and their cells under datashader.js's float32 rule over float32
    offsets from (ox, oy)."""
    f = np.float32
    xlo, xhi = f(x_range[0] - ox), f(x_range[1] - ox)
    ylo, yhi = f(y_range[0] - oy), f(y_range[1] - oy)
    sx, sy = f(w / (x_range[1] - x_range[0])), f(h / (y_range[1] - y_range[0]))
    with np.errstate(invalid="ignore"):
        ok = (xlo <= xo) & (xo <= xhi) & (ylo <= yo) & (yo <= yhi)
        xi = np.minimum(np.floor((xo[ok] - xlo) * sx).astype(np.int64), w - 1)
        yi = np.minimum(np.floor((yo[ok] - ylo) * sy).astype(np.int64), h - 1)
    return ok, yi * w + xi


def browser_count(xo, yo, ox, oy, x_range, y_range, w, h):
    _, cells = browser_cells(xo, yo, ox, oy, x_range, y_range, w, h)
    return np.bincount(cells, minlength=w * h).astype(np.uint32).reshape(h, w)


def test_quantize_round_trip_and_parts():
    x, y, _ = data()
    q = dsr.quantize(x, y)
    assert len(q) == len(x)
    codes = q.codes
    assert codes.dtype == np.uint32
    assert codes[7] == 0xFFFFFFFF and codes[11] == 0xFFFFFFFF
    dx, dy = q.dequantize()
    ox, oy = q.origin
    sx, sy = q.step
    ok = np.isfinite(x) & np.isfinite(y)
    assert np.abs(ox + dx[ok].astype(np.float64) - x[ok]).max() <= 0.5001 * sx
    assert np.abs(oy + dy[ok].astype(np.float64) - y[ok]).max() <= 0.5001 * sy
    assert np.isnan(dx[7]) and np.isnan(dy[11])
    q2 = dsr.Quantized.from_parts(q.origin, q.step, codes)
    np.testing.assert_array_equal(q2.dequantize()[0], dx)
    with pytest.raises(ValueError):
        dsr.Quantized.from_parts((np.nan, 0.0), (1.0, 1.0), codes)
    with pytest.raises(TypeError):
        dsr.quantize(x, y.astype(np.float32))


def test_aggregate_matches_float32_rule_on_dequantized_points():
    x, y, v = data()
    q = dsr.quantize(x, y)
    ox, oy = q.origin
    dx, dy = q.dequantize()
    for x_range, y_range, w, h in [
        ((ox, ox + 36.0), (oy, oy + 16.0), 600, 400),
        ((ox + 7.0, ox + 7.5), (oy + 2.0, oy + 2.3), 64, 48),
    ]:
        got = q.aggregate(x_range, y_range, w, h, "count")
        np.testing.assert_array_equal(got, browser_count(dx, dy, ox, oy, x_range, y_range, w, h))
        ok, cells = browser_cells(dx, dy, ox, oy, x_range, y_range, w, h)
        want = np.bincount(cells, weights=v[ok].astype(np.float64), minlength=w * h)
        hit = np.bincount(cells, minlength=w * h) > 0
        got = q.aggregate(x_range, y_range, w, h, "sum", values=v, parallel=True).ravel()
        assert np.array_equal(np.isnan(got), ~hit)
        np.testing.assert_allclose(got[hit], want[hit], rtol=1e-12)


def test_refined_tiles_cover_the_view():
    x, y, _ = data()
    q = dsr.quantize(x, y)
    ox, oy = q.origin
    view = ((ox + 21.0, ox + 21.05), (oy + 6.0, oy + 6.02), 300, 120)
    assert q.needs_refinement(*view)
    assert not q.needs_refinement((ox, ox + 36.0), (oy, oy + 16.0), 600, 400)
    sx, sy = q.steps_per_pixel(*view)
    assert sx < 8 or sy < 8
    tiles = q.visible_tiles(*view)
    assert tiles.dtype == np.uint32 and 0 < len(tiles) < 64
    rows = q.tile_rows(tiles)
    # Full precision for the refined rows gives the count of the original points.
    dx, dy = q.dequantize()
    rx, ry = dx.copy(), dy.copy()
    rx[rows] = (x[rows] - ox).astype(np.float32)
    ry[rows] = (y[rows] - oy).astype(np.float32)
    fx = (x - ox).astype(np.float32)
    fy = (y - oy).astype(np.float32)
    np.testing.assert_array_equal(
        browser_count(rx, ry, ox, oy, *view), browser_count(fx, fy, ox, oy, *view)
    )
