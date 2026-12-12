import datashader_rs as d
import numpy as np
import pytest


@pytest.fixture(scope="module")
def pts():
    rng = np.random.default_rng(7)
    n = 200_000
    x = np.concatenate([rng.normal(0, 1, n // 2), rng.normal(3, 0.3, n // 2)])
    y = np.concatenate([rng.normal(0, 2, n // 2), rng.normal(-1, 0.5, n // 2)])
    v = rng.uniform(-5, 50, n)
    v[::13] = np.nan
    codes = rng.integers(-1, 4, n).astype(np.int32)
    return x, y, v, codes


def level_canvas(p, level):
    x0, y0, side = p.square
    m = 1 << (p.bits - level)
    return (x0, x0 + side), (y0, y0 + side), m


@pytest.mark.parametrize("reduction", ["count", "min", "max", "sum", "mean", "count_cat"])
def test_levels_match_points_aggregate(pts, reduction):
    x, y, v, codes = pts
    kw = {"codes": codes, "ncat": 4} if reduction == "count_cat" else {"values": v}
    p = d.Pyramid(x, y, reduction, bits=8, **kw)
    for level in (0, 2, 5, 8):
        xr, yr, m = level_canvas(p, level)
        f = p.query(xr, yr, m, m)
        assert f["level"] == level
        if reduction == "count_cat":
            want = d.points_count_cat(x, y, codes, 4, xr, yr, m, m)
            np.testing.assert_array_equal(f["data"], want)
        else:
            want = d.points_aggregate(x, y, xr, yr, m, m, reduction, values=v)
            if reduction in ("sum", "mean"):
                np.testing.assert_allclose(f["data"], want, rtol=1e-10, equal_nan=True)
            else:
                np.testing.assert_array_equal(f["data"], want)


def test_query_covers_the_view_with_cells_no_smaller_than_a_pixel(pts):
    x, y, _, _ = pts
    p = d.Pyramid(x, y, "count", bits=10)
    xr, yr = (-1.0, 2.5), (-2.0, 0.5)
    f = p.query(xr, yr, 300, 200)
    pixel = max((xr[1] - xr[0]) / 300, (yr[1] - yr[0]) / 200)
    cell = (f["x_range"][1] - f["x_range"][0]) / f["data"].shape[1]
    assert pixel <= cell < 2 * pixel
    assert f["x_range"][0] <= xr[0] and f["x_range"][1] >= xr[1]
    assert f["y_range"][0] <= yr[0] and f["y_range"][1] >= yr[1]
    # The frame is the points binned on its own grid.
    h, w = f["data"].shape
    want = d.points_aggregate(x, y, f["x_range"], f["y_range"], w, h, "count")
    # Window edges are recomputed in float64, so a point on a cell edge may move one cell.
    assert np.abs(f["data"].astype(np.int64) - want).sum() <= 4


def test_too_fine_returns_none_and_budget_sizes_the_base(pts):
    x, y, _, _ = pts
    p = d.Pyramid(x, y, "count", budget=4 << 20)
    assert p.nbytes <= 4 << 20
    assert p.bits == 9
    x0, y0, side = p.square
    assert p.query((x0, x0 + side / 100), (y0, y0 + side / 100), 800, 800) is None
    assert p.query((x0 - 3 * side, x0 - 2 * side), (y0, y0 + side), 10, 10) is None


def test_invalid_arguments(pts):
    x, y, v, _ = pts
    with pytest.raises(ValueError, match="ncat"):
        d.Pyramid(x, y, "count_cat")
    with pytest.raises(ValueError):
        d.Pyramid(x, y, "sum")
    with pytest.raises(ValueError, match="bits"):
        d.Pyramid(x, y, "count", bits=20)


def test_bits_over_the_budget_are_refused_before_allocating(pts):
    x, y, _, codes = pts
    with pytest.raises(ValueError, match="budget"):
        d.Pyramid(x, y, "count_cat", codes=codes, ncat=64, bits=14)
    need = d.Pyramid.nbytes_for("count", 1 << 20)
    p = d.Pyramid(x, y, "count", budget=1 << 20)
    assert p.nbytes == need
    assert d.Pyramid(x, y, "count", bits=p.bits, budget=need).nbytes == need
