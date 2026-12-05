import numpy as np
import pandas as pd
import pytest
from datashader_rs import Selection, SpatialIndex, query, select


def data(n=20_011, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.random(n)
    y = rng.random(n)
    x[::500] = np.nan
    gene = rng.random(n).astype(np.float32)
    gene[::97] = np.nan
    cat = rng.integers(-1, 5, n).astype(np.int32)
    count = rng.integers(0, 2**62, n, dtype=np.int64)
    return x, y, {"gene": gene, "cat": cat, "count": count}


def star(cx, cy, r, k=5, inner=0.45):
    a = np.pi * np.arange(2 * k) / k
    rr = np.where(np.arange(2 * k) % 2 == 0, r, inner * r)
    return np.column_stack([cx + rr * np.cos(a), cy + rr * np.sin(a)])


def inside(poly, x, y):
    out = np.zeros(len(x), bool)
    for (ax, ay), (bx, by) in zip(poly, np.roll(poly, -1, axis=0), strict=True):
        if ay > by:
            ax, ay, bx, by = bx, by, ax, ay
        with np.errstate(invalid="ignore"):
            out ^= (ay <= y) & (y < by) & ((bx - ax) * (y - ay) - (x - ax) * (by - ay) > 0)
    return out


def test_queries_match_numpy():
    x, y, cols = data()
    idx = SpatialIndex(x, y)
    finite = np.isfinite(x) & np.isfinite(y)
    gene, cat = cols["gene"], cols["cat"]
    lasso = star(0.5, 0.5, 0.4)
    with np.errstate(invalid="ignore"):
        in_lasso = inside(lasso, x, y) & finite
        cases = [
            (
                {
                    "and": [
                        {"polygon": lasso.ravel().tolist()},
                        {"where": "gene", "op": "gt", "args": [0.5]},
                    ]
                },
                in_lasso & (gene > 0.5),
            ),
            # Nested rings like SpatialIndex.select_polygon, and NaN in the complement.
            (
                {
                    "and": [
                        {"polygon": lasso},
                        {"not": {"where": "gene", "op": "gt", "args": [0.5]}},
                    ]
                },
                in_lasso & ~(gene > 0.5),
            ),
            (
                {
                    "or": [
                        {
                            "and": [
                                {"box": [0.1, 0.4, 0.0, 1.0]},
                                {"where": "cat", "op": "in", "args": [0, 3]},
                            ]
                        },
                        {"radius": [0.8, 0.8, 0.1]},
                    ]
                },
                (finite & (x >= 0.1) & (x <= 0.4) & np.isin(cat, [0, 3]))
                | (finite & ((x - 0.8) ** 2 + (y - 0.8) ** 2 <= 0.01)),
            ),
            # x and y fall back to the index's coordinates.
            ({"where": "x", "op": "between", "args": [0.25, 0.5]}, (x >= 0.25) & (x <= 0.5)),
            ({"and": []}, np.ones(len(x), bool)),
            ({"or": []}, np.zeros(len(x), bool)),
        ]
    for expr, want in cases:
        got = query(expr, cols, index=idx)
        assert isinstance(got, Selection)
        np.testing.assert_array_equal(got.to_bools(), want)
        assert query(expr, cols, index=idx, parallel=False) == got


def test_rows_and_dataframe_columns():
    x, y, cols = data()
    df = pd.DataFrame(cols)
    earlier = select(cols["cat"], "in", 1)
    got = query({"and": [{"rows": earlier}, {"where": "gene", "op": "le", "args": [0.25]}]}, df)
    with np.errstate(invalid="ignore"):
        want = (cols["cat"] == 1) & (cols["gene"] <= 0.25)
    np.testing.assert_array_equal(got.to_bools(), want)


def test_integer_columns_compare_exactly():
    _, _, cols = data()
    count = cols["count"]
    t = int(count[17])
    got = query({"where": "count", "op": "gt", "args": [t]}, cols)
    np.testing.assert_array_equal(got.to_bools(), count > t)
    got = query({"where": "count", "op": "between", "args": [t, t]}, cols)
    assert got.to_indices().tolist() == np.flatnonzero(count == t).tolist()


def test_errors():
    x, y, cols = data(100)
    idx = SpatialIndex(x, y)
    with pytest.raises(KeyError, match='no column "other"'):
        query({"where": "other", "op": "gt", "args": [0]}, cols)
    with pytest.raises(ValueError, match="needs coordinates"):
        query({"and": [{"box": [0, 1, 0, 1]}, {"where": "gene", "op": "gt", "args": [0]}]}, cols)
    with pytest.raises(ValueError, match="unknown query part"):
        query({"lasso": []}, cols, index=idx)
    with pytest.raises(ValueError, match="unknown predicate"):
        query({"where": "gene", "op": "eq", "args": [1]}, cols)
    with pytest.raises(TypeError, match="must be a dict"):
        query({"and": [1]}, cols)
    with pytest.raises(ValueError, match="cannot be combined"):
        query({"rows": Selection(5)}, cols, index=idx)
    with pytest.raises(ValueError, match="index or at least one column"):
        query({"and": []})
    with pytest.raises(ValueError, match="rows"):
        query(
            {"where": "gene", "op": "gt", "args": [0]}, {"gene": np.zeros(5, np.float32)}, index=idx
        )
