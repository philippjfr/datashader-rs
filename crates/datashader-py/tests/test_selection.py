import json
from pathlib import Path

import numpy as np
import pytest
from datashader_rs import Selection, select

FIXTURE = (
    Path(__file__).parents[2] / "datashader-core" / "tests" / "fixtures" / "selections.json"
)


def from_case(case):
    s = Selection.from_indices(case["len"], np.array(case["indices"], dtype=np.int64))
    for start, end in case["ranges"]:
        s.set_range(start, end)
    return s


@pytest.mark.parametrize("case", json.loads(FIXTURE.read_text())["cases"], ids=lambda c: c["name"])
def test_encoding_matches_core(case):
    s = from_case(case)
    assert s.count() == case["count"]
    assert s.encode().hex() == case["encoded"]
    d = Selection.decode(bytes.fromhex(case["encoded"]))
    assert d == s
    assert len(d) == case["len"]


@pytest.mark.parametrize("n", [0, 1, 63, 64, 65, 1000, 70_001])
def test_set_ops_match_numpy(n):
    rng = np.random.default_rng(n)
    a, b = rng.random(n) < 0.3, rng.random(n) < 0.6
    a[n // 3 : n // 2] = True
    sa, sb = Selection.from_bools(a), Selection.from_bools(b)
    np.testing.assert_array_equal(sa.to_bools(), a)
    np.testing.assert_array_equal(sa.to_indices(), np.flatnonzero(a))
    assert sa.to_indices().dtype == np.uint32
    np.testing.assert_array_equal((sa & sb).to_bools(), a & b)
    np.testing.assert_array_equal((sa | sb).to_bools(), a | b)
    np.testing.assert_array_equal((sa ^ sb).to_bools(), a ^ b)
    np.testing.assert_array_equal((sa - sb).to_bools(), a & ~b)
    np.testing.assert_array_equal((~sa).to_bools(), ~a)
    assert sa.count() == a.sum()
    assert sa.any() == a.any() and sa.none() == (not a.any()) and sa.all() == a.all()
    c = sa.copy()
    c |= sb
    c &= sa
    assert c == sa
    c ^= sa
    assert c.none()
    assert Selection.decode(sa.encode()) == sa
    assert Selection.from_words(n, sa.words) == sa
    assert Selection.from_indices(n, np.flatnonzero(a)) == sa


def test_words_view():
    s = Selection(130)
    w = s.words
    assert w.dtype == np.uint64 and w.shape == (3,)
    assert not w.flags.writeable
    s[129] = True
    s.set_range(0, 3)
    s |= Selection.from_indices(130, np.array([64]))
    # The view follows in-place changes without a copy.
    assert list(w) == [0b111, 1, 2]
    assert s[-1] and not s[3]
    del s
    assert list(w) == [0b111, 1, 2]


def test_errors():
    s = Selection(10)
    with pytest.raises(ValueError, match="cannot be combined"):
        s & Selection(11)
    with pytest.raises(IndexError):
        s[10]
    with pytest.raises(IndexError):
        Selection.from_indices(10, np.array([10]))
    with pytest.raises(ValueError, match="past the length"):
        Selection.from_words(10, np.array([1 << 10], dtype=np.uint64))
    with pytest.raises(ValueError, match="not an encoded selection"):
        Selection.decode(b"xx")
    with pytest.raises(TypeError):
        select(np.zeros(3, dtype=np.int64), "gt", 0)
    with pytest.raises(ValueError, match="argument"):
        select(np.zeros(3), "between", 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_float_predicates(dtype):
    rng = np.random.default_rng(1)
    v = rng.normal(size=100_003).astype(dtype)
    v[::17] = np.nan
    cases = {
        ("gt", 0.5): v > 0.5,
        ("ge", 0.5): v >= 0.5,
        ("lt", -1.0): v < -1,
        ("le", -1.0): v <= -1,
        ("between", -0.5, 0.25): (v >= -0.5) & (v <= 0.25),
        ("isnan",): np.isnan(v),
        ("notnan",): ~np.isnan(v),
    }
    for (op, *args), want in cases.items():
        for parallel in (False, True):
            got = select(v, op, *args, parallel=parallel)
            np.testing.assert_array_equal(got.to_bools(), want, err_msg=op)


def test_category_predicates_compose():
    rng = np.random.default_rng(2)
    codes = rng.integers(-1, 20, size=50_000).astype(np.int32)
    expr = rng.random(50_000).astype(np.float32)
    s = select(codes, "in", 3, 7, -1) & select(expr, "gt", 0.8)
    want = np.isin(codes, [3, 7, -1]) & (expr > 0.8)
    np.testing.assert_array_equal(s.to_bools(), want)
    for dtype in (np.int8, np.int16, np.uint8, np.uint16, np.uint32):
        c = np.abs(codes).astype(dtype)
        np.testing.assert_array_equal(select(c, "in", 3).to_bools(), c == 3)
