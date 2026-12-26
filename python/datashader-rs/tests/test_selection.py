import json
from pathlib import Path

import numpy as np
import pytest
from datashader_rs import Selection, select

FIXTURE = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "selections.json"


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
    d = Selection.decode(bytes.fromhex(case["encoded"]), case["len"])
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
    assert Selection.decode(sa.encode(), len(sa)) == sa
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
        Selection.decode(b"xx", 10)
    with pytest.raises(TypeError):
        select(np.zeros(3, dtype=np.float16), "gt", 0)
    with pytest.raises(ValueError, match="int64 members"):
        select(np.zeros(3, dtype=np.uint64), "in", 2**63)
    with pytest.raises(ValueError, match="argument"):
        select(np.zeros(3), "between", 0)
    with pytest.raises(ValueError, match="argument"):
        select(np.arange(6.0)[::2], "between", 1)
    with pytest.raises(TypeError):
        select(np.arange(6.0)[::2], "between", 0, 4)


def test_float_subclass_threshold():
    class FloatWithIndex(float):
        def __index__(self):
            return 1

        def __rshift__(self, n):
            return 1 >> n

    assert list(select(np.arange(4), "gt", FloatWithIndex(2.5)).to_indices()) == [3]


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


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_64bit_integer_predicates(dtype):
    info = np.iinfo(dtype)
    big = 2**60
    v = np.array([info.min, 0, 2, 3, big, big + 1, info.max - 1, info.max], dtype=dtype)
    exact = v.astype(object)
    cases = [
        ("gt", 2),
        ("gt", 2.5),
        ("ge", big + 1),
        ("lt", big + 1),
        ("le", big),
        ("between", big, big + 1),
        ("between", 2.5, 3.5),
        ("gt", int(info.max) - 1),
        ("ge", np.int64(3)),
        ("lt", -1),
        ("gt", -(2**70)),
        ("le", 2**70),
    ]
    ops = {
        "gt": lambda a, t: a > t,
        "ge": lambda a, t: a >= t,
        "lt": lambda a, t: a < t,
        "le": lambda a, t: a <= t,
        "between": lambda a, lo, hi: (a >= lo) & (a <= hi),
    }
    for op, *args in cases:
        # Python ints and object arrays compare exactly, unlike a float64 round trip.
        want = np.array(ops[op](exact, *[a if isinstance(a, float) else int(a) for a in args]))
        for parallel in (False, True):
            got = select(v, op, *args, parallel=parallel)
            np.testing.assert_array_equal(got.to_bools(), want.astype(bool), err_msg=f"{op} {args}")
    assert select(v, "isnan").none() and select(v, "notnan").all()
    np.testing.assert_array_equal(select(v, "in", big + 1, 3).to_bools(), np.isin(exact, [big + 1, 3]))


def test_int64_threshold_past_float_precision():
    big = 2**60
    v = np.array([big, big + 1], dtype=np.int64)
    # float(big + 1) == big, so a float comparison would select nothing here.
    assert list(select(v, "ge", big + 1).to_indices()) == [1]
    assert list(select(v, "gt", big).to_indices()) == [1]
    # A float threshold is compared exactly against the integers too.
    assert list(select(v, "gt", float(big)).to_indices()) == [1]


def test_decode_bounds_the_length():
    full = b"DSEL\x01\x00\x00\x00" + (2**32 - 1).to_bytes(8, "little") + b"\x01" * 65536
    with pytest.raises(ValueError, match="more than the 5000000 allowed"):
        Selection.decode(full, 5_000_000)
    with pytest.raises(ValueError, match="at most"):
        Selection.decode(b"DSEL\x01\x00\x00\x00" + (2**32).to_bytes(8, "little"), 2**32)
    s = Selection.full(70_000)
    assert Selection.decode(s.encode(), 70_000) == s
    with pytest.raises(ValueError, match="allowed"):
        Selection.decode(s.encode(), 69_999)
    with pytest.raises(TypeError):
        Selection.decode(s.encode())


def test_assign_label_in_place():
    import datashader_rs

    rng = np.random.default_rng(3)
    n = 1000
    codes = rng.integers(-1, 4, n).astype(np.int32)
    flags = rng.random(n) < 0.3
    sel = Selection.from_bools(flags)
    want = codes.copy()
    want[flags] = 7
    changed = datashader_rs.assign_label(codes, sel, 7)
    np.testing.assert_array_equal(codes, want)
    assert changed == int(flags.sum())
    assert datashader_rs.assign_label(codes, sel, 7) == 0
    with pytest.raises(ValueError):
        datashader_rs.assign_label(codes[:-1].copy(), sel, 1)
    with pytest.raises((TypeError, ValueError)):
        datashader_rs.assign_label(codes.astype(np.int64), sel, 1)
    frozen = codes.copy()
    frozen.flags.writeable = False
    with pytest.raises(TypeError, match="writeable"):
        datashader_rs.assign_label(frozen, sel, 1)
