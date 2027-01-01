"""Timestamp columns and time windows: conversions, predicates in every unit, and the time part
of the shared parity suite (tests/fixtures/parity/time) on every Python entry point."""

import datetime as dt
import functools
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import datashader_rs
import numpy as np
import pandas as pd
import pytest
from datashader_rs import server
from datashader_rs.time import NAT, TimeColumn, time_window, to_epoch, to_instant

from conftest import gpu_skip_reason

ROOT = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "parity"
MANIFEST = json.loads((ROOT / "time" / "manifest.json").read_text())
CASES = MANIFEST["cases"]
IDS = [c["id"] for c in CASES]
DTYPES = {"float64": "<f8", "uint32": "<u4", "int32": "<i4", "int64": "<i8"}
NS = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}


def _load(entry):
    b = (ROOT / entry["file"]).read_bytes()
    assert hashlib.sha256(b).hexdigest() == entry["sha256"], entry["file"]
    return np.frombuffer(b, dtype=DTYPES[entry["dtype"]])


@functools.cache
def _dataset(name):
    return {k: _load(v) for k, v in MANIFEST["datasets"][name]["columns"].items()}


def _window(case):
    w = case["window"]
    return (None if w["start"] is None else int(w["start"]), None if w["end"] is None else int(w["end"]), w["unit"])


def _want(case):
    e = case["expected"]["float64"]
    return _load(e).reshape(e["shape"])


def _check(case, got, want):
    assert got.shape == want.shape, case["id"]
    if case["agg"] == "mean":
        np.testing.assert_allclose(got, want, rtol=1e-12, err_msg=case["id"])
    else:
        np.testing.assert_array_equal(got, want, err_msg=case["id"])


def _brute(t, unit, start, end, wunit):
    """Rows inside [start, end) as exact integer instants."""
    out = []
    for i, v in enumerate(t.tolist()):
        if v == NAT:
            continue
        inst = v * NS[unit]
        if (start is None or inst >= start * NS[wunit]) and (end is None or inst < end * NS[wunit]):
            out.append(i)
    return out


def test_time_fixtures_match_datashader():
    pytest.importorskip("datashader")
    r = subprocess.run(
        [sys.executable, str(ROOT / "generate.py"), "--check", "--part", "time"], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_to_epoch_numpy_keeps_the_unit_without_copying(unit):
    a = np.array(["2024-05-01T00:00:01", "NaT", "1969-12-31T23:59:59"], dtype=f"datetime64[{unit}]")
    v, u = to_epoch(a)
    assert u == unit and v.dtype == np.int64
    assert np.shares_memory(v, a)
    assert v[1] == NAT
    assert v[2] == -NS["s"] // NS[unit]


def test_to_epoch_conversions():
    d = np.array(["2024-05-01", "NaT"], dtype="datetime64[D]")
    assert to_epoch(d)[1] == "s"
    assert to_epoch(d)[0].tolist() == [1714521600, NAT]
    assert to_epoch(d, "ms")[0].tolist() == [1714521600000, NAT]
    with pytest.raises(ValueError, match="no fixed length"):
        to_epoch(np.array(["2024-05"], dtype="datetime64[M]"))
    with pytest.raises(ValueError, match="needs its unit"):
        to_epoch(np.arange(3))
    assert to_epoch(np.arange(3, dtype=np.int32), "s") == (pytest.approx([0, 1, 2]), "s")
    assert to_epoch([dt.datetime(2024, 5, 1)]) == (pytest.approx([1714521600000000]), "us")


def test_to_epoch_pandas():
    s = pd.Series(pd.to_datetime(["2024-05-01 02:00", None]).astype("datetime64[ns]"))
    v, u = to_epoch(s)
    assert u == "ns" and v.tolist() == [1714528800 * 10**9, NAT]
    # Timezone-aware times are instants: the int64 is UTC.
    berlin = s.dt.tz_localize("Europe/Berlin")
    assert to_epoch(berlin)[0][0] == v[0] - 2 * 3600 * 10**9
    assert to_epoch(pd.DatetimeIndex(s))[0].tolist() == v.tolist()
    v_ms, u_ms = to_epoch(s.astype("datetime64[ms]"))
    assert u_ms == "ms" and v_ms.tolist() == [1714528800000, NAT]


def test_to_epoch_arrow():
    pa = pytest.importorskip("pyarrow")
    arr = pa.array([1, None, 3], type=pa.timestamp("us", tz="UTC"))
    v, u = to_epoch(arr)
    assert u == "us" and v.tolist() == [1, NAT, 3]
    assert to_epoch(pa.chunked_array([arr, arr]))[0].tolist() == [1, NAT, 3] * 2
    assert to_epoch(pa.array([1], type=pa.date32()))[0].tolist() == [86400]
    assert to_epoch(pa.array([5], type=pa.date64())) == (pytest.approx([5]), "ms")


def test_to_instant():
    assert to_instant(None) is None
    assert to_instant(np.datetime64("2024-05-01T00:00:00.123", "ms")) == (1714521600123, "ms")
    assert to_instant("2024-05-01") == (1714521600, "s")
    assert to_instant(pd.Timestamp("2024-05-01", tz="UTC").as_unit("ns")) == (1714521600 * 10**9, "ns")
    assert to_instant(pd.Timestamp("2024-05-01T02:00", tz="Europe/Berlin").as_unit("ms")) == (1714521600000, "ms")
    assert to_instant(pd.Timestamp("2300-01-01").as_unit("s")) == (10413792000, "s")
    assert to_instant(dt.datetime(1970, 1, 1, 0, 0, 1, 5)) == (1_000_005, "us")
    aware = dt.datetime(1970, 1, 1, 1, tzinfo=dt.timezone(dt.timedelta(hours=1)))
    assert to_instant(aware) == (0, "us")
    assert to_instant(dt.date(1970, 1, 2)) == (86400, "s")
    assert to_instant(1500, "ms") == (1500, "ms")
    assert to_instant(1500.0, "ms") == (1500, "ms")
    assert to_instant(1500.25, "ms") == (1_500_250_000, "ns")
    with pytest.raises(TypeError):
        to_instant(True)
    with pytest.raises(ValueError):
        to_instant(float("nan"))
    with pytest.raises(ValueError):
        to_instant(np.datetime64("NaT", "ns"))
    with pytest.raises(ValueError, match="NaT"):
        to_instant(pd.NaT)


def test_to_instant_keeps_sub_millisecond_parts_of_large_floats():
    assert to_instant(1714521600000.25, "ms") == (1714521600000250000, "ns")
    assert to_instant(1714521600.5, "s") == (1714521600500000000, "ns")
    assert to_instant(-1.25, "s") == (-1250000000, "ns")
    tc = TimeColumn(np.array([1714521600000250], dtype=np.int64), "us")
    assert tc.after(1714521600000.25, unit="ms").to_indices().tolist() == [0]
    assert tc.before(1714521600000.25, unit="ms").to_indices().tolist() == []


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("sorted_", [True, False])
def test_windows_in_every_unit(unit, sorted_):
    rng = np.random.default_rng(3)
    t = rng.integers(-(10**12), 10**12, 4000, dtype=np.int64)
    edges = np.array([0, 1, -1, 999, 1000, 1001, 10**6, 10**6 + 1, 10**9 - 1, 10**9, NAT, NAT + 1, 2**63 - 1])
    t = np.r_[t, edges]
    if sorted_:
        t.sort()
    tc = TimeColumn(t, unit)
    assert tc.sorted == sorted_
    bounds = [None, -(10**9), -1, 0, 1, 999, 1000, 10**6, 10**9 + 1, 5 * 10**11]
    for wunit in ("s", "ms", "us", "ns"):
        for a in bounds:
            for b in bounds:
                got = tc.select(a, b, unit=wunit).to_indices().tolist()
                assert got == _brute(t, unit, a, b, wunit), (unit, wunit, a, b)
    a, b = 17, 10**9
    assert tc.between(a, b) == (tc.after(a) & tc.before(b))
    within = datashader_rs.Selection.from_indices(len(t), np.arange(0, len(t), 3, dtype=np.int64))
    assert tc.select(a, b, within=within) == (tc.between(a, b) & within)


def test_time_column_range_and_bounds():
    t = np.array([NAT, 5, 2, 9, NAT], dtype=np.int64)
    tc = TimeColumn(t, "s")
    assert tc.range() == (np.datetime64(2, "s"), np.datetime64(9, "s"))
    assert tc.bounds(2, 9) == (2, 8)
    assert tc.bounds(2500, 9000, unit="ms") == (3, 8)
    assert tc.bounds(5, 5) is None
    assert TimeColumn(np.array([NAT], dtype=np.int64), "s").range() is None
    assert time_window(t, "1970-01-01T00:00:02", "1970-01-01T00:00:06", unit="s").to_indices().tolist() == [1, 2]


def _aggregate(case, selection):
    d = _dataset(case["dataset"])
    xr, yr, w, h = tuple(case["x_range"]), tuple(case["y_range"]), case["width"], case["height"]
    if case["agg"] == "count_cat":
        return datashader_rs.points_count_cat(
            d["x"], d["y"], d["c"], MANIFEST["datasets"][case["dataset"]]["ncat"], xr, yr, w, h, selection=selection
        )
    return datashader_rs.points_aggregate(d["x"], d["y"], xr, yr, w, h, case["agg"], d["v"], selection=selection)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_points_aggregate_in_a_window(case):
    d = _dataset(case["dataset"])
    unit = MANIFEST["datasets"][case["dataset"]]["time_unit"]
    start, end, wunit = _window(case)
    sel = TimeColumn(d["t"], unit).select(start, end, unit=wunit)
    assert sel.count() == case["rows"], case["id"]
    _check(case, _aggregate(case, sel), _want(case))
    # A time-sorted copy is windowed by binary search and picks the same rows.
    order = np.argsort(d["t"], kind="stable")
    st = TimeColumn(d["t"][order], unit)
    assert st.sorted
    rows = np.sort(order[st.select(start, end, unit=wunit).to_indices()])
    np.testing.assert_array_equal(rows, sel.to_indices())


@functools.cache
def _service(name, backend="cpu"):
    d = _dataset(name)
    unit = MANIFEST["datasets"][name]["time_unit"]
    c = pd.Categorical.from_codes(np.where(d["c"] < 0, -1, d["c"]), categories=list(range(4)))
    return server.AggregationService(
        d["x"], d["y"], {"v": d["v"], "c": c}, time=d["t"], time_unit=unit, backend=backend
    )


def _request(case):
    start, end, wunit = _window(case)
    req = {
        "id": 1,
        "x_range": case["x_range"],
        "y_range": case["y_range"],
        "width": case["width"],
        "height": case["height"],
        "reduction": case["agg"],
        "column": "c" if case["agg"] == "count_cat" else "v",
        "time_window": [start, end],
        "time_unit": wunit,
    }
    return req


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_service_in_a_window(case):
    svc = _service(case["dataset"])
    got = svc.aggregate(_request(case))
    _check(case, np.asarray(got), _want(case))
    # Through the wire, with a mask of its own limiting it further: the window applies inside.
    arr, header = server.decode_aggregate(svc.handle(_request(case)))
    assert header["id"] == 1
    _check(case, np.asarray(arr).reshape(_want(case).shape), _want(case))


def test_service_window_and_mask():
    case = next(c for c in CASES if c["agg"] == "count" and c["rows"] > 100)
    svc = _service(case["dataset"])
    n = len(svc)
    mask = np.zeros(n, dtype=bool)
    mask[: n // 2] = True
    d = _dataset(case["dataset"])
    start, end, wunit = _window(case)
    sel = TimeColumn(d["t"], svc.time.unit).select(start, end, unit=wunit) & datashader_rs.Selection.from_bools(mask)
    want = _aggregate(case, sel)
    np.testing.assert_array_equal(svc.aggregate(_request(case), mask=mask), want)
    assert svc.preview(_request(case)) is None


def test_service_window_errors():
    d = _dataset("days_ms")
    svc = server.AggregationService(d["x"], d["y"])
    req = {"x_range": [0, 1], "y_range": [0, 1], "width": 4, "height": 4, "time_window": [0, 1]}
    with pytest.raises(ValueError, match="time column"):
        svc.aggregate(req)
    with pytest.raises(ValueError, match="start, end"):
        server.AggregateRequest.from_dict({**req, "time_window": [0]})
    with pytest.raises(ValueError, match="length"):
        server.AggregationService(d["x"], d["y"], time=d["t"][:-1], time_unit="ms")
    req = server.AggregateRequest.from_dict({**req, "time_window": ["2024-05-01", None]})
    assert req.time_window == ("2024-05-01", None) and req.time_unit == "ms"


@pytest.mark.parametrize("indexed", [False, True])
def test_service_cell_counts_in_a_window(indexed):
    rng = np.random.default_rng(5)
    n = 20_000
    x, y = rng.random(n), rng.random(n)
    cat = pd.Categorical.from_codes(rng.integers(0, 3, n), ["a", "b", "c"])
    t = rng.integers(0, 10 * 86_400_000, n).astype(np.int64)
    svc = server.AggregationService(x, y, {"cat": cat}, time=t, time_unit="ms")
    if indexed:
        svc.index  # noqa: B018
    window = [2 * 86_400_000, 5 * 86_400_000]
    req = {"x_range": [0, 1], "y_range": [0, 1], "width": 7, "height": 5, "column": "cat"}
    want = svc.aggregate({**req, "reduction": "count_cat", "time_window": window})
    assert 0 < int(want.sum()) < n
    for col, row in [(0, 0), (6, 4), (3, 2)]:
        got = svc.cell_counts({**req, "col": col, "row": row, "time_window": window, "time_unit": "ms"})
        assert got == want[row, col].tolist()
    assert svc.cell_counts({**req, "col": 0, "row": 0, "time_window": [5, 5]}) == [0, 0, 0]
    with pytest.raises(ValueError, match="start, end"):
        svc.cell_counts({**req, "col": 0, "row": 0, "time_window": [5]})


def test_service_reads_decimal_string_bounds_exactly():
    t0 = 1714521600000000123
    t = np.array([t0 - 1, t0, t0 + 1, t0 + 2], dtype=np.int64)
    x = np.full(4, 0.5)
    svc = server.AggregationService(x, x, time=t, time_unit="ns")
    req = {"x_range": [0, 1], "y_range": [0, 1], "width": 1, "height": 1, "time_unit": "ns"}
    parsed = server.AggregateRequest.from_dict({**req, "time_window": [str(t0), str(t0 + 2)]})
    assert parsed.time_window == (t0, t0 + 2)
    assert int(np.asarray(svc.aggregate(parsed)).sum()) == 2
    assert int(np.asarray(svc.aggregate({**req, "time_window": [str(-t0), None]})).sum()) == 4


@pytest.mark.skipif(gpu_skip_reason() is not None, reason=str(gpu_skip_reason()))
@pytest.mark.parametrize("name", list(MANIFEST["datasets"]))
def test_gpu_points_in_a_window(name):
    import datashader_rs.gpu as dg

    d = _dataset(name)
    unit = MANIFEST["datasets"][name]["time_unit"]
    pts = dg.Points(d["x"], d["y"], d["v"], codes=d["c"], times=d["t"], time_unit=unit)
    assert pts.time_unit == unit
    for case in (c for c in CASES if c["dataset"] == name):
        start, end, wunit = _window(case)
        xr, yr, w, h = tuple(case["x_range"]), tuple(case["y_range"]), case["width"], case["height"]
        # Numeric bounds of the GPU points are counts of the times' unit: convert exactly.
        window = tuple(None if b is None else np.datetime64(b, wunit) for b in (start, end))
        if case["agg"] == "count_cat":
            got = pts.count_cat(4, xr, yr, w, h, time_window=window)
        else:
            got = pts.aggregate(xr, yr, w, h, case["agg"], time_window=window)
        if case["agg"] in ("sum", "mean"):
            # Fixed-point sums of values that are multiples of 1/8: exact.
            np.testing.assert_allclose(got, _want(case), rtol=1e-6, err_msg=case["id"])
        else:
            _check(case, got, _want(case))
    # A window within a selection, and within its complement.
    case = next(c for c in CASES if c["dataset"] == name and c["agg"] == "count" and c["rows"] > 0)
    start, end, wunit = _window(case)
    window = tuple(None if b is None else np.datetime64(b, wunit) for b in (start, end))
    half = datashader_rs.Selection.from_indices(len(d["x"]), np.arange(len(d["x"]) // 2, dtype=np.int64))
    rows = TimeColumn(d["t"], unit).select(start, end, unit=wunit)
    xr, yr, w, h = tuple(case["x_range"]), tuple(case["y_range"]), case["width"], case["height"]
    for unselected, want_rows in ((False, rows & half), (True, rows - half)):
        got = pts.aggregate(xr, yr, w, h, "count", selection=half, unselected=unselected, time_window=window)
        np.testing.assert_array_equal(got, _aggregate(case, want_rows))


@pytest.mark.skipif(gpu_skip_reason() is not None, reason=str(gpu_skip_reason()))
def test_gpu_points_without_times_refuse_a_window():
    import datashader_rs.gpu as dg

    pts = dg.Points(np.zeros(3, np.float32), np.zeros(3, np.float32))
    assert pts.time_unit is None
    with pytest.raises(ValueError, match="times"):
        pts.aggregate((0, 1), (0, 1), 2, 2, time_window=(0, 1))
