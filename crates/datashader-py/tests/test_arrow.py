import json
from pathlib import Path

import numpy as np
import pytest
from datashader_rs import (
    ArrowTable,
    Selection,
    points_aggregate,
    points_count_cat,
    points_count_split,
    read_ipc,
)

FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "arrow"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())
NUMPY = {"float": "float32", "double": "float64"}


def as_expected(values):
    return np.array([np.nan if v is None else v for v in values], dtype=float)


@pytest.mark.parametrize("name", sorted(EXPECTED["cases"]))
@pytest.mark.parametrize("source", ["bytes", "path"])
def test_fixture_matches_pyarrow(name, source):
    case = EXPECTED["cases"][name]
    path = FIXTURES / name
    table = read_ipc(path.read_bytes() if source == "bytes" else path)
    assert isinstance(table, ArrowTable)
    assert table.num_rows == case["num_rows"]
    assert table.names == list(case["columns"])
    for col, exp in case["columns"].items():
        if exp["type"] == "dictionary":
            codes = table[col]
            assert codes.dtype == np.int32
            np.testing.assert_array_equal(codes, exp["codes"])
            np.testing.assert_array_equal(table.codes(col), exp["codes"])
            assert table.categories(col) == exp["categories"]
        elif exp["type"] == "unsupported":
            with pytest.raises(TypeError, match="unsupported type"):
                table[col]
        else:
            values = table[col]
            want = as_expected(exp["values"])
            if np.isnan(want).any() and exp["type"].startswith(("int", "uint")):
                assert values.dtype == np.float64
            else:
                assert values.dtype == NUMPY.get(exp["type"], exp["type"])
            np.testing.assert_array_equal(values.astype(float), want)
            assert table.categories(col) is None


@pytest.mark.parametrize("name", sorted(EXPECTED["errors"]))
def test_bad_fixture_raises(name):
    with pytest.raises(ValueError, match=EXPECTED["errors"][name]):
        read_ipc((FIXTURES / name).read_bytes())


def test_single_batch_columns_view_the_input():
    data = (FIXTURES / "single.arrows").read_bytes()
    table = read_ipc(data)
    buf = np.frombuffer(data, np.uint8)
    for col in ["x", "y", "v", "cat", "code8", "u16", "i64"]:
        assert np.shares_memory(table[col], buf), col
        assert not table[col].flags.writeable
    # int8 codes widen to int32 for count_cat, which copies.
    assert table.codes("code8").dtype == np.int32
    assert not np.shares_memory(table.codes("code8"), buf)


def test_chunked_and_null_columns_are_copies():
    data = (FIXTURES / "chunked.arrows").read_bytes()
    table = read_ipc(data)
    buf = np.frombuffer(data, np.uint8)
    assert not np.shares_memory(table["x"], buf)
    assert table["i64"].dtype == np.float64
    assert np.isnan(table["i64"][0])
    assert table.codes("i64")[0] == -1


def test_mapped_file_stays_alive(tmp_path):
    path = tmp_path / "data.arrows"
    path.write_bytes((FIXTURES / "single.arrows").read_bytes())
    x = read_ipc(path)["x"]
    expected = as_expected(EXPECTED["cases"]["single.arrows"]["columns"]["x"]["values"])
    np.testing.assert_array_equal(x, expected)


def test_unaligned_buffer_is_copied_not_misread():
    data = (FIXTURES / "single.arrows").read_bytes()
    shifted = np.frombuffer(b"\0" + data, np.uint8)[1:]
    x = read_ipc(shifted)["x"]
    assert x.ctypes.data % 8 == 0
    expected = as_expected(EXPECTED["cases"]["single.arrows"]["columns"]["x"]["values"])
    np.testing.assert_array_equal(x, expected)


def test_missing_column():
    table = read_ipc((FIXTURES / "single.arrows").read_bytes())
    with pytest.raises(KeyError, match="nope"):
        table["nope"]
    with pytest.raises(TypeError, match="categories need integers"):
        table.codes("x")


@pytest.mark.parametrize("reduction", ["count", "sum", "mean", "min", "max"])
def test_float32_columns_aggregate_like_float64(reduction):
    rng = np.random.default_rng(3)
    x = rng.normal(size=20_000).astype(np.float32)
    y = rng.normal(size=20_000).astype(np.float32)
    v = (rng.integers(0, 16, size=20_000) / 8).astype(np.float32)
    args = ((-3.0, 3.0), (-3.0, 3.0), 64, 48, reduction)
    got = points_aggregate(x, y, *args, values=v)
    want = points_aggregate(x.astype(float), y.astype(float), *args, values=v.astype(float))
    np.testing.assert_array_equal(got, want)
    # Mixed dtypes convert the float32 columns.
    mixed = points_aggregate(x, y.astype(float), *args, values=v)
    np.testing.assert_array_equal(mixed, want)


def test_arrow_columns_into_count_cat_and_split():
    table = read_ipc((FIXTURES / "chunked.arrows").read_bytes())
    x, y = table["x"], table["y"]
    assert (x.dtype, y.dtype) == (np.float64, np.float32)
    codes = table.codes("cat")
    ncat = len(table.categories("cat"))
    ranges = ((-3.0, 10.0), (-10.0, 10.0))
    got = points_count_cat(x, y, codes, ncat, *ranges, 8, 8)
    want = points_count_cat(x, y.astype(float), codes, ncat, *ranges, 8, 8)
    np.testing.assert_array_equal(got, want)
    assert got.sum() == (codes >= 0).sum()
    sel = Selection.from_bools(codes == 1)
    split = points_count_split(x, y, sel, *ranges, 8, 8)
    assert split[..., 1].sum() == (codes == 1).sum()


def test_pyarrow_round_trip():
    pa = pytest.importorskip("pyarrow")
    rng = np.random.default_rng(0)
    n = 1000
    tbl = pa.table(
        {
            "x": rng.normal(size=n),
            "y": rng.normal(size=n).astype(np.float32),
            "c": pa.array(rng.choice(["a", "b", "c"], size=n)).dictionary_encode(),
        }
    )
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, tbl.schema) as w:
        w.write_table(tbl)
    table = read_ipc(sink.getvalue())
    np.testing.assert_array_equal(table["x"], tbl["x"].to_numpy())
    np.testing.assert_array_equal(table["y"], tbl["y"].to_numpy())
    c = tbl["c"].combine_chunks()
    np.testing.assert_array_equal(table["c"], c.indices.to_numpy())
    assert table.categories("c") == c.dictionary.to_pylist()
