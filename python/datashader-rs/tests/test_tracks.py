"""Tracks against the datashader and shapely oracles in tests/fixtures/parity/tracks.json."""

import json
from pathlib import Path

import datashader_rs as rs
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "parity"
CASES = json.loads((ROOT / "tracks.json").read_text())


def _frame(case):
    df = pd.DataFrame(
        {
            "x": np.array(case["x"], dtype=float),
            "y": np.array(case["y"], dtype=float),
            "v": np.array(case["v"], dtype=float),
            "c": np.array(case["c"], dtype=np.int32),
        }
    )
    ids = case["id"]
    if any(isinstance(i, str) or i is None for i in ids):
        df["id"] = pd.Series(ids, dtype=object)
    else:
        df["id"] = np.array(ids, dtype=np.int64)
    if case["t"] is not None:
        t = np.array(case["t"])
        df["t"] = t.astype(np.int64) if all(isinstance(v, int) for v in case["t"]) else t.astype(float)
    return df


def _tracks(case, dtype=np.float64, **kwargs):
    df = _frame(case)
    if case["coordinates"] != "lnglat":
        df["x"], df["y"] = df["x"].astype(dtype), df["y"].astype(dtype)
    return df, rs.Tracks.from_dataframe(
        df,
        "x",
        "y",
        "id",
        None if case["t"] is None else "t",
        max_gap=case["max_gap"],
        max_jump=case["max_jump"],
        coordinates=case["coordinates"],
        **kwargs,
    )


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_grouping_order_and_parts(case):
    _, tr = _tracks(case)
    assert list(tr.ids) == case["ids"]
    assert tr.count == len(case["ids"])
    assert tr.num_parts == sum(map(len, case["parts"]))
    for t, rows in enumerate(case["rows"]):
        np.testing.assert_array_equal(tr.rows_of(t), rows)
    assert (tr.order is None) == (case["name"] in ("sorted", "sorted-no-time", "lnglat"))


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
@pytest.mark.parametrize("parallel", [False, True])
def test_aggregates_match_datashader(case, parallel):
    df, tr = _tracks(case, parallel=parallel)
    canvas = (case["x_range"], case["y_range"], case["width"], case["height"])
    shape = (case["height"], case["width"])
    for name, want in case["expected"].items():
        if name == "count_cat":
            got = tr.count_cat(df["c"], case["ncat"], *canvas, parallel=parallel)
            want = np.array(want).reshape(*shape, case["ncat"])
        else:
            reduction = "count" if name == "any" else name
            got = tr.aggregate(
                *canvas, reduction, None if name in ("count", "any", "count_tracks") else df["v"], parallel=parallel
            )
            if name == "any":
                got = got > 0
            want = np.array(want, dtype=float).reshape(shape)
        if name in ("sum", "mean") and parallel:
            np.testing.assert_allclose(got, want, rtol=1e-12, equal_nan=True, err_msg=name)
        else:
            np.testing.assert_array_equal(got, want, err_msg=name)


@pytest.mark.parametrize("case", [c for c in CASES if c["coordinates"] != "lnglat"], ids=lambda c: c["name"])
def test_float32_columns(case):
    df, tr = _tracks(case, np.float32)
    assert tr.x.dtype == np.float32
    got = tr.aggregate(case["x_range"], case["y_range"], case["width"], case["height"])
    np.testing.assert_array_equal(got.ravel(), case["expected"]["count"])


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_whole_track_selection_matches_shapely(case):
    df, tr = _tracks(case)
    for region in case["selections"]:
        kind = region["type"]
        if kind == "box":
            got = tr.select_box(region["x_range"], region["y_range"])
        elif kind == "polygon":
            got = tr.select_polygon(np.array(region["polygon"]))
        elif kind == "circle":
            got = tr.select_radius(region["x"], region["y"], region["r"])
        else:
            mask = np.zeros(len(df), bool)
            mask[region["rows"]] = True
            got = tr.select_rows(mask)
        assert sorted(got.ids, key=str) == sorted(region["ids"], key=str), kind
        # Every row of every selected track, and nothing else.
        want_rows = np.zeros(len(df), bool)
        for t in got.tracks.to_indices():
            want_rows[case["rows"][t]] = True
        np.testing.assert_array_equal(got.rows.to_bools(), want_rows)
        assert rs.Selection.decode(got.rows.encode(), len(df)) == got.rows
        assert tr.select_ids(got.ids).tracks == got.tracks


def test_highlight_is_the_selected_tracks_alone():
    case = next(c for c in CASES if c["name"] == "gaps")
    df, tr = _tracks(case)
    canvas = (case["x_range"], case["y_range"], case["width"], case["height"])
    sel = tr.select_polygon(np.array(case["selections"][2]["polygon"]))
    highlight = tr.aggregate(*canvas, tracks=sel)
    # The same as aggregating only those tracks' rows, built as tracks of their own.
    sub = df.iloc[sel.rows.to_indices()]
    alone = rs.Tracks.from_dataframe(sub, "x", "y", "id", "t", max_gap=case["max_gap"])
    np.testing.assert_array_equal(highlight, alone.aggregate(*canvas))
    # A row selection of the same rows gives the same grid.
    np.testing.assert_array_equal(highlight, tr.aggregate(*canvas, selection=sel.rows))
    assert tr.aggregate(*canvas, "count_tracks", tracks=sel).max() <= len(sel.ids)


def test_summary():
    t0 = pd.Timestamp("2024-05-01")
    df = pd.DataFrame(
        {
            "lon": [3.0, 3.1, 3.2, 4.0, 4.0],
            "lat": [54.0, 54.0, 54.0, 55.0, 55.1],
            "mmsi": [7, 7, 7, 9, 9],
            "t": [t0 + pd.Timedelta(minutes=m) for m in (0, 10, 200, 5, 0)],
        }
    )
    tr = rs.Tracks.from_dataframe(df, "lon", "lat", "mmsi", "t", max_gap=pd.Timedelta("1h"), coordinates="lnglat")
    s = tr.summary(0)
    assert s["id"] == 7 and s["points"] == 3 and s["parts"] == 2
    assert s["start"] == np.datetime64(t0) and s["end"] == np.datetime64(t0 + pd.Timedelta(minutes=10 * 20))
    # One 0.1 degree step at 54 N, about 6.54 km on the ground.
    assert s["length"] == pytest.approx(6540, rel=0.01)
    table = tr.summaries()
    assert list(table["id"]) == [7, 9]
    assert table.loc[1, "start"] == t0 and table.loc[1, "end"] == t0 + pd.Timedelta(minutes=5)
    assert table.loc[1, "length"] == pytest.approx(11_120, rel=0.01)
    assert tr.nearest(4.0, 55.05, 1000, coordinates="lnglat") == 1
    assert tr.nearest(0.0, 0.0, 1000, coordinates="lnglat") is None


def test_invalid_inputs():
    x = np.zeros(3)
    with pytest.raises(ValueError):
        rs.Tracks(x, x, np.zeros(2, np.int64))
    with pytest.raises(ValueError):
        rs.Tracks(x, x, np.zeros(3, np.int64), max_jump=-1)
    with pytest.raises(ValueError):
        rs.Tracks(x, x, np.zeros(3, np.int64), np.arange(3.0), max_gap=pd.Timedelta("1s"))
    with pytest.raises(ValueError):
        rs.Tracks(x, x, np.zeros(3, np.int64), coordinates="polar")
    with pytest.raises(ValueError, match="coordinates"):
        rs.Tracks(x, x, np.zeros(3, np.int64)).select_radius(0, 0, 1, coordinates="degrees")
    with pytest.raises(ValueError, match="coordinates"):
        rs.Tracks(x, x, np.zeros(3, np.int64)).select_polygon([(0, 0), (1, 0), (0, 1)], coordinates="degrees")


def _ships():
    lon = np.array([3.0, 3.1, 3.2, 4.0, 4.0])
    lat = np.array([54.0, 54.0, 54.0, 55.0, 55.1])
    return rs.Tracks(lon, lat, np.array([7, 7, 7, 9, 9]), np.arange(5.0), coordinates="lnglat")


def test_lnglat_polygon_inputs():
    tr = _ships()
    ring = [(3.9, 54.9), (4.1, 54.9), (4.1, 55.2), (3.9, 55.2), (3.9, 54.9)]
    geojson = {"type": "Polygon", "coordinates": [[list(p) for p in ring]]}
    wkt = "POLYGON ((" + ", ".join(f"{x} {y}" for x, y in ring) + "))"
    inputs = [
        ring,
        [ring],
        geojson,
        json.dumps(geojson),
        wkt,
        {"type": "MultiPolygon", "coordinates": [[[[x, y, 10.0] for x, y in ring]]]},
    ]
    try:
        import shapely

        inputs += [shapely.Polygon(ring), shapely.to_wkb(shapely.Polygon(ring))]
    except ImportError:
        pass
    for polygon in inputs:
        sel = tr.select_polygon(polygon, coordinates="lnglat")
        assert list(sel.ids) == [9], polygon
        assert list(sel.rows.to_indices()) == [3, 4]
    # Unprojected, the same degrees are nowhere near the tracks in metres.
    assert len(tr.select_polygon(geojson).ids) == 0


def test_time_as_list():
    tr = rs.Tracks([0.0, 1.0, 2.0], [0.0, 1.0, 0.0], [1, 1, 1], [0.0, 1.0, 5.0], max_gap=2.0)
    assert tr.count == 1 and tr.num_parts == 2


def test_numpy_only(monkeypatch):
    import datetime
    import sys

    monkeypatch.setitem(sys.modules, "pandas", None)
    x = np.array([0.0, 1.0, 2.0, 5.0, 6.0])
    t = np.array([0, 60, 7200, 0, 60], dtype="datetime64[s]")
    for gap in (np.timedelta64(1, "h"), datetime.timedelta(hours=1)):
        tr = rs.Tracks(x, x, np.array([1, 1, 1, 2, 2]), t, max_gap=gap)
        assert tr.count == 2 and tr.num_parts == 3
    tr = rs.Tracks(x, x, np.array(["b", "b", "b", "a", "a"]), np.arange(5.0))
    assert list(tr.ids) == ["b", "a"]
    sel = tr.select_ids(["a", "zz"])
    assert list(sel.ids) == ["a"] and list(sel.rows.to_indices()) == [3, 4]
    assert list(tr.select_box((-1, 1.5), (-1, 1.5)).ids) == ["b"]
