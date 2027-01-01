"""Selections and nearest-row hover across aggregation modes.

In client mode a lasso or box runs in the browser on datashader-core's index (datashader-wasm);
in server mode the geometry goes to the server. Both must give the same bitmask, byte for byte,
and the same hover rows. Server aggregation uses server_stub; selection and hover are tested
against both server_stub and (when datashader_rs is installed) datashader_rs.AggregationService.
"""

import base64
import json
import struct
import textwrap
from pathlib import Path

import numpy as np
import pytest
import server_stub
from bokeh.embed import file_html
from bokeh.plotting import figure
from bokeh.resources import INLINE

from datashader_bokeh import DatashaderRenderer
from datashader_bokeh import selection as selection_module
from datashader_bokeh.selection import (
    FULL,
    MAX_VERTICES,
    SELECT_MODES,
    check_cell_request,
    check_hover_request,
    check_selection_request,
    combine_selections,
    decode_selection,
    encode_selection,
    hover_response,
)
from helpers import HELPER_JS, bokeh_serve
from test_hover import HOVER_JS

TESTS = Path(__file__).resolve().parent
FIXTURES = TESTS.parents[2] / "tests" / "fixtures" / "selections.json"

# ---------------------------------------------------------------- wire format (no browser)


def fixture_cases():
    return json.loads(FIXTURES.read_text())["cases"]


@pytest.mark.parametrize("case", fixture_cases(), ids=lambda c: c["name"])
def test_codec_matches_core_fixtures(case):
    mask = np.zeros(case["len"], bool)
    for a, b in case["ranges"]:
        mask[a:b] = True
    mask[np.asarray(case["indices"], dtype=np.int64)] = True
    assert encode_selection(mask).hex() == case["encoded"]
    decoded = decode_selection(bytes.fromhex(case["encoded"]), case["len"])
    assert np.array_equal(decoded, mask) and decoded.sum() == case["count"]


def test_codec_round_trips_random_masks():
    rng = np.random.default_rng(1)
    for n in (1, 63, 64, 65537, 300_001):
        for p in (0.001, 0.3, 0.97):
            mask = rng.random(n) < p
            mask[n // 3 : n // 2] = True
            assert np.array_equal(decode_selection(encode_selection(mask), n), mask)


def test_codec_matches_datashader_rs():
    rs = pytest.importorskip("datashader_rs")
    rng = np.random.default_rng(2)
    mask = rng.random(200_000) < 0.2
    mask[70_000:140_000] = True
    sel = rs.Selection.from_bools(mask)
    assert encode_selection(mask) == sel.encode() == encode_selection(sel)


@pytest.mark.parametrize(
    "bad",
    [
        b"",
        b"XSEL" + bytes(12),
        b"DSEL\x02" + bytes(11),
        b"DSEL\x01\x00\x00\x01" + bytes(8),
        encode_selection(np.ones(10, bool)) + b"\0",
        encode_selection(np.ones(10, bool))[:-1],
        b"DSEL\x01\x00\x00\x00" + (10).to_bytes(8, "little") + b"\x07",
    ],
)
def test_decode_rejects_invalid_bytes(bad):
    with pytest.raises(ValueError):
        decode_selection(bad, 100)


def test_decode_checks_max_len_first():
    buf = b"DSEL\x01\x00\x00\x00" + (2**32 - 1).to_bytes(8, "little") + b"\x01" * 65536
    with pytest.raises(ValueError, match="more than"):
        decode_selection(buf, 1000)


# ---------------------------------------------------------------- request checks (no browser)

POLY = {"type": "poly", "x": [0, 2, 1], "y": [0, 0, 2]}


def test_selection_requests_are_rebuilt():
    req = check_selection_request({"id": 4, "geometry": POLY, "extra": 1})
    assert req["id"] == 4 and req["type"] == "polygon"
    assert req["polygon"].shape == (3, 2) and req["polygon"].dtype == np.float64
    box = check_selection_request({"id": 0, "geometry": {"type": "rect", "x0": 3, "x1": 1, "y0": 0, "y1": 2}})
    assert box == {"id": 0, "mode": "replace", "type": "box", "x_range": (1.0, 3.0), "y_range": (0.0, 2.0)}
    for mode in SELECT_MODES:
        assert check_selection_request({"id": 1, "geometry": POLY, "mode": mode})["mode"] == mode


def test_geojson_positions_may_carry_elevation():
    ring = [[0, 0, 5], [2, 0, 5, 1], [1, 2, 5]]
    req = check_selection_request({"id": 1, "geometry": {"type": "Polygon", "coordinates": [ring]}})
    assert req["coordinates"] == [ring]
    circle = {"type": "Circle", "coordinates": [10, 50], "radius": 1000, "units": "meters", "projection": "mercator"}
    req = check_selection_request({"id": 2, "geometry": circle})
    assert req == {"id": 2, "mode": "replace", **circle}


def test_null_circle_options_and_empty_polygons_are_accepted():
    # As in the browser, where null units and projection mean the defaults.
    req = check_selection_request(
        {"id": 1, "geometry": {"type": "Circle", "coordinates": [1, 2], "radius": 3, "units": None}}
    )
    assert req == {"id": 1, "mode": "replace", "type": "Circle", "coordinates": [1, 2], "radius": 3}
    meters = {"type": "Circle", "coordinates": [1, 2], "radius": 3, "units": "meters", "projection": None}
    assert check_selection_request({"id": 2, "geometry": meters})["projection"] == "lonlat"
    for kind, coords in [("Polygon", []), ("MultiPolygon", []), ("MultiPolygon", [[]])]:
        req = check_selection_request({"id": 3, "geometry": {"type": kind, "coordinates": coords}})
        assert req["coordinates"] == coords


@pytest.mark.parametrize(
    "bad",
    [
        {"geometry": POLY},
        {"id": -1, "geometry": POLY},
        {"id": True, "geometry": POLY},
        {"id": 1, "geometry": {"type": "point", "x": 0, "y": 0}},
        {"id": 1, "geometry": {**POLY, "x": [0, 1]}},
        {"id": 1, "geometry": {**POLY, "y": [0, 1, float("nan")]}},
        {"id": 1, "geometry": {"type": "poly", "x": [0.0] * (MAX_VERTICES + 1), "y": [0.0] * (MAX_VERTICES + 1)}},
        {"id": 1, "geometry": {"type": "rect", "x0": 0, "x1": 1, "y0": 0}},
        {"id": 1, "geometry": None},
        {"id": 1, "geometry": POLY, "mode": "toggle"},
        {"id": 1, "geometry": POLY, "mode": None},
        {"id": 1, "geometry": {"type": "Circle", "coordinates": [True, False], "radius": True}},
        {"id": 1, "geometry": {"type": "Circle", "coordinates": [0, 0], "radius": 1, "units": "kilometers"}},
        {"id": 1, "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [True, 1]]]}},
        {"id": 1, "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1]]]}},
    ],
)
def test_invalid_selection_requests_are_ignored(bad):
    with pytest.raises(ValueError):
        check_selection_request(bad)
    r = DatashaderRenderer(aggregation="server", x="x", y="y")
    seen = []
    r.on_selection_request(seen.append)
    r._answer_selection(bad)
    assert seen == [] and r.selection is None


def test_selection_answer_sets_mask_then_id():
    r = DatashaderRenderer(aggregation="server", x="x", y="y")
    mask = np.zeros(1000, bool)
    mask[10:20] = True
    r.on_selection_request(lambda req: mask)
    order = []
    r.on_change("selection_id", lambda a, o, n: order.append("id"))
    r.on_change("selection", lambda a, o, n: order.append("selection"))
    r._answer_selection({"id": 7, "geometry": POLY})
    assert order == ["selection", "id"] and r.selection_id == 7
    # The same rows again: only the id changes, which is what tells the browser.
    order.clear()
    r._answer_selection({"id": 8, "geometry": POLY})
    assert order == ["id"] and r.selection_id == 8
    assert np.array_equal(r.selection_mask(1000), mask)
    with pytest.raises(ValueError):
        r.selection_mask(999)
    r.set_selection(np.ones(1000, bool))
    assert r.selection_id == -1 and r.selection_mask(1000).all()


A = np.array([1, 1, 0, 0], bool)
B = np.array([1, 0, 1, 0], bool)


@pytest.mark.parametrize(
    ("mode", "current", "expected"),
    [
        ("replace", A, B),
        ("append", A, [1, 1, 1, 0]),
        ("intersect", A, [1, 0, 0, 0]),
        ("subtract", A, [0, 1, 0, 0]),
        ("xor", A, [0, 1, 1, 0]),
        ("append", None, B),
        ("xor", None, B),
        ("intersect", None, [0, 0, 0, 0]),
        ("subtract", None, [0, 0, 0, 0]),
        # A selection of other rows is replaced.
        ("intersect", np.ones(5, bool), B),
    ],
)
def test_combine_selections(mode, current, expected):
    assert combine_selections(current, B, mode).tolist() == np.asarray(expected, bool).tolist()


@pytest.mark.parametrize("as_bytes", [False, True])
def test_selection_answers_combine_by_mode(as_bytes):
    r = DatashaderRenderer(aggregation="server", x="x", y="y")
    answers = []
    seen = []

    def answer(req):
        seen.append(req)
        mask = answers.pop(0)
        return encode_selection(mask) if as_bytes else mask

    r.on_selection_request(answer)
    steps = [
        (A, "intersect", [0, 0, 0, 0]),
        (A, "replace", A),
        (B, "append", [1, 1, 1, 0]),
        (B, "subtract", [0, 1, 0, 0]),
        (A, "xor", [1, 0, 0, 0]),
        (A, "intersect", [1, 0, 0, 0]),
    ]
    for rid, (mask, mode, expected) in enumerate(steps):
        answers.append(mask)
        r._answer_selection({"id": rid, "geometry": POLY, "mode": mode})
        assert r.selection_id == rid
        assert r.selection_mask(4).tolist() == np.asarray(expected, bool).tolist(), mode
    # The callback gets the geometry without the mode.
    assert len(seen) == len(steps) and all("mode" not in q for q in seen)


@pytest.mark.parametrize("rows", [2, 6])
def test_selection_answers_replace_a_selection_of_other_rows(rows):
    r = DatashaderRenderer(aggregation="server", x="x", y="y")
    r.set_selection(np.ones(rows, bool))
    r.on_selection_request(lambda req: B)
    r._answer_selection({"id": 0, "geometry": POLY, "mode": "intersect"})
    assert r.selection_mask(4).tolist() == B.tolist()


def test_selection_answers_decode_the_current_selection_at_the_new_length(monkeypatch):
    # A few bytes from the browser can declare 2**32 - 1 rows of full chunks; the server
    # must not allocate that many rows before finding the length does not match.
    r = DatashaderRenderer(aggregation="server", x="x", y="y")
    r.set_from_json("selection", struct.pack("<4sB3xQ", b"DSEL", 1, 2**32 - 1) + bytes([FULL]) * 65536)
    zeros = np.zeros

    def small_zeros(n, *args, **kwargs):
        assert n <= 1 << 20, f"allocated {n} rows"
        return zeros(n, *args, **kwargs)

    monkeypatch.setattr(selection_module.np, "zeros", small_zeros)
    r.on_selection_request(lambda req: B)
    r._answer_selection({"id": 0, "geometry": POLY, "mode": "append"})
    assert r.selection_id == 0
    assert r.selection_mask(4).tolist() == B.tolist()


def test_hover_requests_and_responses():
    req = check_hover_request({"id": 2, "x": 1, "y": 2, "max_dist": 0.5}, ["v"])
    assert req == {"id": 2, "x": 1.0, "y": 2.0, "max_dist": 0.5, "k": 1, "columns": ["v"]}
    for bad in ({"id": 2, "x": 1, "y": 2, "max_dist": -1}, {"id": 2, "x": 1, "y": 2, "max_dist": 1, "k": 99}):
        with pytest.raises(ValueError):
            check_hover_request(bad, [])
    # Columns outside hover_columns never leave the server.
    resp = hover_response(2, {"rows": np.array([5], np.uint32), "data": {"v": [np.float32(1.5)], "secret": [1]}}, ["v"])
    assert resp == {"id": 2, "rows": [5], "data": {"v": [1.5]}}
    assert hover_response(3, {"row": 4, "data": {"v": float("nan")}}, ["v"]) == {
        "id": 3,
        "rows": [4],
        "data": {"v": [None]},
    }
    r = DatashaderRenderer(aggregation="server", x="x", y="y", hover_columns=["v"])
    r.on_hover_request(lambda q: None)
    r._answer_hover({"id": 9, "x": 0, "y": 0, "max_dist": 1})
    assert r.hover_response == {"id": 9, "rows": [], "data": {}}


def test_cell_request_validation_order():
    # Pixel fields are checked before empty-range pair validation, after finite range parsing.
    with pytest.raises(ValueError, match="invalid cell request: width, height, col and row must be integers"):
        check_cell_request(
            {
                "id": 3,
                "cell": {"x_range": [1, 1], "y_range": [1, 2], "width": False, "height": 2, "col": 0, "row": 0},
            },
            100,
        )
    with pytest.raises(ValueError, match="invalid cell request: the ranges must be non-empty pairs"):
        check_cell_request(
            {
                "id": 3,
                "cell": {"x_range": [1, 1], "y_range": [1, 2], "width": 2, "height": 2, "col": 0, "row": 0},
            },
            100,
        )


# ---------------------------------------------------------------- Bokeh server: client vs server mode

APP = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, {tests!r})
    import numpy as np
    from bokeh.io import curdoc
    from bokeh.models import ColumnDataSource
    from bokeh.plotting import figure

    from datashader_bokeh import DatashaderHoverTool, DatashaderRenderer
    import server_stub

    N = 200_000
    idx, pts = server_stub.blobs(N)
    data = {{"x": pts[:, 0], "y": pts[:, 1], "v": (pts[:, 0] * pts[:, 1]).astype(np.float32), "cat": idx.astype(np.int16)}}

    args = curdoc().session_context.request.arguments
    mode = args["mode"][0].decode()
    impl = args["impl"][0].decode()
    fig = figure(width=500, height=400, x_range=(-4, 4), y_range=(-3, 4), tools="box_select,lasso_select", active_drag="box_select")
    kw = dict(x="x", y="y", category="cat", categories=["a", "b", "c"], hover_columns=["v", "cat"])
    if mode == "server":
        r = DatashaderRenderer(aggregation="server", data_bounds=(-4, 4, -3, 4), **kw)
        r.on_aggregate_request(lambda request: server_stub.aggregate(data, request))
        if impl == "rs":
            from datashader_rs import AggregationService
            import pandas as pd
            svc = AggregationService(data["x"], data["y"], {{"v": data["v"], "cat": pd.Categorical.from_codes(idx, ["a", "b", "c"])}})
            r.on_selection_request(svc.select)
            r.on_hover_request(svc.nearest_rows)
        else:
            r.on_selection_request(lambda request: server_stub.select(data, request))
            r.on_hover_request(lambda request: server_stub.nearest_rows(data, request))
    else:
        r = DatashaderRenderer(source=ColumnDataSource(data), backend="cpu", **kw)
    fig.renderers.append(r)
    fig.add_tools(DatashaderHoverTool(rows=True, row_radius=8))
    curdoc().add_root(fig)
    """
)

N = 200_000


def app_data():
    idx, pts = server_stub.blobs(N)
    return {"x": pts[:, 0], "y": pts[:, 1], "v": (pts[:, 0] * pts[:, 1]).astype(np.float32), "cat": idx}


IMPLS = [
    "stub",
    pytest.param(
        "rs",
        marks=pytest.mark.skipif(
            not __import__("importlib").util.find_spec("datashader_rs"), reason="datashader_rs is not installed"
        ),
    ),
]


@pytest.fixture(scope="module")
def sel_server(tmp_path_factory):
    d = tmp_path_factory.mktemp("sel_app")
    (d / "main.py").write_text(APP.format(tests=str(TESTS)))
    with bokeh_serve(d, "?mode=client&impl=stub") as (url, _):
        yield url


B64 = """(buf) => {
  if (buf == null) return null
  const u = new Uint8Array(buf)
  let s = ""
  for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode(...u.subarray(i, i + 0x8000))
  return btoa(s)
}"""
SELECT_JS = f"""async (geometry) => {{
  const {{r}} = window.__ds()
  const sel = await r.select_geometry(geometry)
  const b64 = ({B64})(r.model.selection)
  return {{count: sel == null ? null : sel.count(), b64, id: r.model.selection_id, stats: {{...r.stats}}}}
}}"""
NEAREST_JS = """async ([x, y, d]) => {
  const {r} = window.__ds()
  return await r.nearest_rows(x, y, d)
}"""


def open_app(browser, url, mode, impl):
    pg = browser.new_page(viewport={"width": 800, "height": 600})
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.goto(f"{url}?mode={mode}&impl={impl}")
    pg.wait_for_function("window.Bokeh && Bokeh.index && Object.keys(Bokeh.index).length > 0", timeout=30000)
    pg.evaluate(HELPER_JS)
    pg.wait_for_function("() => { const d = window.__ds(); return d != null && d.r.stats.frames > 0 }", timeout=30000)
    pg.errors = errors
    return pg


def mask_of(result):
    return decode_selection(base64.b64decode(result["b64"]), N)


# A self-intersecting lasso across two clusters, so the even-odd rule matters.
LASSO = {"type": "poly", "x": [-2.5, 1.8, -0.5, 0.2, 2.2, -2.0], "y": [-2.0, 1.5, 2.4, -1.5, 0.0, 1.0]}
BOX = {"type": "rect", "x0": -1.0, "x1": 1.5, "y0": -0.5, "y1": 2.0}


@pytest.mark.parametrize("impl", IMPLS)
def test_lasso_and_box_give_the_same_bitmask_in_both_modes(browser, sel_server, impl):
    data = app_data()
    results = {}
    for mode in ("client", "server"):
        pg = open_app(browser, sel_server, mode, impl)
        try:
            # The box twice: the second answer has the same bytes as the first.
            results[mode] = [pg.evaluate(SELECT_JS, g) for g in (LASSO, BOX, BOX)]
            assert not pg.errors, pg.errors
        finally:
            pg.close()
    for k, geom in enumerate((LASSO, BOX, BOX)):
        client, server = results["client"][k], results["server"][k]
        # The same bytes, so linked views and the agent see one selection whichever side ran it.
        assert client["b64"] == server["b64"]
        req = check_selection_request({"id": 0, "geometry": geom})
        expected = server_stub.select(data, req)
        assert np.array_equal(mask_of(client), expected)
        assert client["count"] == server["count"] == expected.sum() > 1000
    assert results["client"][2]["stats"]["local_selections"] == 3
    assert results["client"][2]["stats"]["selection_requests"] == 0
    srv = results["server"][2]
    assert srv["stats"]["local_selections"] == 0
    assert srv["stats"]["selection_requests"] == srv["stats"]["server_selections"] == 3
    assert srv["id"] == 2


@pytest.mark.parametrize("mode", ["client", "server"])
def test_geojson_selection_with_hole(browser, sel_server, mode):
    pytest.importorskip("datashader_rs")
    data = app_data()
    x, y = data["x"], data["y"]
    shell = [[-3, -3], [3, -3], [3, 3], [-3, 3], [-3, -3]]
    hole = [[-2, -2], [0, -2], [0, 0], [-2, 0], [-2, -2]]
    inside = (-3 <= x) & (x < 3) & (-3 <= y) & (y < 3)
    excluded = (-2 <= x) & (x < 0) & (-2 <= y) & (y < 0)
    pg = open_app(browser, sel_server, mode, "rs")
    try:
        result = pg.evaluate(SELECT_JS, {"type": "Polygon", "coordinates": [shell, hole]})
        assert not pg.errors, pg.errors
        assert excluded.any() and (inside & ~excluded).any()
        np.testing.assert_array_equal(mask_of(result), inside & ~excluded)
    finally:
        pg.close()


@pytest.mark.parametrize("projection", ["lonlat", "mercator"])
@pytest.mark.parametrize("mode", ["client", "server"])
def test_meter_circle_selection(browser, sel_server, mode, projection):
    pytest.importorskip("datashader_rs")
    data = app_data()
    lon, lat = data["x"], data["y"]
    if projection == "mercator":
        # The app's points read as Web Mercator metres: their lon/lat for the reference.
        lon, lat = np.degrees(lon / 6378137), np.degrees(np.arctan(np.sinh(lat / 6378137)))
        center, meters = [0.0, 0.0], 1.5
    else:
        center, meters = [0.5, 1.0], 150_000.0
    a, b = np.radians(center[1]), np.radians(lat)
    h = np.sin((b - a) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(np.radians(lon - center[0]) / 2) ** 2
    d = 6371008.8 * 2 * np.arcsin(np.sqrt(h))
    circle = {"type": "Circle", "coordinates": center, "radius": meters, "units": "meters", "projection": projection}
    pg = open_app(browser, sel_server, mode, "rs")
    try:
        result = pg.evaluate(SELECT_JS, circle)
        assert not pg.errors, pg.errors
        got = mask_of(result)
        sure = np.abs(d - meters) > meters * 1e-6
        np.testing.assert_array_equal(got[sure], (d <= meters)[sure])
        assert got.sum() > 100
    finally:
        pg.close()


def test_unknown_circle_units_are_rejected_in_client_mode(browser, sel_server):
    pg = open_app(browser, sel_server, "client", "stub")
    try:
        with pytest.raises(Exception, match="unknown radius units"):
            pg.evaluate(SELECT_JS, {"type": "Circle", "coordinates": [0, 0], "radius": 1, "units": "kilometers"})
        bad = [
            {"coordinates": [True, False], "radius": 1},
            {"coordinates": [None, None], "radius": 1},
            {"coordinates": ["1", "0"], "radius": 0.5},
            {"coordinates": [0, 0, 999], "radius": 1},
            {"coordinates": [0, 0], "radius": True},
            {"coordinates": [0, 0], "radius": None},
            {"coordinates": [0, 0], "radius": -1},
        ]
        for shape in bad:
            with pytest.raises(Exception, match="finite center"):
                pg.evaluate(SELECT_JS, {"type": "Circle", **shape})
    finally:
        pg.close()


@pytest.mark.parametrize("impl", IMPLS)
def test_nearest_rows_are_the_same_in_both_modes(browser, sel_server, impl):
    data = app_data()
    probes = [(-1.5, -1.0, 0.05), (1.2, 0.8, 0.01), (3.9, 3.9, 0.01), (0.0, 1.8, 0.0)]
    found = {}
    for mode in ("client", "server"):
        pg = open_app(browser, sel_server, mode, impl)
        try:
            found[mode] = [pg.evaluate(NEAREST_JS, list(p)) for p in probes]
            stats = pg.evaluate("() => ({...window.__ds().r.stats})")
            assert not pg.errors, pg.errors
        finally:
            pg.close()
        key = "local_hovers" if mode == "client" else "server_hovers"
        assert stats[key] == len(probes)
    for (x, y, d), client, server in zip(probes, found["client"], found["server"], strict=True):
        ref = server_stub.nearest_rows(data, {"x": x, "y": y, "max_dist": d, "k": 1, "columns": []})
        assert client["rows"] == server["rows"] == ref["rows"]
        for c in client["rows"]:
            assert server["data"]["cat"] == [int(data["cat"][c])]
            assert client["data"]["cat"] == [int(data["cat"][c])]
            assert client["data"]["v"] == pytest.approx(server["data"]["v"]) == [float(data["v"][c])]
    assert found["client"][2]["rows"] == []


def drag(pg, points):
    pg.mouse.move(*points[0])
    pg.mouse.down()
    for p in points[1:]:
        pg.mouse.move(*p, steps=4)
    pg.mouse.up()


@pytest.mark.parametrize("mode", ["client", "server"])
def test_select_tools_and_row_hover(browser, sel_server, mode):
    pg = open_app(browser, sel_server, mode, "stub")
    try:
        geo = pg.evaluate("() => { const b = window.__ds().view.frame.bbox; return [b.left, b.top] }")
        box = pg.locator(".bk-Canvas, canvas").first.bounding_box()
        sx0, sy0, sx1, sy1 = geo[0] + 120, geo[1] + 90, geo[0] + 300, geo[1] + 250
        # box_select is the active drag tool.
        drag(pg, [(box["x"] + sx0, box["y"] + sy0), (box["x"] + sx1, box["y"] + sy1)])
        pg.wait_for_function("() => window.__ds().r.model.selection != null", timeout=10000)
        sel = pg.evaluate(
            f"() => ({{b64: ({B64})(window.__ds().r.model.selection), stats: {{...window.__ds().r.stats}}}})"
        )
        x0, x1, y0, y1 = pg.evaluate(
            """([a, b, c, d]) => { const {view} = window.__ds(); const f = view.frame
            const [x0, x1] = f.x_scale.r_invert(a, b); const [y0, y1] = f.y_scale.r_invert(c, d)
            return [x0, x1, y0, y1] }""",
            [sx0, sx1, sy0, sy1],
        )
        expected = server_stub.select(
            app_data(), {"type": "box", "x_range": sorted([x0, x1]), "y_range": sorted([y0, y1])}
        )
        mask = decode_selection(base64.b64decode(sel["b64"]), N)
        assert np.array_equal(mask, expected), (mask.sum(), expected.sum(), geo, box, x0, x1, y0, y1)
        key = "local_selections" if mode == "client" else "server_selections"
        assert sel["stats"][key] == 1

        # The hover tool shows the nearest row next to the aggregate value.
        tx, ty = pg.evaluate(
            """() => { const f = window.__ds().view.frame
            return [f.x_scale.compute(-1.5), f.y_scale.compute(-1.0)] }"""
        )
        pg.mouse.move(box["x"] + tx, box["y"] + ty)
        pg.wait_for_function(
            f"() => {{ const h = ({HOVER_JS})(); return h.visible && h.stats.last_row != null && !h.reading }}",
            timeout=10000,
        )
        hover = pg.evaluate(HOVER_JS)
        rows = dict(hover["rows"])
        row = hover["stats"]["last_row"]
        data = app_data()
        assert rows["row"] == str(row)
        assert rows["cat"] == "abc"[data["cat"][row]]
        assert float(rows["v"]) == pytest.approx(float(data["v"][row]), rel=1e-3)
        assert not pg.errors, pg.errors
    finally:
        pg.close()


# ---------------------------------------------------------------- static page: stale answers


@pytest.fixture(scope="module")
def static_url(pages_dir, server):
    fig = figure(width=400, height=300, x_range=(0, 4), y_range=(0, 3))
    fig.renderers.append(DatashaderRenderer(aggregation="server", x="x", y="y", data_bounds=(0, 4, 0, 3)))
    (pages_dir / "selection_stale.html").write_text(file_html(fig, INLINE, "test"))
    return f"{server}/selection_stale.html"


def test_older_server_answers_are_dropped(browser, static_url):
    pg = browser.new_page()
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    try:
        pg.goto(static_url)
        pg.wait_for_function("window.Bokeh && Bokeh.index && Object.keys(Bokeh.index).length > 0", timeout=30000)
        pg.evaluate(HELPER_JS)
        pg.wait_for_function("() => window.__ds() != null", timeout=30000)
        one, two = encode_selection(np.arange(100) < 10), encode_selection(np.arange(100) >= 90)
        out = pg.evaluate(
            f"""async ([one, two]) => {{
          const {{r}} = window.__ds()
          const bytes = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer
          const geom = {{type: "rect", x0: 0, x1: 1, y0: 0, y1: 1}}
          const first = r.select_geometry(geom)
          const second = r.select_geometry(geom)
          const requests = [r.model.selection_request.id]
          // Python answers the later request first, then the older one.
          r.model.setv({{selection_id: 1, selection: bytes(two)}})
          const [a, b] = await Promise.all([first, second])
          r.model.setv({{selection_id: 0, selection: bytes(one)}})
          return {{first: a, second: b.count(), id: r.model.selection_id,
                   b64: ({B64})(r.model.selection), stats: {{...r.stats}}, requests}}
        }}""",
            [base64.b64encode(one).decode(), base64.b64encode(two).decode()],
        )
        assert out["requests"] == [1]
        assert out["first"] is None and out["second"] == 10
        # The stale answer was replaced by the newer selection again.
        assert out["id"] == 1 and base64.b64decode(out["b64"]) == two
        assert out["stats"]["stale_selections"] == 1 and out["stats"]["server_selections"] == 1
        assert not errors, errors
    finally:
        pg.close()


def test_unanswered_hover_request_times_out(browser, static_url):
    # No Python answers on a static page; the hover tool awaits nearest_rows, so it must resolve.
    pg = browser.new_page()
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    try:
        pg.goto(static_url)
        pg.wait_for_function("window.Bokeh && Bokeh.index && Object.keys(Bokeh.index).length > 0", timeout=30000)
        pg.evaluate(HELPER_JS)
        pg.wait_for_function("() => window.__ds() != null", timeout=30000)
        out = pg.evaluate(
            """async () => {
          const {r} = window.__ds()
          const t0 = performance.now()
          const rows = await r.nearest_rows(1, 1, 0.1)
          return {rows, ms: performance.now() - t0, requests: r.stats.hover_requests}
        }"""
        )
        assert out["rows"] is None and out["requests"] == 1
        assert 500 < out["ms"] < 5000
        assert not errors, errors
    finally:
        pg.close()


def test_local_index_concurrent_invalidation():
    import shutil
    import subprocess

    node = shutil.which("node")
    assert node is not None
    subprocess.run([node, "--test", TESTS / "js" / "row_queries.test.mjs"], check=True, timeout=30)
