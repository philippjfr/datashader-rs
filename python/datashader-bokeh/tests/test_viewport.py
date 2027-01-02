"""Viewport hybrid: server aggregates for wide views, rows of a resident region for small ones.

The unit tests play the browser by setting ``aggregate_request`` from JSON. The Bokeh server test
zooms into a region under the budget and checks that the frame the browser draws from the shipped
rows is identical to the server's for the same view, that views inside the region need no
requests and that views outside it go back to the server.
"""

import os
import textwrap
import threading

import numpy as np
import pandas as pd
import pytest
from server_stub import ScanIndex

from datashader_bokeh import DatashaderRenderer, ViewportHybrid
from datashader_bokeh.resolver import Limits
from helpers import BACKENDS, POINTS_STATE_JS, bokeh_serve, grab_frame, in_session, zoom
from test_capabilities import REPORT
from test_server_aggregation import AGG_JS, STATE_JS, WAIT_SETTLED, open_raw, set_view

TESTS = os.path.dirname(os.path.abspath(__file__))
N = 2000


def make(n=N, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "x": rng.uniform(0, 10, n),
        "y": rng.uniform(0, 10, n),
        "v": rng.normal(0, 1, n),
        "cat": pd.Categorical(rng.choice(["a", "b", "c"], n)),
    }


def renderer(**kw):
    return DatashaderRenderer(x="x", y="y", values="v", category="cat", **kw)


class Recorder:
    def __init__(self):
        self.requests = []

    def __call__(self, columns, request):
        self.requests.append(request)
        ncat = (len(request["categories"]),) if request["agg"] == "count_cat" else ()
        return np.zeros((request["height"], request["width"], *ncat), np.uint32)


def hybrid(r, data=None, **kw):
    data = make() if data is None else data
    agg = Recorder()
    index = ScanIndex(np.asarray(data["x"], np.float32), np.asarray(data["y"], np.float32))
    return ViewportHybrid(r, data, aggregate=agg, index=index, **kw), agg, index


def request(r, rid):
    return {
        "id": rid,
        "x_range": [0, 1],
        "y_range": [0, 1],
        "width": 40,
        "height": 30,
        "agg": r.agg,
        "values": r.values,
        "category": r.category,
        "categories": r.categories,
    }


def ask(r, xr, yr, rid=0):
    r.set_from_json("aggregate_request", {**request(r, rid), "x_range": list(xr), "y_range": list(yr)})


def in_box(h, box):
    x, y = h.columns["x"], h.columns["y"]
    (x0, x1), (y0, y1) = box
    return np.flatnonzero((x0 <= x) & (x <= x1) & (y0 <= y) & (y <= y1))


def test_starts_in_server_mode_without_rows():
    r = renderer(agg="count")
    h, _, _ = hybrid(r, budget=100)
    assert r.aggregation == "server" and r.resident_region is None and h.region is None
    assert {k: len(v) for k, v in r.source.data.items()} == dict.fromkeys(h.columns, 0)
    x, y = h.columns["x"], h.columns["y"]
    assert r.data_bounds == (x.min(), x.max(), y.min(), y.max())


def test_wide_views_stay_on_the_server():
    r = renderer(agg="count")
    h, agg, index = hybrid(r, budget=100)
    ask(r, (0, 10), (0, 10))
    assert len(agg.requests) == 1 and agg.requests[0]["origin"] == h.origin
    assert r.aggregate_response is not None
    assert len(r.source.data["x"]) == 0 and r.resident_region is None and h.shipped == 0
    # One count, stopped at the budget rather than walking every row; the view alone is not tried.
    assert index.limits == [100]


def test_small_views_ship_their_rows_and_box():
    r = renderer(agg="mean")
    h, agg, _ = hybrid(r, budget=200, min_margin=0.5, max_margin=0.5)
    ask(r, (4, 5), (4, 5), rid=7)
    box = ((3.5, 5.5), (3.5, 5.5))
    rows = in_box(h, box)
    assert 0 < len(rows) <= 200
    assert r.resident_region == (3.5, 5.5, 3.5, 5.5) == h.region
    assert r.aggregation == "server" and h.shipped == 1 and h.shipped_rows == len(rows)
    for k, col in h.columns.items():
        np.testing.assert_array_equal(r.source.data[k], col[rows])
        assert r.source.data[k].dtype == col.dtype
    # The aggregate answering the same request bins like the browser will: from the renderer's origin.
    [request] = agg.requests
    assert request["id"] == 7
    assert request["origin"] == h.origin == tuple(r.origin) == (h.columns["x"].min(), h.columns["y"].min())


def test_a_hilbert_index_ships_the_same_rows():
    rs = pytest.importorskip("datashader_rs")
    data = make(20_000, seed=3)
    x, y = np.asarray(data["x"], np.float32), np.asarray(data["y"], np.float32)
    order = rs.RowOrder.hilbert(x, y)
    data = {k: (order.apply(np.asarray(v)) if k != "cat" else v.take(order.order)) for k, v in data.items()}
    r = renderer(agg="count")
    agg = Recorder()
    index = rs.HilbertIndex(order.apply(x), order.apply(y))
    h = ViewportHybrid(r, data, aggregate=agg, index=index, budget=2000, min_margin=0.5, max_margin=0.5)
    ask(r, (4, 5), (4, 5))
    rows = in_box(h, ((3.5, 5.5), (3.5, 5.5)))
    assert 0 < len(rows) <= 2000 and h.shipped_rows == len(rows)
    for k, col in h.columns.items():
        np.testing.assert_array_equal(r.source.data[k], col[rows])


def test_a_parquet_file_ships_boxes_with_input_rows(tmp_path):
    rs = pytest.importorskip("datashader_rs")
    data = make(20_000, seed=3)
    data["x"], data["y"] = (np.asarray(data[k], np.float32) for k in "xy")
    rs.write_parquet(
        tmp_path / "p.parquet", data["x"], data["y"], {"v": data["v"], "cat": data["cat"]}, row_group_rows=512
    )
    views = [((0, 10), (0, 10)), ((4, 5), (4, 5))]
    answers = []
    for source in (data, tmp_path / "p.parquet"):
        r = renderer(agg="count_cat")
        h = ViewportHybrid(
            r, source, budget=2000, min_margin=0.5, max_margin=0.5, row_column="row", preview_frames=False
        )
        assert r.categories == ["a", "b", "c"] and h.rows == 20_000
        assert r.data_bounds == (data["x"].min(), data["x"].max(), data["y"].min(), data["y"].max())
        for i, (xr, yr) in enumerate(views):
            ask(r, xr, yr, rid=i)
            answers.append(r.aggregate_response)
        ids = r.source.data["row"]
        (x0, x1), (y0, y1) = (3.5, 5.5), (3.5, 5.5)
        inside = np.flatnonzero((x0 <= data["x"]) & (data["x"] <= x1) & (y0 <= data["y"]) & (data["y"] <= y1))
        np.testing.assert_array_equal(np.sort(ids), inside)
        np.testing.assert_array_equal(r.source.data["x"], data["x"][ids])
        np.testing.assert_array_equal(r.source.data["cat"], data["cat"].codes[ids])
        assert r.source.data["cat"].dtype == np.int8 and r.source.data["x"].dtype == np.float32
        selected = h.service.select({"type": "box", "x_range": (4, 5), "y_range": (4, 5)})
        brute = (4 <= data["x"]) & (data["x"] <= 5) & (4 <= data["y"]) & (data["y"] <= 5)
        np.testing.assert_array_equal(np.asarray(selected.to_indices()), np.flatnonzero(brute))
        h.close()
    # The same aggregates, from memory and from the file.
    assert answers[:2] == answers[2:]


def test_a_parquet_file_draws_the_view_in_tile_mode(tmp_path):
    rs = pytest.importorskip("datashader_rs")
    data = make(5_000, seed=4)
    rs.write_parquet(
        tmp_path / "p.parquet", data["x"], data["y"], {"v": data["v"], "cat": data["cat"]}, row_group_rows=512
    )
    r = renderer(agg="count")
    r.tile_mode = True
    h = ViewportHybrid(r, tmp_path / "p.parquet", preview_frames=False)
    # No tile normalization over row groups: the browser is not told tiles are answered.
    assert not r.tile_server
    with pytest.raises(NotImplementedError):
        h.service.normalization({"level": 3})
    with pytest.raises(ValueError, match="cannot answer tile requests"):
        r.on_tile_request(h.service)
    h.close()


@pytest.mark.parametrize("coordinates", ["lnglat", "mercator"])
def test_a_geoparquet_file_is_read_in_web_mercator(tmp_path, coordinates):
    """GeoParquet points in degrees or Web Mercator are binned as cartesian metres, from a path
    or an opened file."""
    rs = pytest.importorskip("datashader_rs")
    rng = np.random.default_rng(5)
    lon, lat = rng.uniform(-10, 30, 3000), rng.uniform(35, 60, 3000)
    geom = rs.Geometry("point", lon, lat, [], None, "lnglat")
    if coordinates == "mercator":
        geom = geom.to_mercator()
    path = tmp_path / "points.parquet"
    rs.write_geoparquet(path, geom, {"v": rng.normal(size=3000)}, row_group_rows=500)
    view = {"x_range": (-5e5, 2.5e6), "y_range": (4.5e6, 8e6), "width": 40, "height": 30}
    want = geom.to_mercator().aggregate(**view)
    for source in (path, rs.read_geoparquet(path), rs.read_parquet(path)):
        r = DatashaderRenderer(x="geometry.x", y="geometry.y", agg="count")
        h = ViewportHybrid(r, source, preview_frames=False)
        assert h.rows == 3000 and h.points.coordinates == "cartesian"
        np.testing.assert_array_equal(h.service.aggregate({"reduction": "count", **view}), want)
        h.close()


def test_close_stops_answering_tiles():
    r = renderer(agg="count")
    r.tile_mode = True
    pytest.importorskip("datashader_rs")
    h = ViewportHybrid(r, make(), preview_frames=False)
    assert r.tile_server and r._tile_service is h.service
    h.close()
    assert not r.tile_server and r._tile_service is None


def test_a_parquet_file_must_match_the_renderer(tmp_path):
    rs = pytest.importorskip("datashader_rs")
    data = make()
    rs.write_parquet(tmp_path / "p.parquet", data["x"], data["y"], {"cat": data["cat"]}, names=("lon", "lat"))
    with pytest.raises(ValueError, match="coordinates"):
        ViewportHybrid(renderer(agg="count"), tmp_path / "p.parquet")
    rs.write_parquet(tmp_path / "q.parquet", data["x"], data["y"], {"cat": data["cat"]})
    r = DatashaderRenderer(x="x", y="y", category="cat", categories=["c", "b", "a"], agg="count_cat")
    with pytest.raises(ValueError, match="categories"):
        ViewportHybrid(r, tmp_path / "q.parquet")


def test_a_held_box_is_not_sent_again():
    r = renderer(agg="count")
    h, agg, _ = hybrid(r, budget=200, min_margin=0.5, max_margin=0.5)
    ask(r, (4, 5), (4, 5), rid=1)
    assert h.shipped == 1
    # The same view at another size (a full-resolution frame after a coarse one), or a view
    # inside the box asked for before its rows arrived: answered, nothing shipped again.
    ask(r, (4, 5), (4, 5), rid=2)
    ask(r, (4.2, 4.8), (3.6, 5.4), rid=3)
    assert len(agg.requests) == 3 and h.shipped == 1 and r.resident_region == (3.5, 5.5, 3.5, 5.5)
    ask(r, (6, 7), (6, 7), rid=4)
    assert h.shipped == 2 and r.resident_region == (5.5, 7.5, 5.5, 7.5)


def test_box_grows_to_a_share_of_the_budget():
    r = renderer(agg="count")
    h, _, index = hybrid(r, budget=400, box_fraction=0.5)
    view = ((4.5, 5), (4.5, 5))
    ask(r, *view)
    (x0, x1), (y0, y1) = view
    bx0, bx1, by0, by1 = r.resident_region
    margin = (x1 - bx1) / (x0 - x1)
    # The widest doubling of the margin from 0.25 that holds at most half the budget.
    assert margin in (0.25, 0.5, 1, 2, 4, 8, 16) and margin > 0.25
    assert len(r.source.data["x"]) == len(in_box(h, ((bx0, bx1), (by0, by1)))) <= 200
    wider = (np.array([x0, x1]) + np.array([-1, 1]) * 2 * margin * (x1 - x0),) * 2
    assert len(in_box(h, wider)) > 200
    # Every count stopped at the budget.
    assert set(index.limits) == {400}


def test_box_takes_the_smallest_margin_when_only_the_budget_fits():
    r = renderer(agg="count")
    data = make()
    h, _, _ = hybrid(r, data, budget=10**6)
    view, smallest = ((4, 5), (4, 5)), ((3.75, 5.25), (3.75, 5.25))
    h.budget = len(in_box(h, smallest))
    ask(r, *view)
    assert r.resident_region == (3.75, 5.25, 3.75, 5.25) and len(r.source.data["x"]) == h.budget


def test_a_box_no_wider_than_the_view_is_never_shipped():
    """The taxi preview shipped the view itself when its padded box was over the budget."""
    r = renderer(agg="count")
    h, agg, _ = hybrid(r, budget=10**6)
    view, smallest = ((4, 5), (4, 5)), ((3.75, 5.25), (3.75, 5.25))
    assert len(in_box(h, view)) < len(in_box(h, smallest))
    h.budget = len(in_box(h, smallest)) - 1
    ask(r, *view)
    assert len(agg.requests) == 1 and h.shipped == 0 and r.resident_region is None
    assert len(r.source.data["x"]) == 0


def pan_and_zoom(r, h, views):
    """Plays views as the browser would: inside the resident box they stay local, else they ask."""
    frames = 0
    for view in views:
        box = r.resident_region
        (x0, x1), (y0, y1) = view
        if (
            box is not None
            and r.aggregation == "server"
            and box[0] <= x0
            and x1 <= box[1]
            and box[2] <= y0
            and y1 <= box[3]
        ):
            continue
        if r.aggregation == "client":
            continue
        ask(r, *view, rid=frames)
        frames += 1
    return frames, h.shipped


def sweep(start, step, n):
    (x0, x1), (y0, y1) = start
    return [((x0 + i * step, x1 + i * step), (y0, y1)) for i in range(n)]


def test_pans_stay_inside_a_budget_sized_box():
    data = make(20_000, seed=3)
    # Pan right by a fifth of the view, 25 times: four view widths and a half in all.
    views = sweep(((2, 2.5), (5, 5.5)), 0.1, 25)
    fixed = ViewportHybrid(
        r1 := renderer(agg="count"),
        data,
        aggregate=Recorder(),
        index=ScanIndex(np.float32(data["x"]), np.float32(data["y"])),
        budget=5000,
        min_margin=0.5,
        max_margin=0.5,
    )
    grown = ViewportHybrid(
        r2 := renderer(agg="count"),
        data,
        aggregate=Recorder(),
        index=ScanIndex(np.float32(data["x"]), np.float32(data["y"])),
        budget=5000,
    )
    frames_fixed, shipped_fixed = pan_and_zoom(r1, fixed, views)
    frames_grown, shipped_grown = pan_and_zoom(r2, grown, views)
    # A fixed half-view margin is left every third pan; a box grown to a quarter of the budget
    # (five view widths across here) holds eight pans or more.
    assert (frames_fixed, shipped_fixed) == (9, 9)
    assert (frames_grown, shipped_grown) == (3, 3)


def test_rows_of_every_view_go_to_client_mode():
    r = renderer(agg="count_cat")
    h, _, _ = hybrid(r, budget=N)
    ask(r, (2, 8), (2, 8))
    # The widened box covers the data: the browser holds the dataset in its own row order.
    assert r.aggregation == "client" and r.resident_region is None and h.region is None
    for k, col in h.columns.items():
        np.testing.assert_array_equal(r.source.data[k], col)


def test_policy_keeps_rows_on_the_server():
    r = renderer(agg="count")
    h, agg, _ = hybrid(r, budget=N, client_rows_allowed=False)
    ask(r, (4, 5), (4, 5))
    assert len(agg.requests) == 1 and h.shipped == 0 and len(r.source.data["x"]) == 0


def test_leaving_the_region_ships_the_next_one():
    r = renderer(agg="count")
    h, _, _ = hybrid(r, budget=300, min_margin=0.5, max_margin=0.5)
    ask(r, (1, 2), (1, 2), rid=0)
    ask(r, (7, 8), (7, 8), rid=1)
    assert h.shipped == 2 and r.resident_region == (6.5, 8.5, 6.5, 8.5)
    np.testing.assert_array_equal(r.source.data["x"], h.columns["x"][in_box(h, ((6.5, 8.5), (6.5, 8.5)))])
    # A wide view after that answers with aggregates and keeps the last region.
    ask(r, (0, 10), (0, 10), rid=2)
    assert h.shipped == 2 and r.resident_region == (6.5, 8.5, 6.5, 8.5)


def ack(r):
    """The browser acknowledges the rows its source holds (after a replace, also an unchanged count)."""
    r.set_from_json("received_rows", None)
    r.set_from_json("received_rows", len(r.source.data["x"]))


def test_a_box_streams_in_chunks_and_becomes_resident_after_the_last():
    data = make(20_000, seed=1)
    r = renderer(agg="count")
    h, _, _ = hybrid(r, data, budget=4000, min_margin=0.5, max_margin=0.5, chunk_rows=200)
    _doc, _session = in_session(r)
    ask(r, (4, 5), (4, 5), rid=0)
    box = ((3.5, 5.5), (3.5, 5.5))
    rows = in_box(h, box)
    assert len(rows) > 3 * 200 and h.shipped == 1
    # The first chunk is out; the region follows the last one, so the browser keeps drawing
    # server frames until every row is resident.
    assert len(r.source.data["x"]) == 200 and r.incoming_rows == len(rows)
    assert r.resident_region is None and h.region == (3.5, 5.5, 3.5, 5.5)
    # Unacknowledged, nothing more is sent; a view inside the box is answered, not shipped again.
    ask(r, (4.2, 4.8), (4.2, 4.8), rid=1)
    assert len(r.source.data["x"]) == 200 and h.shipped == 1
    for _ in range(100):
        if r.resident_region is not None:
            break
        ack(r)
    assert r.resident_region == (3.5, 5.5, 3.5, 5.5)
    assert h.chunks == -(-len(rows) // 200)
    for k, col in h.columns.items():
        np.testing.assert_array_equal(r.source.data[k], col[rows])
        assert r.source.data[k].dtype == col.dtype


def test_extra_and_row_columns_go_with_every_box():
    data = {**make(), "label": np.arange(N, dtype=np.int16) % 5}
    r = renderer(agg="count")
    h, _, _ = hybrid(r, data, budget=200, min_margin=0.5, max_margin=0.5, extra_columns=["label"], row_column="row")
    assert r.row_column == "row"
    # The row numbers are made for each box, not kept for every row.
    assert "row" not in h.columns and h.columns["label"].dtype == np.int16
    assert r.source.data["row"].dtype == np.int32 and len(r.source.data["row"]) == 0
    ask(r, (4, 5), (4, 5))
    rows = in_box(h, ((3.5, 5.5), (3.5, 5.5)))
    assert r.source.data["row"].dtype == np.int32
    np.testing.assert_array_equal(r.source.data["row"], rows)
    np.testing.assert_array_equal(r.source.data["label"], data["label"][rows])


def test_row_column_must_be_a_new_column():
    with pytest.raises(ValueError, match="already a column"):
        hybrid(renderer(agg="count"), make(), budget=200, row_column="x")


def test_close_stops_answering_and_sending():
    data = make(20_000, seed=1)
    r = renderer(agg="count")
    h, agg, _ = hybrid(r, data, budget=4000, min_margin=0.5, max_margin=0.5, chunk_rows=200)
    _doc, _session = in_session(r)
    ask(r, (4, 5), (4, 5), rid=0)
    assert len(r.source.data["x"]) == 200 and h._stream is not None
    h.close()
    assert h.closed and h.region is None and h._stream is None
    # No more chunks, answers, selections or hovers from this hybrid.
    ack(r)
    assert len(r.source.data["x"]) == 200 and r.resident_region is None
    ask(r, (0, 10), (0, 10), rid=1)
    assert len(agg.requests) == 1
    assert getattr(r, "_answered_callbacks", []) == []
    # Another one can take the renderer over.
    h2, agg2, _ = hybrid(r, data, budget=4000)
    ask(r, (0, 10), (0, 10), rid=2)
    assert len(agg2.requests) == 1 and len(agg.requests) == 1
    h.close()
    ask(r, (0, 10), (0, 10), rid=3)
    assert len(agg2.requests) == 2


def test_close_drops_a_background_answer_in_flight():
    r = renderer(agg="count")
    release = threading.Event()

    def slow(columns, request):
        release.wait(5)
        return np.zeros((request["height"], request["width"]), np.uint32)

    data = make()
    index = ScanIndex(np.asarray(data["x"], np.float32), np.asarray(data["y"], np.float32))
    h = ViewportHybrid(r, data, aggregate=slow, index=index, background=True)
    doc, _session = in_session(r)
    ticks = []
    doc.add_next_tick_callback = ticks.append
    ask(r, (0, 10), (0, 10), rid=0)
    pool = r._background["pool"]
    h.close()
    release.set()
    pool.shutdown(wait=True)
    for tick in ticks:
        tick()
    assert r.aggregate_response is None and r.stage_counts["answers"] == 0


def test_a_newer_box_replaces_the_one_on_its_way():
    data = make(20_000, seed=1)
    r = renderer(agg="count")
    h, _, _ = hybrid(r, data, budget=4000, min_margin=0.5, max_margin=0.5, chunk_rows=300)
    _doc, _session = in_session(r)
    ask(r, (1, 2), (1, 2), rid=0)
    ack(r)
    ask(r, (7, 8), (7, 8), rid=1)
    assert h.shipped == 2 and h.cancelled == 1 and h.region == (6.5, 8.5, 6.5, 8.5)
    for _ in range(100):
        if r.resident_region is not None:
            break
        ack(r)
    np.testing.assert_array_equal(r.source.data["x"], h.columns["x"][in_box(h, ((6.5, 8.5), (6.5, 8.5)))])


def zoom_in(r, h, center, spans):
    for i, s in enumerate(spans):
        ask(r, (center[0] - s / 2, center[0] + s / 2), (center[1] - s / 2, center[1] + s / 2), rid=i)


def test_zooming_in_prefetches_the_box_of_the_next_step():
    data = make(20_000, seed=2)
    r = renderer(agg="count")
    h, _, _ = hybrid(r, data, budget=1000, min_margin=0.25, max_margin=0.25)
    # 200 rows per unit square: the 0.25-margin box of a view 1.6 wide holds about 1150 rows,
    # that of a view 0.8 wide about 290.
    zoom_in(r, h, (5, 5), [3.2, 1.6])
    assert h.shipped == 1 and h.prefetched == 1
    # The box of the view half as wide about the same centre: (4.6, 5.4) widened by a quarter.
    assert r.resident_region == pytest.approx((4.4, 5.6, 4.4, 5.6))
    # The next step lands inside it: nothing is shipped again.
    zoom_in(r, h, (5, 5), [0.8])
    assert h.shipped == 1


def test_prefetch_follows_the_zoom_anchor():
    data = make(20_000, seed=2)
    r = renderer(agg="count")
    h, _, _ = hybrid(r, data, budget=1000, min_margin=0.25, max_margin=0.25)
    # Zooming about (3, 7), as a wheel over that point does.
    ask(r, (1.0, 5.0), (5.0, 9.0), rid=0)
    ask(r, (2.0, 4.0), (6.0, 8.0), rid=1)
    assert h.prefetched == 1
    bx0, bx1, by0, by1 = r.resident_region
    assert bx0 < 2.5 < 3.5 < bx1 and by0 < 6.5 < 7.5 < by1
    assert (bx0 + bx1) / 2 == pytest.approx(3) and (by0 + by1) / 2 == pytest.approx(7)


def test_no_prefetch_when_not_zooming_in():
    data = make(20_000, seed=2)
    r = renderer(agg="count")
    h, _, _ = hybrid(r, data, budget=1000, min_margin=0.25, max_margin=0.25)
    ask(r, (3.4, 6.6), (3.4, 6.6), rid=0)
    ask(r, (3.6, 6.8), (3.4, 6.6), rid=1)
    ask(r, (1.6, 8.4), (1.6, 8.4), rid=2)
    assert h.shipped == 0
    r2 = renderer(agg="count")
    h2, _, _ = hybrid(r2, data, budget=1000, prefetch_zoom=None, min_margin=0.25, max_margin=0.25)
    zoom_in(r2, h2, (5, 5), [3.2, 1.6])
    assert h2.shipped == 0


def test_moving_away_stops_a_prefetch_on_its_way():
    data = make(20_000, seed=2)
    r = renderer(agg="count")
    h, _, _ = hybrid(r, data, budget=1000, min_margin=0.25, max_margin=0.25, chunk_rows=100)
    _doc, _session = in_session(r)
    zoom_in(r, h, (5, 5), [3.2, 1.6])
    assert h.prefetched == 1 and h.region is not None and r.resident_region is None
    ack(r)
    # The same view again (the full-resolution frame after a coarse one) and the next zoom step
    # keep the box on its way rather than starting another.
    ask(r, (4.2, 5.8), (4.2, 5.8), rid=2)
    ask(r, (4.45, 5.55), (4.45, 5.55), rid=3)
    assert h.shipped == 1 and h.cancelled == 0 and h._stream is not None
    sent = len(r.source.data["x"])
    # Zooming back out: the box is not needed any more.
    ask(r, (1.6, 8.4), (1.6, 8.4), rid=4)
    assert h.cancelled == 1 and h.region is None
    ack(r)
    assert len(r.source.data["x"]) == sent and r.resident_region is None


def test_panning_off_a_box_on_its_way_stops_it():
    data = make(20_000, seed=2)
    r = renderer(agg="count")
    h, _, _ = hybrid(r, data, budget=1000, min_margin=0.25, max_margin=0.25, chunk_rows=100)
    _doc, _session = in_session(r)
    zoom_in(r, h, (5, 5), [3.2, 1.6])
    assert h.prefetched == 1 and h._stream is not None
    # A pan of the same span whose centre is still inside the box keeps it; one that leaves it stops it.
    ask(r, (4.6, 6.2), (4.2, 5.8), rid=2)
    assert h.cancelled == 0
    ask(r, (6.2, 7.8), (4.2, 5.8), rid=3)
    assert h.cancelled == 1 and h._stream is None and h.shipped == 1


def test_chunks_wait_while_a_request_is_answered():
    data = make(20_000, seed=1)
    r = renderer(agg="count")
    h, _, _ = hybrid(r, data, budget=4000, min_margin=0.5, max_margin=0.5, chunk_rows=100)
    _doc, _session = in_session(r)
    ask(r, (4, 5), (4, 5), rid=0)
    ack(r)
    # Two chunks in flight after the first acknowledgement.
    assert len(r.source.data["x"]) == 300
    # A request arrives (answered in the background): acknowledgements send nothing until its
    # answer, which then fills the window again.
    h._hold(request(r, 1))
    ack(r)
    ack(r)
    assert len(r.source.data["x"]) == 300
    h._resume(request(r, 1))
    assert len(r.source.data["x"]) == 500
    # An answer that never comes holds the chunks back only until the timeout.
    h._hold(request(r, 2))
    ack(r)
    assert len(r.source.data["x"]) == 500
    h._release(2)
    assert len(r.source.data["x"]) == 700
    # A request answered before the watcher saw it does not hold anything.
    h._resume(request(r, 3))
    h._hold(request(r, 3))
    assert h._holding is None


def caps(mbps):
    return {
        **REPORT,
        "bandwidth": {"mbps": mbps, "bytes": 10**8, "ms": 10**8 * 8 / (mbps * 1000), "source": "measured"},
    }


def test_boxes_take_at_most_box_seconds_to_send():
    data = make(20_000, seed=2)
    limits = Limits(webgpu_rows=10**6, wasm_rows=10**6, cpu_rows=10**6, max_transfer_seconds=100)
    r = renderer(agg="count")
    h, _, _ = hybrid(r, data, limits=limits, box_fraction=1)
    r.set_from_json("capabilities", caps(0.2))
    b = h._client_budget()
    # 0.2 Mbit/s is 25 kB a second: a box of 1 s holds 25000 / bytes per row rows.
    assert h.box_rows == 25_000 // b.transfer_bytes_per_row < h.max_rows
    ask(r, (4, 5), (4, 5))
    assert 0 < len(r.source.data["x"]) <= h.box_rows
    unlimited = ViewportHybrid(
        r2 := renderer(agg="count"),
        data,
        aggregate=Recorder(),
        index=ScanIndex(np.float32(data["x"]), np.float32(data["y"])),
        limits=limits,
        box_fraction=1,
        box_seconds=None,
    )
    r2.set_from_json("capabilities", caps(0.2))
    ask(r2, (4, 5), (4, 5))
    assert unlimited.box_rows == unlimited.max_rows
    assert len(r2.source.data["x"]) > len(r.source.data["x"])
    # Chunks follow the bandwidth too: about 0.1 s each, within their bounds.
    r.set_from_json("capabilities", caps(400))
    assert h.chunk_rows == min(int(400e6 / 8 * 0.1 / b.transfer_bytes_per_row), 262_144)
    r.set_from_json("capabilities", caps(0.2))
    assert h.chunk_rows == 16_384


def test_default_budget_follows_the_capability_report():
    r = renderer(agg="count")
    h, _, index = hybrid(r, limits=Limits(unknown_client_rows=50, webgpu_rows=500, wasm_rows=500, cpu_rows=500))
    assert h.max_rows == 50
    r.set_from_json("capabilities", REPORT)
    assert h.max_rows == 500
    ask(r, (4, 6), (4, 6))
    assert index.limits[0] == 500 and h.shipped == 1


def test_rejects_bad_arguments():
    with pytest.raises(ValueError, match="margin"):
        hybrid(renderer(), min_margin=0)
    with pytest.raises(ValueError, match="margin"):
        hybrid(renderer(), min_margin=2, max_margin=1)
    with pytest.raises(ValueError, match="box_fraction"):
        hybrid(renderer(), box_fraction=1.5)
    with pytest.raises(ValueError, match="budget"):
        hybrid(renderer(), budget=-1)


# ---------------------------------------------------------------- Bokeh server, hand-over is invisible

APP = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, {tests!r})
    import numpy as np
    from bokeh.io import curdoc
    from bokeh.plotting import figure

    from datashader_bokeh import DatashaderRenderer, ViewportHybrid
    import server_stub

    N = 200_000
    idx, pts = server_stub.blobs(N)
    data = {{"x": pts[:, 0], "y": pts[:, 1], "v": np.sin(pts[:, 0] * 1.5) + np.cos(pts[:, 1] * 2.0), "cat": idx}}

    args = curdoc().session_context.request.arguments
    agg = args["agg"][0].decode()
    backend = args["backend"][0].decode()
    chunk = int(args.get("chunk", [b"262144"])[0])
    fig = figure(width=500, height=400, x_range=(-4, 4), y_range=(-3, 4), tools="pan,wheel_zoom")
    r = DatashaderRenderer(x="x", y="y", values="v", category="cat", categories=["a", "b", "c"], agg=agg,
                           how="linear", backend=backend)
    index = server_stub.ScanIndex(pts[:, 0].astype(np.float32), pts[:, 1].astype(np.float32))
    h = ViewportHybrid(r, data, aggregate=server_stub.aggregate, index=index, budget=30_000,
                       min_margin=0.5, max_margin=0.5, chunk_rows=chunk)
    # The test holds the rows back until it has read the server's frame of the same view.
    ship = h._ship
    h._ship = lambda: ship() if r.tags == ["go"] else None
    r.on_change("tags", lambda attr, old, new: ship())
    fig.renderers.append(r)
    points = int(args.get("points", [b"0"])[0])
    if points:
        r.add_points(fig, threshold=points, size=6)
    curdoc().add_root(fig)
    """
)


@pytest.fixture(scope="module")
def app_url(tmp_path_factory):
    d = tmp_path_factory.mktemp("viewport_app")
    (d / "main.py").write_text(APP.format(tests=TESTS))
    with bokeh_serve(d, "?agg=count&backend=cpu") as (url, _):
        yield url


LOCAL = """() => { const d = window.__ds()
  return d.r.model.resident_region != null && d.r.stats.uploads == 1 && !d.r.busy
    && d.r.stats.drawn == d.r.stats.frames && d.r.has_finished() }"""
SOURCE_ROWS = "() => window.__ds().r.model.source.get_length()"


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("agg", ["count", "mean", "count_cat"])
def test_zoom_into_region_is_invisible_and_local(browser, app_url, agg, backend):
    pg = open_raw(browser, f"{app_url}?agg={agg}&backend={backend}")
    try:
        pg.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        # The whole dataset is over the budget: server aggregates, no rows.
        assert pg.evaluate(STATE_JS)["active_backend"] == "server"
        assert pg.evaluate(SOURCE_ROWS) == 0
        # A view of the sparse upper right holds a few thousand points.
        view = ((1.5, 3.0), (1.5, 2.6))
        set_view(pg, *view)
        server_agg = pg.evaluate(AGG_JS)
        server_px, _ = grab_frame(pg)
        assert pg.evaluate(SOURCE_ROWS) == 0
        pg.evaluate('() => { window.__ds().r.model.tags = ["go"] }')
        pg.wait_for_function(LOCAL, timeout=60000)
        state = pg.evaluate(STATE_JS)
        assert state["active_backend"] == backend
        rows = pg.evaluate(SOURCE_ROWS)
        assert 0 < rows <= 30_000
        assert pg.evaluate("() => window.__ds().r.rows_resident") is False
        # The browser timed the answer: the server's aggregate and the rows shipped with it.
        transfer = pg.evaluate("() => window.__ds().r.model.transfer")
        assert transfer["id"] == state["stats"]["requests"] - 1
        assert transfer["bytes"] > rows * 8 and transfer["ms"] > 0
        local_px, _ = grab_frame(pg)
        diff = np.abs(server_px.astype(int) - local_px.astype(int)).max(axis=-1)
        print(f"{agg} {backend}: {rows} rows; {int((diff > 0).sum())} of {diff.size} pixels differ, by {diff.max()}")
        if backend == "cpu":
            # server_stub bins as the JS CPU loop, from the same float32 rows and origin.
            assert server_agg == pg.evaluate(AGG_JS)
            assert (diff == 0).all()
        else:
            # WebGPU may move a point within rounding of a cell edge and shades count_cat on the
            # GPU, which rounds some colours 1/255 away from the CPU shading of the server aggregate.
            assert (diff > 1).mean() < 1e-3

        # Pans and zooms inside the region are aggregated here without a request.
        requests = state["stats"]["requests"]
        set_view(pg, (1.7, 2.7), (1.6, 2.4))
        set_view(pg, (1.2, 2.2), (1.1, 1.9))
        state = pg.evaluate(STATE_JS)
        assert state["stats"]["requests"] == requests and state["stats"]["uploads"] == 1
        assert state["active_backend"] == backend

        # Zooming out of it goes back to server aggregates; the rows stay for a return.
        set_view(pg, (-4, 4), (-3, 4))
        state = pg.evaluate(STATE_JS)
        assert state["stats"]["requests"] == requests + 1 and state["active_backend"] == "server"
        assert pg.evaluate(SOURCE_ROWS) == rows
        set_view(pg, (1.5, 3.0), (1.5, 2.6))
        state = pg.evaluate(STATE_JS)
        assert state["stats"]["requests"] == requests + 1 and state["stats"]["uploads"] == 1
        assert not pg.errors, pg.errors
    finally:
        pg.close()


def test_rows_are_timed_against_the_request_they_answer(browser, app_url):
    # The rows shipped after the aggregate of request n may arrive once request n + 1 is out;
    # timing them from n + 1 would make a slow link look fast.
    pg = open_raw(browser, f"{app_url}?agg=count&backend=cpu")
    try:
        pg.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        transfer = pg.evaluate(
            """async () => {
              const v = window.__ds().r, now = performance.now()
              v.transfer_samples.set(1000, {t0: now - 400, bytes: 0, last: 0})
              v.transfer_samples.set(1001, {t0: now - 10, bytes: 0, last: 0})
              v.rows_answer = 1000
              const data = new Map([["x", new Float32Array(50000)], ["y", new Float32Array(50000)]])
              v.model.source.setv({data}, {sync: false})
              await new Promise((resolve) => setTimeout(resolve, 20))
              return v.model.transfer
            }"""
        )
        assert transfer["id"] == 1000 and transfer["bytes"] == 400_000 and transfer["ms"] >= 400
        assert not pg.errors, pg.errors
    finally:
        pg.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_streamed_box_is_uploaded_chunk_by_chunk_and_drawn_once_complete(browser, app_url, backend):
    pg = open_raw(browser, f"{app_url}?agg=count&backend={backend}&chunk=1500")
    try:
        pg.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        view = ((1.5, 3.0), (1.5, 2.6))
        set_view(pg, *view)
        server_px, _ = grab_frame(pg)
        # Records the mode of every frame drawn while the chunks arrive.
        pg.evaluate(
            """() => { const r = window.__ds().r; window.__modes = []
              const tick = () => { window.__modes.push([r.model.resident_region != null, r.model.active_backend,
                r.model.source.get_length()]); if (window.__modes.length < 2000) requestAnimationFrame(tick) }
              requestAnimationFrame(tick) }"""
        )
        pg.evaluate('() => { window.__ds().r.model.tags = ["go"] }')
        pg.wait_for_function(LOCAL, timeout=60000)
        rows = pg.evaluate(SOURCE_ROWS)
        stats = pg.evaluate(STATE_JS)["stats"]
        assert rows > 3 * 1500
        # One upload of the first chunk into buffers sized for the box, the rest appended.
        assert stats["uploads"] == 1 and stats["appends"] >= 1
        modes = pg.evaluate("() => window.__modes")
        # Part of the box never reaches the screen: server frames until the region is set.
        assert all(backend_ == "server" for held, backend_, _ in modes if not held)
        assert any(n < rows and not held for held, _, n in modes)
        assert pg.evaluate(STATE_JS)["active_backend"] == backend
        local_px, _ = grab_frame(pg)
        diff = np.abs(server_px.astype(int) - local_px.astype(int)).max(axis=-1)
        if backend == "cpu":
            assert (diff == 0).all()
        else:
            assert (diff > 1).mean() < 1e-3
        assert not pg.errors, pg.errors
    finally:
        pg.close()


ROWS_IN_VIEW = """([x0, x1, y0, y1]) => {
  const {r} = window.__ds()
  const x = r.model.source.get_column("x"), y = r.model.source.get_column("y")
  const rows = []
  for (let i = 0; i < x.length; i++) {
    if (x[i] >= x0 && x[i] <= x1 && y[i] >= y0 && y[i] <= y1) rows.push(i)
  }
  return rows
}"""


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("agg", ["count_cat", "count"])
def test_markers_inside_the_resident_region(browser, app_url, agg, backend):
    sent = []
    pg = open_raw(browser, f"{app_url}?agg={agg}&backend={backend}&points=500", sent=sent)
    try:
        pg.wait_for_function(WAIT_SETTLED, arg=0, timeout=30000)
        set_view(pg, (1.5, 3.0), (1.5, 2.6))
        # Server aggregates have no rows to draw as markers.
        assert pg.evaluate(POINTS_STATE_JS)["stats"]["points_switches"] == 0
        pg.evaluate('() => { window.__ds().r.model.tags = ["go"] }')
        pg.wait_for_function(LOCAL, timeout=60000)
        # A few hundred of the region's rows in view: drawn as markers from the source.
        view = ((1.5, 2.0), (1.5, 2.0))
        rows = pg.evaluate(ROWS_IN_VIEW, [*view[0], *view[1]])
        assert 0 < len(rows) <= 500
        state = zoom(pg, view, switches=1)
        # The rows of a box around the view, all from the region's source.
        assert state["points_mode"] and set(rows) <= set(state["shown"])
        assert state["drawn_rows"] == len(state["shown"]) <= 500
        # The markers are faded by their overlap, and for count coloured by it, in the browser
        # only: no change of the glyphs' alphas or colours (or the markers' rows and colour
        # column) goes back to the server.
        zoom(pg, ((1.6, 1.9), (1.6, 1.9)))
        glyph = pg.evaluate(
            """() => { const {r} = window.__ds(); const g = r.model.points_renderer.glyph
            return {alpha: r.stats.points_alpha, fill_alpha: g.fill_alpha.value, field: g.fill_color.field ?? null} }"""
        )
        assert glyph["alpha"] is not None and glyph["alpha"] < 1 and glyph["fill_alpha"] == glyph["alpha"]
        assert glyph["field"] == ("__ds_density_color" if agg == "count" else "cat"), glyph
        texts = [f for f in sent if isinstance(f, str)]
        assert any("PATCH-DOC" in f for f in texts)
        for attr in ("fill_alpha", "line_alpha", "fill_color", "line_color", "data"):
            assert not [f for f in texts if f'"attr":"{attr}"' in f], attr
        requests = state["stats"]["requests"]
        # Out of the region the server aggregates again and the markers go.
        set_view(pg, (-4, 4), (-3, 4))
        state = pg.evaluate(POINTS_STATE_JS)
        assert state["stats"]["requests"] == requests + 1
        assert not state["points_mode"] and state["drawn_rows"] == 0 and state["stats"]["points_switches"] == 2
        assert not pg.errors, pg.errors
    finally:
        pg.close()


def test_parquet_points_accepts_subclasses_and_stand_in_readers(tmp_path):
    rs = pytest.importorskip("datashader_rs")
    hv = pytest.importorskip("holoviews")
    hv.extension("bokeh")
    from bokeh.plotting import figure

    from datashader_bokeh.histogram import _projections, add_histogram
    from datashader_bokeh.holoviews import histogram
    from datashader_bokeh.viewport import ViewportHybrid, _parquet_points
    from datashader_bokeh.wire import decode_aggregate

    class SubclassReader(rs.ParquetPoints):
        pass

    class InterfaceReader:
        """Exposes only the documented ParquetPoints reader interface, with no file_id or path."""

        def __init__(self, inner):
            self.x_name = inner.x_name
            self.y_name = inner.y_name
            self.row_ids = inner.row_ids
            self.names = inner.names
            self.bounds = inner.bounds
            self.group_rows = inner.group_rows
            self.group_start = inner.group_start
            self.row_groups = inner.row_groups
            self.extent = inner.extent
            self._inner = inner
            self._cached_x = np.array(
                inner.read_offsets("x", np.arange(inner.row_groups), origin=None),
                copy=True,
                order="C",
            )
            assert self._cached_x.flags.writeable

        def __len__(self):
            return len(self._inner)

        def dtype(self, name):
            return self._inner.dtype(name)

        def categories(self, name):
            return self._inner.categories(name)

        def column_range(self, name):
            return self._inner.column_range(name)

        def groups_box(self, x_range, y_range):
            return self._inner.groups_box(x_range, y_range)

        def read(self, name, groups):
            return self._inner.read(name, groups)

        def read_offsets(self, name, groups, origin=None):
            if name == "x" and origin is None and len(groups) == self.row_groups:
                return self._cached_x
            return self._inner.read_offsets(name, groups, origin=origin)

        def take(self, name, rows):
            return self._inner.take(name, rows)

        def original_rows(self, rows):
            return self._inner.original_rows(rows)

        def batches(self, groups, max_rows):
            return self._inner.batches(groups, max_rows)

    path = tmp_path / "pts.parquet"
    rs.write_parquet(path, np.linspace(0, 1, 128), np.linspace(0, 1, 128))
    req = dict(id=1, width=4, height=1, x_range=[0.0, 1.0], y_range=[0.0, 1.0], agg="count")
    for reader in (SubclassReader(path), InterfaceReader(rs.read_parquet(path))):
        assert _parquet_points(reader) is reader
        r = DatashaderRenderer(x="lon", y="lat")
        h_vp = ViewportHybrid(r, reader, aliases={"lon": "x", "lat": "y"}, preview_frames=False)
        try:
            assert h_vp.points is reader and h_vp.rows == 128
            ask(r, (0, 1), (0, 1), rid=1)
            _, vp_counts = decode_aggregate(r.aggregate_response)
            assert int(vp_counts.sum()) == 128
            assert h_vp.shipped_rows == 128
        finally:
            h_vp.close()

        before_keys = set(_projections.keys())
        direct = add_histogram(figure(), reader, "x")
        assert direct.aggregation == "server" and not direct.source.data
        direct._answer(req)
        _, counts = decode_aggregate(direct.aggregate_response)
        assert int(counts.sum()) == 128

        h = histogram(source=reader, dimension="x")
        assert h.kdims[0].name == "x"
        rendered = hv.render(h)
        (hv_renderer,) = rendered.renderers
        assert hv_renderer.aggregation == "server" and not hv_renderer.source.data
        hv_renderer._answer(req)
        _, hv_counts = decode_aggregate(hv_renderer.aggregate_response)
        assert int(hv_counts.sum()) == 128

        if not hasattr(reader, "file_id"):
            assert set(_projections.keys()) == before_keys
            assert reader._cached_x.flags.writeable
            reader._cached_x[0] = reader._cached_x[0]

    # A ParquetPoints instance without file_id still triggers the datashader-rs version guard.
    stale = SubclassReader(path)
    del stale.file_id
    with pytest.raises(ImportError, match=r"datashader-rs 0\.2\.0 or later"):
        add_histogram(figure(), stale, "x")


def test_dataframe_with_reader_like_columns_stays_in_memory():
    pd = pytest.importorskip("pandas")
    from bokeh.plotting import figure

    from datashader_bokeh.histogram import add_histogram
    from datashader_bokeh.viewport import _parquet_points

    n = 100
    vals = np.linspace(0.0, 1.0, n)
    df = pd.DataFrame(
        {
            "x": vals,
            "y": vals,
            "read": vals,
            "bounds": vals,
            "row_groups": vals,
            "x_name": vals,
            "y_name": vals,
        }
    )
    assert _parquet_points(df) is None

    r = DatashaderRenderer(x="x", y="y")
    h, _, _ = hybrid(r, data=df, preview_frames=False)
    try:
        assert h.points is None
        assert h.rows == n
    finally:
        h.close()

    hist_renderer = add_histogram(figure(), df, "x")
    assert hist_renderer is not None
