import numpy as np
import pytest
from bokeh.plotting import figure

from datashader_bokeh import DatashaderRenderer, add_histogram
from datashader_bokeh.wire import decode_aggregate


def test_holoviews_threshold():
    hv = pytest.importorskip("holoviews")
    hv.extension("bokeh")
    from datashader_bokeh.holoviews import histogram

    ds = hv.Dataset({"x": np.arange(10.0)}, kdims=["x"])
    fixed = histogram(ds, "x", datashade_threshold=10, normalize=True)
    assert isinstance(fixed, hv.Histogram)
    assert np.sum(fixed.dimension_values(1) * np.diff(fixed.edges)) == pytest.approx(1)
    h = histogram(ds, "x", datashade_threshold=9).opts(bin_px=7, logy=True)
    (r,) = hv.render(h).renderers
    assert isinstance(r, DatashaderRenderer) and r.histogram and r.bin_px == 7
    np.testing.assert_array_equal(r.source.data["x"], np.arange(10.0))
    assert hv.render(h.opts(density=True, normalize=False)).renderers[0].normalize


def test_histogram_composes_with_shared_x():
    hv = pytest.importorskip("holoviews")
    hv.extension("bokeh")
    from datashader_bokeh.holoviews import histogram

    points = hv.Points((np.arange(12.0), np.arange(12.0)), ["x", "y"])
    h = histogram(points, "x", datashade_threshold=10)
    for other in (points, h):
        layout = hv.render(h + other)
        left, right = [child[0] for child in layout.children]
        assert left.x_range is right.x_range
        assert left.yaxis[0].axis_label == "Count"
    assert len(hv.render(h * hv.VLine(0)).renderers) == 2
    assert len(hv.render(h * h).renderers) == 2


@pytest.mark.parametrize("framewise", [False, True], ids=["holomap", "framewise_dynamic_map"])
def test_histogram_x_range_across_disjoint_frames(framewise):
    """Count histograms share the full x range unless each frame requests its own."""
    hv = pytest.importorskip("holoviews")
    hv.extension("bokeh")
    from datashader_bokeh.holoviews import histogram

    def frame(offset):
        data = hv.Dataset({"x": np.linspace(offset, offset + 1, 50)}, kdims=["x"])
        return histogram(data, "x", datashade_threshold=0).opts(padding=0)

    offsets = [0, 10]
    if framewise:
        frames = hv.DynamicMap(frame, kdims=[hv.Dimension("offset", values=offsets)]).opts(framewise=True)
    else:
        frames = hv.HoloMap({offset: frame(offset) for offset in offsets})
    plot = hv.renderer("bokeh").get_plot(frames)
    for offset in offsets:
        plot.update((offset,))
        x_range = plot.state.x_range
        assert (x_range.start, x_range.end) == ((offset, offset + 1) if framewise else (0, 11))
        assert not plot.state.renderers[0].normalize


def test_histogram_holomap_updates_in_place():
    hv = pytest.importorskip("holoviews")
    hv.extension("bokeh")
    from datashader_bokeh.holoviews import histogram

    def frame(n):
        data = hv.Dataset(dict(x=np.arange(n), group=list("abc")[:n], w=np.ones(n)), kdims=["x", "group", "w"])
        opts = dict(normalize=True, weights="w", agg="mean") if n == 3 else {}
        return histogram(data, "x", category="group", bins=n, **opts)

    plot = hv.renderer("bokeh").get_plot(hv.HoloMap({n: frame(n) for n in (2, 3)}, kdims="n"))
    (r,) = plot.state.renderers
    source = r.source
    assert r.bins == 2 and r.categories == ["a", "b"] and not r.normalize
    assert r.agg == "count_cat" and r.values is None
    plot.update((3,))
    assert plot.state.renderers == [r] and r.source is source
    assert r.bins == 3 and r.categories == ["a", "b", "c"] and r.normalize
    assert r.agg == "mean" and r.values == "w"
    np.testing.assert_array_equal(source.data["x"], [0, 1, 2])
    np.testing.assert_array_equal(source.data["group"], [0, 1, 2])


@pytest.mark.datashader_rs
def test_histogram_dynamic_map_refreshes_server_rows():
    hv = pytest.importorskip("holoviews")
    hv.extension("bokeh")
    from datashader_bokeh.holoviews import histogram

    def frame(n):
        data = hv.Dataset(dict(x=np.arange(n, dtype=float)), kdims=["x"])
        return histogram(data, "x", datashade_threshold=0, server_threshold=2, bins=2)

    stream = hv.streams.Stream.define("Rows", n=2)()
    plot = hv.renderer("bokeh").get_plot(hv.DynamicMap(frame, streams=[stream]))
    (r,) = plot.state.renderers
    assert r.aggregation == "client"
    stream.event(n=3)
    assert r.aggregation == "server" and not r.source.data
    r.set_from_json("aggregate_request", dict(id=0, width=2, height=1, x_range=[0, 4], y_range=[0, 1], agg="count"))
    np.testing.assert_array_equal(decode_aggregate(r.aggregate_response)[1], [[2, 1]])
    stream.event(n=5)
    np.testing.assert_array_equal(decode_aggregate(r.aggregate_response)[1], [[2, 3]])
    stream.event(n=2)
    assert plot.state.renderers == [r] and r.aggregation == "client"
    np.testing.assert_array_equal(r.source.data["x"], [0, 1])


def test_parquet_sessions_share_projected_columns(tmp_path):
    rs = pytest.importorskip("datashader_rs")
    path = tmp_path / "shared.parquet"
    x = np.arange(12, dtype="float32")
    rs.write_parquet(path, x, x, {"c": (np.arange(12) % 2, ["a", "b"]), "w": x}, row_group_rows=4)
    first = rs.read_parquet(path)
    second = rs.read_parquet(path)
    a = add_histogram(figure(), first, "x", category="c", weights="w")
    b = add_histogram(figure(), second, "x", category="c", weights="w")
    assert first.groups_read == 3 * first.row_groups and second.groups_read == 0
    for r in (a, b):
        r._answer(
            dict(
                id=0,
                width=1,
                height=1,
                x_range=[0, 11],
                y_range=[0, 1],
                agg="sum",
                category="c",
                categories=["a", "b"],
                values="w",
            )
        )
        np.testing.assert_array_equal(decode_aggregate(r.aggregate_response)[1].ravel(), [6, 6, 30, 36])

    replacement = tmp_path / "replacement.parquet"
    rs.write_parquet(replacement, x + 1, x)
    replacement.replace(path)
    new = add_histogram(figure(), rs.read_parquet(path), "x")
    assert new.data_bounds[:2] == (1, 12)


def test_parquet_histogram(tmp_path):
    rs = pytest.importorskip("datashader_rs")
    hv = pytest.importorskip("holoviews")
    hv.extension("bokeh")
    from datashader_bokeh.holoviews import histogram

    path = tmp_path / "sample.parquet"
    x = np.arange(6, dtype="float32")
    rs.write_parquet(path, x, x, {"w": x * 2})
    h = histogram(source=rs.read_parquet(path), dimension="x", weights="w", agg="mean", bins=2)
    p = hv.render(h)
    (r,) = p.renderers
    assert not r.source.data and r.aggregation == "server"
    assert (p.x_range.start, p.x_range.end) == (0, 5)
    r._answer(dict(id=0, width=2, height=1, x_range=[0, 4], y_range=[0, 1], agg="mean", values="w"))
    _, result = decode_aggregate(r.aggregate_response)
    np.testing.assert_array_equal(result, [[2, 3], [2, 18]])


def test_missing_categories_and_weights():
    data = dict(x=[0.0, 0.5, 0.5, 1.0], c=["a", None, "b", "b"], w=[1.0, 2.0, np.nan, 3.0])
    r = add_histogram(figure(), data, "x", category="c", weights="w")
    assert r.categories == ["a", "b"]
    np.testing.assert_array_equal(r.source.data["c"], [0, -1, 1, 1])


def test_empty_and_constant():
    for x, bounds in [([], (0, 1)), ([np.nan], (0, 1)), ([1], (0.5, 1.5))]:
        p = figure()
        add_histogram(p, {"x": x}, "x")
        assert (p.x_range.start, p.x_range.end) == bounds


def test_server_histograms_name_the_needed_datashader_rs(monkeypatch):
    import sys
    import types

    monkeypatch.setitem(sys.modules, "datashader_rs", types.ModuleType("datashader_rs"))
    with pytest.raises(ImportError, match=r"datashader-rs 0\.2\.0 or later"):
        add_histogram(figure(), dict(x=np.arange(4.0)), "x", server_threshold=0)


def test_integer_columns_are_flagged_and_padded():
    ints = add_histogram(figure(), dict(x=np.arange(100)), "x", server_threshold=None)
    floats = add_histogram(figure(), dict(x=np.arange(100.0)), "x", server_threshold=None)
    assert ints.integer_x is True and ints.data_bounds[:2] == (-0.5, 99.5)
    assert floats.integer_x is False and floats.data_bounds[:2] == (0.0, 99.0)


def test_holoviews_ylim_reaches_the_renderer():
    hv = pytest.importorskip("holoviews")
    hv.extension("bokeh")
    from datashader_bokeh.holoviews import histogram

    h = histogram(hv.Dataset({"x": np.arange(10.0)}, kdims=["x"]), "x", datashade_threshold=0)
    assert hv.render(h).renderers[0].y_limits is None
    assert hv.render(h.opts(ylim=(0, 50))).renderers[0].y_limits == (0, 50)
    assert hv.render(h.opts(ylim=(None, 7))).renderers[0].y_limits == (None, 7)
    overlay = h.opts(ylim=(0, 50)) * hv.Curve(([0, 9], [0, 100000]))
    assert hv.render(overlay).y_range.end == 50


def test_holoviews_dict_cmap_is_the_color_key():
    hv = pytest.importorskip("holoviews")
    hv.extension("bokeh")
    from datashader_bokeh.holoviews import histogram

    data = hv.Dataset({"x": np.arange(10.0), "c": np.array(list("ab") * 5)}, kdims=["x", "c"])
    colors = {"a": "#ff0000", "b": "#00ff00"}
    renderer = hv.render(histogram(data, "x", category="c").opts(cmap=colors)).renderers[0]
    assert renderer.color_key == colors
    explicit = {"a": "#0000ff", "b": "#ffff00"}
    renderer = hv.render(histogram(data, "x", category="c", color_key=explicit).opts(cmap=colors)).renderers[0]
    assert renderer.color_key == explicit
